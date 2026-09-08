"""Governed publication onto Delta.

The local parquet reference writes two tables and hopes both land.  That is not a
publication transaction: a crash between the two leaves history ahead of serving, and
two concurrent writers doing read-concatenate-replace silently lose one another's
appends.

This layer removes the failure mode rather than narrowing it.  `segment_history` is
the single source of truth and is only ever appended to.  A run becomes servable when
its `run_id` appears in `segment_run_manifest`, and that manifest append is the commit
point.  `current_segments` is a derived materialisation of "the newest complete run",
so it holds no authoritative state and can be rebuilt at any time.

  crash before the manifest append -> orphan history rows, never served, run re-runs
  crash after  the manifest append -> `rebuild_current` is idempotent, just re-run it

Delta appends are ACID, so concurrent writers cannot clobber each other the way the
parquet rewrite does.
"""

from dataclasses import dataclass
from datetime import datetime, timezone

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


@dataclass(frozen=True)
class TablePaths:
    """Delta locations. Use table names on Unity Catalog; paths keep tests hermetic."""

    history: str
    manifest: str
    current: str


def _append(frame: DataFrame, path: str) -> None:
    frame.write.format("delta").mode("append").option("mergeSchema", "false").save(path)


def _table_exists(spark: SparkSession, path: str) -> bool:
    from delta.tables import DeltaTable

    return DeltaTable.isDeltaTable(spark, path)


def publish_run(
    spark: SparkSession,
    assignments: DataFrame,
    paths: TablePaths,
    run_id: str,
    feature_snapshot_id: str,
) -> str:
    """Append a run to history, commit it in the manifest, then refresh serving."""
    if assignments.limit(1).count() == 0:
        raise ValueError("Refusing to publish an empty segmentation")
    distinct_users = assignments.select("user_id").distinct().count()
    row_count = assignments.count()
    if distinct_users != row_count:
        raise ValueError(
            f"Refusing to publish: {row_count - distinct_users} duplicate user_id rows"
        )

    published_at = datetime.now(tz=timezone.utc)
    run_rows = (
        assignments.withColumn("run_id", F.lit(run_id))
        .withColumn("feature_snapshot_id", F.lit(feature_snapshot_id))
        .withColumn("published_at", F.lit(published_at).cast("timestamp"))
    )
    _append(run_rows, paths.history)

    # --- commit point -------------------------------------------------------
    first = run_rows.select("model_algorithm", "model_k", "segment_mapping_version",
                            "as_of_date").limit(1).collect()[0]
    manifest_row = spark.createDataFrame(
        [(run_id, feature_snapshot_id, str(first["as_of_date"]), str(first["model_algorithm"]),
          int(first["model_k"]), str(first["segment_mapping_version"]), int(row_count),
          published_at, "complete")],
        schema=("run_id string, feature_snapshot_id string, as_of_date string, "
                "model_algorithm string, model_k int, segment_mapping_version string, "
                "row_count int, published_at timestamp, status string"),
    )
    _append(manifest_row, paths.manifest)
    # ------------------------------------------------------------------------

    rebuild_current(spark, paths)
    return run_id


def latest_complete_run(spark: SparkSession, paths: TablePaths) -> str | None:
    """The newest run that reached its commit point, or None if there is none."""
    if not _table_exists(spark, paths.manifest):
        return None
    rows = (
        spark.read.format("delta").load(paths.manifest)
        .where(F.col("status") == "complete")
        .orderBy(F.col("published_at").desc(), F.col("run_id").desc())
        .limit(1)
        .collect()
    )
    return rows[0]["run_id"] if rows else None


def rebuild_current(spark: SparkSession, paths: TablePaths) -> str | None:
    """Materialise the newest complete run. Idempotent; safe to re-run after a crash."""
    run_id = latest_complete_run(spark, paths)
    if run_id is None:
        return None
    served = (
        spark.read.format("delta").load(paths.history).where(F.col("run_id") == F.lit(run_id))
    )
    served.write.format("delta").mode("overwrite").option(
        "overwriteSchema", "true"
    ).save(paths.current)
    return run_id


def read_current(spark: SparkSession, paths: TablePaths) -> DataFrame:
    return spark.read.format("delta").load(paths.current)
