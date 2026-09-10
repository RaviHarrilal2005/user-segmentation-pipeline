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

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from ..config import VALIDATION_KINDS
from . import delta_io
from .provenance import RunProvenance


@dataclass(frozen=True)
class TablePaths:
    """Delta locations: Unity Catalog names in the bundle, paths in the tests.

    `delta_io` resolves which address form each one is; nothing here picks a
    path-only Spark API by hand.
    """

    history: str
    manifest: str
    current: str


def _manifest_is_missing_columns(spark: SparkSession, manifest: str, columns) -> bool:
    """Whether an existing manifest predates a column this build writes.

    A table that does not exist yet is created with the full schema and needs no
    merge, so only a real migration turns merging on.
    """
    if not delta_io.exists(spark, manifest):
        return False
    return bool(set(columns) - set(delta_io.read(spark, manifest).columns))


def _run_already_committed(spark: SparkSession, paths: TablePaths, run_id: str) -> bool:
    if not delta_io.exists(spark, paths.manifest):
        return False
    return (
        delta_io.read(spark, paths.manifest)
        .where(F.col("run_id") == F.lit(run_id))
        .limit(1)
        .count()
        > 0
    )


def publish_run(
    spark: SparkSession,
    assignments: DataFrame,
    paths: TablePaths,
    run_id: str,
    feature_snapshot_id: str,
    provenance: RunProvenance,
) -> str:
    """Append a run to history, commit it in the manifest, then refresh serving.

    `run_id` is the idempotency key.  Delta resolves append conflicts optimistically,
    so two racing jobs can both land history rows; refusing a run_id that is already
    committed keeps the manifest single-valued and makes a retry safe to issue.
    """
    # The invariant belongs at the commit point, with the other publication refusals,
    # rather than only in the job that usually calls this. `RunProvenance.build` writes
    # an empty kind when there is no approval, and nothing in this module looked at it,
    # so "every published run records what it was validated against" was true of the
    # deployed path and not of the function that does the publishing.
    if provenance.business_validation_kind not in VALIDATION_KINDS:
        raise ValueError(
            "Refusing to publish: business_validation_kind is "
            f"{provenance.business_validation_kind!r}, expected one of {VALIDATION_KINDS}"
        )
    if _run_already_committed(spark, paths, run_id):
        raise ValueError(f"run_id {run_id} is already committed; issue a new run_id to republish")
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
    delta_io.append(run_rows, paths.history)

    # --- commit point -------------------------------------------------------
    first = run_rows.select("model_algorithm", "model_k", "segment_mapping_version",
                            "as_of_date").limit(1).collect()[0]
    manifest_row = spark.createDataFrame(
        [(run_id, feature_snapshot_id, str(first["as_of_date"]), str(first["model_algorithm"]),
          int(first["model_k"]), str(first["segment_mapping_version"]), int(row_count),
          published_at, "complete",
          provenance.source_table, provenance.source_delta_version,
          provenance.event_schema_version, provenance.feature_version,
          provenance.lookback_days, provenance.feature_columns,
          provenance.bot_filter_version, provenance.events_excluded_by_bot_filter,
          provenance.users_excluded_by_bot_filter, provenance.code_version,
          provenance.config_digest, provenance.artifact_uri,
          provenance.business_validation_id, provenance.business_validation_kind,
          provenance.business_outcome_metric,
          provenance.business_approved_by, provenance.business_approved_at,
          provenance.business_evidence_uri)],
        schema=("run_id string, feature_snapshot_id string, as_of_date string, "
                "model_algorithm string, model_k int, segment_mapping_version string, "
                "row_count int, published_at timestamp, status string, "
                "source_table string, source_delta_version int, "
                "event_schema_version string, feature_version string, "
                "lookback_days int, feature_columns string, "
                "bot_filter_version string, events_excluded_by_bot_filter int, "
                "users_excluded_by_bot_filter int, code_version string, "
                "config_digest string, artifact_uri string, "
                "business_validation_id string, business_validation_kind string, "
                "business_outcome_metric string, "
                "business_approved_by string, business_approved_at string, "
                "business_evidence_uri string"),
    )
    # Schema merging is enabled only while an existing manifest is genuinely missing
    # columns this build writes -- the one-off provenance migration -- and is off
    # again on the very next append. Leaving it on permanently would mean the run
    # manifest, the table that decides what is servable, silently absorbs any column
    # a future bug adds. A migration is an event, not a setting.
    delta_io.append(
        manifest_row,
        paths.manifest,
        merge_schema=_manifest_is_missing_columns(spark, paths.manifest, manifest_row.columns),
    )
    # ------------------------------------------------------------------------

    rebuild_current(spark, paths)
    return run_id


WITHDRAWN = "withdrawn"


def _resolved_manifest(spark: SparkSession, paths: TablePaths) -> DataFrame:
    """One row per run_id: its latest status.

    The manifest is append-only, so withdrawing a run adds a row rather than editing
    the one already there. That keeps the record of what was served and when, which
    is the point of the table; resolving to the newest row per run_id is what turns
    that history into current state.
    """
    newest = Window.partitionBy("run_id").orderBy(
        F.col("published_at").desc(), F.col("status").asc()
    )
    return (
        delta_io.read(spark, paths.manifest)
        .withColumn("_rank", F.row_number().over(newest))
        .where(F.col("_rank") == 1)
        .drop("_rank")
    )


def withdraw_run(
    spark: SparkSession, paths: TablePaths, run_id: str, reason: str
) -> str | None:
    """Stop serving a published run, and say in the record why.

    A run could be published but never un-published, so anything that reached the
    manifest was servable forever -- including a run made to measure something rather
    than to serve anyone. Deleting it is not the answer: `segment_history` is
    append-only and the fact that it *was* served is exactly what an audit needs.
    This appends a withdrawal instead, so the run keeps its history rows and its
    manifest entry, and stops being eligible for serving.

    Returns the run that serving falls back to, or None if nothing remains.
    """
    if not reason.strip():
        raise ValueError("a withdrawal must record why; serving state is not changed silently")
    if not delta_io.exists(spark, paths.manifest):
        raise ValueError("no manifest exists, so no run has ever been published")

    current = _resolved_manifest(spark, paths).where(F.col("run_id") == F.lit(run_id))
    rows = current.limit(1).collect()
    if not rows:
        raise ValueError(f"run_id {run_id} is not in the manifest")
    if rows[0]["status"] == WITHDRAWN:
        return rebuild_current(spark, paths)

    withdrawal = (
        current.withColumn("status", F.lit(WITHDRAWN))
        .withColumn("published_at", F.lit(datetime.now(tz=timezone.utc)).cast("timestamp"))
        .withColumn("artifact_uri", F.lit(f"withdrawn: {reason}"))
    )
    delta_io.append(withdrawal, paths.manifest)
    return rebuild_current(spark, paths)


def latest_complete_run(spark: SparkSession, paths: TablePaths) -> str | None:
    """The newest complete *as-of date*, breaking same-date ties by publication."""
    if not delta_io.exists(spark, paths.manifest):
        return None
    rows = (
        _resolved_manifest(spark, paths)
        .where(F.col("status") == "complete")
        .orderBy(
            F.col("as_of_date").desc(), F.col("published_at").desc(), F.col("run_id").desc()
        )
        .limit(1)
        .collect()
    )
    return rows[0]["run_id"] if rows else None


def rebuild_current(spark: SparkSession, paths: TablePaths) -> str | None:
    """Materialise the newest complete run. Idempotent; safe to re-run after a crash."""
    run_id = latest_complete_run(spark, paths)
    if run_id is None:
        return None
    # Serving is the newest COMPLETE run as a whole, never each user's latest history
    # row: a run that legitimately drops users would otherwise leave their stale
    # assignments behind and mix two cohorts in one table.
    served = delta_io.read(spark, paths.history).where(F.col("run_id") == F.lit(run_id))
    delta_io.write(
        served.write.format("delta").mode("overwrite").option("overwriteSchema", "true"),
        paths.current,
    )
    return run_id


def read_current(spark: SparkSession, paths: TablePaths) -> DataFrame:
    return delta_io.read(spark, paths.current)
