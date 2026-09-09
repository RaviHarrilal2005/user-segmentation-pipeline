"""End-to-end Databricks batch job.

Spark prepares the events and the immutable feature snapshot; the clustering itself
runs on the driver with sklearn, because ~100k users by six features is a single-node
problem and a distributed fit would buy scheduling overhead rather than model quality.
`MAX_DRIVER_POPULATION` makes that boundary explicit: cross it and the job fails
loudly rather than quietly OOM-ing a driver.
"""

import argparse
from dataclasses import dataclass, replace
from datetime import date, timedelta
from uuid import uuid4

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from ..config import SegmentationConfig
from ..modeling import train_and_select
from . import delta_io
from .features_spark import build_user_features_spark, filter_bot_traffic
from .provenance import RunProvenance
from .publish_delta import TablePaths, publish_run
from .schema import FEATURE_VERSION, feature_snapshot_id

# Above this the single-node assumption stops holding and the design needs revisiting,
# rather than the driver silently degrading.
MAX_DRIVER_POPULATION = 2_000_000


@dataclass(frozen=True)
class JobPaths:
    """Delta references: Unity Catalog names from the bundle, paths from the tests."""

    events: str
    feature_snapshots: str
    tables: TablePaths


@dataclass(frozen=True)
class BotFilterAudit:
    """What the bot rule removed. Unrecorded exclusions are invisible selection bias."""

    events_excluded: int
    users_excluded: int


@dataclass(frozen=True)
class Snapshot:
    """A built feature snapshot and the input state it was built from.

    `source_version` is carried out rather than re-read at publication time: reading
    the events table again after the fit would record whatever version had landed in
    the meantime, which is not the version the snapshot actually saw.
    """

    snapshot_id: str
    source_version: int
    features: DataFrame
    audit: BotFilterAudit


def build_snapshot(
    spark: SparkSession, paths: JobPaths, config: SegmentationConfig
) -> Snapshot:
    """Write an immutable feature snapshot and return its identity.

    The snapshot is written once per (as_of_date, lookback, feature version, input
    Delta version).  Re-running the same inputs re-derives the same id, so a repeat
    run overwrites its own partition rather than forking history.
    """
    version = delta_io.latest_version(spark, paths.events)
    snapshot_id = feature_snapshot_id(config.as_of_date, config.lookback_days, version)

    events = delta_io.read(spark, paths.events, version=version)
    kept = filter_bot_traffic(events)
    # Deliberately not cached: serverless compute rejects PERSIST TABLE
    # ([NOT_SUPPORTED_WITH_SERVERLESS]), so `.cache()` fails on the deployed job.
    # Each side is collapsed into one aggregation instead, which costs one extra
    # evaluation of the bot filter but runs on both classic and serverless compute.
    _counts = F.count("*").alias("events"), F.countDistinct("user_id").alias("users")
    before = events.select(*_counts).collect()[0]
    after = kept.select(*_counts).collect()[0]
    audit = BotFilterAudit(
        events_excluded=before["events"] - after["events"],
        users_excluded=before["users"] - after["users"],
    )
    features = build_user_features_spark(kept, config.as_of_date, config.lookback_days)
    delta_io.write(
        features.withColumn("feature_snapshot_id", F.lit(snapshot_id))
        .write.format("delta").mode("overwrite")
        .option("replaceWhere", f"feature_snapshot_id = '{snapshot_id}'")
        .partitionBy("feature_snapshot_id"),
        paths.feature_snapshots,
    )
    return Snapshot(snapshot_id, version, features, audit)


def run_job(spark: SparkSession, paths: JobPaths, config: SegmentationConfig) -> int:
    snapshot = build_snapshot(spark, paths, config)
    snapshot_id, audit = snapshot.snapshot_id, snapshot.audit

    population = snapshot.features.count()
    if population > MAX_DRIVER_POPULATION:
        raise RuntimeError(
            f"{population:,} users exceeds the {MAX_DRIVER_POPULATION:,} single-node "
            "budget; revisit the modelling placement rather than scaling the driver"
        )
    pdf = snapshot.features.toPandas()
    result = train_and_select(pdf, config)

    if not result.production_eligible:
        print(f"REJECTED feature_snapshot_id={snapshot_id} feature_version={FEATURE_VERSION}")
        print(f"  {result.rejection_reason}")
        return 2

    provenance = RunProvenance.build(
        config,
        source_table=paths.events,
        source_delta_version=snapshot.source_version,
        events_excluded=audit.events_excluded,
        users_excluded=audit.users_excluded,
    )
    run_id = publish_run(
        spark, spark.createDataFrame(result.assignments), paths.tables,
        str(uuid4()), snapshot_id, provenance,
    )
    print(
        f"PUBLISHED run_id={run_id} feature_snapshot_id={snapshot_id} "
        f"code_version={provenance.code_version} "
        f"bot_filter={provenance.bot_filter_version} "
        f"excluded_events={audit.events_excluded} excluded_users={audit.users_excluded}"
    )
    return 0


def backfill_as_of_dates(
    spark: SparkSession, paths: JobPaths, as_of_date: date, correction_horizon_days: int
) -> list[date]:
    """Completed dates eligible for correction, in oldest-first order.

    Event ingestion does not currently carry a reliable arrival timestamp, so this
    deliberately reprocesses every already-published date in the window rather than
    guessing which date a new event affects.  A date outside the horizon is never
    selected here; changing that policy requires an explicit manual backfill.
    """
    if correction_horizon_days < 0:
        raise ValueError("correction_horizon_days must be >= 0")
    if correction_horizon_days == 0 or not delta_io.exists(spark, paths.tables.manifest):
        return []

    start = (as_of_date - timedelta(days=correction_horizon_days)).isoformat()
    end = as_of_date.isoformat()
    rows = (
        delta_io.read(spark, paths.tables.manifest)
        .where(
            (F.col("status") == "complete")
            & (F.col("as_of_date") >= F.lit(start))
            & (F.col("as_of_date") < F.lit(end))
        )
        .select("as_of_date")
        .distinct()
        .orderBy("as_of_date")
        .collect()
    )
    return [date.fromisoformat(row["as_of_date"]) for row in rows]


def run_with_correction_horizon(
    spark: SparkSession, paths: JobPaths, config: SegmentationConfig
) -> int:
    """Backfill eligible historical dates, then publish the scheduled date.

    Publishing the scheduled date last makes operational chronology intuitive; the
    serving selector independently orders by `as_of_date`, so an interrupted or
    manually-run older backfill can never replace a newer serving cohort.
    """
    for prior_date in backfill_as_of_dates(
        spark, paths, config.as_of_date, config.correction_horizon_days
    ):
        status = run_job(spark, paths, replace(config, as_of_date=prior_date))
        if status:
            return status
    return run_job(spark, paths, config)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", required=True, help="Delta path for silver events")
    parser.add_argument("--feature-snapshots", required=True)
    parser.add_argument("--history", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--current", required=True)
    parser.add_argument("--as-of-date", type=date.fromisoformat, required=True)
    parser.add_argument("--lookback-days", type=int, default=30)
    parser.add_argument("--correction-horizon-days", type=int, default=7)
    args = parser.parse_args()

    spark = SparkSession.builder.getOrCreate()
    # Serverless compute rejects cluster-level spark_conf, so this line -- not the
    # job definition -- is what keeps the Spark builder's date arithmetic in agreement
    # with the pandas reference. Removing it silently breaks `recency_days` parity.
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    paths = JobPaths(
        events=args.events,
        feature_snapshots=args.feature_snapshots,
        tables=TablePaths(history=args.history, manifest=args.manifest, current=args.current),
    )
    config = SegmentationConfig(
        as_of_date=args.as_of_date,
        lookback_days=args.lookback_days,
        correction_horizon_days=args.correction_horizon_days,
    )
    return run_with_correction_horizon(spark, paths, config)


if __name__ == "__main__":
    raise SystemExit(main())
