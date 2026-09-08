"""End-to-end Databricks batch job.

Spark prepares the events and the immutable feature snapshot; the clustering itself
runs on the driver with sklearn, because ~100k users by six features is a single-node
problem and a distributed fit would buy scheduling overhead rather than model quality.
`MAX_DRIVER_POPULATION` makes that boundary explicit: cross it and the job fails
loudly rather than quietly OOM-ing a driver.
"""

import argparse
from dataclasses import dataclass
from datetime import date
from uuid import uuid4

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from ..config import SegmentationConfig
from ..modeling import train_and_select
from .features_spark import build_user_features_spark, filter_bot_traffic
from .provenance import RunProvenance
from .publish_delta import TablePaths, publish_run
from .schema import FEATURE_VERSION, feature_snapshot_id

# Above this the single-node assumption stops holding and the design needs revisiting,
# rather than the driver silently degrading.
MAX_DRIVER_POPULATION = 2_000_000


@dataclass(frozen=True)
class JobPaths:
    events: str
    feature_snapshots: str
    tables: TablePaths


def source_delta_version(spark: SparkSession, path: str) -> int:
    """The input table version this run observed, so the snapshot can be replayed."""
    from delta.tables import DeltaTable

    return int(DeltaTable.forPath(spark, path).history(1).collect()[0]["version"])


@dataclass(frozen=True)
class BotFilterAudit:
    """What the bot rule removed. Unrecorded exclusions are invisible selection bias."""

    events_excluded: int
    users_excluded: int


def build_snapshot(
    spark: SparkSession, paths: JobPaths, config: SegmentationConfig
) -> tuple[str, DataFrame, BotFilterAudit]:
    """Write an immutable feature snapshot and return its identity.

    The snapshot is written once per (as_of_date, lookback, feature version, input
    Delta version).  Re-running the same inputs re-derives the same id, so a repeat
    run overwrites its own partition rather than forking history.
    """
    version = source_delta_version(spark, paths.events)
    snapshot_id = feature_snapshot_id(config.as_of_date, config.lookback_days, version)

    events = spark.read.format("delta").option("versionAsOf", version).load(paths.events)
    kept = filter_bot_traffic(events).cache()
    audit = BotFilterAudit(
        events_excluded=events.count() - kept.count(),
        users_excluded=(
            events.select("user_id").distinct().count()
            - kept.select("user_id").distinct().count()
        ),
    )
    features = build_user_features_spark(kept, config.as_of_date, config.lookback_days)
    (
        features.withColumn("feature_snapshot_id", F.lit(snapshot_id))
        .write.format("delta").mode("overwrite")
        .option("replaceWhere", f"feature_snapshot_id = '{snapshot_id}'")
        .partitionBy("feature_snapshot_id")
        .save(paths.feature_snapshots)
    )
    return snapshot_id, features, audit


def run_job(spark: SparkSession, paths: JobPaths, config: SegmentationConfig) -> int:
    snapshot_id, features, audit = build_snapshot(spark, paths, config)

    population = features.count()
    if population > MAX_DRIVER_POPULATION:
        raise RuntimeError(
            f"{population:,} users exceeds the {MAX_DRIVER_POPULATION:,} single-node "
            "budget; revisit the modelling placement rather than scaling the driver"
        )
    pdf = features.toPandas()
    result = train_and_select(pdf, config)

    if not result.production_eligible:
        print(f"REJECTED feature_snapshot_id={snapshot_id} feature_version={FEATURE_VERSION}")
        print(f"  {result.rejection_reason}")
        return 2

    provenance = RunProvenance.build(
        config,
        source_table=paths.events,
        source_delta_version=source_delta_version(spark, paths.events),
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", required=True, help="Delta path for silver events")
    parser.add_argument("--feature-snapshots", required=True)
    parser.add_argument("--history", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--current", required=True)
    parser.add_argument("--as-of-date", type=date.fromisoformat, required=True)
    parser.add_argument("--lookback-days", type=int, default=30)
    args = parser.parse_args()

    spark = SparkSession.builder.getOrCreate()
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    paths = JobPaths(
        events=args.events,
        feature_snapshots=args.feature_snapshots,
        tables=TablePaths(history=args.history, manifest=args.manifest, current=args.current),
    )
    config = SegmentationConfig(as_of_date=args.as_of_date, lookback_days=args.lookback_days)
    return run_job(spark, paths, config)


if __name__ == "__main__":
    raise SystemExit(main())
