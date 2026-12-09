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
from time import perf_counter
from uuid import uuid4

from py4j.protocol import Py4JJavaError
from pyspark.errors import PySparkException
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from .. import tracking
from ..config import VALIDATION_KINDS, BusinessOutcomeApproval, SegmentationConfig
from ..modeling import train_and_select
from ..retail import RETAIL_FEATURE_VERSION, retail_config
from . import delta_io
from .features_spark import build_user_features_spark, filter_bot_traffic
from .provenance import RunProvenance
from .publish_delta import TablePaths, publish_run
from .retail_spark import build_retail_features_spark, validate_retail_silver_schema
from .schema import FEATURE_VERSION, feature_snapshot_id, validate_silver_event_schema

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
    events = delta_io.read(spark, paths.events, version=version)
    if config.feature_set == "retail":
        snapshot_id = feature_snapshot_id(
            config.as_of_date, config.lookback_days, version,
            feature_version=f"retail-{RETAIL_FEATURE_VERSION}",
        )
        validate_retail_silver_schema(events)
        # No bot rule: it judges sessions, and a purchase ledger has none.
        audit = BotFilterAudit(events_excluded=0, users_excluded=0)
        features = build_retail_features_spark(events, config.as_of_date, config.lookback_days)
    else:
        snapshot_id = feature_snapshot_id(config.as_of_date, config.lookback_days, version)
        validate_silver_event_schema(events)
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
    # Read the snapshot back instead of returning the lazy plan that built it.
    # `features` is a multi-shuffle pipeline over the whole event window, so
    # returning it unmaterialised made every later action replay bot filtering,
    # session aggregation and the joins from the source table: the population count
    # and the toPandas() that feeds the model were two more full recomputations on
    # top of the write. The snapshot was just persisted and is one row per user, so
    # reading it back is both far cheaper and stricter -- the model now sees exactly
    # the bytes that were written, rather than a replay that could differ from them.
    # This is what `.cache()` used to buy before serverless rejected it, except that
    # it survives across actions and is durable.
    persisted = (
        delta_io.read(spark, paths.feature_snapshots)
        .where(F.col("feature_snapshot_id") == F.lit(snapshot_id))
        .drop("feature_snapshot_id")
    )
    return Snapshot(snapshot_id, version, persisted, audit)


def perfnow(started: float) -> str:
    return f"{perf_counter() - started:.1f}"


def business_approval_error(config: SegmentationConfig) -> str | None:
    """Return the unmet campaign-publication requirement, if any."""
    approval = config.business_outcome_approval
    if approval is None:
        return "approval record"
    missing = approval.missing_fields()
    return ", ".join(missing) if missing else None


def run_job(spark: SparkSession, paths: JobPaths, config: SegmentationConfig) -> int:
    started = perf_counter()
    # A precondition, not a result: the approval record is fully known before any
    # Spark work starts. Checking it after `train_and_select` -- as this did -- spent
    # the whole pipeline, most of a seventeen-minute run, to reject on a config field
    # that was readable at argument-parse time.
    approval_error = business_approval_error(config)
    if approval_error:
        print(f"REJECTED as_of_date={config.as_of_date.isoformat()} feature_version={FEATURE_VERSION}")
        print(
            "  Campaign publication requires business-outcome approval: "
            f"{approval_error} is missing."
        )
        return 2

    snapshot = build_snapshot(spark, paths, config)
    snapshot_id, audit = snapshot.snapshot_id, snapshot.audit
    print(f"SNAPSHOT_READY feature_snapshot_id={snapshot_id} elapsed_s={perf_counter() - started:.1f}")

    population = snapshot.features.count()
    if population > MAX_DRIVER_POPULATION:
        raise RuntimeError(
            f"{population:,} users exceeds the {MAX_DRIVER_POPULATION:,} single-node "
            "budget; revisit the modelling placement rather than scaling the driver"
        )
    pdf = snapshot.features.toPandas()
    print(
        f"MODEL_INPUT_READY feature_snapshot_id={snapshot_id} users={population} "
        f"elapsed_s={perf_counter() - started:.1f}"
    )
    result = train_and_select(pdf, config)
    phases = " ".join(f"{name}_s={value:.1f}" for name, value in sorted(result.phase_seconds.items()))
    print(
        f"MODEL_EVALUATED feature_snapshot_id={snapshot_id} "
        f"elapsed_s={perfnow(started)} {phases}"
    )

    # The tracked run spans the publication decision rather than wrapping either
    # branch, so a rejected candidate is recorded with its reason and a published one
    # can carry identifiers that do not exist at the same moment: the MLflow artifact
    # location is needed *before* the manifest row that cites it is written, and the
    # Delta run id only exists *after*. Tracking is a no-op unless configured.
    with tracking.track_run(config, result) as tracked:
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
            artifact_uri=tracked.artifact_uri,
        )
        run_id = publish_run(
            spark, spark.createDataFrame(result.assignments), paths.tables,
            str(uuid4()), snapshot_id, provenance,
        )
        tracked.tag("segment_run_id", run_id)
        print(
            f"PUBLISHED run_id={run_id} feature_snapshot_id={snapshot_id} "
            f"code_version={provenance.code_version} "
            f"bot_filter={provenance.bot_filter_version} "
            f"artifact_uri={provenance.artifact_uri or '-'} "
            f"excluded_events={audit.events_excluded} excluded_users={audit.users_excluded} "
            f"elapsed_s={perf_counter() - started:.1f}"
        )
    return 0


def _window_changed(
    spark: SparkSession,
    events: str,
    prior_version: int,
    current_version: int,
    as_of_date: date,
    lookback_days: int,
    time_column: str = "timestamp",
) -> bool:
    """Whether the raw event multiset in a feature window differs between versions.

    ``exceptAll`` intentionally compares every column and preserves duplicate rows:
    this is an exact input comparison, not a count or checksum heuristic.  Delta
    retention can make ``prior_version`` unavailable.  In that case (and for a
    schema incompatibility), absence of proof is not proof of no correction.
    """
    if prior_version == current_version:
        return False

    end = as_of_date + timedelta(days=1)
    start = end - timedelta(days=lookback_days)
    try:
        when = F.col(time_column)
        prior_window = delta_io.read(spark, events, version=prior_version).where(
            (when >= F.lit(start)) & (when < F.lit(end))
        )
        current_window = delta_io.read(spark, events, version=current_version).where(
            (when >= F.lit(start)) & (when < F.lit(end))
        )
        return (
            prior_window.exceptAll(current_window).limit(1).count() > 0
            or current_window.exceptAll(prior_window).limit(1).count() > 0
        )
    except (Py4JJavaError, PySparkException) as error:
        # Delta may have vacuumed the required old files, or versions may no longer
        # have a comparable schema. Both mean we must schedule the correction.
        print(
            f"CORRECTION_REQUIRED as_of_date={as_of_date.isoformat()} "
            f"reason=unverifiable_prior_delta_version "
            f"prior_version={prior_version} current_version={current_version} "
            f"error={type(error).__name__}"
        )
        return True


def _completed_correction_runs(
    spark: SparkSession, paths: JobPaths, as_of_date: date, correction_horizon_days: int
) -> list[tuple[date, int | None]]:
    """Latest completed run and observed source version for each candidate date."""
    start = (as_of_date - timedelta(days=correction_horizon_days)).isoformat()
    end = as_of_date.isoformat()
    latest_for_date = Window.partitionBy("as_of_date").orderBy(
        F.col("published_at").desc(), F.col("run_id").desc()
    )
    rows = (
        delta_io.read(spark, paths.tables.manifest)
        .where(
            (F.col("status") == "complete")
            & (F.col("as_of_date") >= F.lit(start))
            & (F.col("as_of_date") < F.lit(end))
        )
        .withColumn("_run_rank", F.row_number().over(latest_for_date))
        .where(F.col("_run_rank") == 1)
        .select("as_of_date", "source_delta_version")
        .orderBy("as_of_date")
        .collect()
    )
    return [
        (date.fromisoformat(row["as_of_date"]), row["source_delta_version"])
        for row in rows
    ]


def backfill_as_of_dates(
    spark: SparkSession,
    paths: JobPaths,
    as_of_date: date,
    correction_horizon_days: int,
    lookback_days: int = 30,
    time_column: str = "timestamp",
) -> list[date]:
    """Completed dates eligible for correction, in oldest-first order.

    Each candidate's raw event window is compared with the Delta version its latest
    completed run observed.  This avoids re-fitting unchanged windows without
    pretending Silver has arrival timestamps.  A date outside the horizon is never
    selected here; changing that policy requires an explicit manual backfill.
    """
    if correction_horizon_days < 0:
        raise ValueError("correction_horizon_days must be >= 0")
    if correction_horizon_days == 0 or not delta_io.exists(spark, paths.tables.manifest):
        return []

    current_version = delta_io.latest_version(spark, paths.events)
    dates = []
    for prior_date, prior_version in _completed_correction_runs(
        spark, paths, as_of_date, correction_horizon_days
    ):
        if prior_version is None or _window_changed(
            spark, paths.events, prior_version, current_version, prior_date, lookback_days,
            time_column,
        ):
            dates.append(prior_date)
        else:
            print(
                f"CORRECTION_SKIPPED as_of_date={prior_date.isoformat()} "
                f"reason=unchanged_event_window source_delta_version={prior_version}"
            )
    return dates


def run_with_correction_horizon(
    spark: SparkSession, paths: JobPaths, config: SegmentationConfig
) -> int:
    """Backfill eligible historical dates, then publish the scheduled date.

    Publishing the scheduled date last makes operational chronology intuitive; the
    serving selector independently orders by `as_of_date`, so an interrupted or
    manually-run older backfill can never replace a newer serving cohort.
    """
    # Retail windows are read on invoice_at; the clickstream column does not exist there,
    # and a failed read counts as "unverifiable", which would re-run every past date.
    time_column = "invoice_at" if config.feature_set == "retail" else "timestamp"
    for prior_date in backfill_as_of_dates(
        spark, paths, config.as_of_date, config.correction_horizon_days, config.lookback_days,
        time_column,
    ):
        status = run_job(spark, paths, replace(config, as_of_date=prior_date))
        if status == 2:
            # A historical gate rejection is observable above but must not keep the
            # scheduled cohort stale: current-date eligibility is a separate decision.
            print(
                f"CORRECTION_REJECTED as_of_date={prior_date.isoformat()} status={status}; "
                "continuing_to_scheduled_date"
            )
            continue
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
    parser.add_argument(
        "--feature-set", choices=("clickstream", "retail"), default="clickstream",
        help="clickstream: generated events in --events. retail: Online Retail II "
             "transactions in --events, modeled with the retail feature set.",
    )
    parser.add_argument(
        "--lookback-days", type=int,
        help="Feature window. Defaults to 30 for clickstream and 365 for retail.",
    )
    parser.add_argument("--correction-horizon-days", type=int, default=7)
    parser.add_argument("--business-validation-id")
    parser.add_argument("--business-outcome-metric")
    parser.add_argument("--business-approved-by")
    parser.add_argument("--business-approved-at", type=date.fromisoformat)
    parser.add_argument("--business-evidence-uri")
    parser.add_argument(
        "--validation-kind",
        choices=VALIDATION_KINDS,
        help="What the outcomes were: measured behaviour, or generated for a demo. "
             "Required with an approval record; argparse rejects anything else, so a "
             "run cannot reach the manifest describing its evidence as it pleases.",
    )
    parser.add_argument(
        "--mlflow-experiment",
        help="Workspace experiment path. Omit to run without tracking.",
    )
    parser.add_argument(
        "--mlflow-registered-model",
        help="Unity Catalog model name. Registration also requires the approval record.",
    )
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
    approval_values = (
        args.business_validation_id,
        args.business_outcome_metric,
        args.business_approved_by,
        args.business_approved_at,
        args.business_evidence_uri,
        args.validation_kind,
    )
    if any(value is not None for value in approval_values) and not all(approval_values):
        parser.error(
            "business approval requires --business-validation-id, --business-outcome-metric, "
            "--business-approved-by, --business-approved-at, --business-evidence-uri and "
            "--validation-kind together"
        )
    # Field order matches the dataclass, and `--validation-kind` is inside the group
    # rather than beside it: an approval that does not say what it was validated
    # against is not a lesser approval, it is an incomplete one.
    approval = (
        BusinessOutcomeApproval(*approval_values) if all(approval_values) else None
    )
    if args.mlflow_registered_model and not args.mlflow_experiment:
        parser.error("--mlflow-registered-model requires --mlflow-experiment")
    if args.mlflow_experiment:
        # Fail now, not after twelve minutes of candidate evaluation, for the same
        # reason the approval gate is checked before any Spark work: a run that cannot
        # do what it was configured to do should say so while it is still cheap.
        tracking.require_mlflow()

    make_config = retail_config if args.feature_set == "retail" else SegmentationConfig
    lookback = {"lookback_days": args.lookback_days} if args.lookback_days else {}
    config = make_config(
        as_of_date=args.as_of_date,
        **lookback,
        correction_horizon_days=args.correction_horizon_days,
        business_outcome_approval=approval,
        mlflow_experiment=args.mlflow_experiment,
        mlflow_registered_model=args.mlflow_registered_model,
    )
    status = run_with_correction_horizon(spark, paths, config)
    if status:
        # Raise rather than return. Databricks serverless invokes a `python_wheel_task`
        # entry point in-process and discards its return value, so a rejected run
        # reported `result_state: SUCCESS` and `email_notifications.on_failure` never
        # fired -- the run that "must page someone" paged no one, and the serving
        # tables silently kept yesterday's cohort. Observed on run 365529016747659:
        # the log ends in `REJECTED as_of_date=2026-09-10` and the run is SUCCESS.
        # Every earlier run either published or died on an infrastructure error, so
        # nothing had ever exercised this path's result state.
        #
        # `SystemExit` keeps the console-script contract identical -- setuptools'
        # wrapper does `sys.exit(main())`, and an escaping SystemExit carries the same
        # code -- while also failing the task when the entry point is called directly.
        raise SystemExit(status)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
