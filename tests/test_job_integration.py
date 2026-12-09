"""Whole-job integration: Delta events in, governed serving table out."""

import sys
from dataclasses import replace
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyspark")

from user_segmentation.config import BusinessOutcomeApproval, SegmentationConfig
from user_segmentation.databricks import job as job_module
from user_segmentation.databricks.delta_io import latest_version
from user_segmentation.databricks.job import (
    JobPaths,
    _window_changed,
    backfill_as_of_dates,
    build_snapshot,
    business_approval_error,
    run_job,
    run_with_correction_horizon,
)
from user_segmentation.databricks.publish_delta import TablePaths, read_current
from user_segmentation.databricks.schema import BRONZE_EVENT_SCHEMA, feature_snapshot_id


def _events(seed: int = 21) -> pd.DataFrame:
    """Three archetypes, emitted as raw events. Researchers browse hard and rarely buy,
    so a spend-quantile cut cannot recover the structure and the model earns its place."""
    rng = np.random.default_rng(seed)
    rows = []
    specs = {
        "lurker": (2, 40, 0.08, 8), "researcher": (24, 400, 0.08, 8), "buyer": (9, 160, 0.85, 900),
    }
    for name, (sessions, duration, buy_rate, spend) in specs.items():
        for u in range(70):
            uid = f"{name}-{u}"
            for s in range(max(1, int(sessions * rng.lognormal(0, .15)))):
                sid = f"{uid}-s{s}"
                start = pd.Timestamp("2026-01-22", tz="UTC") + pd.Timedelta(
                    days=int(rng.integers(0, 10)), seconds=int(rng.integers(0, 80_000))
                )
                rows.append({"event_id": f"{sid}-a", "user_id": uid, "session_id": sid,
                             "event_type": "click", "timestamp": start,
                             "purchase_amount_usd": 0.0})
                rows.append({"event_id": f"{sid}-b", "user_id": uid, "session_id": sid,
                             "event_type": "click",
                             "timestamp": start + pd.Timedelta(seconds=int(duration)),
                             "purchase_amount_usd": 0.0})
                if rng.random() < buy_rate:
                    rows.append({"event_id": f"{sid}-p", "user_id": uid, "session_id": sid,
                                 "event_type": "purchase",
                                 "timestamp": start + pd.Timedelta(seconds=int(duration)),
                                 "purchase_amount_usd": float(spend * rng.lognormal(0, .5))})
    return pd.DataFrame(rows)


def _paths(spark, tmp_path) -> JobPaths:
    events = str(tmp_path / "silver_events")
    spark.createDataFrame(_events()).write.format("delta").mode("overwrite").save(events)
    return JobPaths(
        events=events,
        feature_snapshots=str(tmp_path / "feature_snapshots"),
        tables=TablePaths(
            history=str(tmp_path / "segment_history"),
            manifest=str(tmp_path / "segment_run_manifest"),
            current=str(tmp_path / "current_segments"),
        ),
    )


def _config(**kw) -> SegmentationConfig:
    base = {"as_of_date": date(2026, 2, 1), "k_values": (3,), "bootstrap_runs": 4,
            "min_cluster_share": .10, "max_cluster_share": .60, "min_stability_ari": .50,
            "business_outcome_approval": BusinessOutcomeApproval(
                validation_id="validation-123", outcome_metric="retention_lift",
                approved_by="analytics-owner", approved_at=date(2026, 2, 1),
                evidence_uri="https://example.invalid/validation-123",
                validation_kind="synthetic",
            )}
    return SegmentationConfig(**{**base, **kw})


def test_campaign_publication_requires_a_complete_business_approval():
    assert business_approval_error(SegmentationConfig(as_of_date=date(2026, 2, 1))) == "approval record"
    incomplete = BusinessOutcomeApproval(
        validation_id="", outcome_metric="retention_lift", approved_by="owner",
        approved_at=date(2026, 2, 1), evidence_uri="https://example.invalid/evidence",
        validation_kind="synthetic",
    )
    assert business_approval_error(_config(business_outcome_approval=incomplete)) == "validation_id"
    assert business_approval_error(_config()) is None


def test_job_publishes_a_governed_serving_table(spark, tmp_path):
    paths = _paths(spark, tmp_path)
    assert run_job(spark, paths, _config()) == 0

    served = read_current(spark, paths.tables).toPandas()
    assert served.user_id.is_unique
    assert len(served) == 210
    assert served.segment_label.nunique() > 1, "labels carry no information"
    assert served.model_algorithm.nunique() == 1, "two algorithms reached serving"
    assert served.feature_snapshot_id.nunique() == 1
    assert set(served.as_of_date) == {"2026-02-01"}


def test_snapshot_id_binds_the_input_delta_version(spark, tmp_path):
    """Reproducibility means replaying the input state the run actually saw."""
    paths = _paths(spark, tmp_path)
    config = _config()
    version = latest_version(spark, paths.events)
    expected = feature_snapshot_id(config.as_of_date, config.lookback_days, version)

    run_job(spark, paths, config)
    served = read_current(spark, paths.tables).toPandas()
    assert served.feature_snapshot_id.iloc[0] == expected

    # a new input version must yield a different snapshot identity
    spark.createDataFrame(_events(seed=99)).write.format("delta").mode("append").save(paths.events)
    bumped = latest_version(spark, paths.events)
    assert bumped != version
    assert feature_snapshot_id(config.as_of_date, config.lookback_days, bumped) != expected


def test_a_snapshot_without_an_input_version_is_refused(spark, tmp_path):
    with pytest.raises(ValueError, match="source_delta_version is required"):
        feature_snapshot_id(date(2026, 2, 1), 30, None)


def test_rerunning_the_same_inputs_does_not_fork_history(spark, tmp_path):
    paths = _paths(spark, tmp_path)
    config = _config()
    run_job(spark, paths, config)
    run_job(spark, paths, config)

    snapshots = spark.read.format("delta").load(paths.feature_snapshots).toPandas()
    assert snapshots.feature_snapshot_id.nunique() == 1
    assert snapshots.user_id.is_unique, "re-running duplicated the immutable snapshot"

    served = read_current(spark, paths.tables).toPandas()
    assert served.user_id.is_unique
    assert spark.read.format("delta").load(paths.tables.manifest).count() == 2


def test_correction_horizon_selects_only_completed_dates_inside_the_window(spark, tmp_path):
    paths = _paths(spark, tmp_path)
    run_job(spark, paths, _config(as_of_date=date(2026, 2, 1)))
    run_job(spark, paths, _config(as_of_date=date(2026, 2, 3)))

    # Both completed runs observed the current events version, so no model is re-fit.
    assert backfill_as_of_dates(spark, paths, date(2026, 2, 5), 3) == []
    assert backfill_as_of_dates(spark, paths, date(2026, 2, 5), 4) == []

    # A new event only changes the lookback windows that contain its timestamp.
    late = _events(seed=99).iloc[:1].copy()
    late["event_id"] = "late-event"
    late["timestamp"] = pd.Timestamp("2026-01-31T12:00:00Z")
    spark.createDataFrame(late).write.format("delta").mode("append").save(paths.events)
    assert backfill_as_of_dates(spark, paths, date(2026, 2, 5), 3) == [date(2026, 2, 3)]
    assert backfill_as_of_dates(spark, paths, date(2026, 2, 5), 4) == [
        date(2026, 2, 1), date(2026, 2, 3)
    ]
    assert backfill_as_of_dates(spark, paths, date(2026, 2, 5), 0) == []


def test_unreadable_old_delta_version_requires_a_correction(spark, tmp_path, capsys):
    paths = _paths(spark, tmp_path)
    current_version = latest_version(spark, paths.events)

    assert _window_changed(
        spark, paths.events, 999_999, current_version, date(2026, 2, 1), 30
    )
    assert "reason=unverifiable_prior_delta_version" in capsys.readouterr().out


def test_rejected_correction_does_not_block_the_scheduled_date(monkeypatch, spark, tmp_path, capsys):
    paths = _paths(spark, tmp_path)
    scheduled = date(2026, 2, 5)
    correction = date(2026, 2, 3)
    calls = []

    monkeypatch.setattr(
        "user_segmentation.databricks.job.backfill_as_of_dates", lambda *args: [correction]
    )

    def fake_run_job(_spark, _paths, config):
        calls.append(config.as_of_date)
        return 2 if config.as_of_date == correction else 0

    monkeypatch.setattr("user_segmentation.databricks.job.run_job", fake_run_job)

    assert run_with_correction_horizon(spark, paths, _config(as_of_date=scheduled)) == 0
    assert calls == [correction, scheduled]
    assert "CORRECTION_REJECTED as_of_date=2026-02-03 status=2" in capsys.readouterr().out


def test_the_snapshot_reads_back_what_it_persisted_rather_than_replaying_the_source(
    spark, tmp_path
):
    """The returned frame must be the written snapshot, not the plan that built it.

    Returning the lazy plan meant the population count and the toPandas() feeding the
    model each replayed bot filtering, session aggregation and the joins over the full
    event window. Rewriting the source after the snapshot is written is the sharpest
    way to tell the two apart: a replay would pick up the new events, a read-back
    cannot.
    """
    paths = _paths(spark, tmp_path)
    config = _config(as_of_date=date(2026, 2, 1))
    snapshot = build_snapshot(spark, paths, config)
    original = snapshot.features.count()
    assert original > 0

    # Replace the source with a single unrelated event dated inside the same window.
    spark.createDataFrame(
        [("late-1", "brand-new-user", "s-late", "click",
          datetime(2026, 1, 20, tzinfo=timezone.utc), None, None, None, None)],
        schema=BRONZE_EVENT_SCHEMA,
    ).write.format("delta").mode("overwrite").option(
        "overwriteSchema", "true"
    ).save(paths.events)

    assert snapshot.features.count() == original, "the snapshot replayed the source"
    assert "brand-new-user" not in {
        row["user_id"] for row in snapshot.features.select("user_id").collect()
    }


def test_a_rejected_run_fails_the_task_rather_than_returning_a_status(
    monkeypatch, spark, tmp_path, capsys
):
    """A non-zero return is not a failure on Databricks serverless.

    `python_wheel_task` invokes the entry point in-process -- inside an IPython shell,
    per the driver log -- so the int `main` returned was discarded and the run reported
    `result_state: SUCCESS`. A rejected segmentation therefore paged nobody, because
    `email_notifications.on_failure` only fires on a failed task, while the serving
    tables kept the previous cohort. Observed on run 365529016747659: the log ends in
    `REJECTED as_of_date=2026-09-10` and the run succeeded. Raising SystemExit fails
    the task under that harness and leaves the console-script exit code unchanged;
    run 836995058935932 reported FAILED with `SystemExit: 2` after the change.
    """
    paths = _paths(spark, tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "segmentation-job",
        "--events", paths.events,
        "--feature-snapshots", paths.feature_snapshots,
        "--history", paths.tables.history,
        "--manifest", paths.tables.manifest,
        "--current", paths.tables.current,
        "--as-of-date", "2026-02-01",
    ])
    with pytest.raises(SystemExit) as raised:
        job_module.main()
    assert raised.value.code == 2
    assert "Campaign publication requires business-outcome approval" in capsys.readouterr().out


def test_configuring_a_registered_model_without_an_experiment_is_refused(
    monkeypatch, spark, tmp_path, capsys
):
    """Naming a registry target with nowhere to log it is a configuration error.

    argparse exits 2 for a usage error, which is the same code a rejected segmentation
    uses -- both mean "this run must not serve", and both now fail the task. That
    collision is why the exit code alone proves nothing here: this fixture carries no
    business approval either, so it would exit 2 further down even with the validation
    removed. The assertion has to be on the usage message argparse writes to stderr.
    """
    paths = _paths(spark, tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "segmentation-job",
        "--events", paths.events,
        "--feature-snapshots", paths.feature_snapshots,
        "--history", paths.tables.history,
        "--manifest", paths.tables.manifest,
        "--current", paths.tables.current,
        "--as-of-date", "2026-02-01",
        "--mlflow-registered-model", "workspace.segmentation_dev.champion",
    ])
    with pytest.raises(SystemExit) as raised:
        job_module.main()
    assert raised.value.code == 2
    assert "--mlflow-registered-model requires --mlflow-experiment" in capsys.readouterr().err


def _approval_argv(paths, **overrides):
    argv = {
        "--business-validation-id": "synthetic-abc123",
        "--business-outcome-metric": "outcome_value",
        "--business-approved-by": "portfolio-owner",
        "--business-approved-at": "2026-02-01",
        "--business-evidence-uri": "https://example.invalid/evidence",
        "--validation-kind": "synthetic",
    }
    argv.update(overrides)
    flat = ["segmentation-job",
            "--events", paths.events,
            "--feature-snapshots", paths.feature_snapshots,
            "--history", paths.tables.history,
            "--manifest", paths.tables.manifest,
            "--current", paths.tables.current,
            "--as-of-date", "2026-02-01"]
    for flag, value in argv.items():
        if value is not None:
            flat += [flag, value]
    return flat


def test_an_approval_without_a_validation_kind_is_incomplete(monkeypatch, spark, tmp_path, capsys):
    """The kind sits inside the approval group, not beside it.

    An approval that does not say what it was validated against is not a lesser
    approval that should publish with a caveat; it is an incomplete one.
    """
    paths = _paths(spark, tmp_path)
    monkeypatch.setattr(sys, "argv", _approval_argv(paths, **{"--validation-kind": None}))
    with pytest.raises(SystemExit) as raised:
        job_module.main()
    assert raised.value.code == 2
    assert "--validation-kind" in capsys.readouterr().err


def test_a_validation_kind_outside_the_closed_set_is_refused_before_any_spark_work(
    monkeypatch, spark, tmp_path, capsys
):
    """argparse rejects it at parse time, so an invented kind costs no compute and,
    more to the point, can never reach the manifest."""
    paths = _paths(spark, tmp_path)
    monkeypatch.setattr(sys, "argv", _approval_argv(paths, **{"--validation-kind": "measured-ish"}))
    with pytest.raises(SystemExit) as raised:
        job_module.main()
    assert raised.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_a_synthetic_run_records_its_kind_in_the_manifest(monkeypatch, spark, tmp_path):
    """End to end: what the CLI declared is what the serving record says."""
    paths = _paths(spark, tmp_path)
    monkeypatch.setattr(sys, "argv", _approval_argv(paths))
    assert job_module.main() == 0

    manifest = spark.read.format("delta").load(paths.tables.manifest).toPandas()
    assert list(manifest.business_validation_kind) == ["synthetic"]


def test_retail_job_publishes_with_retail_provenance(spark, tmp_path):
    """--feature-set retail: transactions in, retail features, no bot filter, published."""
    from test_retail import AS_OF, _two_years
    from test_retail_spark_parity import TX_COLUMNS, TX_SCHEMA

    from user_segmentation.databricks.delta_io import read
    from user_segmentation.retail import retail_config

    tx = str(tmp_path / "silver_retail_transactions")
    spark.createDataFrame(_two_years(n_per=40)[TX_COLUMNS], TX_SCHEMA) \
        .write.format("delta").save(tx)
    paths = JobPaths(
        events=tx, feature_snapshots=str(tmp_path / "retail_feature_snapshots"),
        tables=TablePaths(history=str(tmp_path / "h"), manifest=str(tmp_path / "m"),
                          current=str(tmp_path / "c")),
    )
    approval = _config().business_outcome_approval
    config = retail_config(
        AS_OF, feature_set="retail", k_values=(3,), bootstrap_runs=4,
        min_cluster_share=.10, max_cluster_share=.60, min_stability_ari=.50,
        business_outcome_approval=replace(approval, approved_at=AS_OF, validation_kind="measured"),
    )
    assert run_job(spark, paths, config) == 0
    assert read_current(spark, paths.tables).count() == 120
    manifest = read(spark, paths.tables.manifest).toPandas().iloc[0]
    assert manifest.feature_version == "retail-1.0.0"
    assert manifest.bot_filter_version == "not applied (retail)"
    assert manifest.feature_columns == ",".join(config.feature_columns)
    # The deployed entry point goes through the correction-horizon wrapper; a re-run of
    # the same date with horizon 0 must not trip over clickstream-only window checks.
    rerun = replace(config, correction_horizon_days=0)
    assert run_with_correction_horizon(spark, paths, rerun) == 0


def test_feature_set_is_a_closed_set():
    with pytest.raises(ValueError, match="feature_set"):
        SegmentationConfig(as_of_date=date(2026, 2, 1), feature_set="clicks")


def test_retail_load_keeps_wall_clock_timestamps(spark, tmp_path):
    """pandas-written parquet -> Delta, read back as TIMESTAMP_NTZ with the same wall clock."""
    from test_retail import _history

    from user_segmentation.databricks.delta_io import read
    from user_segmentation.databricks.retail_load import load_retail

    source = tmp_path / "clean.parquet"
    _history().to_parquet(source, index=False)
    table = str(tmp_path / "silver_retail_transactions")
    assert load_retail(spark, str(source), table) == 8
    loaded = read(spark, table)
    assert loaded.schema["invoice_at"].dataType.typeName() == "timestamp_ntz"
    late = loaded.where("invoice = 'I3'").select("invoice_at").collect()[0][0]
    assert late == datetime(2011, 8, 31, 23, 59)  # noqa: DTZ001 -- naive on purpose: wall clock


def test_retail_correction_horizon_compares_invoice_windows(spark, tmp_path, capsys):
    """A reload of identical transactions is not a correction. The window check must read
    invoice_at; reading the clickstream `timestamp` column fails, and that failure was
    treated as "unverifiable", re-running every past date for no reason."""
    from datetime import timedelta

    from test_retail import AS_OF, _two_years
    from test_retail_spark_parity import TX_COLUMNS, TX_SCHEMA

    from user_segmentation.retail import retail_config

    tx = str(tmp_path / "tx")
    frame = spark.createDataFrame(_two_years(n_per=40)[TX_COLUMNS], TX_SCHEMA)
    frame.write.format("delta").save(tx)
    paths = JobPaths(events=tx, feature_snapshots=str(tmp_path / "fs"),
                     tables=TablePaths(history=str(tmp_path / "h"),
                                       manifest=str(tmp_path / "m"), current=str(tmp_path / "c")))
    approval = replace(_config().business_outcome_approval, approved_at=AS_OF,
                       validation_kind="measured")
    config = retail_config(AS_OF, k_values=(3,), bootstrap_runs=4, min_cluster_share=.10,
                           max_cluster_share=.60, min_stability_ari=.50,
                           business_outcome_approval=approval, correction_horizon_days=7)
    assert run_job(spark, paths, config) == 0
    frame.write.format("delta").mode("overwrite").save(tx)   # new version, same rows
    capsys.readouterr()
    assert backfill_as_of_dates(
        spark, paths, AS_OF + timedelta(days=1), 7, config.lookback_days, time_column="invoice_at"
    ) == []
    assert "CORRECTION_REQUIRED" not in capsys.readouterr().out
