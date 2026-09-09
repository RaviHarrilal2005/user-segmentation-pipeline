"""Whole-job integration: Delta events in, governed serving table out."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyspark")

from user_segmentation.config import SegmentationConfig
from user_segmentation.databricks.delta_io import latest_version
from user_segmentation.databricks.job import (
    JobPaths,
    backfill_as_of_dates,
    run_job,
)
from user_segmentation.databricks.publish_delta import TablePaths, read_current
from user_segmentation.databricks.schema import feature_snapshot_id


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
            "min_cluster_share": .10, "max_cluster_share": .60, "min_stability_ari": .50}
    return SegmentationConfig(**{**base, **kw})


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

    assert backfill_as_of_dates(spark, paths, date(2026, 2, 5), 3) == [
        date(2026, 2, 3)
    ]
    assert backfill_as_of_dates(spark, paths, date(2026, 2, 5), 4) == [
        date(2026, 2, 1), date(2026, 2, 3)
    ]
    assert backfill_as_of_dates(spark, paths, date(2026, 2, 5), 0) == []
