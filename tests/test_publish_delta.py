"""Publication must survive the failure modes the parquet reference cannot.

Each test names a crash point or a race and asserts what a campaign reader sees.
"""

from datetime import datetime, timezone

import pandas as pd
import pytest

pytest.importorskip("pyspark")
from pyspark.sql import functions as F

from user_segmentation.databricks.publish_delta import (
    TablePaths,
    latest_complete_run,
    publish_run,
    read_current,
    rebuild_current,
)


def _paths(tmp_path) -> TablePaths:
    return TablePaths(
        history=str(tmp_path / "segment_history"),
        manifest=str(tmp_path / "segment_run_manifest"),
        current=str(tmp_path / "current_segments"),
    )


def _assignments(spark, as_of: str, labels: list[str], k: int = 3):
    return spark.createDataFrame(pd.DataFrame({
        "user_id": ["u1", "u2"], "cluster_id": [0, 1], "segment_label": labels,
        "model_algorithm": ["kmeans"] * 2, "model_k": [k] * 2,
        "segment_mapping_version": ["2026.02-quantile-grid"] * 2, "as_of_date": [as_of] * 2,
    }))


def test_serving_table_holds_one_row_per_user_after_repeated_runs(spark, tmp_path):
    paths = _paths(tmp_path)
    publish_run(spark, _assignments(spark, "2026-02-01", ["High", "Low"]), paths, "r1", "snap1")
    publish_run(spark, _assignments(spark, "2026-02-02", ["Low", "High"]), paths, "r2", "snap2")

    served = read_current(spark, paths).toPandas()
    assert len(served) == 2
    assert served.user_id.is_unique
    assert set(served.as_of_date) == {"2026-02-02"}
    assert served.loc[served.user_id == "u1", "segment_label"].item() == "Low"
    # history keeps both runs, so segment migration stays measurable
    assert spark.read.format("delta").load(paths.history).count() == 4


def test_a_run_that_dies_before_its_commit_is_never_served(spark, tmp_path):
    """Crash between the history append and the manifest append."""
    paths = _paths(tmp_path)
    publish_run(spark, _assignments(spark, "2026-02-01", ["High", "Low"]), paths, "r1", "snap1")

    # simulate the partial run: history rows land, the commit never does
    (_assignments(spark, "2026-02-02", ["WRONG", "WRONG"])
     .withColumn("run_id", F.lit("r2-partial"))
     .withColumn("feature_snapshot_id", F.lit("snap2"))
     .withColumn("published_at", F.lit(datetime.now(tz=timezone.utc)).cast("timestamp"))
     .write.format("delta").mode("append").save(paths.history))

    assert latest_complete_run(spark, paths) == "r1"
    served = read_current(spark, paths).toPandas()
    assert "WRONG" not in set(served.segment_label)
    assert set(served.as_of_date) == {"2026-02-01"}

    # and the orphan rows are still visible for debugging
    assert spark.read.format("delta").load(paths.history).count() == 4


def test_rebuild_after_a_crash_past_the_commit_point_is_idempotent(spark, tmp_path):
    """Crash between the manifest append and the serving refresh."""
    paths = _paths(tmp_path)
    publish_run(spark, _assignments(spark, "2026-02-01", ["High", "Low"]), paths, "r1", "snap1")
    publish_run(spark, _assignments(spark, "2026-02-02", ["Low", "High"]), paths, "r2", "snap2")

    before = read_current(spark, paths).toPandas().sort_values("user_id").reset_index(drop=True)
    for _ in range(3):
        assert rebuild_current(spark, paths) == "r2"
    after = read_current(spark, paths).toPandas().sort_values("user_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(before, after)


def test_concurrent_appends_do_not_lose_a_run(spark, tmp_path):
    """The parquet reference read-concatenates-replaces; Delta appends are ACID."""
    from concurrent.futures import ThreadPoolExecutor

    paths = _paths(tmp_path)
    publish_run(spark, _assignments(spark, "2026-02-01", ["High", "Low"]), paths, "r0", "snap0")

    def append(tag: str) -> None:
        (_assignments(spark, f"2026-02-{tag}", ["A", "B"])
         .withColumn("run_id", F.lit(f"r{tag}"))
         .withColumn("feature_snapshot_id", F.lit(f"snap{tag}"))
         .withColumn("published_at", F.lit(datetime.now(tz=timezone.utc)).cast("timestamp"))
         .write.format("delta").mode("append").save(paths.history))

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(append, ["10", "11", "12", "13"]))

    history = spark.read.format("delta").load(paths.history).toPandas()
    assert set(history.run_id) == {"r0", "r10", "r11", "r12", "r13"}
    assert len(history) == 10


def test_refuses_duplicate_users_and_empty_runs(spark, tmp_path):
    paths = _paths(tmp_path)
    doubled = _assignments(spark, "2026-02-01", ["High", "Low"]).union(
        _assignments(spark, "2026-02-01", ["High", "Low"])
    )
    with pytest.raises(ValueError, match="duplicate user_id"):
        publish_run(spark, doubled, paths, "r1", "snap1")
    empty = _assignments(spark, "2026-02-01", ["High", "Low"]).where(F.lit(False))
    with pytest.raises(ValueError, match="empty"):
        publish_run(spark, empty, paths, "r2", "snap2")
