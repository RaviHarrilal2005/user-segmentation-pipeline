"""Local parquet publication. Mirrors tests/test_publish_delta.py case for case."""

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pytest

from user_segmentation.publish import (
    SnapshotPaths,
    latest_complete_run,
    publish_snapshot,
    rebuild_current,
)


def _day(as_of: str, labels: list[str]) -> pd.DataFrame:
    return pd.DataFrame({
        "user_id": ["u1", "u2"], "cluster_id": [0, 1],
        "segment_label": labels, "as_of_date": [as_of] * 2,
    })


def test_serving_table_holds_one_row_per_user_after_repeated_runs(tmp_path: Path):
    paths = SnapshotPaths.under(tmp_path)
    publish_snapshot(_day("2026-02-01", ["High", "Low"]), paths)
    publish_snapshot(_day("2026-02-02", ["Low", "High"]), paths)

    served = pd.read_parquet(paths.current)
    assert len(served) == 2
    assert served.user_id.is_unique
    assert served.as_of_date.unique().tolist() == ["2026-02-02"]
    assert served.loc[served.user_id == "u1", "segment_label"].item() == "Low"

    kept = pd.read_parquet(paths.history)
    assert len(kept) == 4
    assert kept.run_id.nunique() == 2


def test_a_late_historical_backfill_cannot_replace_the_newest_serving_date(tmp_path: Path):
    paths = SnapshotPaths.under(tmp_path)
    current = publish_snapshot(_day("2026-02-02", ["High", "Low"]), paths)
    publish_snapshot(_day("2026-02-01", ["Corrected", "Corrected"]), paths)

    served = pd.read_parquet(paths.current)
    assert set(served.run_id) == {current}
    assert served.as_of_date.unique().tolist() == ["2026-02-02"]


def test_a_run_that_dies_before_its_commit_is_never_served(tmp_path: Path):
    paths = SnapshotPaths.under(tmp_path)
    good = publish_snapshot(_day("2026-02-01", ["High", "Low"]), paths)

    # history rows land; the manifest commit never does
    partial = _day("2026-02-02", ["WRONG", "WRONG"])
    partial["run_id"] = "partial"
    partial["feature_snapshot_id"] = "snap2"
    partial["published_at"] = pd.Timestamp.now(tz="UTC")
    pd.concat([pd.read_parquet(paths.history), partial], ignore_index=True).to_parquet(
        paths.history, index=False
    )

    assert latest_complete_run(paths) == good
    served = pd.read_parquet(paths.current)
    assert "WRONG" not in set(served.segment_label)
    assert served.as_of_date.unique().tolist() == ["2026-02-01"]


def test_rebuild_after_a_crash_past_the_commit_point_is_idempotent(tmp_path: Path):
    paths = SnapshotPaths.under(tmp_path)
    publish_snapshot(_day("2026-02-01", ["High", "Low"]), paths)
    second = publish_snapshot(_day("2026-02-02", ["Low", "High"]), paths)

    before = pd.read_parquet(paths.current)
    for _ in range(3):
        assert rebuild_current(paths) == second
    pd.testing.assert_frame_equal(pd.read_parquet(paths.current), before)


def test_refuses_to_publish_duplicate_users(tmp_path: Path):
    frame = pd.concat([_day("2026-02-01", ["High", "Low"])] * 2, ignore_index=True)
    with pytest.raises(ValueError, match="duplicate user_id"):
        publish_snapshot(frame, SnapshotPaths.under(tmp_path))


def test_refuses_to_publish_an_empty_segmentation(tmp_path: Path):
    with pytest.raises(ValueError, match="empty"):
        publish_snapshot(pd.DataFrame(columns=["user_id"]), SnapshotPaths.under(tmp_path))


def test_a_failed_write_leaves_no_partial_table(tmp_path: Path):
    paths = SnapshotPaths.under(tmp_path)
    publish_snapshot(_day("2026-02-01", ["High", "Low"]), paths)
    good = pd.read_parquet(paths.current)

    broken = _day("2026-02-02", ["Low", "High"])
    broken["bad"] = [object(), object()]
    with pytest.raises((TypeError, ValueError, pa.ArrowException)):
        publish_snapshot(broken, paths)

    pd.testing.assert_frame_equal(pd.read_parquet(paths.current), good)
    assert not list(tmp_path.glob(".*tmp")), "temp file left behind"
