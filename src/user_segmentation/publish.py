"""Local parquet reference for the publication contract in `databricks.publish_delta`.

Same shape, same guarantees, one writer.  `segment_history` is the only authoritative
table and is append-only; a run becomes servable when its `run_id` lands in the run
manifest, and that append is the commit point; `current_segments` is a derived
materialisation of the newest complete run and can be rebuilt at any time.

Writing both tables independently -- as this file previously did -- is not a
publication transaction: a crash between them leaves serving and history disagreeing,
with no way to tell which run a reader is looking at.

This reference is single-writer.  Concurrent runs need the Delta layer, whose appends
are ACID; the read-concatenate-replace below would lose one of two racing appends.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

import pandas as pd


@dataclass(frozen=True)
class SnapshotPaths:
    history: Path
    manifest: Path
    current: Path

    @classmethod
    def under(cls, root: Path) -> "SnapshotPaths":
        return cls(
            history=root / "segment_history.parquet",
            manifest=root / "segment_run_manifest.parquet",
            current=root / "current_segments.parquet",
        )


def _atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Write via a sibling temp file and rename, so a crash never leaves a torn table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        frame.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _append(frame: pd.DataFrame, path: Path) -> None:
    if path.exists():
        frame = pd.concat([pd.read_parquet(path), frame], ignore_index=True)
    _atomic_parquet(frame, path)


WITHDRAWN = "withdrawn"


def _resolved_manifest(paths: SnapshotPaths) -> pd.DataFrame:
    """One row per run_id: its latest status. Mirrors `databricks.publish_delta`."""
    manifest = pd.read_parquet(paths.manifest)
    return (
        manifest.sort_values(["published_at", "status"])
        .groupby("run_id", as_index=False)
        .tail(1)
    )


def withdraw_run(paths: SnapshotPaths, run_id: str, reason: str) -> str | None:
    """Stop serving a published run, recording why. Append-only, like publication."""
    if not reason.strip():
        raise ValueError("a withdrawal must record why; serving state is not changed silently")
    if not paths.manifest.exists():
        raise ValueError("no manifest exists, so no run has ever been published")
    resolved = _resolved_manifest(paths)
    row = resolved[resolved["run_id"] == run_id]
    if row.empty:
        raise ValueError(f"run_id {run_id} is not in the manifest")
    if row.iloc[0]["status"] == WITHDRAWN:
        return rebuild_current(paths)
    withdrawal = row.copy()
    withdrawal["status"] = WITHDRAWN
    withdrawal["published_at"] = pd.Timestamp.now(tz="UTC")
    withdrawal["withdrawal_reason"] = reason
    _append(withdrawal, paths.manifest)
    return rebuild_current(paths)


def latest_complete_run(paths: SnapshotPaths) -> str | None:
    if not paths.manifest.exists():
        return None
    resolved = _resolved_manifest(paths)
    complete = resolved[resolved["status"] == "complete"]
    if complete.empty:
        return None
    return complete.sort_values(["as_of_date", "published_at", "run_id"]).iloc[-1]["run_id"]


def rebuild_current(paths: SnapshotPaths) -> str | None:
    """Materialise the newest complete run. Idempotent; safe to re-run after a crash."""
    run_id = latest_complete_run(paths)
    if run_id is None:
        return None
    history = pd.read_parquet(paths.history)
    _atomic_parquet(history[history["run_id"] == run_id].reset_index(drop=True), paths.current)
    return run_id


def publish_snapshot(
    assignments: pd.DataFrame,
    paths: SnapshotPaths,
    feature_snapshot_id: str = "local-reference",
) -> str:
    """Append a run to history, commit it in the manifest, then refresh serving."""
    if assignments.empty:
        raise ValueError("Refusing to publish an empty segmentation")
    if assignments["user_id"].duplicated().any():
        dupes = int(assignments["user_id"].duplicated().sum())
        raise ValueError(f"Refusing to publish: {dupes} duplicate user_id rows in the snapshot")

    run_id = str(uuid4())
    published_at = pd.Timestamp.now(tz="UTC")
    run_rows = assignments.copy()
    run_rows["run_id"] = run_id
    run_rows["feature_snapshot_id"] = feature_snapshot_id
    run_rows["published_at"] = published_at
    _append(run_rows, paths.history)

    # --- commit point: before this line the run exists but is not servable ---
    _append(pd.DataFrame([{
        "run_id": run_id,
        "feature_snapshot_id": feature_snapshot_id,
        "as_of_date": str(assignments["as_of_date"].iloc[0]),
        "row_count": len(assignments),
        "published_at": published_at,
        "status": "complete",
    }]), paths.manifest)
    # ------------------------------------------------------------------------

    rebuild_current(paths)
    return run_id
