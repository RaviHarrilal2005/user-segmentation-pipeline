"""Command-line batch entry point for a point-in-time segmentation run."""

import argparse
from datetime import date
from pathlib import Path

import pandas as pd

from .config import SegmentationConfig
from .features import build_user_features
from .modeling import train_and_select
from .publish import SnapshotPaths, publish_snapshot


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=Path, required=True, help="Parquet event snapshot")
    parser.add_argument("--as-of-date", type=date.fromisoformat, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = SegmentationConfig(as_of_date=args.as_of_date)
    features = build_user_features(pd.read_parquet(args.events), config.as_of_date, config.lookback_days)
    run = train_and_select(features, config)
    args.output.mkdir(parents=True, exist_ok=True)
    run.candidates.to_parquet(args.output / "candidate_metrics.parquet", index=False)
    if not run.production_eligible:
        print(f"REJECTED: {run.rejection_reason}")
        return 2
    run_id = publish_snapshot(run.assignments, SnapshotPaths.under(args.output))
    print(f"PUBLISHED run_id={run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
