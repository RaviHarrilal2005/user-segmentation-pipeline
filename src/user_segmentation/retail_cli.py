"""Online Retail II end to end on one machine.

    segmentation-retail fetch --zip online_retail_ii.zip --out ~/Projects/data/online_retail_ii
    segmentation-retail run --clean .../clean.parquet --as-of-date 2011-08-31 --output ./retail-run

`fetch` turns the UCI download into cleaned parquet plus an audit of every dropped row.
`run` segments customers as of a date and validates the segments against what those
customers actually did in the following 90 days. Exit code 2 means the model was
rejected by its gates; the summary still records why.
"""

import argparse
import dataclasses
import hashlib
import json
import zipfile
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

from .business_validation import validate_business_outcome
from .modeling import train_and_select
from .retail import (
    RETAIL_FEATURE_VERSION,
    RETAIL_MODEL_FEATURES,
    build_retail_features,
    clean_transactions,
    repurchase_outcomes,
    retail_config,
)

SOURCE_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
HORIZON_DAYS = 90


def fetch(zip_path: Path, out_dir: Path) -> dict:
    """Read both workbook sheets, clean them, and write parquet plus the audit."""
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    with zipfile.ZipFile(zip_path) as archive:
        sheets = pd.read_excel(
            archive.open("online_retail_II.xlsx"), sheet_name=None,
            dtype={"Invoice": str, "StockCode": str, "Description": str},
        )
    raw = pd.concat(sheets.values(), ignore_index=True)
    clean, audit = clean_transactions(raw)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(out_dir / "raw.parquet", index=False)
    clean.to_parquet(out_dir / "clean.parquet", index=False)
    record = {
        "source_url": SOURCE_URL, "zip_sha256": digest,
        "sheet_rows": {name: len(frame) for name, frame in sheets.items()},
        "first_invoice": str(clean["invoice_at"].min()),
        "last_invoice": str(clean["invoice_at"].max()),
        **audit,
    }
    (out_dir / "clean_audit.json").write_text(json.dumps(record, indent=2))
    return record


def run_retail(tx: pd.DataFrame, as_of_date: date, output: Path, approved_at: date,
               approved_by: str = "offline-validation", **config_overrides) -> dict:
    """Features, model selection and measured validation; writes summary.json."""
    config = retail_config(as_of_date, **config_overrides)
    features = build_retail_features(tx, as_of_date, config.lookback_days)
    run = train_and_select(features, config)
    summary = {
        "as_of_date": as_of_date.isoformat(), "lookback_days": config.lookback_days,
        "horizon_days": HORIZON_DAYS, "feature_version": RETAIL_FEATURE_VERSION,
        "transactions_in": len(tx), "population": len(features),
        "model": {"eligible": run.production_eligible, "rejection_reason": run.rejection_reason},
        "candidates": run.candidates.to_dict("records"),
        "phase_seconds": run.phase_seconds,
        "validation": None,
    }
    output.mkdir(parents=True, exist_ok=True)
    if run.production_eligible:
        assignments = run.assignments
        outcomes = repurchase_outcomes(tx, assignments["user_id"], as_of_date, HORIZON_DAYS)
        summary["model"].update(
            algorithm=str(assignments["model_algorithm"].iloc[0]),
            k=int(assignments["model_k"].iloc[0]),
        )
        profile = (
            assignments[["user_id", "segment_label"]]
            .merge(features, on="user_id").merge(outcomes, on="user_id")
            .groupby("segment_label")
        )
        summary["segments"] = (
            profile[list(RETAIL_MODEL_FEATURES)].median()
            .assign(customers=profile.size(), repurchase_rate=profile["outcome_value"].mean())
            .round(3).to_dict("index")
        )
        result = validate_business_outcome(
            assignments, features, outcomes, as_of_date, approved_by=approved_by,
            approved_at=approved_at, validation_kind="measured", spend_column=config.spend_column,
        )
        summary["validation"] = {"kind": "measured", **dataclasses.asdict(result)}
        assignments.to_parquet(output / "assignments.parquet", index=False)
        outcomes.to_csv(output / "outcomes.csv", index=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch", help="clean the UCI zip into parquet")
    f.add_argument("--zip", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run", help="segment and validate as of a date")
    r.add_argument("--clean", type=Path, required=True)
    r.add_argument("--as-of-date", type=date.fromisoformat, default=date(2011, 8, 31))
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--approved-by", default="offline-validation")
    args = parser.parse_args()

    if args.command == "fetch":
        print(json.dumps(fetch(args.zip, args.out), indent=2))
        return 0
    summary = run_retail(pd.read_parquet(args.clean), args.as_of_date, args.output,
                         approved_at=datetime.now(UTC).date(), approved_by=args.approved_by)
    print(json.dumps({k: v for k, v in summary.items() if k != "candidates"},
                     indent=2, default=str))
    return 0 if summary["model"]["eligible"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
