"""Strict, data-only CSV boundary for untrusted public downloads.

CSV cells are never evaluated as code, commands, templates, or URLs.  The formula
check also prevents a downstream spreadsheet export from turning a cell into a
formula (CSV injection).
"""

from pathlib import Path

import pandas as pd

OUTCOME_COLUMNS = ("user_id", "outcome_value", "outcome_date")
_FORMULA_PREFIXES = ("=", "+", "-", "@")


def load_outcomes_csv(path: str | Path, *, max_bytes: int = 25_000_000, max_rows: int = 1_000_000) -> pd.DataFrame:
    """Load only the versioned outcome schema required for offline validation."""
    source = Path(path)
    if source.suffix.lower() != ".csv":
        raise ValueError("Only .csv outcome files are accepted")
    if not source.is_file() or source.stat().st_size > max_bytes:
        raise ValueError("Outcome CSV is missing, not a regular file, or exceeds the size limit")

    header = pd.read_csv(source, nrows=0, engine="c", on_bad_lines="error")
    if tuple(header.columns) != OUTCOME_COLUMNS:
        raise ValueError(f"Outcome CSV columns must be exactly {OUTCOME_COLUMNS}")
    frame = pd.read_csv(source, dtype="string", engine="c", on_bad_lines="error")
    if len(frame) > max_rows:
        raise ValueError("Outcome CSV exceeds the row limit")
    if frame.isna().any().any() or (frame["user_id"].str.len() > 256).any():
        raise ValueError("Outcome CSV contains missing values or an oversized user_id")
    text = frame.astype("string").apply(lambda column: column.str.lstrip())
    if text.apply(lambda column: column.str.startswith(_FORMULA_PREFIXES)).any().any():
        raise ValueError("Outcome CSV contains a spreadsheet-formula prefix")
    if not frame["outcome_value"].isin(["0", "1"]).all():
        raise ValueError("outcome_value must contain only 0 or 1")
    parsed_dates = pd.to_datetime(frame["outcome_date"], format="%Y-%m-%d", errors="coerce")
    if parsed_dates.isna().any():
        raise ValueError("outcome_date must use ISO YYYY-MM-DD format")
    return pd.DataFrame({
        "user_id": frame["user_id"].astype(str),
        "outcome_value": frame["outcome_value"].astype(int),
        "outcome_date": parsed_dates.dt.strftime("%Y-%m-%d"),
    })
