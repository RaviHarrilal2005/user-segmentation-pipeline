"""Real transactions: UCI Online Retail II, cleaned into RFM-style customer features.

The clickstream contract in `features.py` needs sessions and clicks, which a purchase
ledger does not have, so retail data gets its own feature set instead of being forced
into that one. Everything downstream -- candidate selection, gates, publication --
is shared; `retail_config` only names which columns to model and which one is money.

Timestamps are naive UK local time, as the source records them. The window rules
match `features.py`: half-open `[as_of - (lookback - 1) days, as_of + 1 day)`, and
recency is a calendar-day difference anchored on `as_of_date`.
"""

from datetime import date, timedelta

import pandas as pd

from .config import SegmentationConfig

RETAIL_FEATURE_VERSION = "1.0.0"
RETAIL_FEATURE_COLUMNS = (
    "user_id",
    "recency_days",
    "frequency_invoices",
    "total_spend_gbp",
    "avg_basket_gbp",
    "distinct_products",
    "tenure_days",
    "as_of_date",
)
RETAIL_MODEL_FEATURES = RETAIL_FEATURE_COLUMNS[1:-1]

# Stock codes that are not merchandise: postage, carriage, manual adjustments, fees,
# samples, charity, tests. From profiling the dataset (2026-12-08); `gift_*` codes,
# gift vouchers, are matched by prefix below. Product codes such as `DCGS*` are kept.
NON_PRODUCT_CODES = frozenset({
    "POST", "DOT", "M", "m", "C2", "D", "S", "B", "BANK CHARGES", "ADJUST", "ADJUST2",
    "AMAZONFEE", "CRUK", "PADS", "TEST001", "TEST002",
})

_EMPTY_DTYPES = {
    "user_id": "object", "recency_days": "int64", "frequency_invoices": "int64",
    "total_spend_gbp": "float64", "avg_basket_gbp": "float64",
    "distinct_products": "int64", "tenure_days": "int64", "as_of_date": "datetime64[ns]",
}


def clean_transactions(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop what cannot describe a customer's purchasing, and count every drop.

    Order matters for the counts: each rule only sees what the previous rules kept.
    Cancellations are excluded rather than netted against spend (v1).
    """
    audit = {"rows_in": len(raw)}
    frame = raw.drop_duplicates()
    audit["duplicate_lines"] = len(raw) - len(frame)

    rules = [
        ("no_customer_id", lambda f: f["Customer ID"].isna()),
        ("cancellations", lambda f: f["Invoice"].astype(str).str.startswith("C")),
        ("non_product_lines", lambda f: f["StockCode"].astype(str).isin(NON_PRODUCT_CODES)
         | f["StockCode"].astype(str).str.startswith("gift_")),
        ("non_positive_quantity_or_price", lambda f: (f["Quantity"] <= 0) | (f["Price"] <= 0)),
    ]
    for name, rule in rules:
        drop = rule(frame)
        audit[name] = int(drop.sum())
        frame = frame[~drop]

    clean = pd.DataFrame({
        "invoice": frame["Invoice"].astype(str),
        "stock_code": frame["StockCode"].astype(str),
        "quantity": frame["Quantity"].astype("int64"),
        "price_gbp": frame["Price"].astype(float),
        "invoice_at": pd.to_datetime(frame["InvoiceDate"]),
        # Excel hands ids back as floats (12345.0); the id is the integer.
        "user_id": frame["Customer ID"].astype("int64").astype(str),
        "country": frame["Country"].astype(str),
    }).reset_index(drop=True)
    clean["line_total_gbp"] = clean["quantity"] * clean["price_gbp"]
    audit["rows_out"] = len(clean)
    audit["customers_out"] = int(clean["user_id"].nunique())
    return clean, audit


def build_retail_features(
    tx: pd.DataFrame, as_of_date: date, lookback_days: int = 365
) -> pd.DataFrame:
    """One row per customer who bought inside the window. Never reads past as_of_date."""
    if lookback_days < 1:
        raise ValueError("lookback_days must be >= 1")
    as_of = pd.Timestamp(as_of_date)
    end = as_of + pd.Timedelta(days=1)
    start = end - pd.Timedelta(days=lookback_days)
    past = tx[tx["invoice_at"] < end]
    window = past[past["invoice_at"] >= start]
    if window.empty:
        return pd.DataFrame({c: pd.Series(dtype=t) for c, t in _EMPTY_DTYPES.items()})

    out = window.groupby("user_id").agg(
        last_at=("invoice_at", "max"),
        frequency_invoices=("invoice", "nunique"),
        total_spend_gbp=("line_total_gbp", "sum"),
        distinct_products=("stock_code", "nunique"),
    )
    # Tenure reads history before the window too: a loyal customer who was quiet
    # last year is not new. It still never reads past as_of_date.
    first_at = past.groupby("user_id")["invoice_at"].min().loc[out.index]
    out["recency_days"] = (as_of - out.pop("last_at").dt.normalize()).dt.days.astype("int64")
    out["tenure_days"] = (as_of - first_at.dt.normalize()).dt.days.astype("int64")
    out["avg_basket_gbp"] = out["total_spend_gbp"] / out["frequency_invoices"]
    out["as_of_date"] = as_of
    out = out.reset_index()
    for column in ("frequency_invoices", "distinct_products"):
        out[column] = out[column].astype("int64")
    return out.loc[:, list(RETAIL_FEATURE_COLUMNS)]


def repurchase_outcomes(
    tx: pd.DataFrame, user_ids, as_of_date: date, horizon_days: int = 90
) -> pd.DataFrame:
    """Did each customer buy again in the `horizon_days` after as_of_date (1/0)?

    Every requested customer gets a row, so a quiet customer is a 0 rather than a
    missing row that would shrink validation coverage.
    """
    start = pd.Timestamp(as_of_date) + pd.Timedelta(days=1)
    end = start + pd.Timedelta(days=horizon_days)
    if tx["invoice_at"].max() < end - pd.Timedelta(days=1):
        raise ValueError(
            f"transactions end {tx['invoice_at'].max().date()}, before the {horizon_days}-day "
            f"outcome horizon closes on {(end - pd.Timedelta(days=1)).date()}"
        )
    buyers = set(tx.loc[(tx["invoice_at"] >= start) & (tx["invoice_at"] < end), "user_id"])
    ids = list(user_ids)
    return pd.DataFrame({
        "user_id": ids,
        "outcome_value": [int(u in buyers) for u in ids],
        "outcome_date": [as_of_date + timedelta(days=horizon_days)] * len(ids),
    })


def retail_config(as_of_date: date, **overrides) -> SegmentationConfig:
    """The shared model config, pointed at the retail feature set."""
    settings = {
        "lookback_days": 365,
        "feature_columns": RETAIL_MODEL_FEATURES,
        "spend_column": "total_spend_gbp",
        "feature_set": "retail",
        **overrides,
    }
    return SegmentationConfig(as_of_date=as_of_date, **settings)
