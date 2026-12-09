from datetime import date

import numpy as np
import pandas as pd
import pytest

from user_segmentation.retail import (
    RETAIL_FEATURE_COLUMNS,
    RETAIL_MODEL_FEATURES,
    build_retail_features,
    clean_transactions,
    repurchase_outcomes,
    retail_config,
)

AS_OF = date(2011, 8, 31)


def _raw(rows):
    """Rows in the UCI Online Retail II layout."""
    cols = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price",
            "Customer ID", "Country"]
    frame = pd.DataFrame(rows, columns=cols)
    frame["InvoiceDate"] = pd.to_datetime(frame["InvoiceDate"], format="ISO8601")
    return frame


def _tx(rows):
    """Already-cleaned transactions: (user_id, invoice, stock_code, qty, price, when)."""
    frame = pd.DataFrame(rows, columns=["user_id", "invoice", "stock_code", "quantity",
                                        "price_gbp", "invoice_at"])
    frame["invoice_at"] = pd.to_datetime(frame["invoice_at"])
    frame["line_total_gbp"] = frame["quantity"] * frame["price_gbp"]
    frame["country"] = "United Kingdom"
    return frame


GOOD = ["500001", "85123A", "HEART", 2, "2011-01-05 10:00", 2.5, 12345.0, "United Kingdom"]


def test_clean_counts_each_rule():
    raw = _raw([
        GOOD,
        GOOD,                                                                   # duplicate
        ["500003", "85123A", "HEART", 1, "2011-01-05", 2.5, np.nan, "UK"],      # no customer
        ["C500004", "85123A", "HEART", -1, "2011-01-06", 2.5, 12345.0, "UK"],   # cancellation
        ["500005", "POST", "POSTAGE", 1, "2011-01-06", 18.0, 12345.0, "UK"],   # postage
        ["500006", "gift_0001_20", "VOUCHER", 1, "2011-01-06", 20.0, 12345.0, "UK"],  # voucher
        ["500007", "85123A", "HEART", 3, "2011-01-07", 0.0, 12345.0, "UK"],    # zero price
    ])
    clean, audit = clean_transactions(raw)
    assert audit == {
        "rows_in": 7, "duplicate_lines": 1, "no_customer_id": 1, "cancellations": 1,
        "non_product_lines": 2, "non_positive_quantity_or_price": 1,
        "rows_out": 1, "customers_out": 1,
    }
    assert len(clean) == 1


def test_clean_normalizes_customer_id():
    clean, _ = clean_transactions(_raw([GOOD]))
    row = clean.iloc[0]
    assert row.user_id == "12345"
    assert row.line_total_gbp == 5.0
    assert row.invoice == "500001" and row.stock_code == "85123A"
    assert row.invoice_at == pd.Timestamp("2011-01-05 10:00")


def _history():
    return _tx([
        ("A", "I1", "P1", 1, 10.0, "2010-06-01 09:00"),   # before the window: tenure only
        ("A", "I2", "P1", 2, 5.0, "2011-03-01 12:00"),
        ("A", "I2", "P2", 1, 4.0, "2011-03-01 12:00"),
        ("A", "I3", "P3", 1, 6.0, "2011-08-31 23:59"),    # late on as_of_date: counts
        ("A", "I4", "P1", 1, 6.0, "2011-09-02 10:00"),    # after as_of_date: never a feature
        ("B", "I5", "P1", 3, 1.0, "2010-09-01 00:00"),    # first moment of the window
        ("C", "I6", "P1", 1, 1.0, "2010-08-31 23:59"),    # last moment before the window
        ("D", "I7", "P9", 1, 1.0, "2011-12-05 10:00"),    # data runs past the horizon
    ])


def test_features_hand_computed():
    features = build_retail_features(_history(), AS_OF)
    assert tuple(features.columns) == RETAIL_FEATURE_COLUMNS
    rows = features.set_index("user_id")
    assert rows.loc["A"].to_dict() == {
        "recency_days": 0, "frequency_invoices": 2, "total_spend_gbp": 20.0,
        "avg_basket_gbp": 10.0, "distinct_products": 3, "tenure_days": 456,
        "as_of_date": pd.Timestamp(AS_OF),
    }
    assert rows.loc["B", "recency_days"] == 364
    assert rows.loc["B", "tenure_days"] == 364
    assert rows.loc["B", "total_spend_gbp"] == 3.0


def test_customer_outside_window_is_absent():
    features = build_retail_features(_history(), AS_OF)
    assert set(features.user_id) == {"A", "B"}


def test_tenure_uses_pre_window_history():
    with_old = build_retail_features(_history(), AS_OF).set_index("user_id")
    without_old = build_retail_features(
        _history().query("invoice != 'I1'"), AS_OF
    ).set_index("user_id")
    assert with_old.loc["A", "tenure_days"] == 456
    assert without_old.loc["A", "tenure_days"] == 183   # from 2011-03-01


def test_as_of_day_purchase_in_features_not_outcomes():
    tx = pd.concat([_history(), _tx([("E", "I8", "P1", 1, 2.0, "2011-08-31 23:59")])])
    features = build_retail_features(tx, AS_OF).set_index("user_id")
    outcomes = repurchase_outcomes(tx, ["E"], AS_OF).set_index("user_id")
    assert features.loc["E", "recency_days"] == 0
    assert outcomes.loc["E", "outcome_value"] == 0


def test_outcomes_cover_every_user_with_zeros():
    outcomes = repurchase_outcomes(_history(), ["A", "B", "Z"], AS_OF)
    assert outcomes.to_dict("list") == {
        "user_id": ["A", "B", "Z"],
        "outcome_value": [1, 0, 0],
        "outcome_date": [date(2011, 11, 29)] * 3,
    }


def test_outcomes_refuse_uncovered_horizon():
    short = _history().query("user_id != 'D'")   # data now ends 2011-09-02
    with pytest.raises(ValueError, match="horizon"):
        repurchase_outcomes(short, ["A"], AS_OF)


def test_retail_config_columns():
    config = retail_config(AS_OF, bootstrap_runs=2)
    assert config.spend_column == "total_spend_gbp"
    assert config.lookback_days == 365
    assert config.bootstrap_runs == 2
    assert config.feature_columns == RETAIL_MODEL_FEATURES == (
        "recency_days", "frequency_invoices", "total_spend_gbp", "avg_basket_gbp",
        "distinct_products", "tenure_days",
    )


def _two_years(n_per: int = 150, seed: int = 3) -> pd.DataFrame:
    """Three generated archetypes over the dataset's real date range: loyal, occasional,
    and lapsed customers who stopped buying in 2010."""
    rng = np.random.default_rng(seed)
    rows = []
    specs = {"loyal": (20, 300.0, "2010-01-04", "2011-12-09"),
             "occasional": (90, 60.0, "2010-01-04", "2011-12-09"),
             "lapsed": (30, 40.0, "2010-09-01", "2010-12-20")}
    for name, (gap, basket, first, last) in specs.items():
        for i in range(n_per):
            when = pd.Timestamp(first) + pd.Timedelta(days=int(rng.integers(0, gap)))
            n = 0
            while when <= pd.Timestamp(last):
                for p in range(int(rng.integers(1, 6))):
                    rows.append((f"{name}-{i}", f"{name}-{i}-{n}", f"P{rng.integers(0, 400)}",
                                 1, basket / 3 * rng.lognormal(0, .3), when))
                n += 1
                when += pd.Timedelta(days=max(1, int(gap * rng.lognormal(0, .4))))
    return _tx(rows)


def test_run_end_to_end_on_small_frame(tmp_path):
    from user_segmentation.retail_cli import run_retail

    summary = run_retail(_two_years(), AS_OF, tmp_path, approved_at=date(2026, 12, 8),
                         k_values=(3,), bootstrap_runs=2)
    assert (tmp_path / "summary.json").exists()
    assert summary["population"] == 450
    assert summary["validation"]["kind"] == "measured"
    assert summary["validation"]["coverage"] == 1.0
