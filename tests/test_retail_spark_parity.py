"""The Spark and pandas retail builders must produce identical snapshots."""

from datetime import date

import pandas as pd
import pytest

pytest.importorskip("pyspark")

from test_retail import AS_OF, _history, _two_years, _tx

from user_segmentation.databricks.retail_spark import (
    build_retail_features_spark,
    validate_retail_silver_schema,
)
from user_segmentation.retail import RETAIL_FEATURE_COLUMNS, build_retail_features

TX_COLUMNS = ["user_id", "invoice", "stock_code", "quantity", "price_gbp", "line_total_gbp",
              "invoice_at", "country"]
# TIMESTAMP_NTZ, as Spark reads the pandas-written parquet in production. Letting
# createDataFrame infer TIMESTAMP would reinterpret the wall clock in the local zone.
TX_SCHEMA = ("user_id string, invoice string, stock_code string, quantity long, "
             "price_gbp double, line_total_gbp double, invoice_at timestamp_ntz, country string")


def _edges():
    """Purchases on the exact window and as_of boundaries, at 00:00 and 23:59."""
    return _tx([
        ("edge-1", "E1", "P1", 1, 2.0, "2010-09-01 00:00"),
        ("edge-1", "E2", "P2", 1, 3.0, "2011-08-31 23:59"),
        ("edge-2", "E3", "P1", 2, 1.5, "2010-08-31 23:59"),
        ("edge-2", "E4", "P1", 1, 1.0, "2011-09-01 00:00"),
        ("edge-3", "E5", "P3", 4, 0.5, "2011-08-31 00:00"),
    ])


def _compare(spark, tx: pd.DataFrame, as_of_date: date, lookback_days: int = 365):
    tx = tx[TX_COLUMNS].reset_index(drop=True)
    expected = build_retail_features(tx, as_of_date, lookback_days)
    actual = build_retail_features_spark(
        spark.createDataFrame(tx, TX_SCHEMA), as_of_date, lookback_days
    ).toPandas()
    assert list(actual.columns) == list(RETAIL_FEATURE_COLUMNS)
    actual["as_of_date"] = pd.to_datetime(actual["as_of_date"])
    pd.testing.assert_frame_equal(
        actual.sort_values("user_id").reset_index(drop=True),
        expected.sort_values("user_id").reset_index(drop=True),
        check_dtype=False, rtol=1e-9,
    )
    return expected


def test_parity_on_hand_computed_history(spark):
    expected = _compare(spark, pd.concat([_history(), _edges()]), AS_OF)
    # edge-2 bought just before the window and just after as_of: in neither snapshot
    assert set(expected.user_id) == {"A", "B", "edge-1", "edge-3"}


def test_parity_on_generated_two_years(spark):
    _compare(spark, _two_years(n_per=40), AS_OF)


def test_parity_with_short_lookback(spark):
    _compare(spark, pd.concat([_history(), _edges()]), AS_OF, lookback_days=1)


def test_retail_schema_check_names_missing_columns(spark):
    frame = spark.createDataFrame(_history()[["user_id", "invoice"]])
    with pytest.raises(ValueError, match="invoice_at"):
        validate_retail_silver_schema(frame)
