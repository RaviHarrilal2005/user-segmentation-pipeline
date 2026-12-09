"""Spark implementation of the retail feature contract in `user_segmentation.retail`.

`tests/test_retail_spark_parity.py` runs the same transactions through both builders
and asserts identical output, so the two cannot drift apart. Each step mirrors the
pandas reference: the half-open window, calendar-day recency and tenure via
`datediff` on `to_date`, and tenure from all history before the window end.
Timestamps are naive UK local time. Parquet written by pandas stores them without a
zone, which Spark 3.4+ reads as TIMESTAMP_NTZ, so `to_date` returns the recorded day.
"""

from datetime import date, timedelta

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import NumericType, StringType, TimestampNTZType, TimestampType

from ..retail import RETAIL_FEATURE_COLUMNS


def validate_retail_silver_schema(tx: DataFrame) -> None:
    """Fail before any aggregation when the table cannot build the retail contract."""
    fields = {field.name: field.dataType for field in tx.schema.fields}
    expected = {
        "user_id": (StringType,), "invoice": (StringType,), "stock_code": (StringType,),
        "invoice_at": (TimestampType, TimestampNTZType), "line_total_gbp": (NumericType,),
    }
    missing = sorted(set(expected) - set(fields))
    if missing:
        raise ValueError(f"Retail transactions table is missing required columns: {missing}")
    wrong = [
        f"{name} (got {fields[name].__class__.__name__})"
        for name, kinds in expected.items() if not isinstance(fields[name], kinds)
    ]
    if wrong:
        raise ValueError("Retail transactions table has incompatible columns: " + "; ".join(wrong))


def build_retail_features_spark(
    tx: DataFrame, as_of_date: date, lookback_days: int = 365
) -> DataFrame:
    """Point-in-time retail snapshot. Never reads the wall clock or past as_of_date."""
    if lookback_days < 1:
        raise ValueError("lookback_days must be >= 1")
    # Date literals, never datetime ones: pyspark turns a naive `datetime` literal into
    # an instant using the driver's local zone, which moved the window edges by the
    # local UTC offset. `to_date` on the wall-clock timestamp compared with a date has
    # no zone in it, and `day < end` is the same half-open window as `ts < end 00:00`.
    end = as_of_date + timedelta(days=1)
    start = end - timedelta(days=lookback_days)
    as_of = F.lit(as_of_date)
    day = F.to_date("invoice_at")

    past = tx.where(day < F.lit(end))
    first = past.groupBy("user_id").agg(F.min("invoice_at").alias("first_at"))
    window = past.where(day >= F.lit(start)).groupBy("user_id").agg(
        F.max("invoice_at").alias("last_at"),
        F.countDistinct("invoice").cast("long").alias("frequency_invoices"),
        F.sum("line_total_gbp").cast("double").alias("total_spend_gbp"),
        F.countDistinct("stock_code").cast("long").alias("distinct_products"),
    )
    return (
        window.join(first, "user_id")
        .withColumn("recency_days", F.datediff(as_of, F.to_date("last_at")).cast("long"))
        .withColumn("tenure_days", F.datediff(as_of, F.to_date("first_at")).cast("long"))
        .withColumn("avg_basket_gbp", F.col("total_spend_gbp") / F.col("frequency_invoices"))
        .withColumn("as_of_date", F.lit(as_of_date.isoformat()))
        .select(*RETAIL_FEATURE_COLUMNS)
    )
