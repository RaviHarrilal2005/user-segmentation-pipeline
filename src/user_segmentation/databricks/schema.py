"""Versioned contracts for the event and feature layers.

FEATURE_VERSION participates in `feature_snapshot_id`, so changing a feature
definition produces a new snapshot identity rather than silently rewriting history
under an existing MLflow run.
"""

import hashlib
from datetime import date

from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

EVENT_SCHEMA_VERSION = "1.0.0"
FEATURE_VERSION = "1.1.0"  # 1.1.0: calendar-day recency, purchase-only spend

BRONZE_EVENT_SCHEMA = StructType([
    StructField("event_id", StringType(), nullable=False),
    StructField("user_id", StringType(), nullable=False),
    StructField("session_id", StringType(), nullable=False),
    StructField("event_type", StringType(), nullable=False),
    StructField("timestamp", TimestampType(), nullable=False),
    StructField("purchase_amount_usd", DoubleType(), nullable=True),
    StructField("device_os", StringType(), nullable=True),
    StructField("page_context", StringType(), nullable=True),
    StructField("metadata_json", StringType(), nullable=True),
])

FEATURE_SNAPSHOT_SCHEMA = StructType([
    StructField("user_id", StringType(), nullable=False),
    StructField("total_sessions", LongType(), nullable=False),
    StructField("avg_session_duration_sec", DoubleType(), nullable=False),
    StructField("total_clicks", LongType(), nullable=False),
    StructField("total_purchases", LongType(), nullable=False),
    StructField("total_spend_usd", DoubleType(), nullable=False),
    StructField("recency_days", IntegerType(), nullable=False),
    StructField("as_of_date", StringType(), nullable=False),
])


def feature_snapshot_id(
    as_of_date: date, lookback_days: int, source_delta_version: int | None
) -> str:
    """Deterministic snapshot identity.

    Binding the source Delta version into the id is what makes NFR-07 honest: a run
    can be replayed against exactly the input state it saw, rather than against
    whatever the table looks like now.
    """
    if source_delta_version is None:
        raise ValueError(
            "source_delta_version is required; a snapshot without an input version "
            "cannot be replayed and must not be treated as reproducible"
        )
    payload = "|".join([
        as_of_date.isoformat(), str(lookback_days),
        EVENT_SCHEMA_VERSION, FEATURE_VERSION, str(source_delta_version),
    ])
    return hashlib.sha256(payload.encode()).hexdigest()[:32]
