"""Spark implementation of the feature contract in `user_segmentation.features`.

Two implementations of one contract is the real hazard in this design: the Spark job
builds the snapshot in production while the pandas builder backs the tests, and
nothing stops them drifting apart.  `tests/test_spark_parity.py` runs identical
events through both and asserts identical output, so drift fails the build.

Every step below mirrors the pandas reference deliberately, including the parts that
look like they could be simplified:
  * spend sums purchase events only,
  * recency is a calendar-day difference anchored on as_of_date, never a timedelta,
  * the window is half-open, [as_of - (lookback-1) days, as_of + 1 day).
"""

from datetime import date, timedelta

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

BOT_POLICY_VERSION = "1.1.0"  # 1.1.0: median inter-event gap, not minimum


def filter_bot_traffic(
    events: DataFrame,
    max_events_per_session: int = 2_000,
    min_median_gap_sec: float = 0.05,
    min_events_for_cadence: int = 20,
) -> DataFrame:
    """Drop sessions that no human could have produced.

    The cadence rule tests the MEDIAN inter-event gap, not the minimum.  A purchase
    is emitted by the same request as the click that triggered it, so real buying
    sessions routinely contain a zero-second gap; a minimum-gap rule reads those as
    machine traffic and silently deletes the most valuable users in the population.
    A human session can contain a few instantaneous pairs, but its median gap cannot
    be milliseconds.  The rule needs `min_events_for_cadence` events before it fires,
    since the median of a two-event session is that session's only gap.

    Kept out of `build_user_features_spark` on purpose: filtering changes which rows
    exist, so folding it into feature construction would make the pandas parity test
    compare two different populations and quietly lose its value.
    """
    ordered = Window.partitionBy("session_id").orderBy("timestamp")
    gaps = events.withColumn(
        "_gap",
        F.unix_timestamp("timestamp") - F.unix_timestamp(F.lag("timestamp").over(ordered)),
    )
    per_session = gaps.groupBy("session_id").agg(
        F.count("*").alias("_session_events"),
        F.percentile_approx("_gap", 0.5).alias("_median_gap"),
    )
    flagged = per_session.where(
        (F.col("_session_events") > max_events_per_session)
        | (
            (F.col("_session_events") >= min_events_for_cadence)
            & (F.col("_median_gap") < F.lit(min_median_gap_sec))
        )
    )
    return events.join(flagged.select("session_id"), "session_id", "left_anti")


def build_user_features_spark(
    events: DataFrame, as_of_date: date, lookback_days: int = 30
) -> DataFrame:
    """Point-in-time feature snapshot. Never reads the wall clock."""
    if lookback_days < 1:
        raise ValueError("lookback_days must be >= 1")

    end = as_of_date + timedelta(days=1)
    start = end - timedelta(days=lookback_days)
    frame = (
        events.dropDuplicates(["event_id"])
        .where((F.col("timestamp") >= F.lit(start)) & (F.col("timestamp") < F.lit(end)))
    )

    sessions = frame.groupBy("user_id", "session_id").agg(
        F.min("timestamp").alias("session_start"), F.max("timestamp").alias("session_end")
    )
    base = (
        sessions.withColumn(
            "session_duration_sec",
            F.col("session_end").cast("double") - F.col("session_start").cast("double"),
        )
        .groupBy("user_id")
        .agg(
            F.countDistinct("session_id").alias("total_sessions"),
            F.avg("session_duration_sec").alias("avg_session_duration_sec"),
        )
    )
    interactions = frame.groupBy("user_id").agg(
        F.sum(F.when(F.col("event_type") == "click", 1).otherwise(0)).alias("total_clicks"),
        F.sum(F.when(F.col("event_type") == "purchase", 1).otherwise(0)).alias("total_purchases"),
        # spend is purchase-only; summing the column over every event type inflates
        # revenue whenever a non-purchase row carries a basket value
        F.coalesce(
            F.sum(F.when(F.col("event_type") == "purchase", F.col("purchase_amount_usd"))),
            F.lit(0.0),
        ).alias("total_spend_usd"),
        F.max("timestamp").alias("last_event_at"),
    )
    return (
        base.join(interactions, "user_id")
        .withColumn("recency_days", F.datediff(F.lit(as_of_date), F.to_date("last_event_at")))
        .withColumn("as_of_date", F.lit(as_of_date.isoformat()))
        .drop("last_event_at")
        .select(
            "user_id", "total_sessions", "avg_session_duration_sec", "total_clicks",
            "total_purchases", "total_spend_usd", "recency_days", "as_of_date",
        )
    )
