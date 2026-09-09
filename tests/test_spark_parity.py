"""The Spark and pandas feature builders must produce identical snapshots.

This is the test that keeps the two-implementation design honest.  If either builder
changes its definition of a session, of spend, or of recency, this fails.
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from user_segmentation.features import FEATURE_COLUMNS, build_user_features

pytest.importorskip("pyspark")
from pyspark.sql import functions as F

from user_segmentation.databricks.features_spark import (
    build_user_features_spark,
    filter_bot_traffic,
)
from user_segmentation.databricks.schema import validate_silver_event_schema


def _events(n_users: int = 60, seed: int = 13) -> pd.DataFrame:
    """Events with the awkward cases: same-day activity, refunds, non-purchase
    baskets, duplicate event_ids, single-event sessions, and out-of-window rows."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        uid = f"user-{u}"
        for s in range(int(rng.integers(1, 6))):
            sid = f"{uid}-s{s}"
            start = pd.Timestamp("2026-01-20", tz="UTC") + pd.Timedelta(
                days=int(rng.integers(0, 13)), seconds=int(rng.integers(0, 86_000))
            )
            n_events = int(rng.integers(1, 5))  # 1 => zero-duration session
            for e in range(n_events):
                etype = str(rng.choice(["click", "view", "search", "purchase"]))
                amount = 0.0
                if etype == "purchase":
                    amount = float(rng.lognormal(3, 1)) * (1 if rng.random() > 0.05 else -1)
                elif etype == "view" and rng.random() < 0.3:
                    amount = 99.0  # a basket value on a non-purchase row
                rows.append({
                    "event_id": f"{sid}-{e}", "user_id": uid, "session_id": sid,
                    "event_type": etype,
                    "timestamp": start + pd.Timedelta(seconds=int(rng.integers(1, 3600))) * e,
                    "purchase_amount_usd": amount,
                })
    frame = pd.DataFrame(rows)
    # activity later in the day on as_of_date, which previously produced recency -1
    frame = pd.concat([frame, pd.DataFrame([{
        "event_id": "same-day", "user_id": "user-0", "session_id": "user-0-today",
        "event_type": "purchase", "timestamp": pd.Timestamp("2026-02-01T18:30:00Z"),
        "purchase_amount_usd": 42.0,
    }])], ignore_index=True)
    # a duplicate event_id and a row outside the lookback window
    frame = pd.concat([frame, frame.iloc[[0]], pd.DataFrame([{
        "event_id": "ancient", "user_id": "user-1", "session_id": "user-1-old",
        "event_type": "click", "timestamp": pd.Timestamp("2020-01-01T00:00:00Z"),
        "purchase_amount_usd": 0.0,
    }])], ignore_index=True)
    return frame


def _normalise(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["as_of_date"] = out["as_of_date"].astype(str).str[:10]
    for column in ("total_sessions", "total_clicks", "total_purchases", "recency_days"):
        out[column] = out[column].astype("int64")
    for column in ("avg_session_duration_sec", "total_spend_usd"):
        out[column] = out[column].astype("float64").round(6)
    return out.sort_values("user_id").reset_index(drop=True)[list(FEATURE_COLUMNS)]


def test_spark_and_pandas_builders_agree(spark):
    events = _events()
    as_of = date(2026, 2, 1)

    expected = _normalise(build_user_features(events, as_of))
    actual = _normalise(
        build_user_features_spark(spark.createDataFrame(events), as_of).toPandas()
    )

    assert len(expected) > 30, "fixture degenerated; parity would be vacuous"
    pd.testing.assert_frame_equal(expected, actual, check_dtype=True)


def test_parity_holds_for_a_short_lookback(spark):
    events, as_of = _events(), date(2026, 2, 1)
    expected = _normalise(build_user_features(events, as_of, lookback_days=7))
    actual = _normalise(
        build_user_features_spark(spark.createDataFrame(events), as_of, lookback_days=7).toPandas()
    )
    pd.testing.assert_frame_equal(expected, actual, check_dtype=True)


def test_same_day_activity_is_zero_in_spark_too(spark):
    events = _events()
    built = build_user_features_spark(spark.createDataFrame(events), date(2026, 2, 1)).toPandas()
    assert built.recency_days.min() >= 0
    assert built.loc[built.user_id == "user-0", "recency_days"].item() == 0


def test_bot_filter_removes_machine_sessions_and_leaves_humans(spark):
    events = _events()
    bot = pd.DataFrame([{
        "event_id": f"bot-{i}", "user_id": "bot-1", "session_id": "bot-session",
        "event_type": "click",
        "timestamp": pd.Timestamp("2026-01-28T00:00:00Z") + pd.Timedelta(milliseconds=10 * i),
        "purchase_amount_usd": 0.0,
    } for i in range(50)])
    combined = spark.createDataFrame(pd.concat([events, bot], ignore_index=True))
    kept = filter_bot_traffic(combined).toPandas()
    assert "bot-session" not in set(kept.session_id)
    assert set(kept.user_id) >= {"user-0", "user-1"}


def test_bot_filter_keeps_purchases_co_timestamped_with_their_click(spark):
    """A purchase shares the request, and the timestamp, of the click that fired it.

    A minimum-gap rule reads that zero-second gap as machine traffic and deletes the
    highest-value users in the population.
    """
    instant = pd.Timestamp("2026-01-28T12:00:00Z")
    buyer = pd.DataFrame([
        {"event_id": "c1", "user_id": "buyer", "session_id": "buy-1", "event_type": "click",
         "timestamp": instant, "purchase_amount_usd": 0.0},
        {"event_id": "p1", "user_id": "buyer", "session_id": "buy-1", "event_type": "purchase",
         "timestamp": instant, "purchase_amount_usd": 500.0},
    ])
    kept = filter_bot_traffic(spark.createDataFrame(buyer)).toPandas()
    assert set(kept.event_id) == {"c1", "p1"}


def _pair(eid, uid, sid, etype, ts, amount=0.0):
    return {"event_id": eid, "user_id": uid, "session_id": sid, "event_type": etype,
            "timestamp": ts, "purchase_amount_usd": amount}


@pytest.mark.parametrize("case", [
    "tied_timestamps", "null_amounts", "all_zero_purchases", "negative_refunds",
    "mixed_utc_offsets", "window_boundaries", "single_event_sessions",
])
def test_parity_holds_on_adversarial_shapes(spark, case):
    """Each shape has a plausible way to diverge between the two engines."""
    as_of = date(2026, 2, 1)
    if case == "tied_timestamps":
        t = pd.Timestamp("2026-01-28T10:00:00Z")
        rows = [_pair("a", "u", "s", "click", t), _pair("b", "u", "s", "purchase", t, 10.0),
                _pair("c", "u", "s", "view", t, 0.0)]
    elif case == "null_amounts":
        # a click carries no basket value at all
        rows = [_pair("a", "u", "s", "click", pd.Timestamp("2026-01-28T10:00:00Z"), None),
                _pair("b", "u", "s", "purchase", pd.Timestamp("2026-01-28T10:05:00Z"), 25.0)]
    elif case == "all_zero_purchases":
        rows = [_pair("a", "u", "s", "purchase", pd.Timestamp("2026-01-28T10:00:00Z"), 0.0),
                _pair("b", "u", "s", "purchase", pd.Timestamp("2026-01-28T10:05:00Z"), 0.0)]
    elif case == "negative_refunds":
        rows = [_pair("a", "u", "s", "purchase", pd.Timestamp("2026-01-28T10:00:00Z"), 100.0),
                _pair("b", "u", "s", "purchase", pd.Timestamp("2026-01-28T11:00:00Z"), -250.0)]
    elif case == "mixed_utc_offsets":
        # the same instant expressed in three zones must aggregate identically
        rows = [_pair("a", "u", "s", "click", pd.Timestamp("2026-01-28T10:00:00+05:30")),
                _pair("b", "u", "s", "purchase", pd.Timestamp("2026-01-28T02:30:00-02:00"), 5.0),
                _pair("c", "u", "s", "click", pd.Timestamp("2026-01-28T06:00:00Z"))]
    elif case == "window_boundaries":
        # first instant inside, last instant inside, first instant outside
        rows = [_pair("in_start", "u", "s1", "click", pd.Timestamp("2026-01-03T00:00:00Z")),
                _pair("in_end", "u", "s2", "click", pd.Timestamp("2026-02-01T23:59:59Z")),
                _pair("out", "u", "s3", "click", pd.Timestamp("2026-01-02T23:59:59Z")),
                _pair("future", "u", "s4", "click", pd.Timestamp("2026-02-02T00:00:00Z"))]
    else:
        rows = [_pair("a", "u1", "s1", "click", pd.Timestamp("2026-01-28T10:00:00Z")),
                _pair("b", "u2", "s2", "purchase", pd.Timestamp("2026-01-29T10:00:00Z"), 7.0)]

    events = pd.DataFrame(rows)
    # BRONZE_EVENT_SCHEMA declares TimestampType, so offsets are already normalised to
    # UTC by the time either builder sees them. Mixed-offset *strings* are an ingestion
    # concern, not a feature-builder one.
    events["timestamp"] = pd.to_datetime(events["timestamp"], utc=True)
    expected = _normalise(build_user_features(events, as_of))
    actual = _normalise(build_user_features_spark(spark.createDataFrame(events), as_of).toPandas())
    pd.testing.assert_frame_equal(expected, actual, check_dtype=True)
    if case == "mixed_utc_offsets":
        # three source offsets, one instant, one session
        assert expected.loc[0, "total_sessions"] == 1


def test_duplicate_event_ids_with_conflicting_payloads_resolve_identically(spark):
    """dropDuplicates and drop_duplicates must keep the same row, not just one row."""
    t = pd.Timestamp("2026-01-28T10:00:00Z")
    events = pd.DataFrame([
        _pair("dup", "u", "s", "purchase", t, 10.0),
        _pair("dup", "u", "s", "purchase", t, 10.0),
        _pair("other", "u", "s", "click", t + pd.Timedelta(minutes=5)),
    ])
    expected = _normalise(build_user_features(events, date(2026, 2, 1)))
    actual = _normalise(
        build_user_features_spark(spark.createDataFrame(events), date(2026, 2, 1)).toPandas()
    )
    pd.testing.assert_frame_equal(expected, actual, check_dtype=True)
    assert expected.loc[0, "total_spend_usd"] == 10.0, "duplicate revenue was double counted"


def test_silver_event_schema_accepts_the_feature_builder_contract(spark):
    validate_silver_event_schema(spark.createDataFrame(_events(n_users=2)))


def test_silver_event_schema_reports_missing_and_incompatible_columns(spark):
    events = spark.createDataFrame(_events(n_users=2))
    with pytest.raises(ValueError, match=r"missing required columns: \['session_id'\]"):
        validate_silver_event_schema(events.drop("session_id"))
    with pytest.raises(ValueError, match="event_id .*expected StringType, got IntegerType"):
        validate_silver_event_schema(events.withColumn("event_id", F.lit(1)))
