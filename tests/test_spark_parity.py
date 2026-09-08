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
from user_segmentation.databricks.features_spark import (
    build_user_features_spark,
    filter_bot_traffic,
)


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
