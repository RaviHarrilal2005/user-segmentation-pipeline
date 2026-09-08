from datetime import date

import pandas as pd
import pytest

from user_segmentation.features import FEATURE_COLUMNS, build_user_features


def _event(eid, uid, sid, etype, ts, amount=0.0):
    return {
        "event_id": eid, "user_id": uid, "session_id": sid, "event_type": etype,
        "timestamp": ts, "purchase_amount_usd": amount,
    }


def test_features_are_point_in_time_and_deduplicate_events():
    events = pd.DataFrame([
        _event("e1", "p1", "s1", "click", "2026-01-30T10:00:00Z"),
        _event("e2", "p1", "s1", "purchase", "2026-01-30T10:10:00Z", 20),
        _event("e2", "p1", "s1", "purchase", "2026-01-30T10:10:00Z", 20),
    ])
    result = build_user_features(events, date(2026, 2, 1))
    assert result.loc[0, "total_spend_usd"] == 20
    assert result.loc[0, "avg_session_duration_sec"] == 600
    # Jan 30 is two calendar days before Feb 1.
    assert result.loc[0, "recency_days"] == 2


def test_same_day_activity_is_zero_days_recent_not_negative():
    events = pd.DataFrame([
        _event("a", "u1", "s1", "click", "2026-02-01T09:00:00Z"),
        _event("b", "u1", "s1", "purchase", "2026-02-01T18:30:00Z", 50),
    ])
    result = build_user_features(events, date(2026, 2, 1))
    assert result.loc[0, "recency_days"] == 0


def test_spend_counts_purchase_events_only():
    events = pd.DataFrame([
        # a basket value carried on a non-purchase row must not become revenue
        _event("a", "u1", "s1", "view", "2026-02-01T09:00:00Z", 999),
        _event("b", "u1", "s1", "purchase", "2026-02-01T09:05:00Z", 25),
    ])
    result = build_user_features(events, date(2026, 2, 1))
    assert result.loc[0, "total_spend_usd"] == 25


def test_empty_window_still_honours_the_feature_contract():
    events = pd.DataFrame([_event("x", "u", "s", "click", "2020-01-01T00:00:00Z")])
    result = build_user_features(events, date(2026, 2, 1))
    assert result.empty
    assert list(result.columns) == list(FEATURE_COLUMNS)


def test_rejects_lookback_shorter_than_a_day():
    events = pd.DataFrame([_event("a", "u1", "s1", "click", "2026-02-01T09:00:00Z")])
    with pytest.raises(ValueError, match="lookback_days"):
        build_user_features(events, date(2026, 2, 1), lookback_days=0)
