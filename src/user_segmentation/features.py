from datetime import date, timedelta

import pandas as pd

REQUIRED_EVENT_COLUMNS = {
    "event_id", "user_id", "session_id", "event_type", "timestamp", "purchase_amount_usd"
}

# The snapshot contract.  An empty window must still satisfy it, otherwise a quiet
# "no events" day surfaces downstream as a confusing schema error.
FEATURE_COLUMNS = (
    "user_id",
    "total_sessions",
    "avg_session_duration_sec",
    "total_clicks",
    "total_purchases",
    "total_spend_usd",
    "recency_days",
    "as_of_date",
)

_EMPTY_DTYPES = {
    "user_id": "object",
    "total_sessions": "int64",
    "avg_session_duration_sec": "float64",
    "total_clicks": "int64",
    "total_purchases": "int64",
    "total_spend_usd": "float64",
    "recency_days": "int64",
    "as_of_date": "datetime64[ns]",
}


def empty_feature_frame() -> pd.DataFrame:
    """A zero-row frame that still honours the feature contract."""
    return pd.DataFrame({c: pd.Series(dtype=t) for c, t in _EMPTY_DTYPES.items()})


def build_user_features(events: pd.DataFrame, as_of_date: date, lookback_days: int = 30) -> pd.DataFrame:
    """Create a point-in-time feature snapshot without reading the wall clock."""
    missing = REQUIRED_EVENT_COLUMNS - set(events.columns)
    if missing:
        raise ValueError(f"Event data is missing required columns: {sorted(missing)}")
    if events["user_id"].isna().any():
        raise ValueError("user_id must be a governed pseudonymous identifier")
    if lookback_days < 1:
        raise ValueError("lookback_days must be >= 1")

    frame = events.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="raise")
    frame = frame.drop_duplicates("event_id")
    as_of = pd.Timestamp(as_of_date, tz="UTC")
    end = as_of + pd.Timedelta(days=1)
    start = end - timedelta(days=lookback_days)
    frame = frame[(frame["timestamp"] >= start) & (frame["timestamp"] < end)]
    if frame.empty:
        return empty_feature_frame()

    session = frame.groupby(["user_id", "session_id"], as_index=False).agg(
        session_start=("timestamp", "min"), session_end=("timestamp", "max")
    )
    session["session_duration_sec"] = (
        session["session_end"] - session["session_start"]
    ).dt.total_seconds()
    base = session.groupby("user_id", as_index=False).agg(
        total_sessions=("session_id", "nunique"),
        avg_session_duration_sec=("session_duration_sec", "mean"),
    )
    interactions = frame.pivot_table(
        index="user_id", columns="event_type", values="event_id", aggfunc="count", fill_value=0
    ).reset_index()
    interactions.columns.name = None
    for event_type in ("click", "purchase"):
        if event_type not in interactions:
            interactions[event_type] = 0
    # Spend is the sum over purchase events only.  Summing the column across every
    # event type inflates the total whenever a non-purchase row carries a basket value.
    purchases = frame[frame["event_type"] == "purchase"]
    spend = (
        purchases.groupby("user_id", as_index=False)
        .agg(total_spend_usd=("purchase_amount_usd", "sum"))
    )
    activity = frame.groupby("user_id", as_index=False).agg(last_event_at=("timestamp", "max"))
    output = (
        base.merge(interactions[["user_id", "click", "purchase"]], on="user_id")
        .merge(activity, on="user_id")
        .merge(spend, on="user_id", how="left")
    )
    output["total_spend_usd"] = output["total_spend_usd"].fillna(0.0)
    output = output.rename(columns={"click": "total_clicks", "purchase": "total_purchases"})
    # Recency is a calendar-day difference anchored on as_of_date.  Using the raw
    # timedelta made anyone active later on as_of_date land on -1 day.
    last_day = output.pop("last_event_at").dt.normalize()
    output["recency_days"] = (as_of.normalize() - last_day).dt.days.astype("int64")
    if (output["recency_days"] < 0).any():
        raise ValueError("Events dated after as_of_date leaked into the snapshot window")
    output["as_of_date"] = pd.Timestamp(as_of_date)
    return output.loc[:, list(FEATURE_COLUMNS)]
