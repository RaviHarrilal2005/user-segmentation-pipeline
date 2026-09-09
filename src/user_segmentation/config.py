from dataclasses import dataclass, field
from datetime import date


@dataclass(frozen=True)
class SegmentationConfig:
    """Explicit run controls. `as_of_date` is part of the data identity."""

    as_of_date: date
    lookback_days: int = 30
    # Scheduled runs recompute already-published dates in this trailing window so
    # late events can amend their immutable snapshots.  Older dates stay frozen.
    correction_horizon_days: int = 7
    random_state: int = 42
    k_values: tuple[int, ...] = tuple(range(3, 11))
    bootstrap_runs: int = 12
    min_cluster_share: float = 0.01
    max_cluster_share: float = 0.80
    min_silhouette: float = 0.10
    min_stability_ari: float = 0.60
    # Above this agreement with a plain spend-quantile cut the model adds nothing.
    max_baseline_ari: float = 0.80
    # Spend percentile above which a user is flagged for profiling, independent
    # of which cluster they land in.
    high_value_percentile: float = 0.95
    algorithms: tuple[str, ...] = ("kmeans", "gmm")
    feature_columns: tuple[str, ...] = field(
        default=(
            "total_sessions",
            "avg_session_duration_sec",
            "total_clicks",
            "total_purchases",
            "total_spend_usd",
            "recency_days",
        )
    )
