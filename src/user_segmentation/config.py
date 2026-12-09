from dataclasses import dataclass, field
from datetime import date

# What the outcomes a run was approved against actually were. A closed set, because
# the honest answer is one of exactly two things and anything else is a typo or a
# fiction. `synthetic` is a fully supported mode, not a degraded one: this pipeline is
# a reference implementation with no real users, so generated outcomes are the normal
# case. What it may never do is go unrecorded.
VALIDATION_KINDS = ("measured", "synthetic")

# Which feature contract a run builds: generated clickstream events, or real retail
# transactions (UCI Online Retail II). A closed set for the same reason as above.
FEATURE_SETS = ("clickstream", "retail")


@dataclass(frozen=True)
class BusinessOutcomeApproval:
    """Sign-off on the outcomes a run was validated against, required before serving."""

    validation_id: str
    outcome_metric: str
    approved_by: str
    approved_at: date
    evidence_uri: str
    validation_kind: str

    def __post_init__(self) -> None:
        # Raised rather than reported through `missing_fields`, which is deliberate:
        # the four text fields above are free-form human input, where the useful
        # response to a blank is "you forgot this". `validation_kind` is a choice
        # between two known values, where the useful response to anything else is to
        # refuse. It used to be a prefix glued onto `validation_id` -- a label that
        # held by convention, since nothing read it back or checked it -- so a run
        # validated on generated outcomes could reach the manifest claiming anything
        # the operator typed.
        if self.validation_kind not in VALIDATION_KINDS:
            raise ValueError(
                f"validation_kind must be one of {VALIDATION_KINDS}, "
                f"got {self.validation_kind!r}"
            )

    def missing_fields(self) -> list[str]:
        values = {
            "validation_id": self.validation_id,
            "outcome_metric": self.outcome_metric,
            "approved_by": self.approved_by,
            "evidence_uri": self.evidence_uri,
        }
        return [name for name, value in values.items() if not value.strip()]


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
    # Resamples per candidate; pairs scored is bootstrap_runs choose 2, so this is
    # the runtime lever. Lowered from 12 to 6 after measuring the deployed job:
    # stability resampling was 889.6s of a 1164.8s run, and 6 runs costs 57% of
    # the 12-run time across the whole grid. It buys that honestly, in precision
    # rather than in what the number means -- the k=10 KMeans estimate moves
    # 0.9425 to 0.9057, far above the 0.60 gate. The cost lands on the reported
    # interval: at 6 runs only 15 pairs are scored, so the reported
    # stability_ari_spread bounds sit close to the plain range of those scores.
    # Raise this, not the fitting budget, if the interval needs to mean more.
    bootstrap_runs: int = 6
    # One fitting budget, used for the production fit AND the stability resamples.
    # They must never diverge. A stability estimate produced with fewer restarts
    # measures a worse-fitting estimator than the one that ships, and it does not
    # penalise the algorithms equally: KMeans depends far more on restarts than GMM,
    # so a cheaper resample fit quietly biases the algorithm-neutral tiebreak. Tune
    # cost with `bootstrap_runs`, which costs precision honestly, not with these.
    kmeans_n_init: int = 30
    gmm_n_init: int = 5
    min_cluster_share: float = 0.01
    max_cluster_share: float = 0.80
    min_silhouette: float = 0.10
    min_stability_ari: float = 0.60
    # Above this agreement with a plain spend-quantile cut the model adds nothing.
    max_baseline_ari: float = 0.80
    # Spend percentile above which a user is flagged for profiling, independent
    # of which cluster they land in.
    high_value_percentile: float = 0.95
    # Statistical gates alone do not authorize campaign use. This record is required
    # by the Databricks job before it publishes serving tables.
    business_outcome_approval: BusinessOutcomeApproval | None = None
    # Where to log this run. Tracking is off unless an experiment is named, so local
    # runs and tests need no MLflow install. Registration additionally requires the
    # approval record above: a model that clears the statistical gates is still not
    # authorized for campaign use, so the registry never sees an unapproved champion.
    # Both live here for the same reason the approval record does -- they are run
    # controls the operator sets per target -- and both are excluded from
    # `config_digest` for the same reason: they cannot change a result.
    mlflow_experiment: str | None = None
    mlflow_registered_model: str | None = None
    algorithms: tuple[str, ...] = ("kmeans", "gmm")
    # The feature that carries money. The baseline rule, profile labels and the
    # high-value tail all key on it, so a feature set in another currency names it
    # here rather than renaming its column to a lie.
    spend_column: str = "total_spend_usd"
    feature_set: str = "clickstream"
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

    def __post_init__(self) -> None:
        if self.feature_set not in FEATURE_SETS:
            raise ValueError(f"feature_set must be one of {FEATURE_SETS}, got {self.feature_set!r}")
