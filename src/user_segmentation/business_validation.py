"""Offline, time-aware business validation for campaign publication.

This is deliberately an observational gate: it demonstrates that segments separate
future outcomes better than a spend-only tier. It does not claim causal campaign lift.
"""

import hashlib
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from scipy.stats import norm, t
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .config import VALIDATION_KINDS, BusinessOutcomeApproval
from .csv_safety import load_outcomes_csv


@dataclass(frozen=True)
class BusinessOutcomeCriteria:
    outcome_column: str = "outcome_value"
    outcome_date_column: str = "outcome_date"
    min_users_per_segment: int = 30
    min_outcome_rate_spread: float = 0.05
    min_auc_lift_over_spend: float = 0.01
    folds: int = 5
    # Outcomes join to the population inner, so a partial outcome file silently
    # shrinks the evidence base. Approving a campaign on a convenient tenth of the
    # users is not approving the campaign.
    min_outcome_coverage: float = 0.80


@dataclass(frozen=True)
class BusinessValidationResult:
    approved: bool
    reason: str | None
    outcome_rate_spread: float
    spread_low: float
    spend_auc: float
    segment_plus_spend_auc: float
    auc_lift: float
    auc_lift_low: float
    users: int
    coverage: float
    approval: BusinessOutcomeApproval | None


def _fold_aucs(features: pd.DataFrame, outcome: np.ndarray, splits: list) -> np.ndarray:
    """Per-fold AUC. The caller supplies the splits so two models can be compared.

    Returning the folds rather than their mean is what makes the spend-only and
    segment-plus-spend models a PAIRED comparison on identical splits; averaging
    first throws away the pairing and with it any way to say whether the lift is
    distinguishable from zero.
    """
    scores = []
    for train, test in splits:
        model = LogisticRegression(max_iter=1_000, random_state=42)
        model.fit(features.iloc[train], outcome[train])
        scores.append(roc_auc_score(outcome[test], model.predict_proba(features.iloc[test])[:, 1]))
    return np.asarray(scores, dtype=float)


def validate_business_outcome(
    assignments: pd.DataFrame,
    features: pd.DataFrame,
    outcomes: pd.DataFrame,
    as_of_date: date,
    *,
    criteria: BusinessOutcomeCriteria | None = None,
    approved_by: str = "offline-validation",
    approved_at: date | None = None,
    evidence_uri: str = "",
    validation_kind: str,
    spend_column: str = "total_spend_usd",
) -> BusinessValidationResult:
    """Validate post-segmentation outcomes against a spend-tier baseline.

    `validation_kind` says what the outcomes were: `measured` or `synthetic`. It has no
    default. A default would have to be one of them, and the wrong guess is the one that
    claims more -- silence should not be able to assert that outcomes were observed.
    Generated
    outcomes are constructed to separate by segment, so they approve by construction,
    and without that field the resulting record is indistinguishable in the manifest
    from one earned on observed behaviour. It reaches `segment_run_manifest` as its own
    column, and is also stamped into the minted `validation_id` so the id stays
    self-describing wherever it is quoted on its own.
    """
    if criteria is None:
        criteria = BusinessOutcomeCriteria()
    # A precondition, checked before any work, for the same reason the job checks its
    # approval record before starting Spark: this is readable from the arguments. It
    # used to be validated at the point the approval was minted, which meant an invalid
    # kind on a run that went on to be *rejected* returned a normal rejection and never
    # mentioned it -- the error surfaced only on the path that was already going well.
    if validation_kind not in VALIDATION_KINDS:
        raise ValueError(
            f"validation_kind must be one of {VALIDATION_KINDS}, got {validation_kind!r}"
        )
    if approved_at is None:
        raise ValueError("approved_at is required for an auditable approval record")
    missing = (
        ({"user_id", "segment_label"} - set(assignments))
        | ({"user_id", spend_column} - set(features))
        | ({"user_id", criteria.outcome_column, criteria.outcome_date_column} - set(outcomes))
    )
    if missing:
        raise ValueError(f"Business validation is missing columns: {sorted(missing)}")

    frame = (
        assignments[["user_id", "segment_label"]]
        .merge(
            features[["user_id", spend_column]].rename(columns={spend_column: "_spend"}),
            on="user_id", validate="one_to_one",
        )
        .merge(
            outcomes[["user_id", criteria.outcome_column, criteria.outcome_date_column]],
            on="user_id", validate="one_to_one",
        )
    )
    # The outcome join is inner, so users without an outcome vanish silently. An
    # approval measured on a convenient subset is not an approval of the campaign,
    # and the shortfall has to be visible in the record rather than inferred from a
    # user count nobody compares against the population.
    coverage = float(len(frame) / len(assignments)) if len(assignments) else 0.0
    def _reject(reason: str, *stats) -> BusinessValidationResult:
        return BusinessValidationResult(False, reason, *stats, len(frame), coverage, None)

    if coverage < criteria.min_outcome_coverage:
        return _reject(
            f"outcomes cover {coverage:.1%} of the population, below the required "
            f"{criteria.min_outcome_coverage:.0%}",
            np.nan, np.nan, np.nan, np.nan, np.nan, np.nan,
        )

    dates = pd.to_datetime(frame[criteria.outcome_date_column]).dt.date
    if not (dates > as_of_date).all():
        raise ValueError("Outcome dates must be strictly after as_of_date to avoid leakage")
    # The other end of the same window. `as_of_date` stops the evidence reaching back
    # into what the model already saw; this stops the sign-off reaching forward past
    # what had actually happened when it was given. `approved_at` was required to exist
    # and then written straight into the manifest unexamined, so a record could claim a
    # human approved outcomes that had not been observed yet -- which reads like
    # provenance and is not. This bites measured outcomes exactly as it does generated
    # ones, so it is checked here rather than anywhere synthetic-specific.
    latest_outcome = max(dates)
    if approved_at < latest_outcome:
        raise ValueError(
            f"approved_at {approved_at} precedes the last outcome date {latest_outcome}: "
            "an approval cannot predate the evidence it signs off"
        )
    y = frame[criteria.outcome_column].astype(int).to_numpy()
    if set(np.unique(y)) - {0, 1} or len(np.unique(y)) < 2:
        raise ValueError("outcome_value must be binary and contain both classes")

    rates = frame.groupby("segment_label")[criteria.outcome_column].agg(["mean", "count"])
    if (rates["count"] < criteria.min_users_per_segment).any():
        return _reject(
            "A segment lacks the minimum outcome sample.",
            np.nan, np.nan, np.nan, np.nan, np.nan, np.nan,
        )

    # The extremes are CHOSEN for being extreme, so a plain 1.96-sigma interval on
    # them is a winner's-curse estimate: it is the maximum of many segment rates
    # minus the minimum, and the naive interval is too narrow in proportion to how
    # many segments were searched. Widening by the number of pairwise comparisons is
    # the cheapest honest correction; without it the gate certifies a spread that
    # multiple comparisons alone would produce.
    high, low = rates.loc[rates["mean"].idxmax()], rates.loc[rates["mean"].idxmin()]
    spread = float(high["mean"] - low["mean"])
    se = float(np.sqrt(
        high["mean"] * (1 - high["mean"]) / high["count"]
        + low["mean"] * (1 - low["mean"]) / low["count"]
    ))
    comparisons = max(1, len(rates) * (len(rates) - 1) // 2)
    z = float(norm.ppf(1 - 0.05 / (2 * comparisons)))
    spread_low = float(spread - z * se)

    tiers = pd.qcut(frame["_spend"].rank(method="first"), q=3, labels=False)
    spend_x = pd.get_dummies(tiers, prefix="spend_tier", dtype=float)
    both_x = pd.concat(
        [spend_x, pd.get_dummies(frame.segment_label, prefix="segment", dtype=float)], axis=1
    )
    # One split list for both models, so the lift is a paired per-fold difference and
    # its uncertainty is measurable. The spread was already reported with an interval
    # while the lift was a bare point estimate; a gate cannot be rigorous about one
    # criterion and credulous about the other.
    splits = list(StratifiedKFold(n_splits=criteria.folds, shuffle=True, random_state=42)
                  .split(spend_x, y))
    spend_folds = _fold_aucs(spend_x, y, splits)
    both_folds = _fold_aucs(both_x, y, splits)
    spend_auc, both_auc = float(spend_folds.mean()), float(both_folds.mean())
    lift_folds = both_folds - spend_folds
    lift = float(lift_folds.mean())
    lift_se = float(lift_folds.std(ddof=1) / np.sqrt(len(lift_folds)))
    lift_low = float(lift - t.ppf(0.975, len(lift_folds) - 1) * lift_se) if lift_se else lift

    failures = []
    if spread < criteria.min_outcome_rate_spread or spread_low <= 0:
        failures.append("held-out outcome rates do not differ reliably enough")
    if lift < criteria.min_auc_lift_over_spend or lift_low <= 0:
        failures.append("segments add insufficient predictive value beyond spend tiers")
    if failures:
        return _reject(
            "; ".join(failures), spread, spread_low, spend_auc, both_auc, lift, lift_low
        )

    digest = hashlib.sha256(
        f"{as_of_date}|{spread:.6f}|{lift:.6f}|{len(frame)}".encode()
    ).hexdigest()[:16]
    approval = BusinessOutcomeApproval(
        f"{validation_kind}-{digest}", criteria.outcome_column,
        approved_by, approved_at, evidence_uri, validation_kind,
    )
    return BusinessValidationResult(
        True, None, spread, spread_low, spend_auc, both_auc, lift, lift_low,
        len(frame), coverage, approval,
    )


def validate_business_outcome_csv(
    assignments: pd.DataFrame,
    features: pd.DataFrame,
    outcome_csv: str,
    as_of_date: date,
    **kwargs,
) -> BusinessValidationResult:
    """Validate an untrusted public CSV through the strict parser boundary."""
    return validate_business_outcome(
        assignments, features, load_outcomes_csv(outcome_csv), as_of_date, **kwargs
    )
