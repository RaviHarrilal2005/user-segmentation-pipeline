"""Offline, time-aware business validation for campaign publication.

This is deliberately an observational gate: it demonstrates that segments separate
future outcomes better than a spend-only tier. It does not claim causal campaign lift.
"""

import hashlib
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .config import BusinessOutcomeApproval
from .csv_safety import load_outcomes_csv


@dataclass(frozen=True)
class BusinessOutcomeCriteria:
    outcome_column: str = "outcome_value"
    outcome_date_column: str = "outcome_date"
    min_users_per_segment: int = 30
    min_outcome_rate_spread: float = 0.05
    min_auc_lift_over_spend: float = 0.01
    folds: int = 5


@dataclass(frozen=True)
class BusinessValidationResult:
    approved: bool
    reason: str | None
    outcome_rate_spread: float
    spread_ci_low: float
    spend_auc: float
    segment_plus_spend_auc: float
    auc_lift: float
    users: int
    approval: BusinessOutcomeApproval | None


def _auc(features: pd.DataFrame, outcome: np.ndarray, folds: int) -> float:
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    scores = []
    for train, test in splitter.split(features, outcome):
        model = LogisticRegression(max_iter=1_000, random_state=42)
        model.fit(features.iloc[train], outcome[train])
        scores.append(roc_auc_score(outcome[test], model.predict_proba(features.iloc[test])[:, 1]))
    return float(np.mean(scores))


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
) -> BusinessValidationResult:
    """Validate post-segmentation outcomes against a spend-tier baseline."""
    if criteria is None:
        criteria = BusinessOutcomeCriteria()
    if approved_at is None:
        raise ValueError("approved_at is required for an auditable approval record")
    required = {"user_id", "segment_label"}
    missing = required - set(assignments) | {"user_id", "total_spend_usd"} - set(features)
    missing |= {"user_id", criteria.outcome_column, criteria.outcome_date_column} - set(outcomes)
    if missing:
        raise ValueError(f"Business validation is missing columns: {sorted(missing)}")
    frame = assignments[["user_id", "segment_label"]].merge(
        features[["user_id", "total_spend_usd"]], on="user_id", validate="one_to_one"
    ).merge(outcomes[["user_id", criteria.outcome_column, criteria.outcome_date_column]], on="user_id", validate="one_to_one")
    dates = pd.to_datetime(frame[criteria.outcome_date_column]).dt.date
    if not (dates > as_of_date).all():
        raise ValueError("Outcome dates must be strictly after as_of_date to avoid leakage")
    y = frame[criteria.outcome_column].astype(int).to_numpy()
    if set(np.unique(y)) - {0, 1} or len(np.unique(y)) < 2:
        raise ValueError("outcome_value must be binary and contain both classes")
    rates = frame.groupby("segment_label")[criteria.outcome_column].agg(["mean", "count"])
    if (rates["count"] < criteria.min_users_per_segment).any():
        return BusinessValidationResult(False, "A segment lacks the minimum outcome sample.", np.nan, np.nan, np.nan, np.nan, np.nan, len(frame), None)
    high, low = rates.loc[rates["mean"].idxmax()], rates.loc[rates["mean"].idxmin()]
    spread = float(high["mean"] - low["mean"])
    se = np.sqrt(high["mean"] * (1 - high["mean"]) / high["count"] + low["mean"] * (1 - low["mean"]) / low["count"])
    spread_low = float(spread - 1.96 * se)
    tiers = pd.qcut(frame.total_spend_usd.rank(method="first"), q=3, labels=False)
    spend_x = pd.get_dummies(tiers, prefix="spend_tier", dtype=float)
    both_x = pd.concat(
        [spend_x, pd.get_dummies(frame.segment_label, prefix="segment", dtype=float)], axis=1
    )
    spend_auc, both_auc = _auc(spend_x, y, criteria.folds), _auc(both_x, y, criteria.folds)
    lift = both_auc - spend_auc
    failures = []
    if spread < criteria.min_outcome_rate_spread or spread_low <= 0:
        failures.append("held-out outcome rates do not differ reliably enough")
    if lift < criteria.min_auc_lift_over_spend:
        failures.append("segments add insufficient predictive value beyond spend tiers")
    if failures:
        return BusinessValidationResult(False, "; ".join(failures), spread, spread_low, spend_auc, both_auc, lift, len(frame), None)
    digest = hashlib.sha256(f"{as_of_date}|{spread:.6f}|{lift:.6f}|{len(frame)}".encode()).hexdigest()[:16]
    approval = BusinessOutcomeApproval(
        f"offline-{digest}", criteria.outcome_column, approved_by, approved_at, evidence_uri
    )
    return BusinessValidationResult(True, None, spread, spread_low, spend_auc, both_auc, lift, len(frame), approval)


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
