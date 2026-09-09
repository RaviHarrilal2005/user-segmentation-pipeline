"""Reproducible demo-only future outcomes for validating the approval workflow."""

from datetime import date, timedelta

import numpy as np
import pandas as pd

from .business_validation import BusinessValidationResult, validate_business_outcome

# Stamped into the validation_id, and from there into segment_run_manifest, so a demo
# approval can never be mistaken for one earned on measured behaviour.
SYNTHETIC_OUTCOME_SOURCE = "synthetic"


def synthetic_future_outcomes(
    assignments: pd.DataFrame, as_of_date: date, *, seed: int = 20260909
) -> pd.DataFrame:
    """Create a disclosed synthetic outcome CSV shape from segment assignments.

    This is suitable for exercising the pipeline mechanics only. It must never be
    represented as real customer behaviour or causal campaign-lift evidence.
    """
    if not {"user_id", "segment_label"}.issubset(assignments):
        raise ValueError("assignments must contain user_id and segment_label")
    rng = np.random.default_rng(seed)
    ordered = assignments.groupby("segment_label").ngroup()
    probability = 0.15 + 0.60 * ordered / max(int(ordered.max()), 1)
    return pd.DataFrame({
        "user_id": assignments["user_id"].astype(str),
        "outcome_value": rng.binomial(1, probability),
        "outcome_date": (as_of_date + timedelta(days=30)).isoformat(),
    })


def validate_synthetic_demo(
    assignments: pd.DataFrame, features: pd.DataFrame, as_of_date: date, **kwargs
) -> BusinessValidationResult:
    """Run the approval workflow on generated outcomes, marked as such.

    These outcomes are built to separate by segment, so this approves by construction
    and demonstrates the mechanics only. The approval it mints is labelled
    `synthetic-...` so the manifest shows what the campaign was signed off against.
    """
    return validate_business_outcome(
        assignments, features, synthetic_future_outcomes(assignments, as_of_date),
        as_of_date, outcome_source=SYNTHETIC_OUTCOME_SOURCE, **kwargs
    )
