"""Reproducible demo-only future outcomes for validating the approval workflow."""

import hashlib
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .business_validation import BusinessValidationResult, validate_business_outcome

# This module can only ever produce one kind of outcome, so it does not take the kind
# as an argument -- it declares it. That is the difference between a label a caller
# remembers to pass and one the code cannot get wrong.
SYNTHETIC_VALIDATION_KIND = "synthetic"


def synthetic_future_outcomes(
    assignments: pd.DataFrame, as_of_date: date, *, seed: int = 20260909
) -> pd.DataFrame:
    """Create a disclosed synthetic outcome CSV shape from segment assignments.

    This is suitable for exercising the pipeline mechanics only. It must never be
    represented as real customer behaviour or causal campaign-lift evidence.
    """
    if not {"user_id", "segment_label"}.issubset(assignments):
        raise ValueError("assignments must contain user_id and segment_label")
    user_ids = assignments["user_id"].astype(str).to_numpy()
    # `ngroup` numbers by sorted label, so the probability a user gets is already
    # independent of where its row sits. Everything below is taken positionally and
    # converted to numpy together, so the frame's index cannot misalign the columns.
    ordered = assignments.groupby("segment_label").ngroup().to_numpy()
    probability = 0.15 + 0.60 * ordered / max(int(ordered.max()), 1)
    return pd.DataFrame({
        "user_id": user_ids,
        "outcome_value": (_draw_per_user(user_ids, seed) < probability).astype(int),
        "outcome_date": (as_of_date + timedelta(days=30)).isoformat(),
    })


def _draw_per_user(user_ids: np.ndarray, seed: int) -> np.ndarray:
    """A uniform draw in [0, 1) per user, fixed by identity rather than by position.

    This was `rng.binomial(1, probability)`, which consumes its stream positionally:
    the same seed over the same users in a different row order paired each draw with a
    different user, so a quarter of them changed outcome. The assignments frame reaches
    here from `toPandas()`, and Spark does not guarantee row order, so the docstring's
    "reproducible" held only for a frame that happened never to move — and the test did
    not catch it because it called this twice on the *same* frame, which proves the
    function is pure and nothing about ordering.

    `hashlib` rather than the builtin `hash()`, which is salted per interpreter run and
    would make this reproducible only within a single process.
    """
    draws = np.empty(len(user_ids), dtype=np.float64)
    for i, user_id in enumerate(user_ids):
        digest = hashlib.blake2b(f"{seed}|{user_id}".encode(), digest_size=8).digest()
        draws[i] = int.from_bytes(digest, "big") / 2**64
    return draws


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
        as_of_date, validation_kind=SYNTHETIC_VALIDATION_KIND, **kwargs
    )
