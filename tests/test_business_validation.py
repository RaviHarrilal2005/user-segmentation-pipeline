from datetime import date

import numpy as np
import pandas as pd
import pytest

from user_segmentation.business_validation import (
    validate_business_outcome,
    validate_business_outcome_csv,
)


def _frames(seed: int = 4):
    rng = np.random.default_rng(seed)
    n = 120
    labels = np.repeat(["High intent", "Low intent"], n // 2)
    assignments = pd.DataFrame({"user_id": [f"u{i}" for i in range(n)], "segment_label": labels})
    features = pd.DataFrame({"user_id": assignments.user_id, "total_spend_usd": rng.lognormal(3, .5, n)})
    probability = np.where(labels == "High intent", .75, .15)
    outcomes = pd.DataFrame({"user_id": assignments.user_id, "outcome_value": rng.binomial(1, probability), "outcome_date": "2026-03-01"})
    return assignments, features, outcomes


def test_approves_future_outcomes_that_beat_a_spend_tier_baseline():
    result = validate_business_outcome(
        *_frames(), date(2026, 2, 1), approved_at=date(2026, 3, 15),
        evidence_uri="https://example.test/report"
    )
    assert result.approved, result.reason
    assert result.approval and result.approval.validation_id.startswith("offline-")
    assert result.auc_lift >= .01


def test_rejects_outcomes_in_the_feature_window():
    assignments, features, outcomes = _frames()
    outcomes.loc[0, "outcome_date"] = "2026-02-01"
    with pytest.raises(ValueError, match="strictly after"):
        validate_business_outcome(
            assignments, features, outcomes, date(2026, 2, 1), approved_at=date(2026, 3, 15)
        )


def test_csv_validation_uses_the_safe_parser(tmp_path):
    assignments, features, outcomes = _frames()
    path = tmp_path / "outcomes.csv"
    outcomes.to_csv(path, index=False)
    result = validate_business_outcome_csv(
        assignments, features, str(path), date(2026, 2, 1), approved_at=date(2026, 3, 15)
    )
    assert result.approved

    outcomes.loc[0, "user_id"] = "=IMPORTXML(\"https://evil.example\")"
    outcomes.to_csv(path, index=False)
    with pytest.raises(ValueError, match="formula"):
        validate_business_outcome_csv(
            assignments, features, str(path), date(2026, 2, 1), approved_at=date(2026, 3, 15)
        )
