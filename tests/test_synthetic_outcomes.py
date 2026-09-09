from datetime import date

import pandas as pd

from user_segmentation.synthetic_outcomes import synthetic_future_outcomes


def test_synthetic_outcomes_are_reproducible_and_future_dated():
    assignments = pd.DataFrame({"user_id": ["u1", "u2", "u3"], "segment_label": ["A", "B", "B"]})
    first = synthetic_future_outcomes(assignments, date(2026, 2, 1), seed=7)
    second = synthetic_future_outcomes(assignments, date(2026, 2, 1), seed=7)
    pd.testing.assert_frame_equal(first, second)
    assert set(first.columns) == {"user_id", "outcome_value", "outcome_date"}
    assert set(first.outcome_value) <= {0, 1}
    assert set(first.outcome_date) == {"2026-03-03"}


def test_a_demo_approval_is_labelled_synthetic_in_the_record():
    """Demo outcomes separate by segment by construction, so they always approve.

    The validation_id is what reaches segment_run_manifest, and it is the only thing
    distinguishing a campaign signed off on generated data from one signed off on
    measured behaviour.
    """
    import numpy as np

    from user_segmentation.synthetic_outcomes import validate_synthetic_demo

    rng = np.random.default_rng(3)
    users = [f"u{i}" for i in range(200)]
    assignments = pd.DataFrame({
        "user_id": users, "segment_label": np.tile(["A", "B"], 100),
    })
    features = pd.DataFrame({"user_id": users, "total_spend_usd": rng.lognormal(3, .5, 200)})

    result = validate_synthetic_demo(
        assignments, features, date(2026, 2, 1), approved_at=date(2026, 3, 15),
    )
    assert result.approved, result.reason
    assert result.approval.validation_id.startswith("synthetic-")


def test_measured_outcomes_are_not_labelled_synthetic():
    import numpy as np

    from user_segmentation.business_validation import validate_business_outcome

    rng = np.random.default_rng(4)
    users = [f"u{i}" for i in range(200)]
    labels = np.tile(["A", "B"], 100)
    result = validate_business_outcome(
        pd.DataFrame({"user_id": users, "segment_label": labels}),
        pd.DataFrame({"user_id": users, "total_spend_usd": rng.lognormal(3, .5, 200)}),
        pd.DataFrame({"user_id": users,
                      "outcome_value": rng.binomial(1, np.where(labels == "A", .75, .15)),
                      "outcome_date": "2026-03-01"}),
        date(2026, 2, 1), approved_at=date(2026, 3, 15),
    )
    assert result.approved, result.reason
    assert result.approval.validation_id.startswith("measured-")
