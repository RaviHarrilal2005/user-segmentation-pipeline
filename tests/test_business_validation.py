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
        validation_kind="measured",
        evidence_uri="https://example.test/report"
    )
    assert result.approved, result.reason
    # The prefix names where the outcomes came from; it reaches segment_run_manifest
    # and is what separates a demo sign-off from one earned on measured behaviour.
    assert result.approval and result.approval.validation_id.startswith("measured-")
    assert result.auc_lift >= .01


def test_rejects_outcomes_in_the_feature_window():
    assignments, features, outcomes = _frames()
    outcomes.loc[0, "outcome_date"] = "2026-02-01"
    with pytest.raises(ValueError, match="strictly after"):
        validate_business_outcome(
            assignments, features, outcomes, date(2026, 2, 1), approved_at=date(2026, 3, 15), validation_kind="measured"
        )


def test_csv_validation_uses_the_safe_parser(tmp_path):
    assignments, features, outcomes = _frames()
    path = tmp_path / "outcomes.csv"
    outcomes.to_csv(path, index=False)
    result = validate_business_outcome_csv(
        assignments, features, str(path), date(2026, 2, 1), approved_at=date(2026, 3, 15), validation_kind="measured"
    )
    assert result.approved

    outcomes.loc[0, "user_id"] = "=IMPORTXML(\"https://evil.example\")"
    outcomes.to_csv(path, index=False)
    with pytest.raises(ValueError, match="formula"):
        validate_business_outcome_csv(
            assignments, features, str(path), date(2026, 2, 1), approved_at=date(2026, 3, 15), validation_kind="measured"
        )


def test_partial_outcome_coverage_is_rejected_not_silently_approved():
    """The outcome join is inner, so a partial file shrinks the evidence base.

    A campaign approved on a convenient tenth of the population is not an approved
    campaign, and nothing downstream can tell the difference from a user count.
    """
    assignments, features, outcomes = _frames()
    result = validate_business_outcome(
        assignments, features, outcomes.head(40), date(2026, 2, 1),
        approved_at=date(2026, 3, 15),
        validation_kind="measured",
    )
    assert not result.approved
    assert "cover" in result.reason
    assert result.coverage == pytest.approx(40 / 120)
    assert result.approval is None


def test_coverage_is_reported_on_an_approved_result():
    result = validate_business_outcome(
        *_frames(), date(2026, 2, 1), approved_at=date(2026, 3, 15),
        validation_kind="measured",
        evidence_uri="https://example.test/report",
    )
    assert result.approved and result.coverage == 1.0


def test_the_spread_interval_widens_with_the_number_of_segments_searched():
    """Max-minus-min over k segments is a selected statistic, not a fixed pair.

    The naive 1.96-sigma bound ignores that the extremes were chosen for being
    extreme, so it certifies spreads that multiple comparisons alone would produce.
    Splitting the same users into more segments must not tighten the bound.
    """
    from user_segmentation.business_validation import BusinessOutcomeCriteria

    rng = np.random.default_rng(11)
    n = 400
    two = np.repeat(["A", "B"], n // 2)
    many = np.tile(["A", "B", "C", "D"], n // 4)
    spend = rng.lognormal(3, 0.5, n)
    users = [f"u{i}" for i in range(n)]
    outcome = rng.binomial(1, np.where(two == "A", 0.7, 0.2))
    criteria = BusinessOutcomeCriteria(min_outcome_coverage=0.0)

    def run(labels):
        return validate_business_outcome(
            pd.DataFrame({"user_id": users, "segment_label": labels}),
            pd.DataFrame({"user_id": users, "total_spend_usd": spend}),
            pd.DataFrame({"user_id": users, "outcome_value": outcome,
                          "outcome_date": "2026-03-01"}),
            date(2026, 2, 1), criteria=criteria, approved_at=date(2026, 3, 15),
            validation_kind="measured",
        )

    fewer, more = run(two), run(many)
    penalty_fewer = fewer.outcome_rate_spread - fewer.spread_low
    penalty_more = more.outcome_rate_spread - more.spread_low
    assert penalty_more > penalty_fewer, "searching more segments must widen the bound"


def test_the_auc_lift_carries_its_own_uncertainty():
    """The spread was reported with an interval while the lift was a bare mean.

    Both are now paired per-fold estimates on identical splits, so a lift that is
    positive on average but indistinguishable from zero cannot approve a campaign.
    """
    result = validate_business_outcome(
        *_frames(), date(2026, 2, 1), approved_at=date(2026, 3, 15),
        validation_kind="measured",
        evidence_uri="https://example.test/report",
    )
    assert result.auc_lift_low <= result.auc_lift
    assert result.auc_lift_low > 0, "an approved run must clear zero, not merely average above it"


def test_noise_segments_are_not_approved():
    """Labels unrelated to the outcome must fail both criteria, not squeak past one."""
    rng = np.random.default_rng(7)
    n = 300
    users = [f"u{i}" for i in range(n)]
    result = validate_business_outcome(
        pd.DataFrame({"user_id": users, "segment_label": rng.choice(["A", "B"], n)}),
        pd.DataFrame({"user_id": users, "total_spend_usd": rng.lognormal(3, .5, n)}),
        pd.DataFrame({"user_id": users, "outcome_value": rng.binomial(1, .4, n),
                      "outcome_date": "2026-03-01"}),
        date(2026, 2, 1), approved_at=date(2026, 3, 15),
        validation_kind="measured",
    )
    assert not result.approved and result.approval is None


def test_an_approval_cannot_predate_the_evidence_it_signs_off():
    """`as_of_date` guards one end of the window; nothing guarded the other.

    `approved_at` was required to be present and then written straight into
    `segment_run_manifest`, never compared to the outcomes. A record could therefore
    claim a human signed off on behaviour that had not happened yet — which reads like
    provenance while carrying none, the same failure mode as a `code_version` of
    "unknown". This is not synthetic-specific: it bites measured outcomes identically.
    """
    assignments, features, outcomes = _frames()
    # After as_of_date, so it clears the leakage check, but before the outcomes land.
    with pytest.raises(ValueError, match="precedes the last outcome date"):
        validate_business_outcome(
            assignments, features, outcomes, date(2026, 2, 1),
            approved_at=date(2026, 2, 15), evidence_uri="https://example.test/report",
            validation_kind="measured",
        )


def test_an_approval_on_the_day_the_last_outcome_lands_is_allowed():
    """The bound is `>=`, not `>`: evidence complete on the day it is signed off is
    coherent, and requiring a day's gap would be arbitrary."""
    assignments, features, outcomes = _frames()
    result = validate_business_outcome(
        assignments, features, outcomes, date(2026, 2, 1),
        approved_at=date(2026, 3, 1), evidence_uri="https://example.test/report",
        validation_kind="measured",
    )
    assert result.approved, result.reason


def test_the_validation_kind_is_a_closed_set():
    """`synthetic` used to be a prefix glued onto the validation_id by a caller.

    Nothing read it back or checked it, so the label held by convention: a run
    validated on generated outcomes could reach `segment_run_manifest` describing its
    evidence as anything the operator typed. The kind is now a value the record
    refuses to hold unless it is one of the two things it can honestly be.
    """
    from user_segmentation.config import VALIDATION_KINDS, BusinessOutcomeApproval

    assert set(VALIDATION_KINDS) == {"measured", "synthetic"}

    # On the record itself, not only on the path that happens to mint one. Asserting
    # this through `validate_business_outcome` alone passed even with the record's own
    # check deleted, because that function repeats the check -- so the test proved the
    # duplicate and not the guarantee. Anything holding an approval must be unable to
    # hold a dishonest one, however it was constructed.
    with pytest.raises(ValueError, match="validation_kind must be one of"):
        BusinessOutcomeApproval(
            "id", "outcome_value", "owner", date(2026, 2, 1),
            "https://example.test/evidence", "real-ish",
        )
    with pytest.raises(ValueError, match="validation_kind must be one of"):
        BusinessOutcomeApproval(
            "id", "outcome_value", "owner", date(2026, 2, 1),
            "https://example.test/evidence", "",
        )

    assignments, features, outcomes = _frames()
    with pytest.raises(ValueError, match="validation_kind must be one of"):
        validate_business_outcome(
            assignments, features, outcomes, date(2026, 2, 1),
            approved_at=date(2026, 3, 15), validation_kind="real-ish",
        )


def test_the_minted_record_carries_the_kind_as_a_field_not_just_a_prefix():
    assignments, features, outcomes = _frames()
    result = validate_business_outcome(
        assignments, features, outcomes, date(2026, 2, 1),
        approved_at=date(2026, 3, 15), evidence_uri="https://example.test/report",
        validation_kind="synthetic",
    )
    assert result.approved, result.reason
    assert result.approval.validation_kind == "synthetic"
    # The prefix stays so the id remains self-describing wherever it is quoted alone,
    # but it is now a consequence of the field rather than the only record of it.
    assert result.approval.validation_id.startswith("synthetic-")


def test_the_validation_kind_is_checked_before_any_validation_work():
    """Ordering, not just presence.

    The check used to sit where the approval was minted, after the statistics had run
    and only on the path that was already succeeding, so an invalid kind on a run that
    went on to be rejected produced a normal rejection and never mentioned it. Passing
    outcomes that are also missing their required columns pins the order: the kind is
    what surfaces, because it is readable from the arguments and the frames are not.
    """
    assignments, features, _ = _frames()
    unusable = pd.DataFrame({"user_id": assignments.user_id})
    with pytest.raises(ValueError, match="validation_kind must be one of"):
        validate_business_outcome(
            assignments, features, unusable, date(2026, 2, 1),
            approved_at=date(2026, 3, 15), validation_kind="real-ish",
        )


def test_validation_uses_configured_spend_column():
    assignments, features, outcomes = _frames()
    result = validate_business_outcome(
        assignments, features.rename(columns={"total_spend_usd": "total_spend_gbp"}), outcomes,
        date(2026, 2, 1), approved_at=date(2026, 3, 15), validation_kind="measured",
        spend_column="total_spend_gbp",
    )
    expected = validate_business_outcome(
        assignments, features, outcomes, date(2026, 2, 1), approved_at=date(2026, 3, 15),
        validation_kind="measured",
    )
    assert result.approved, result.reason
    assert result.auc_lift == expected.auc_lift
