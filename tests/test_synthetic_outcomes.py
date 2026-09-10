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
        validation_kind="measured",
    )
    assert result.approved, result.reason
    assert result.approval.validation_id.startswith("measured-")


def test_generated_outcomes_do_not_depend_on_row_order():
    """The assignments frame arrives from `toPandas()`, whose row order Spark does not
    guarantee, so a per-user outcome that moves when the rows move is not reproducible
    in the only environment this runs in.

    The original draw was `rng.binomial(1, probability)`, which consumes its stream
    positionally: reversing twelve rows changed four users' outcomes. The previous
    reproducibility test could not catch it, because it called the generator twice on
    the *same* frame — that shows the function is pure and says nothing about ordering.
    """
    users = [f"u{i:02d}" for i in range(12)]
    labels = ["loyal", "casual", "at_risk"] * 4
    ordered = pd.DataFrame({"user_id": users, "segment_label": labels})

    def per_user(frame):
        out = synthetic_future_outcomes(frame, date(2026, 2, 1), seed=7)
        return dict(zip(out.user_id, out.outcome_value))

    baseline = per_user(ordered)
    reversed_rows = per_user(ordered.iloc[::-1].reset_index(drop=True))
    shuffled = per_user(ordered.sample(frac=1, random_state=3).reset_index(drop=True))
    assert baseline == reversed_rows
    assert baseline == shuffled


def test_a_non_default_index_does_not_misalign_the_columns():
    """`user_id` was taken as an indexed Series while the draw was a positional array,
    so a frame whose index is not 0..n-1 could pair a user with another's outcome."""
    users = [f"u{i}" for i in range(6)]
    frame = pd.DataFrame(
        {"user_id": users, "segment_label": ["A", "B"] * 3},
        index=[100, 7, 42, 3, 88, 15],
    )
    out = synthetic_future_outcomes(frame, date(2026, 2, 1), seed=7)
    assert list(out.user_id) == users
    assert out.outcome_value.notna().all()


def test_the_draw_is_stable_across_processes():
    """`hashlib`, not the builtin `hash()`, which is salted per interpreter run.

    A seed that only reproduces within one process is not reproducible for a job that
    runs on a Databricks driver and is checked on someone's laptop.
    """
    import subprocess
    import sys

    script = (
        "import pandas as pd;"
        "from datetime import date;"
        "import sys; sys.path.insert(0, 'src');"
        "from user_segmentation.synthetic_outcomes import synthetic_future_outcomes;"
        "f = pd.DataFrame({'user_id': ['a','b','c','d'],"
        " 'segment_label': ['A','B','A','B']});"
        "print(list(synthetic_future_outcomes(f, date(2026,2,1), seed=7).outcome_value))"
    )
    runs = {
        subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=True,
            env={"PYTHONHASHSEED": seed, "PATH": "/usr/bin:/bin"},
        ).stdout.strip()
        for seed in ("0", "1", "12345")
    }
    assert len(runs) == 1, f"outcome depends on PYTHONHASHSEED: {runs}"


def test_the_demo_path_cannot_mislabel_what_it_generated():
    """`validate_synthetic_demo` declares the kind rather than accepting one.

    A caller cannot pass `validation_kind="measured"` through it to launder generated
    outcomes into a record that reads as observed behaviour.
    """
    import numpy as np
    import pytest

    from user_segmentation.synthetic_outcomes import validate_synthetic_demo

    rng = np.random.default_rng(3)
    users = [f"u{i}" for i in range(200)]
    assignments = pd.DataFrame({"user_id": users, "segment_label": np.tile(["A", "B"], 100)})
    features = pd.DataFrame({"user_id": users, "total_spend_usd": rng.lognormal(3, .5, 200)})

    result = validate_synthetic_demo(assignments, features, date(2026, 2, 1),
                                     approved_at=date(2026, 3, 15))
    assert result.approval.validation_kind == "synthetic"

    with pytest.raises(TypeError):
        validate_synthetic_demo(assignments, features, date(2026, 2, 1),
                                approved_at=date(2026, 3, 15), validation_kind="measured")
