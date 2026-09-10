"""Tracking is optional, must never cost a segmentation, and must not gate on itself.

MLflow is an optional extra and is deliberately not installed for the test suite, so
these tests drive the adapter against a fake module injected into `sys.modules`. That
is the point rather than a workaround: the adapter's contract is that a run works with
MLflow absent, present, or broken, and only one of those three is testable with the
real dependency installed.
"""

import sys
from dataclasses import dataclass
from datetime import date

import pandas as pd
import pytest

from user_segmentation import tracking
from user_segmentation.config import BusinessOutcomeApproval, SegmentationConfig
from user_segmentation.modeling import SegmentationRun

APPROVAL = BusinessOutcomeApproval(
    validation_id="validation-123", outcome_metric="retention_lift",
    approved_by="analytics-owner", approved_at=date(2026, 2, 1),
    evidence_uri="https://example.invalid/validation-123", validation_kind="synthetic",
)


class _PredictingModel:
    """Stands in for the fitted Pipeline, which is all `infer_signature` needs of it."""

    def predict(self, frame):
        return [0] * len(frame)


EXAMPLE = pd.DataFrame({"total_sessions": [1.0, 9.0], "total_spend_usd": [2.0, 40.0]})


def _run(production_eligible=True, rejection_reason=None, describable=False):
    return SegmentationRun(
        model=_PredictingModel() if describable else "pipeline-object",
        candidates=pd.DataFrame({"k": [3], "silhouette": [0.4]}),
        assignments=pd.DataFrame({"user_id": ["u1"], "segment_label": ["loyal"]}),
        production_eligible=production_eligible,
        rejection_reason=rejection_reason,
        phase_seconds={"fit": 1.5},
        input_example=EXAMPLE if describable else pd.DataFrame(),
    )


@dataclass
class _Info:
    artifact_uri: str = "dbfs:/databricks/mlflow-tracking/exp/run/artifacts"


class _Active:
    info = _Info()


class FakeMlflow:
    """Records calls. `fail_on` makes one named stage raise, like a real outage."""

    def __init__(self, fail_on=None):
        self.fail_on = fail_on
        self.experiment = None
        self.params = {}
        self.tags = {}
        self.metrics = {}
        self.tables = []
        self.logged_models = []
        self.signatures = []
        self.input_examples = []
        self.started = 0
        self.ended = 0
        self.sklearn = self
        self.models = self

    def _maybe_fail(self, stage):
        if self.fail_on == stage:
            raise RuntimeError(f"mlflow {stage} unavailable")

    def set_experiment(self, name):
        self._maybe_fail("set_experiment")
        self.experiment = name

    def start_run(self):
        self._maybe_fail("start_run")
        self.started += 1
        return _Active()

    def end_run(self):
        self.ended += 1

    def log_params(self, params):
        self._maybe_fail("log_params")
        self.params.update(params)

    def log_metric(self, key, value):
        self.metrics[key] = value

    def log_table(self, data, path):
        self.tables.append(path)

    def set_tag(self, key, value):
        self._maybe_fail("set_tag")
        self.tags[key] = value

    def infer_signature(self, inputs, outputs):
        self._maybe_fail("infer_signature")
        return f"signature[{','.join(inputs.columns)} -> {len(outputs)}]"

    def log_model(self, model, path, registered_model_name=None, signature=None,
                  input_example=None):
        self.logged_models.append((path, registered_model_name))
        self.signatures.append(signature)
        self.input_examples.append(input_example)


@pytest.fixture
def fake_mlflow(monkeypatch):
    def install(fail_on=None):
        fake = FakeMlflow(fail_on=fail_on)
        monkeypatch.setitem(sys.modules, "mlflow", fake)
        monkeypatch.setitem(sys.modules, "mlflow.sklearn", fake)
        monkeypatch.setitem(sys.modules, "mlflow.models", fake)
        return fake

    return install


def _config(**kw):
    return SegmentationConfig(as_of_date=date(2026, 2, 1), **kw)


def test_tracking_is_off_unless_an_experiment_is_named(fake_mlflow):
    fake = fake_mlflow()
    with tracking.track_run(_config(), _run()) as tracked:
        assert tracked.artifact_uri == ""
    # Naming no experiment must not reach MLflow at all, so a workspace without it
    # -- every local run and this test suite -- is unaffected.
    assert fake.started == 0


def test_a_tracked_run_reports_its_artifact_uri_and_closes(fake_mlflow):
    fake = fake_mlflow()
    config = _config(mlflow_experiment="/Shared/segmentation", business_outcome_approval=APPROVAL)
    with tracking.track_run(config, _run()) as tracked:
        assert tracked.artifact_uri.endswith("/artifacts")
        tracked.tag("segment_run_id", "run-1")
    assert fake.experiment == "/Shared/segmentation"
    assert fake.started == 1 and fake.ended == 1
    assert fake.tags["segment_run_id"] == "run-1"
    assert fake.params["as_of_date"] == "2026-02-01"
    assert fake.metrics["phase_fit_seconds"] == 1.5


def test_the_registry_never_sees_an_unapproved_champion(fake_mlflow):
    fake = fake_mlflow()
    config = _config(
        mlflow_experiment="/Shared/segmentation",
        mlflow_registered_model="workspace.segmentation_dev.champion",
    )
    with tracking.track_run(config, _run()):
        pass
    # Logged, so the artifact exists for inspection, but not registered: the model
    # cleared its statistical gates and still has no business-outcome approval.
    assert fake.logged_models == [("champion", None)]
    assert fake.tags["registry_eligible"] == "false"


def test_an_approved_champion_is_registered(fake_mlflow):
    fake = fake_mlflow()
    config = _config(
        mlflow_experiment="/Shared/segmentation",
        mlflow_registered_model="workspace.segmentation_dev.champion",
        business_outcome_approval=APPROVAL,
    )
    with tracking.track_run(config, _run()):
        pass
    assert fake.logged_models == [("champion", "workspace.segmentation_dev.champion")]
    assert fake.tags["registry_eligible"] == "true"
    assert fake.tags["business_validation_id"] == "validation-123"


def test_a_rejected_run_is_recorded_and_never_logs_a_model(fake_mlflow):
    fake = fake_mlflow()
    config = _config(
        mlflow_experiment="/Shared/segmentation",
        mlflow_registered_model="workspace.segmentation_dev.champion",
        business_outcome_approval=APPROVAL,
    )
    run = _run(production_eligible=False, rejection_reason="stability_ari 0.41 below 0.60")
    with tracking.track_run(config, run):
        pass
    assert fake.logged_models == []
    assert fake.tags["rejection_reason"] == "stability_ari 0.41 below 0.60"
    assert fake.tags["registry_eligible"] == "false"


@pytest.mark.parametrize("stage", ["set_experiment", "start_run", "log_params"])
def test_a_tracking_outage_degrades_instead_of_costing_the_segmentation(
    fake_mlflow, capsys, stage
):
    fake = fake_mlflow(fail_on=stage)
    config = _config(mlflow_experiment="/Shared/segmentation", business_outcome_approval=APPROVAL)
    with tracking.track_run(config, _run()) as tracked:
        # Empty rather than a URI to a run whose contents are unknown: the manifest
        # records the absence of an artifact, it does not cite a broken one.
        assert tracked.artifact_uri == ""
    assert "TRACKING_DEGRADED" in capsys.readouterr().out
    # A run that was started must be closed even when logging into it failed, or the
    # next run inherits an active one. Without this the test passed while leaking.
    assert fake.ended == fake.started


def test_configuring_tracking_without_mlflow_installed_fails_loudly(monkeypatch):
    monkeypatch.setitem(sys.modules, "mlflow", None)
    with pytest.raises(tracking.TrackingUnavailable):
        tracking.require_mlflow()


def test_returning_from_inside_the_with_block_still_closes_the_run(fake_mlflow):
    """`run_job` returns 2 from inside the `with` on a rejected segmentation.

    A `return` inside a `with` resumes the generator at its `yield`, so the `finally`
    runs -- but the previous test only ever left the block normally, so a regression in
    that unwinding would not have been caught.
    """
    fake = fake_mlflow()
    config = _config(mlflow_experiment="/Shared/segmentation", business_outcome_approval=APPROVAL)

    def rejects_from_inside_the_block():
        with tracking.track_run(config, _run()):
            return 2

    assert rejects_from_inside_the_block() == 2
    assert fake.started == 1 and fake.ended == 1


def test_a_failure_during_publication_closes_the_run_and_propagates(fake_mlflow):
    """Publication raising must not leave the MLflow run open, or be swallowed.

    The exception is thrown into the generator at the `yield`; `SystemExit` is included
    because that is what `job.main` now raises to fail a Databricks task.
    """
    fake = fake_mlflow()
    config = _config(mlflow_experiment="/Shared/segmentation", business_outcome_approval=APPROVAL)
    with pytest.raises(SystemExit), tracking.track_run(config, _run()):
        raise SystemExit(2)
    assert fake.started == 1 and fake.ended == 1


def test_configured_tracking_without_mlflow_is_fatal_for_every_caller(monkeypatch):
    """The invariant belongs to the adapter, not to the CLI that usually enforces it.

    `job.main` calls `require_mlflow` early so the failure is cheap, but a caller
    reaching `run_job` directly must get the same answer rather than degrading to an
    untracked run -- which is what happened while `track_run` caught this under its
    broad handler.
    """
    monkeypatch.setitem(sys.modules, "mlflow", None)
    config = _config(mlflow_experiment="/Shared/segmentation", business_outcome_approval=APPROVAL)
    with pytest.raises(tracking.TrackingUnavailable), tracking.track_run(config, _run()):
        pass


def _describable_config():
    return _config(mlflow_experiment="/Shared/segmentation", business_outcome_approval=APPROVAL)


def test_a_logged_champion_carries_its_input_contract(fake_mlflow):
    fake = fake_mlflow()
    with tracking.track_run(_describable_config(), _run(describable=True)):
        pass
    assert fake.signatures == ["signature[total_sessions,total_spend_usd -> 2]"]
    # The example itself is logged too, not just the schema derived from it: the
    # schema says what the champion accepts, the example is what a reader loads it
    # with to check that claim.
    pd.testing.assert_frame_equal(fake.input_examples[0], EXAMPLE)


def test_a_run_with_no_example_logs_the_model_without_a_signature(fake_mlflow):
    """Both rejection paths in `train_and_select` leave `input_example` empty.

    Neither logs a model today, so this is about the field being empty rather than
    about those paths -- describing an input the run never produced would be worse
    than the warning MLflow prints for the absence.
    """
    fake = fake_mlflow()
    with tracking.track_run(_describable_config(), _run()):
        pass
    assert fake.logged_models == [("champion", None)]
    assert fake.signatures == [None] and fake.input_examples == [None]


def test_a_signature_failure_still_logs_the_champion(fake_mlflow, capsys):
    """The description must never cost the artifact it describes.

    Without the local handler this raises through `_log_run`, which is caught one
    level up -- and there the whole log is abandoned and `artifact_uri` emptied, so a
    failure to summarise the model would have thrown the model away with it.
    """
    fake = fake_mlflow(fail_on="infer_signature")
    with tracking.track_run(_describable_config(), _run(describable=True)) as tracked:
        assert tracked.artifact_uri.endswith("/artifacts")
    assert fake.logged_models == [("champion", None)]
    assert fake.signatures == [None]
    assert "TRACKING_DEGRADED stage=signature" in capsys.readouterr().out


def test_a_registered_champion_records_what_it_was_validated_against(fake_mlflow):
    """The kind is on the run, not only in the manifest row it publishes.

    A registered model is read on its own, away from the Delta table, so an approval
    tag that names an id without its kind lets generated outcomes read as measured
    ones at the one place a reader is most likely to trust them.
    """
    fake = fake_mlflow()
    config = _config(
        mlflow_experiment="/Shared/segmentation",
        mlflow_registered_model="workspace.segmentation_dev.champion",
        business_outcome_approval=APPROVAL,
    )
    with tracking.track_run(config, _run(describable=True)):
        pass
    assert fake.tags["business_validation_kind"] == "synthetic"
    assert fake.tags["business_validation_id"] == "validation-123"
