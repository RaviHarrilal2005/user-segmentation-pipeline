"""MLflow adapter kept separate from modeling so local development stays lightweight.

Tracking is optional and off unless an experiment is configured.  Two decisions are
worth stating, because both trade something away:

*Configuring tracking and not having MLflow is fatal.*  `TrackingUnavailable` escapes
`track_run`, so the rule holds for any caller.  `job.main` additionally calls
`require_mlflow` while arguments are being parsed, before any Spark work, for the same
reason the business-approval gate moved there: a run that cannot do what it was
configured to do should say so in seconds, not after twelve minutes of candidate
evaluation.  That early call is an optimisation, not the enforcement.

*A tracking failure during a run is not fatal.*  It degrades to no tracking, prints a
greppable `TRACKING_DEGRADED` line, and leaves `artifact_uri` empty so the manifest
records the absence rather than a URI to a run that holds nothing.  Serving decisions
belong to the data gates; an observability sidecar must not be able to withhold a
segmentation that cleared them.  The cost is that a silently degraded run publishes
with a thinner audit trail than the operator asked for -- hence the loud line.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from .modeling import SegmentationRun


class TrackingUnavailable(RuntimeError):
    """MLflow tracking was configured for this run but cannot be used."""


def require_mlflow() -> Any:
    """Import MLflow or fail loudly. Called at startup when tracking is configured."""
    try:
        import mlflow
        import mlflow.models  # `infer_signature`
        import mlflow.sklearn  # registers the sklearn flavour on `mlflow`
    except ImportError as exc:
        raise TrackingUnavailable(
            "MLflow tracking is configured but mlflow is not importable; install the "
            "'tracking' extra, or unset the experiment to run without tracking"
        ) from exc
    return mlflow


@dataclass
class TrackedRun:
    """Handle on an open MLflow run.

    The null instance -- tracking off, or degraded -- carries an empty `artifact_uri`
    and drops tags, so call sites need no branch of their own.
    """

    artifact_uri: str = ""
    mlflow: Any | None = None

    def tag(self, key: str, value: str) -> None:
        if self.mlflow is None:
            return
        try:
            self.mlflow.set_tag(key, value)
        except Exception as error:  # noqa: BLE001
            print(
                f"TRACKING_DEGRADED stage=tag key={key} "
                f"error={type(error).__name__}: {error}"
            )


def _signature_kwargs(mlflow: Any, run: SegmentationRun) -> dict[str, Any]:
    """The champion's input contract, or nothing when it cannot be derived.

    Failure is caught here rather than left to the handler around `_log_run`, which
    would abandon the whole log -- the champion artifact included -- over a description
    of it. The same reasoning that keeps tracking from costing a segmentation keeps a
    signature from costing the logged model; MLflow's own "logged without a signature"
    warning is then the accurate outcome, and the degraded line says why.
    """
    example = getattr(run, "input_example", None)
    if example is None or example.empty:
        return {}
    try:
        signature = mlflow.models.infer_signature(example, run.model.predict(example))
    except Exception as error:  # noqa: BLE001
        print(f"TRACKING_DEGRADED stage=signature error={type(error).__name__}: {error}")
        return {}
    return {"signature": signature, "input_example": example}


def _log_run(mlflow: Any, config: Any, run: SegmentationRun) -> None:
    """Everything recorded before the publication decision is known."""
    mlflow.log_params({
        "as_of_date": config.as_of_date.isoformat(),
        "lookback_days": config.lookback_days,
        "feature_columns": ",".join(config.feature_columns),
        "random_state": config.random_state,
        "bootstrap_runs": config.bootstrap_runs,
        "kmeans_n_init": config.kmeans_n_init,
        "gmm_n_init": config.gmm_n_init,
    })
    mlflow.log_table(run.candidates, "candidate_metrics.json")
    for phase, seconds in sorted(run.phase_seconds.items()):
        mlflow.log_metric(f"phase_{phase}_seconds", seconds)
    mlflow.set_tag("segment_mapping_version", run.segment_mapping_version)

    approval = getattr(config, "business_outcome_approval", None)
    if not run.production_eligible:
        mlflow.set_tag("registry_eligible", "false")
        mlflow.set_tag("rejection_reason", run.rejection_reason or "unknown")
        return

    # Registration is gated on the approval record, not on the statistical gates: a
    # model that clears silhouette and stability is still not authorized for campaign
    # use. `registered_model_name` is what promotes a logged model into the registry,
    # so passing it only under approval is the gate, not the tag below it.
    registered_model = getattr(config, "mlflow_registered_model", None)
    register = bool(approval) and bool(registered_model)
    mlflow.sklearn.log_model(
        run.model, "champion",
        registered_model_name=registered_model if register else None,
        **_signature_kwargs(mlflow, run),
    )
    mlflow.set_tag("business_validation_id", approval.validation_id if approval else "PENDING")
    # The kind travels with the id everywhere the id travels. It is already enforced in
    # the config record and again where the manifest row is written; a registered model
    # is the third place someone reads an approval, and reading one there without the
    # kind beside it is how generated outcomes come to look like measured ones.
    mlflow.set_tag(
        "business_validation_kind", approval.validation_kind if approval else "PENDING"
    )
    mlflow.set_tag("registry_eligible", str(bool(approval)).lower())


@contextmanager
def track_run(config: Any, run: SegmentationRun) -> Iterator[TrackedRun]:
    """Open a tracked run around the publication decision, or yield the null handle.

    The run stays open across publication so the link is bidirectional: the caller
    reads `artifact_uri` into the manifest row before it is written, and tags the
    resulting Delta run id back onto this MLflow run afterwards.  Neither identifier
    exists at the same moment, which is why this is a context manager rather than a
    call that logs everything at once.
    """
    experiment = getattr(config, "mlflow_experiment", None)
    if not experiment:
        yield TrackedRun()
        return

    # Not inside the degradation handler below: "configured for tracking, on a machine
    # with no MLflow" is a deployment error, not an outage, and degrading it would make
    # the invariant in the module docstring true only of `job.main` -- which calls
    # `require_mlflow` early purely so the failure costs seconds rather than a full
    # candidate evaluation. Enforcing it here too makes that early call an optimisation
    # rather than the only thing enforcing it, so a caller reaching `run_job` directly
    # gets the same answer as one coming through the CLI.
    mlflow = require_mlflow()
    try:
        mlflow.set_experiment(experiment)
        active = mlflow.start_run()
    except Exception as error:  # noqa: BLE001
        print(
            f"TRACKING_DEGRADED stage=start experiment={experiment} "
            f"error={type(error).__name__}: {error}"
        )
        yield TrackedRun()
        return

    try:
        try:
            _log_run(mlflow, config, run)
            artifact_uri = active.info.artifact_uri or ""
        except Exception as error:  # noqa: BLE001
            # The manifest must not cite an artifact location whose contents are
            # unknown, so a partial log is reported as no artifact at all.
            print(f"TRACKING_DEGRADED stage=log error={type(error).__name__}: {error}")
            artifact_uri = ""
        yield TrackedRun(artifact_uri=artifact_uri, mlflow=mlflow)
    finally:
        try:
            mlflow.end_run()
        except Exception as error:  # noqa: BLE001
            print(f"TRACKING_DEGRADED stage=end error={type(error).__name__}: {error}")
