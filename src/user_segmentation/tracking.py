"""MLflow adapter kept separate from modeling so local development stays lightweight."""

from typing import Any

from .modeling import SegmentationRun


def log_mlflow(run: SegmentationRun, config: Any, business_validation_id: str | None = None) -> None:
    """Log candidates and the champion; never register without business validation."""
    try:
        import mlflow
        import mlflow.sklearn
    except ImportError as exc:
        raise RuntimeError("Install the 'tracking' extra to use MLflow logging") from exc

    with mlflow.start_run():
        mlflow.log_params({
            "as_of_date": config.as_of_date.isoformat(),
            "lookback_days": config.lookback_days,
            "feature_columns": ",".join(config.feature_columns),
            "random_state": config.random_state,
        })
        mlflow.log_table(run.candidates, "candidate_metrics.json")
        if run.production_eligible:
            mlflow.sklearn.log_model(run.model, "champion")
            mlflow.set_tag("business_validation_id", business_validation_id or "PENDING")
            mlflow.set_tag("registry_eligible", str(bool(business_validation_id)).lower())
        else:
            mlflow.set_tag("registry_eligible", "false")
            mlflow.set_tag("rejection_reason", run.rejection_reason or "unknown")
