"""What a published run must carry to be explainable a year from now.

An input Delta version alone is meaningless without the table it counts versions of,
and a feature snapshot is not reproducible unless the code and configuration that
built it are pinned alongside the data. This record is written into the run manifest,
so every served segment can be traced to the exact inputs, rule versions, and build
that produced it.
"""

import hashlib
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from ..config import SegmentationConfig
from ..retail import RETAIL_FEATURE_VERSION
from .features_spark import BOT_POLICY_VERSION
from .schema import EVENT_SCHEMA_VERSION, FEATURE_VERSION


def _git_code_version() -> str:
    """The live sha of the checkout this module sits in, or "" if there is no repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent, capture_output=True, text=True,
            timeout=5, check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            dirty = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=Path(__file__).resolve().parent, capture_output=True, text=True,
                timeout=5, check=False,
            )
            suffix = "-dirty" if dirty.stdout.strip() else ""
            return result.stdout.strip() + suffix
    except (OSError, subprocess.SubprocessError):
        pass
    return ""


def _stamped_code_version() -> str:
    """The sha recorded when this package was built into a wheel, or "" if unbuilt."""
    try:
        from .._build_info import GIT_SHA
    except ImportError:
        return ""
    return GIT_SHA if GIT_SHA != "unknown" else ""


def code_version() -> str:
    """Best-effort build identity. Never raises; an unknown build is still recorded.

    Live git first, then the build-time stamp.  That order matters in both directions:
    from a checkout git is authoritative and reports `-dirty`, and a stale stamp left
    behind by an earlier local build cannot mask the tree you are actually running;
    from an installed wheel there is no repository, so the stamp is all there is.  A
    Databricks run used to reach this function with neither and record "unknown",
    which reads like provenance while carrying none.
    """
    return _git_code_version() or _stamped_code_version() or "unknown"


# Recorded in its own manifest columns, or purely operational, and cannot change a
# model result, so these must not perturb the digest: two identical models approved by
# different people -- or logged to different MLflow experiments -- are the same model,
# and a digest that disagrees is useless for comparing runs.
_NON_MODEL_CONFIG_FIELDS = frozenset({
    "business_outcome_approval",
    "mlflow_experiment",
    "mlflow_registered_model",
})


def config_digest(config: SegmentationConfig) -> str:
    """Stable hash of every knob that can change a result."""
    payload = "|".join(
        f"{k}={v}"
        for k, v in sorted(asdict(config).items())
        if k not in _NON_MODEL_CONFIG_FIELDS
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


@dataclass(frozen=True)
class RunProvenance:
    source_table: str
    source_delta_version: int
    event_schema_version: str
    feature_version: str
    lookback_days: int
    feature_columns: str
    bot_filter_version: str
    events_excluded_by_bot_filter: int
    users_excluded_by_bot_filter: int
    code_version: str
    config_digest: str
    artifact_uri: str
    business_validation_id: str
    business_validation_kind: str
    business_outcome_metric: str
    business_approved_by: str
    business_approved_at: str
    business_evidence_uri: str

    @classmethod
    def build(
        cls,
        config: SegmentationConfig,
        source_table: str,
        source_delta_version: int,
        events_excluded: int,
        users_excluded: int,
        artifact_uri: str = "",
    ) -> "RunProvenance":
        approval = config.business_outcome_approval
        retail = config.feature_set == "retail"
        return cls(
            source_table=source_table,
            source_delta_version=source_delta_version,
            event_schema_version=EVENT_SCHEMA_VERSION,
            feature_version=f"retail-{RETAIL_FEATURE_VERSION}" if retail else FEATURE_VERSION,
            lookback_days=config.lookback_days,
            feature_columns=",".join(config.feature_columns),
            # A purchase ledger has no sessions for the bot rule to judge.
            bot_filter_version="not applied (retail)" if retail else BOT_POLICY_VERSION,
            events_excluded_by_bot_filter=events_excluded,
            users_excluded_by_bot_filter=users_excluded,
            code_version=code_version(),
            config_digest=config_digest(config),
            artifact_uri=artifact_uri,
            business_validation_id=approval.validation_id if approval else "",
            # Its own field rather than something a reader has to parse back out of the
            # id. A run that was validated on generated outcomes says so in a column.
            business_validation_kind=approval.validation_kind if approval else "",
            business_outcome_metric=approval.outcome_metric if approval else "",
            business_approved_by=approval.approved_by if approval else "",
            business_approved_at=approval.approved_at.isoformat() if approval else "",
            business_evidence_uri=approval.evidence_uri if approval else "",
        )
