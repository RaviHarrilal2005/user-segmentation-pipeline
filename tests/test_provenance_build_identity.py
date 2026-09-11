"""A wheel must carry its own build identity.

`code_version` shelled out to git, which works from a checkout and returns nothing
from an installed wheel.  The first real Databricks run published
`code_version=unknown`, so the manifest carried a provenance field in exactly the
environment provenance exists for -- and it said nothing.
"""

import importlib.util
import subprocess
import sys
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest

from user_segmentation.databricks import provenance

ROOT = Path(__file__).resolve().parents[1]


def _backend_module():
    spec = importlib.util.spec_from_file_location("build_backend", ROOT / "_build" / "backend.py")
    assert spec and spec.loader
    backend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    return backend


def _git_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    for command in (
        ["git", "init"],
        ["git", "config", "user.email", "test@example.com"],
        ["git", "config", "user.name", "Test User"],
    ):
        subprocess.run(command, cwd=repo, check=True, capture_output=True)
    (repo / "tracked.py").write_text("original\n")
    subprocess.run(["git", "add", "tracked.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=repo, check=True, capture_output=True)
    return repo


def _short_sha(repo):
    return subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def test_build_stamp_ignores_untracked_files(monkeypatch, tmp_path):
    repo = _git_repo(tmp_path)
    backend = _backend_module()
    (repo / "untracked.py").write_text("untracked\n")
    monkeypatch.setattr(backend, "_ROOT", repo)
    monkeypatch.setattr(backend, "_TARGET", repo / "_build_info.py")
    backend._stamp()

    # Exact value, not merely the absence of "-dirty": `_git` swallows failures and the
    # stamp falls back to "unknown", which would satisfy a negative assertion on its own.
    assert f"GIT_SHA = {_short_sha(repo)!r}" in backend._TARGET.read_text()


def test_build_stamp_still_marks_modified_tracked_files_dirty(monkeypatch, tmp_path):
    repo = _git_repo(tmp_path)
    backend = _backend_module()
    (repo / "tracked.py").write_text("modified\n")
    monkeypatch.setattr(backend, "_ROOT", repo)
    monkeypatch.setattr(backend, "_TARGET", repo / "_build_info.py")
    backend._stamp()

    assert f"GIT_SHA = {_short_sha(repo) + '-dirty'!r}" in backend._TARGET.read_text()


def test_git_is_preferred_so_a_stale_stamp_cannot_mask_the_working_tree(monkeypatch):
    monkeypatch.setattr(provenance, "_git_code_version", lambda: "abc1234-dirty")
    monkeypatch.setattr(provenance, "_stamped_code_version", lambda: "0000000")
    assert provenance.code_version() == "abc1234-dirty"


def test_the_build_stamp_is_used_when_there_is_no_repository(monkeypatch):
    """The wheel-on-Databricks case: no git, so the stamp is the only identity."""
    monkeypatch.setattr(provenance, "_git_code_version", lambda: "")
    monkeypatch.setattr(provenance, "_stamped_code_version", lambda: "deadbee")
    assert provenance.code_version() == "deadbee"


def test_unknown_is_still_recorded_rather_than_raising(monkeypatch):
    monkeypatch.setattr(provenance, "_git_code_version", lambda: "")
    monkeypatch.setattr(provenance, "_stamped_code_version", lambda: "")
    assert provenance.code_version() == "unknown"


def test_a_missing_build_stamp_is_not_an_error(monkeypatch):
    """`_build_info` is a build artifact; running from a checkout it does not exist."""
    monkeypatch.setitem(sys.modules, "user_segmentation._build_info", None)
    assert provenance._stamped_code_version() == ""


@pytest.mark.slow
def test_a_built_wheel_contains_a_real_sha(tmp_path):
    """The end-to-end guarantee: build the wheel, read the sha back out of it.

    Mocking the two halves apart cannot catch the failure that actually happened --
    a wheel that simply has no identity in it -- so this builds one for real.
    """
    build = subprocess.run(
        [sys.executable, "-m", "build", "--wheel", "--outdir", str(tmp_path)],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert build.returncode == 0, build.stderr[-3000:]
    wheel = next(tmp_path.glob("*.whl"))
    with zipfile.ZipFile(wheel) as archive:
        stamped = archive.read("user_segmentation/_build_info.py").decode()
    assert "GIT_SHA" in stamped
    assert "unknown" not in stamped, "the wheel was built without a resolvable sha"


def test_the_approval_record_does_not_perturb_the_config_digest():
    """An approver is provenance, not a knob.

    `business_outcome_approval` lives on SegmentationConfig and so was swept into
    `asdict`, making two identical models hash differently because different people
    signed them off. The digest exists to tell runs apart by what could change a
    result, so that made it useless for exactly that.
    """
    from datetime import date

    from user_segmentation.config import BusinessOutcomeApproval, SegmentationConfig

    base = SegmentationConfig(as_of_date=date(2026, 2, 1))
    approved = replace(
        base,
        business_outcome_approval=BusinessOutcomeApproval(
            "offline-abc123", "conversion_30d", "a.reviewer",
            date(2026, 2, 2), "s3://evidence/abc123", "measured",
        ),
    )
    assert provenance.config_digest(base) == provenance.config_digest(approved)
    # a knob that CAN change the result must still move it
    assert provenance.config_digest(base) != provenance.config_digest(
        replace(base, kmeans_n_init=3)
    )


def test_tracking_configuration_does_not_perturb_the_config_digest():
    """Where a run is logged is not part of what it computed.

    `mlflow_experiment` and `mlflow_registered_model` live on SegmentationConfig for
    the same reason the approval record does -- an operator sets them per target -- and
    so they land in `asdict` the same way. Two identical models logged to different
    experiments are the same model, so the digest must not tell them apart.
    """
    from datetime import date

    from user_segmentation.config import SegmentationConfig

    base = SegmentationConfig(as_of_date=date(2026, 2, 1))
    tracked = replace(
        base,
        mlflow_experiment="/Shared/segmentation",
        mlflow_registered_model="workspace.segmentation_dev.champion",
    )
    assert provenance.config_digest(base) == provenance.config_digest(tracked)
