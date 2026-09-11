"""In-tree PEP 517 backend that stamps the build's git sha into the package.

`provenance.code_version` shells out to `git rev-parse` against the installed package
directory.  That works from a checkout and returns "unknown" from a wheel, because a
wheel carries no repository -- so the build identity was blank in exactly the
environment the audit trail exists for.  A published Databricks run recorded
`code_version=unknown`, which is worse than no field at all: it looks like provenance.

Stamping happens here rather than in a deploy script so that *any* wheel built from
this repository carries its own identity, however it was built.  The generated module
is a build artifact and is not committed; `code_version` still prefers live git when a
repository is present, so a stale stamp left in a working tree cannot mask reality.
"""

import pathlib
import subprocess

from setuptools import build_meta as _setuptools

# PEP 517 requires the backend to expose every hook, so the ones this wrapper does not
# need to intervene in are re-exported unchanged. Attribute assignment rather than
# `import *` keeps the delegation visible and survives import sorting.
get_requires_for_build_sdist = _setuptools.get_requires_for_build_sdist
get_requires_for_build_wheel = _setuptools.get_requires_for_build_wheel
prepare_metadata_for_build_wheel = _setuptools.prepare_metadata_for_build_wheel

# Editable installs are optional in the protocol and depend on the setuptools version.
_build_editable = getattr(_setuptools, "build_editable", None)
for _optional in ("get_requires_for_build_editable", "prepare_metadata_for_build_editable"):
    if hasattr(_setuptools, _optional):
        globals()[_optional] = getattr(_setuptools, _optional)

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_TARGET = _ROOT / "src" / "user_segmentation" / "_build_info.py"


def _git(*args: str) -> str:
    """Best effort. A build outside a repository is stamped "unknown", never failed."""
    try:
        result = subprocess.run(
            ["git", *args], cwd=_ROOT, capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def _stamp() -> None:
    sha = _git("rev-parse", "--short", "HEAD")
    if sha and _git("status", "--porcelain", "--untracked-files=no"):
        # A wheel built from a dirty tree is not reproducible from its sha alone, and
        # the manifest must say so rather than implying a clean build.
        sha += "-dirty"
    _TARGET.write_text(
        '"""Generated at build time by `_build/backend.py`. Do not edit or commit."""\n\n'
        f"GIT_SHA = {sha or 'unknown'!r}\n"
    )


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    _stamp()
    return _setuptools.build_wheel(wheel_directory, config_settings, metadata_directory)


def build_sdist(sdist_directory, config_settings=None):
    _stamp()
    return _setuptools.build_sdist(sdist_directory, config_settings)


if _build_editable is not None:

    def build_editable(wheel_directory, config_settings=None, metadata_directory=None):
        _stamp()
        return _build_editable(wheel_directory, config_settings, metadata_directory)
