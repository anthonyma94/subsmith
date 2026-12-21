"""Project configuration: the Python floor, the version literal and the commit hook.

These are mechanical checks over build and tooling files, kept after the documentation
suite went: they assert what the toolchain needs to run, not what any document says.
"""

import os
import re
import tomllib
from pathlib import Path

from subsmith import __version__

ROOT = Path(__file__).resolve().parents[1]
SEMVER = re.compile(r"^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$")


def test_pyproject_declares_the_project_and_python_floor() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["name"] == "subsmith"
    assert data["project"]["requires-python"] == ">=3.14"


def test_version_is_semver() -> None:
    assert SEMVER.match(__version__), f"version {__version__!r} is not SemVer"


def test_commit_hook_is_versioned_and_installable() -> None:
    hook = ROOT / ".githooks" / "commit-msg"
    assert hook.is_file(), "the commit-msg hook must be in the repo"
    if os.name != "nt":
        assert hook.stat().st_mode & 0o111, "the commit-msg hook must be executable"
    installer = (ROOT / "scripts" / "install-hooks.sh").read_text(encoding="utf-8")
    assert "core.hooksPath" in installer


def test_build_and_licence_files_exist() -> None:
    for name in ("Makefile", "pyproject.toml", "LICENSE"):
        assert (ROOT / name).is_file(), f"missing {name}"
