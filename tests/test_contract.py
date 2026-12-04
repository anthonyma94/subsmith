"""Contract tests: the repo's own rules, enforced before any product code exists."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ASSERTION = re.compile(r"^- [A-Z]{2,3}\d+\.\d+ ", re.MULTILINE)

REQUIRED = (
    "SPEC.md",
    "AGENTS.md",
    "README.md",
    "Makefile",
    "pyproject.toml",
    "LICENSE",
)


def test_required_files_exist() -> None:
    for name in REQUIRED:
        assert (ROOT / name).is_file(), f"missing {name}"


def test_lane_specs_have_numbered_assertions() -> None:
    specs = sorted((ROOT / "docs" / "spec").glob("*.md"))
    assert specs, "no lane specs found"
    for spec in specs:
        hits = ASSERTION.findall(spec.read_text(encoding="utf-8"))
        assert len(hits) >= 5, f"{spec.name} has {len(hits)} numbered assertions, want 5+"


def test_design_doc_is_committed() -> None:
    docs = list((ROOT / "docs" / "superpowers" / "specs").glob("*-design.md"))
    assert docs, "no design document"


def test_pyproject_declares_python_314() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["name"] == "subsmith"
    assert data["project"]["requires-python"] == ">=3.14"


def test_agents_md_names_the_check_command() -> None:
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "make check" in text


SEMVER = re.compile(r"^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$")


def test_version_is_semver() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = data["project"]["version"]
    assert SEMVER.match(version), f"version {version!r} is not SemVer"


def test_commit_hook_is_versioned_and_installable() -> None:
    hook = ROOT / ".githooks" / "commit-msg"
    assert hook.is_file(), "the commit-msg hook must be in the repo"
    assert hook.stat().st_mode & 0o111, "the commit-msg hook must be executable"
    installer = (ROOT / "scripts" / "install-hooks.sh").read_text(encoding="utf-8")
    assert "core.hooksPath" in installer


BANNED = ("hermes", "kanban", "discord", "notify-subscribe", "agents.local")


def test_versioned_docs_hold_no_agent_or_operator_specifics() -> None:
    """The docs describe the code. Anything about a runtime, a board or a person is out."""
    docs = [
        ROOT / "README.md",
        ROOT / "SPEC.md",
        ROOT / "AGENTS.md",
        ROOT / "CONTRIBUTING.md",
    ]
    docs.extend(sorted((ROOT / "docs").rglob("*.md")))
    offenders = [
        f"{path.relative_to(ROOT)}: {token}"
        for path in docs
        for token in BANNED
        if token in path.read_text(encoding="utf-8").lower()
    ]
    assert not offenders, offenders
