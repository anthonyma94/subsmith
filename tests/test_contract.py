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


def test_pyproject_parses_and_declares_python_312() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["name"] == "subsmith"
    assert data["project"]["requires-python"] == ">=3.12"


def test_agents_md_names_the_check_command() -> None:
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "make check" in text
