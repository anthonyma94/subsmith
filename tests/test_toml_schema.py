"""The shipped language profiles against their JSON Schema.

A profile is the one TOML a person writes by hand: adding a language is a file beside the
others plus a golden test. Settings are written by the app and read by the app, so they
carry no schema, because there is no author for an editor to help.

Editors validate a profile from the `#:schema` directive on its first line; the loader and
the application ignore that comment. CI has no editor, so these tests are the same
contract enforced where the gate can see it, written as whole documents parsed by
`tomllib` rather than as one test per key.
"""

from __future__ import annotations

import functools
import json
import tomllib
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft7Validator

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "docs" / "schema" / "profile.schema.json"
PROFILE_DIR = ROOT / "src" / "subsmith" / "languages" / "profiles"


@functools.cache
def validator() -> Draft7Validator:
    return Draft7Validator(json.loads(SCHEMA.read_text(encoding="utf-8")))


def failures(document: str) -> list[tuple[str, str, str]]:
    data: dict[str, Any] = tomllib.loads(document)
    return [
        (error.json_path, str(error.validator), error.message)
        for error in validator().iter_errors(data)
    ]


def test_the_schema_is_valid_draft_7() -> None:
    Draft7Validator.check_schema(json.loads(SCHEMA.read_text(encoding="utf-8")))


ACCEPTED = {
    "a name and nothing else": 'name = "Example"\n',
    "one cue number": 'name = "Example"\n\n[cue]\nmax_chars_per_line = 30\n',
    "every cue number": (
        'name = "Example"\n\n[cue]\nmax_chars_per_line = 30\nmax_cps = 15\n'
        "min_duration_ms = 800\nmax_duration_ms = 6000\n"
    ),
    "a whisper token and aliases": (
        'name = "Javanese"\n\n[codes]\nwhisper = "jw"\naliases = ["jav", "jw"]\n'
    ),
    "both prompt fragments": (
        'name = "Korean"\n\n[prompt]\nsource_rules = "Romanize names."\n'
        'target_rules = "Use sentence case."\n'
    ),
}


@pytest.mark.parametrize("document", ACCEPTED.values(), ids=ACCEPTED.keys())
def test_a_valid_profile_is_accepted(document: str) -> None:
    assert not failures(document)


REFUSED = {
    "no name": ("[cue]\nmax_cps = 15\n", "$", "required", "'name'"),
    "an empty name": ('name = ""\n', "$.name", "minLength", "non-empty"),
    "a key that is not a profile key": (
        'name = "Example"\nwieght = 3\n',
        "$",
        "additionalProperties",
        "wieght",
    ),
    "a line count": (
        'name = "Example"\n\n[cue]\nmax_lines = 2\n',
        "$.cue",
        "additionalProperties",
        "max_lines",
    ),
    "a language name where whisper wants a token": (
        'name = "Example"\n\n[codes]\nwhisper = "korean"\n',
        "$.codes.whisper",
        "pattern",
        "korean",
    ),
    "an alias in upper case": (
        'name = "Example"\n\n[codes]\naliases = ["JAV"]\n',
        "$.codes.aliases[0]",
        "pattern",
        "JAV",
    ),
    "the same alias twice": (
        'name = "Example"\n\n[codes]\naliases = ["jav", "jav"]\n',
        "$.codes.aliases",
        "uniqueItems",
        "non-unique",
    ),
    "a character count of zero": (
        'name = "Example"\n\n[cue]\nmax_chars_per_line = 0\n',
        "$.cue.max_chars_per_line",
        "minimum",
        "0",
    ),
    "a reading speed of zero": (
        'name = "Example"\n\n[cue]\nmax_cps = 0\n',
        "$.cue.max_cps",
        "exclusiveMinimum",
        "0",
    ),
}


@pytest.mark.parametrize(
    ("document", "path", "keyword", "fragment"),
    REFUSED.values(),
    ids=REFUSED.keys(),
)
def test_an_invalid_profile_is_refused(
    document: str, path: str, keyword: str, fragment: str
) -> None:
    found = failures(document)
    assert found, "the schema accepted a document it should refuse"
    assert (path, keyword) in [(at, rule) for at, rule, _ in found], found
    assert any(fragment in message for _, _, message in found), found


def test_every_shipped_profile_matches_the_schema() -> None:
    profiles = [
        path for path in sorted(PROFILE_DIR.glob("*.toml")) if path.name != "_defaults.toml"
    ]
    if not profiles:
        pytest.skip("the languages module is not in this tree yet")
    for profile in profiles:
        text = profile.read_text(encoding="utf-8")
        assert text.splitlines()[0].startswith("#:schema "), (
            f"{profile.name} does not name its schema on the first line"
        )
        found = failures(text)
        assert not found, [f"{profile.name}: {message}" for _, _, message in found]
