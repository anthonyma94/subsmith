"""The repository's TOML files against their JSON Schemas.

TOML has no schema key of its own. Editors that read the `#:schema` directive (Taplo and
the extensions built on it) validate a file from a comment on its first line; the loader
and the application ignore that comment. These tests are the same contract enforced where
CI can see it, so a profile or a settings file cannot drift from the schema that documents
it.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft7Validator

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_DIR = ROOT / "docs" / "schema"
PROFILE_SCHEMA = SCHEMA_DIR / "profile.schema.json"
SETTINGS_SCHEMA = SCHEMA_DIR / "settings.schema.json"
EXAMPLE = SCHEMA_DIR / "settings.example.toml"
PROFILE_DIR = ROOT / "src" / "subsmith" / "languages"


def load_toml(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def validator(schema_path: Path) -> Draft7Validator:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    Draft7Validator.check_schema(schema)
    return Draft7Validator(schema)


def test_the_schemas_are_valid_draft_7() -> None:
    validator(PROFILE_SCHEMA)
    validator(SETTINGS_SCHEMA)


def test_the_example_settings_match_the_schema() -> None:
    errors = sorted(validator(SETTINGS_SCHEMA).iter_errors(load_toml(EXAMPLE)), key=str)
    assert not errors, [error.message for error in errors]


def test_the_example_names_its_schema_on_the_first_line() -> None:
    first = EXAMPLE.read_text(encoding="utf-8").splitlines()[0]
    assert first.startswith("#:schema "), first
    target = first.split(maxsplit=1)[1].strip()
    assert (EXAMPLE.parent / target).resolve() == SETTINGS_SCHEMA.resolve()


def test_a_settings_file_without_the_endpoint_is_refused() -> None:
    data = load_toml(EXAMPLE)
    del data["endpoint"]
    assert list(validator(SETTINGS_SCHEMA).iter_errors(data))


def test_an_llm_engine_without_an_endpoint_is_refused() -> None:
    data = load_toml(EXAMPLE)
    onscreen = data["onscreen"]
    assert isinstance(onscreen, dict)
    onscreen["engine"] = "llm"
    assert list(validator(SETTINGS_SCHEMA).iter_errors(data))


def test_a_translation_endpoint_that_is_not_http_is_refused() -> None:
    data = load_toml(EXAMPLE)
    endpoint = data["endpoint"]
    assert isinstance(endpoint, dict)
    endpoint["base_url"] = "gateway.example.com/v1"
    assert list(validator(SETTINGS_SCHEMA).iter_errors(data))


def test_a_profile_needs_only_its_name() -> None:
    data = {"name": "Example"}
    assert not list(validator(PROFILE_SCHEMA).iter_errors(data))


def test_a_profile_may_override_one_cue_number() -> None:
    data = {"name": "Example", "cue": {"max_chars_per_line": 30}}
    assert not list(validator(PROFILE_SCHEMA).iter_errors(data))


def test_a_line_count_is_refused_in_a_profile() -> None:
    data = {"name": "Example", "cue": {"max_lines": 2}}
    assert list(validator(PROFILE_SCHEMA).iter_errors(data))


def test_a_bad_whisper_token_is_refused() -> None:
    data = {"name": "Example", "codes": {"whisper": "korean"}}
    assert list(validator(PROFILE_SCHEMA).iter_errors(data))


def test_an_alias_list_is_accepted() -> None:
    data = {"name": "Example", "codes": {"whisper": "jw", "aliases": ["jav", "jw"]}}
    assert not list(validator(PROFILE_SCHEMA).iter_errors(data))


def test_every_shipped_profile_matches_the_schema() -> None:
    profiles = sorted(PROFILE_DIR.glob("*.toml"))
    if not profiles:
        pytest.skip("the languages lane is not in this tree yet")
    schema = validator(PROFILE_SCHEMA)
    for profile in profiles:
        errors = sorted(schema.iter_errors(load_toml(profile)), key=str)
        assert not errors, [f"{profile.name}: {error.message}" for error in errors]


def test_a_language_prompt_override_is_accepted() -> None:
    data = load_toml(EXAMPLE)
    data["language"] = {"zh-hant": {"prompt": {"target_rules": "Write Taiwan Mandarin."}}}
    assert not list(validator(SETTINGS_SCHEMA).iter_errors(data))


def test_a_cue_override_under_a_language_is_refused() -> None:
    data = load_toml(EXAMPLE)
    data["language"] = {"ko": {"cue": {"max_chars_per_line": 30}}}
    assert list(validator(SETTINGS_SCHEMA).iter_errors(data))


def test_a_language_key_that_is_not_a_tag_is_refused() -> None:
    data = load_toml(EXAMPLE)
    data["language"] = {"not a tag": {"prompt": {"source_rules": "x"}}}
    assert list(validator(SETTINGS_SCHEMA).iter_errors(data))
