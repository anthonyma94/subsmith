"""Language profiles are data: a pair loads from TOML, and a bad pair is refused.

The loader is the only place that reads a profile file. Nothing here may name a
language or one of its numbers in Python: a test that swaps the data directory proves
the values come from the files (design, "Languages as data").
"""

from __future__ import annotations

from pathlib import Path

import pytest

from subsmith.languages.profile import (
    CueSettings,
    LanguageProfile,
    ProfileError,
    load_pair,
    load_profile,
)

KO_TOML = """
code = "ko"
name = "Korean"
whisper_language = "ko"

[prompt]
source_rules = "Keep names romanized. Speech level is content."

[cue]
max_chars_per_line = 42
max_lines = 2
max_cps = 21.0
min_duration_ms = 800
max_duration_ms = 7000
"""

EN_TOML = """
code = "en"
name = "English"
whisper_language = "en"

[prompt]
target_rules = "Natural spoken English. Never use em-dashes."

[cue]
max_chars_per_line = 42
max_lines = 2
max_cps = 21.0
min_duration_ms = 800
max_duration_ms = 7000
"""


def write_pair(directory: Path, source: str = KO_TOML, target: str = EN_TOML) -> Path:
    (directory / "ko.toml").write_text(source, encoding="utf-8")
    (directory / "en.toml").write_text(target, encoding="utf-8")
    return directory


def test_load_ko_profile_carries_the_design_data() -> None:
    profile = load_profile("ko")

    assert isinstance(profile, LanguageProfile)
    assert profile.code == "ko"
    assert profile.name == "Korean"
    assert profile.whisper_language == "ko"
    assert "romanized" in profile.prompt.source_rules
    assert profile.prompt.target_rules == ""
    assert profile.cue == CueSettings(
        max_chars_per_line=42,
        max_lines=2,
        max_cps=21.0,
        min_duration_ms=800,
        max_duration_ms=7000,
    )


def test_load_en_profile_keeps_the_no_em_dash_rule_in_data() -> None:
    profile = load_profile("en")

    assert profile.code == "en"
    assert profile.name == "English"
    assert "em-dash" in profile.prompt.target_rules
    assert profile.prompt.source_rules == ""
    assert "\u2014" not in profile.prompt.target_rules
    assert "\u2013" not in profile.prompt.target_rules
    assert profile.cue.max_chars_per_line == 42
    assert profile.cue.max_cps == 21.0
    assert profile.cue.min_duration_ms == 800
    assert profile.cue.max_duration_ms == 7000


def test_load_pair_returns_source_and_target_in_order() -> None:
    pair = load_pair("ko", "en")

    assert pair.source.code == "ko"
    assert pair.target.code == "en"


def test_shipped_profiles_all_load() -> None:
    directory = Path(__file__).resolve().parents[2] / "src" / "subsmith" / "languages"
    names = sorted(path.stem for path in directory.glob("*.toml"))

    assert names == ["en", "ko"]
    for name in names:
        assert load_profile(name).code == name


def test_missing_language_file_is_refused(tmp_path: Path) -> None:
    write_pair(tmp_path)
    (tmp_path / "en.toml").unlink()

    with pytest.raises(ProfileError, match="en"):
        load_pair("ko", "en", directory=tmp_path)


def test_unknown_profile_is_refused() -> None:
    with pytest.raises(ProfileError, match="xx"):
        load_profile("xx")


def test_pair_without_a_target_fragment_is_refused(tmp_path: Path) -> None:
    write_pair(
        tmp_path,
        target=EN_TOML.replace(
            'target_rules = "Natural spoken English. Never use em-dashes."\n', ""
        ),
    )

    with pytest.raises(ProfileError, match="target_rules"):
        load_pair("ko", "en", directory=tmp_path)


def test_pair_without_a_source_fragment_is_refused(tmp_path: Path) -> None:
    write_pair(
        tmp_path,
        source=KO_TOML.replace(
            'source_rules = "Keep names romanized. Speech level is content."\n', ""
        ),
    )

    with pytest.raises(ProfileError, match="source_rules"):
        load_pair("ko", "en", directory=tmp_path)


def test_unknown_key_is_refused(tmp_path: Path) -> None:
    write_pair(
        tmp_path, source=KO_TOML.replace('name = "Korean"', 'name = "Korean"\ncolour = "blue"')
    )

    with pytest.raises(ProfileError, match="colour"):
        load_profile("ko", directory=tmp_path)


def test_a_missing_cue_number_is_refused(tmp_path: Path) -> None:
    write_pair(tmp_path, source=KO_TOML.replace("max_cps = 21.0\n", ""))

    with pytest.raises(ProfileError, match="max_cps"):
        load_profile("ko", directory=tmp_path)


def test_a_cue_policy_that_cannot_hold_itself_is_refused(tmp_path: Path) -> None:
    write_pair(
        tmp_path,
        source=KO_TOML.replace("min_duration_ms = 800", "min_duration_ms = 9000"),
    )

    with pytest.raises(ProfileError, match="min_duration_ms"):
        load_profile("ko", directory=tmp_path)


def test_broken_toml_is_refused_as_a_profile_error(tmp_path: Path) -> None:
    write_pair(tmp_path, source="code = \n")

    with pytest.raises(ProfileError, match=r"ko\.toml"):
        load_profile("ko", directory=tmp_path)


def test_values_come_from_the_file_not_the_code(tmp_path: Path) -> None:
    other_ko = KO_TOML.replace("max_chars_per_line = 42", "max_chars_per_line = 16").replace(
        "Keep names romanized. Speech level is content.",
        "Mark every honorific.",
    )
    other_en = EN_TOML.replace("Natural spoken English.", "Plain conversational English.")
    write_pair(tmp_path, source=other_ko, target=other_en)

    pair = load_pair("ko", "en", directory=tmp_path)

    assert pair.source.cue.max_chars_per_line == 16
    assert pair.source.prompt.source_rules == "Mark every honorific."
    assert pair.target.prompt.target_rules == "Plain conversational English. Never use em-dashes."


def test_blank_language_identity_is_refused(tmp_path: Path) -> None:
    write_pair(
        tmp_path, source=KO_TOML.replace('whisper_language = "ko"', 'whisper_language = "  "')
    )

    with pytest.raises(ProfileError, match="whisper_language"):
        load_profile("ko", directory=tmp_path)
