"""Language profiles are data: identity from the filename, numbers from the defaults.

The loader is the only place that reads a profile file. Nothing here may name a language
or one of its numbers in Python: a test that swaps the data directory proves the values
come from the files (design, "Languages as data").
"""

from __future__ import annotations

from pathlib import Path

import pytest

from subsmith.languages.profile import (
    DEFAULTS_FILE,
    CueSettings,
    LanguageProfile,
    ProfileError,
    load_pair,
    load_profile,
)

DEFAULTS = """
[cue]
max_chars_per_line = 42
max_cps = 21.0
min_duration_ms = 800
max_duration_ms = 7000
"""

KO_TOML = """
name = "Korean"

[prompt]
source_rules = "Keep names romanized. Speech level is content."

[codes]
aliases = ["kor"]
"""

EN_TOML = """
name = "English"

[prompt]
target_rules = "Natural spoken English. Never use em-dashes."
"""


def write_pair(
    directory: Path,
    *,
    source: str = KO_TOML,
    target: str = EN_TOML,
    defaults: str | None = DEFAULTS,
) -> Path:
    (directory / "ko.toml").write_text(source, encoding="utf-8")
    (directory / "en.toml").write_text(target, encoding="utf-8")
    if defaults is not None:
        (directory / DEFAULTS_FILE).write_text(defaults, encoding="utf-8")
    return directory


def test_the_shipped_korean_profile_reads_its_identity_from_the_filename() -> None:
    profile = load_profile("ko")

    assert isinstance(profile, LanguageProfile)
    assert profile.tag == "ko"
    assert profile.name == "Korean"
    assert profile.whisper == "ko", "the token defaults to the language subtag"
    assert profile.codes.aliases == ("kor",)
    assert "romanized" in profile.prompt.source_rules
    assert profile.prompt.target_rules == ""


def test_the_shipped_english_profile_keeps_the_no_em_dash_rule_in_data() -> None:
    profile = load_profile("en")

    assert profile.tag == "en"
    assert profile.name == "English"
    assert "em-dash" in profile.prompt.target_rules
    assert "\u2014" not in profile.prompt.target_rules
    assert "\u2013" not in profile.prompt.target_rules


def test_cue_numbers_come_from_the_defaults_file() -> None:
    profile = load_profile("en")

    assert profile.cue == CueSettings(
        max_chars_per_line=42,
        max_cps=21.0,
        min_duration_ms=800,
        max_duration_ms=7000,
    )


def test_a_profile_may_override_one_default_number(tmp_path: Path) -> None:
    write_pair(tmp_path, source=KO_TOML + "\n[cue]\nmax_chars_per_line = 30\n")

    profile = load_profile("ko", directory=tmp_path)

    assert profile.cue.max_chars_per_line == 30
    assert profile.cue.max_cps == 21.0, "the other three still come from the defaults"


def test_a_line_count_in_the_cue_table_is_refused(tmp_path: Path) -> None:
    write_pair(tmp_path, source=KO_TOML + "\n[cue]\nmax_lines = 2\n")

    with pytest.raises(ProfileError, match="max_lines"):
        load_profile("ko", directory=tmp_path)


def test_a_tag_written_inside_the_file_is_refused(tmp_path: Path) -> None:
    write_pair(tmp_path, source='tag = "ko"\n' + KO_TOML)

    with pytest.raises(ProfileError, match="filename"):
        load_profile("ko", directory=tmp_path)


def test_an_uppercase_tag_folds_to_the_filename(tmp_path: Path) -> None:
    write_pair(tmp_path)

    profile = load_profile("KO", directory=tmp_path)

    assert profile.tag == "ko"


def test_a_deprecated_tag_is_refused_with_its_replacement(tmp_path: Path) -> None:
    (tmp_path / "jw.toml").write_text(KO_TOML, encoding="utf-8")

    with pytest.raises(ProfileError, match="jv"):
        load_profile("jw", directory=tmp_path)


def test_load_pair_returns_source_and_target_in_order() -> None:
    pair = load_pair("ko", "en")

    assert pair.source.tag == "ko"
    assert pair.target.tag == "en"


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


def test_a_missing_cue_number_is_refused_when_the_directory_has_no_defaults(tmp_path: Path) -> None:
    write_pair(tmp_path, defaults=None)

    with pytest.raises(ProfileError, match="max_chars_per_line"):
        load_profile("ko", directory=tmp_path)


def test_a_cue_policy_that_cannot_hold_itself_is_refused(tmp_path: Path) -> None:
    write_pair(tmp_path, source=KO_TOML + "\n[cue]\nmin_duration_ms = 9000\n")

    with pytest.raises(ProfileError, match="min_duration_ms"):
        load_profile("ko", directory=tmp_path)


def test_a_bad_whisper_token_is_refused(tmp_path: Path) -> None:
    write_pair(
        tmp_path,
        source=KO_TOML.replace('aliases = ["kor"]', 'whisper = "korean"\naliases = ["kor"]'),
    )

    with pytest.raises(ProfileError, match="whisper"):
        load_profile("ko", directory=tmp_path)


def test_a_duplicate_alias_is_refused(tmp_path: Path) -> None:
    write_pair(tmp_path, source=KO_TOML.replace('aliases = ["kor"]', 'aliases = ["kor", "KOR"]'))

    with pytest.raises(ProfileError, match="twice"):
        load_profile("ko", directory=tmp_path)


def test_broken_toml_is_refused_as_a_profile_error(tmp_path: Path) -> None:
    write_pair(tmp_path, source="name = \n")

    with pytest.raises(ProfileError, match=r"ko\.toml"):
        load_profile("ko", directory=tmp_path)


def test_values_come_from_the_file_not_the_code(tmp_path: Path) -> None:
    other_ko = (
        KO_TOML.replace("Korean", "Korean (demo)").replace(
            "Keep names romanized. Speech level is content.", "Mark every honorific."
        )
        + "\n[cue]\nmax_chars_per_line = 16\n"
    )
    other_en = EN_TOML.replace("Natural spoken English.", "Plain conversational English.")
    write_pair(tmp_path, source=other_ko, target=other_en)

    pair = load_pair("ko", "en", directory=tmp_path)

    assert pair.source.cue.max_chars_per_line == 16
    assert pair.source.prompt.source_rules == "Mark every honorific."
    assert pair.target.prompt.target_rules == "Plain conversational English. Never use em-dashes."


def test_blank_name_is_refused(tmp_path: Path) -> None:
    write_pair(tmp_path, source=KO_TOML.replace('name = "Korean"', 'name = "  "'))

    with pytest.raises(ProfileError, match="name"):
        load_profile("ko", directory=tmp_path)
