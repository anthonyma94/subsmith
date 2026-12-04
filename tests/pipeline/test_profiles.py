"""Language profiles: identity from the filename, numbers from the defaults.

These tests assert the loader's contract, not the content of a shipped file. Wording or
numbers in `profiles/*.toml` may change and keep them green; a change to how identity is
read, how defaults are merged or how bad input is refused still fails. The shipped
profiles are checked structurally, so adding a language needs no test edit.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from subsmith.languages.profile import (
    DEFAULTS_FILE,
    PROFILE_DIR,
    CueSettings,
    ProfileError,
    load_pair,
    load_profile,
)
from subsmith.languages.tags import DEPRECATED

DEFAULTS = """
[cue]
max_chars_per_line = 40
max_cps = 20.0
min_duration_ms = 900
max_duration_ms = 8000
"""

SOURCE = """
name = "Source"

[prompt]
source_rules = "Keep honorifics."
"""

TARGET = """
name = "Target"

[prompt]
target_rules = "Write plain sentences."
"""

# Every shipped profile, discovered rather than listed: a new language is covered here
# without editing this file.
SHIPPED = sorted(path.stem for path in PROFILE_DIR.glob("*.toml") if path.name != DEFAULTS_FILE)


def write_languages(
    directory: Path,
    *,
    source: str = SOURCE,
    target: str = TARGET,
    defaults: str | None = DEFAULTS,
) -> Path:
    """Write a two-language directory; `defaults=None` omits the shared defaults file."""
    (directory / "aa.toml").write_text(source, encoding="utf-8")
    (directory / "bb.toml").write_text(target, encoding="utf-8")
    if defaults is not None:
        (directory / DEFAULTS_FILE).write_text(defaults, encoding="utf-8")
    return directory


@pytest.mark.parametrize("tag", SHIPPED)
def test_a_shipped_profile_loads(tag: str) -> None:
    profile = load_profile(tag)

    assert profile.tag == tag
    assert profile.name.strip()
    assert profile.cue.max_chars_per_line > 0
    assert 0 < profile.cue.min_duration_ms <= profile.cue.max_duration_ms
    assert profile.whisper.islower()
    assert 2 <= len(profile.whisper) <= 3


@pytest.mark.parametrize("tag", SHIPPED)
def test_lookup_folds_case_to_the_filename(tag: str) -> None:
    assert load_profile(tag.upper()).tag == tag


def test_cue_numbers_come_from_the_defaults_file(tmp_path: Path) -> None:
    write_languages(tmp_path)

    profile = load_profile("aa", directory=tmp_path)

    assert profile.cue == CueSettings(
        max_chars_per_line=40,
        max_cps=20.0,
        min_duration_ms=900,
        max_duration_ms=8000,
    )


def test_a_profile_overrides_one_default_number(tmp_path: Path) -> None:
    write_languages(tmp_path, source=SOURCE + "\n[cue]\nmax_chars_per_line = 30\n")

    cue = load_profile("aa", directory=tmp_path).cue

    assert cue.max_chars_per_line == 30
    assert cue.max_cps == 20.0
    assert cue.min_duration_ms == 900
    assert cue.max_duration_ms == 8000


def test_values_are_read_from_the_file_not_from_code(tmp_path: Path) -> None:
    write_languages(
        tmp_path,
        source=SOURCE.replace("Source", "Source (demo)").replace(
            "Keep honorifics.", "Mark every honorific."
        ),
        target=TARGET.replace("Target", "Target (demo)"),
    )

    pair = load_pair("aa", "bb", directory=tmp_path)

    assert pair.source.name == "Source (demo)"
    assert pair.source.prompt.source_rules == "Mark every honorific."
    assert pair.target.name == "Target (demo)"


def test_load_pair_keeps_the_requested_roles(tmp_path: Path) -> None:
    write_languages(tmp_path)

    pair = load_pair("aa", "bb", directory=tmp_path)

    assert pair.source.tag == "aa"
    assert pair.target.tag == "bb"


def test_a_tag_written_inside_the_file_is_refused(tmp_path: Path) -> None:
    write_languages(tmp_path, source='tag = "aa"\n' + SOURCE)

    with pytest.raises(ProfileError, match="filename"):
        load_profile("aa", directory=tmp_path)


@pytest.mark.parametrize(("tag", "replacement"), sorted(DEPRECATED.items()))
def test_a_deprecated_tag_is_refused_with_its_replacement(
    tmp_path: Path, tag: str, replacement: str
) -> None:
    with pytest.raises(ProfileError, match=replacement):
        load_profile(tag, directory=tmp_path)


def test_a_missing_profile_is_refused() -> None:
    with pytest.raises(ProfileError, match="zz"):
        load_profile("zz")


def test_a_pair_needs_both_files(tmp_path: Path) -> None:
    write_languages(tmp_path)
    (tmp_path / "bb.toml").unlink()

    with pytest.raises(ProfileError, match="bb"):
        load_pair("aa", "bb", directory=tmp_path)


@pytest.mark.parametrize("missing", ["source_rules", "target_rules"])
def test_a_pair_needs_the_fragment_for_its_role(tmp_path: Path, missing: str) -> None:
    source = SOURCE.replace('source_rules = "Keep honorifics."\n', "")
    target = TARGET.replace('target_rules = "Write plain sentences."\n', "")
    write_languages(
        tmp_path,
        source=source if missing == "source_rules" else SOURCE,
        target=target if missing == "target_rules" else TARGET,
    )

    with pytest.raises(ProfileError, match=missing):
        load_pair("aa", "bb", directory=tmp_path)


@pytest.mark.parametrize(
    ("defaults", "cue", "match"),
    [
        (DEFAULTS, "\n[cue]\nmax_lines = 2\n", "max_lines"),
        (DEFAULTS, "\n[cue]\nmin_duration_ms = 9000\n", "min_duration_ms"),
        (None, "", "max_chars_per_line"),
    ],
)
def test_an_invalid_cue_policy_is_refused(
    tmp_path: Path, defaults: str | None, cue: str, match: str
) -> None:
    write_languages(tmp_path, source=SOURCE + cue, defaults=defaults)

    with pytest.raises(ProfileError, match=match):
        load_profile("aa", directory=tmp_path)


@pytest.mark.parametrize(
    ("codes", "match"),
    [
        ('\n[codes]\nwhisper = "korean"\n', "whisper"),
        ('\n[codes]\naliases = ["kor", "KOR"]\n', "twice"),
    ],
)
def test_invalid_codes_are_refused(tmp_path: Path, codes: str, match: str) -> None:
    write_languages(tmp_path, source=SOURCE + codes)

    with pytest.raises(ProfileError, match=match):
        load_profile("aa", directory=tmp_path)


@pytest.mark.parametrize(
    ("body", "match"),
    [
        (SOURCE.replace('name = "Source"', 'name = "  "'), "name"),
        (SOURCE + '\ncolour = "blue"\n', "colour"),
        ("name = \n", r"aa\.toml"),
    ],
)
def test_a_malformed_profile_is_refused(tmp_path: Path, body: str, match: str) -> None:
    write_languages(tmp_path, source=body)

    with pytest.raises(ProfileError, match=match):
        load_profile("aa", directory=tmp_path)
