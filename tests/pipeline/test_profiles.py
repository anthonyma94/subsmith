"""Language profiles: identity from the filename, numbers from the defaults.

These tests assert the loader's contract, not the content of a shipped file. Wording or
numbers in `profiles/*.toml` may change and keep them green; a change to how identity is
read, how defaults are merged or how bad input is refused still fails. The shipped
profiles are discovered rather than listed, so adding a language needs no test edit.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from subsmith.languages.profile import (
    DEFAULTS_FILE,
    PROFILE_DIR,
    ProfileError,
    load_pair,
    load_profile,
)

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
def test_a_shipped_profile_loads_under_its_filename(tag: str) -> None:
    assert load_profile(tag).tag == tag
    assert load_profile(tag.upper()).tag == tag


@pytest.mark.parametrize(
    ("cue", "expected"),
    [
        ("", (40, 20.0, 900, 8000)),
        ("\n[cue]\nmax_chars_per_line = 30\n", (30, 20.0, 900, 8000)),
    ],
)
def test_cue_defaults_apply_and_a_profile_may_override_one(
    tmp_path: Path, cue: str, expected: tuple[int, float, int, int]
) -> None:
    write_languages(tmp_path, source=SOURCE + cue)

    loaded = load_profile("aa", directory=tmp_path).cue

    assert (
        loaded.max_chars_per_line,
        loaded.max_cps,
        loaded.min_duration_ms,
        loaded.max_duration_ms,
    ) == expected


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


def test_a_tag_written_inside_the_file_is_refused(tmp_path: Path) -> None:
    write_languages(tmp_path, source='tag = "aa"\n' + SOURCE)

    with pytest.raises(ProfileError, match="filename"):
        load_profile("aa", directory=tmp_path)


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
        ('\n[codes]\naliases = ["kor", "KOR"]\n', "kor"),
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
