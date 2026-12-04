"""The registry reads every profile once and builds the alias map from their claims.

As with the loader tests, the shipped languages are discovered and checked structurally:
the intended set is whatever the files declare, so adding a language does not break a
hard-coded list, while a duplicate or a broken claim still fails.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from subsmith.languages.profile import DEFAULTS_FILE, PROFILE_DIR, ProfileError
from subsmith.languages.registry import LanguageRegistry

DEFAULTS = """
[cue]
max_chars_per_line = 40
max_cps = 20.0
min_duration_ms = 900
max_duration_ms = 8000
"""

SHIPPED = sorted(path.stem for path in PROFILE_DIR.glob("*.toml") if path.name != DEFAULTS_FILE)


def profile_toml(name: str, *, aliases: tuple[str, ...] = ()) -> str:
    listed = ", ".join(f'"{alias}"' for alias in aliases)
    codes = f"\n[codes]\naliases = [{listed}]\n" if aliases else ""
    return f'name = "{name}"\n{codes}'


def write_languages(directory: Path, files: dict[str, str]) -> Path:
    (directory / DEFAULTS_FILE).write_text(DEFAULTS, encoding="utf-8")
    for stem, body in files.items():
        (directory / f"{stem}.toml").write_text(body, encoding="utf-8")
    return directory


@pytest.mark.parametrize("tag", SHIPPED)
def test_every_shipped_profile_is_registered_and_folds_case(tag: str) -> None:
    registry = LanguageRegistry.load()

    assert registry.profile(tag).tag == tag
    assert registry.profile(tag.upper()).tag == tag


def test_every_alias_resolves_to_the_profile_that_claims_it() -> None:
    registry = LanguageRegistry.load()

    for profile in registry.profiles.values():
        for alias in profile.codes.aliases:
            assert profile.tag in registry.tags_for_alias(alias)


def test_an_unknown_alias_matches_nothing() -> None:
    registry = LanguageRegistry.load()

    assert registry.tags_for_alias("not-a-code") == ()
    assert registry.tags_for_alias("  ") == ()


def test_an_unknown_tag_is_refused() -> None:
    with pytest.raises(ProfileError, match="zz"):
        LanguageRegistry.load().profile("zz")


def test_a_deprecated_tag_in_a_filename_is_refused_at_load(tmp_path: Path) -> None:
    write_languages(tmp_path, {"jw": profile_toml("Javanese")})

    with pytest.raises(ProfileError, match="jv"):
        LanguageRegistry.load(tmp_path)


def test_the_defaults_file_is_not_a_language(tmp_path: Path) -> None:
    write_languages(tmp_path, {"aa": profile_toml("Source")})

    assert LanguageRegistry.load(tmp_path).supported() == ("aa",)


def test_two_profiles_claiming_one_alias_are_reported_as_ambiguous(tmp_path: Path) -> None:
    write_languages(
        tmp_path,
        {
            "zh-hant": profile_toml("Chinese (Traditional)", aliases=("chi", "zho")),
            "yue": profile_toml("Cantonese", aliases=("chi",)),
        },
    )

    registry = LanguageRegistry.load(tmp_path)

    assert registry.tags_for_alias("chi") == ("yue", "zh-hant")
    assert registry.tags_for_alias("zho") == ("zh-hant",)


def test_every_shipped_whisper_token_is_one_the_model_accepts() -> None:
    """The token is only useful if faster-whisper will take it (LG11.5)."""
    from faster_whisper import tokenizer as whisper_tokenizer  # type: ignore[import-untyped]

    accepted = set(getattr(whisper_tokenizer, "_LANGUAGE_CODES", ()))
    assert accepted, "faster-whisper must expose its accepted language tokens"

    registry = LanguageRegistry.load()
    rejected = {
        profile.tag: profile.whisper
        for profile in registry.profiles.values()
        if profile.whisper not in accepted
    }

    assert not rejected, rejected
