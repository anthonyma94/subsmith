"""The language registry: one load at startup, and the alias map built from it."""

from __future__ import annotations

from pathlib import Path

import pytest

from subsmith.languages.profile import DEFAULTS_FILE, ProfileError
from subsmith.languages.registry import LanguageRegistry

DEFAULTS = """
[cue]
max_chars_per_line = 42
max_cps = 21.0
min_duration_ms = 800
max_duration_ms = 7000
"""


def profile_toml(name: str, *, aliases: tuple[str, ...] = ()) -> str:
    listed = ", ".join(f'"{alias}"' for alias in aliases)
    codes = f"\n[codes]\naliases = [{listed}]\n" if aliases else ""
    return f'name = "{name}"\n{codes}'


def write_languages(directory: Path, files: dict[str, str]) -> Path:
    (directory / DEFAULTS_FILE).write_text(DEFAULTS, encoding="utf-8")
    for stem, body in files.items():
        (directory / f"{stem}.toml").write_text(body, encoding="utf-8")
    return directory


def test_the_shipped_registry_lists_the_shipped_languages() -> None:
    registry = LanguageRegistry.load()

    assert registry.supported() == ("en", "ko")
    assert registry.aliases == {"kor": ("ko",)}


def test_lookup_is_case_insensitive() -> None:
    registry = LanguageRegistry.load()

    assert registry.profile("KO").tag == "ko"


def test_an_unknown_tag_is_refused() -> None:
    registry = LanguageRegistry.load()

    with pytest.raises(ProfileError, match="xx"):
        registry.profile("xx")


def test_a_file_named_by_a_deprecated_tag_is_refused_at_load(tmp_path: Path) -> None:
    write_languages(tmp_path, {"jw": profile_toml("Javanese")})

    with pytest.raises(ProfileError, match="jv"):
        LanguageRegistry.load(tmp_path)


def test_the_defaults_file_is_not_a_language(tmp_path: Path) -> None:
    write_languages(tmp_path, {"ko": profile_toml("Korean")})
    registry = LanguageRegistry.load(tmp_path)

    assert registry.supported() == ("ko",)
    assert "_defaults" not in registry.supported()


def test_two_profiles_claiming_one_alias_make_it_ambiguous(tmp_path: Path) -> None:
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


def test_an_unknown_alias_has_no_tags() -> None:
    registry = LanguageRegistry.load()

    assert registry.tags_for_alias("swe") == ()
    assert registry.tags_for_alias("  ") == ()


def test_an_ambiguous_alias_is_listed_once_per_profile(tmp_path: Path) -> None:
    write_languages(
        tmp_path,
        {
            "ko": profile_toml("Korean", aliases=("kor",)),
            "en": profile_toml("English", aliases=("eng",)),
        },
    )
    registry = LanguageRegistry.load(tmp_path)

    assert registry.aliases == {"eng": ("en",), "kor": ("ko",)}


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
