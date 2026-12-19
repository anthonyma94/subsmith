"""The registry reads every shipped profile once and builds the alias map from their claims.

As with the profile tests, the shipped languages are discovered from the package rather
than listed here: the intended set is whatever the modules declare, so adding a language
does not break a hard-coded list, while a duplicate, a misnamed module or a broken claim
still fails.
"""

from types import ModuleType, SimpleNamespace
from typing import cast

import pytest

from subsmith.languages import profiles as profile_package
from subsmith.languages.attribution import WordAttribution
from subsmith.languages.profile import (
    Codes,
    LanguageProfile,
    OnscreenOcr,
    ProfileError,
    PromptRules,
)
from subsmith.languages.profiles import REGISTRY, LanguageRegistry, load_pair
from subsmith.languages.profiles._defaults import CUE_DEFAULTS
from subsmith.languages.script import LATIN
from subsmith.languages.tags import Tag
from subsmith.pipeline.prompt import compose_prompt

SHIPPED = tuple(module.__name__.rsplit(".", 1)[-1] for module in profile_package.MODULES)


def make_profile(
    tag: str,
    *,
    name: str = "Language",
    aliases: tuple[str, ...] = (),
    source_rules: str = "Keep honorifics.",
    target_rules: str = "",
) -> LanguageProfile:
    return LanguageProfile(
        tag=Tag(tag),
        name=name,
        prompt=PromptRules(source_rules=source_rules, target_rules=target_rules),
        cue=CUE_DEFAULTS,
        codes=Codes(aliases=aliases),
        script=LATIN,
        attribution=None,
        onscreen=OnscreenOcr(recognisers=()),
    )


@pytest.mark.parametrize("tag", SHIPPED)
def test_every_shipped_profile_is_registered_and_folds_case(tag: str) -> None:
    assert REGISTRY.profile(tag).tag == tag
    assert REGISTRY.profile(tag.upper()).tag == tag


def test_the_shipped_set_is_every_module_in_the_package() -> None:
    """The module name is the tag with `-` written as `_`, so the two sets must agree."""
    assert REGISTRY.supported() == tuple(sorted(stem.replace("_", "-") for stem in SHIPPED))


@pytest.mark.parametrize("module", profile_package.MODULES)
def test_every_shipped_module_is_named_for_its_tag(module: ModuleType) -> None:
    """The file name is the canonical tag, already lowercase, hyphens as underscores."""
    profile = cast(LanguageProfile, module.PROFILE)
    stem = module.__name__.rsplit(".", 1)[-1]

    assert stem == str(profile.tag).replace("-", "_")
    assert Tag(str(profile.tag)) == profile.tag


def test_a_module_for_a_regional_tag_loads_from_its_underscored_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    regional = SimpleNamespace(
        __name__="subsmith.languages.profiles.zh_hant", PROFILE=make_profile("zh-hant")
    )
    monkeypatch.setattr(profile_package, "MODULES", (regional,))

    registry = LanguageRegistry.load()

    assert registry.supported() == ("zh-hant",)


def test_every_alias_resolves_to_the_profile_that_claims_it() -> None:
    for profile in REGISTRY.profiles.values():
        for alias in profile.codes.aliases:
            assert profile.tag in REGISTRY.tags_for_alias(alias)


def test_an_unknown_alias_matches_nothing() -> None:
    assert REGISTRY.tags_for_alias("not-a-code") == ()
    assert REGISTRY.tags_for_alias("  ") == ()


def test_an_unknown_tag_is_refused() -> None:
    with pytest.raises(ProfileError, match="zz"):
        REGISTRY.profile("zz")


def test_a_deprecated_tag_is_refused_with_its_replacement() -> None:
    with pytest.raises(ProfileError, match="jv"):
        REGISTRY.profile("jw")


def test_a_module_named_for_another_tag_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    misnamed = SimpleNamespace(
        __name__="subsmith.languages.profiles.ja", PROFILE=make_profile("ko")
    )
    monkeypatch.setattr(profile_package, "MODULES", (misnamed,))

    with pytest.raises(ProfileError, match=r"ja\.py declares ko"):
        LanguageRegistry.load()


def test_two_profiles_resolving_to_one_tag_are_refused() -> None:
    with pytest.raises(ProfileError, match="aa"):
        LanguageRegistry.from_profiles([make_profile("aa"), make_profile("aa", name="Other")])


def test_two_profiles_claiming_one_alias_are_reported_as_ambiguous() -> None:
    registry = LanguageRegistry.from_profiles(
        [
            make_profile("zh-hant", name="Chinese (Traditional)", aliases=("chi", "zho")),
            make_profile("yue", name="Cantonese", aliases=("chi",)),
        ]
    )

    assert registry.tags_for_alias("chi") == ("yue", "zh-hant")
    assert registry.tags_for_alias("zho") == ("zh-hant",)


def test_the_defaults_module_is_not_a_language() -> None:
    assert "_defaults" not in REGISTRY.supported()


def test_load_pair_resolves_both_sides() -> None:
    pair = load_pair("ko", "en")

    assert pair.source.tag == "ko"
    assert pair.target.tag == "en"
    assert isinstance(pair.source.attribution, WordAttribution)


@pytest.mark.parametrize("tag", SHIPPED)
def test_load_pair_resolves_a_same_language_pair(tag: str) -> None:
    pair = load_pair(tag, tag)

    assert pair.source.tag == tag
    assert pair.target.tag == tag


def test_load_pair_still_refuses_a_cross_language_pair_missing_a_role_fragment() -> None:
    with pytest.raises(ProfileError, match="source_rules"):
        load_pair("en", "ko")


def test_the_japanese_profile_is_registered_by_ja_in_any_casing_with_jpn_codes() -> None:
    profile = REGISTRY.profile("ja")

    assert profile.name == "Japanese"
    assert REGISTRY.profile("JA") is profile
    assert profile.codes.iso_639_2b == "jpn"
    assert profile.codes.aliases == ("jpn",)
    assert REGISTRY.tags_for_alias("jpn") == ("ja",)


def test_japanese_is_a_source_only_profile() -> None:
    pair = load_pair("ja", "en")

    assert "## Source language: Japanese [ja]" in compose_prompt(pair.source, pair.target)
    for source in ("en", "ko"):
        with pytest.raises(
            ProfileError,
            match=r"ja has no prompt\.target_rules, so it cannot be the target",
        ):
            load_pair(source, "ja")
    same = load_pair("ja", "ja")
    assert not same.translates


def test_a_detected_token_resolves_through_the_registry_when_a_profile_claims_it() -> None:
    assert REGISTRY.tag_for_whisper("ja") == "ja"
    assert REGISTRY.tag_for_whisper(" JA ") == "ja"
    assert REGISTRY.tag_for_whisper("xx") is None


def test_a_profile_whose_whisper_token_differs_from_its_tag_resolves_to_the_tag() -> None:
    # A language can recognise under a token other than its tag; the registry answers with
    # the shipped tag so a dropped span is named by the tag a profile is keyed by.
    profile = make_profile("nb")
    profile = profile.model_copy(update={"codes": Codes(whisper="no")})
    registry = LanguageRegistry.from_profiles([profile])
    assert registry.tag_for_whisper("no") == "nb"
    assert registry.tag_for_whisper("nb") == "nb"
    assert registry.tag_for_whisper("nn") is None
