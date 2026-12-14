"""The registry reads every shipped profile once and builds the alias map from their claims.

As with the profile tests, the shipped languages are discovered from the package rather
than listed here: the intended set is whatever the modules declare, so adding a language
does not break a hard-coded list, while a duplicate, a misnamed module or a broken claim
still fails.
"""

from types import SimpleNamespace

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
from subsmith.languages.tags import Tag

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
        attribution=None,
        onscreen=OnscreenOcr(recognisers=()),
    )


@pytest.mark.parametrize("tag", SHIPPED)
def test_every_shipped_profile_is_registered_and_folds_case(tag: str) -> None:
    assert REGISTRY.profile(tag).tag == tag
    assert REGISTRY.profile(tag.upper()).tag == tag


def test_the_shipped_set_is_every_module_in_the_package() -> None:
    assert REGISTRY.supported() == tuple(sorted(SHIPPED))


def test_every_alias_resolves_to_the_profile_that_claims_it() -> None:
    for profile in REGISTRY.profiles.values():
        for alias in profile.codes.aliases:
            assert profile.tag in REGISTRY.tags_for_alias(alias)


def test_an_unknown_alias_matches_nothing() -> None:
    assert REGISTRY.tags_for_alias("not-a-code") == ()
    assert REGISTRY.tags_for_alias("  ") == ()


@pytest.mark.parametrize("tag", SHIPPED)
def test_a_marker_token_answers_for_the_tag_the_name_and_the_aliases(tag: str) -> None:
    """One lookup covers the three spellings a track's marker can carry."""
    profile = REGISTRY.profile(tag)
    spellings = (str(profile.tag), profile.name, *profile.codes.aliases)
    for spelling in spellings:
        assert profile.tag in REGISTRY.tags_for_marker(spelling)
        assert profile.tag in REGISTRY.tags_for_marker(spelling.upper())
    assert REGISTRY.tags_for_marker("") == ()
    assert REGISTRY.tags_for_marker("  ") == ()
    assert REGISTRY.tags_for_marker("not-a-code") == ()


def test_a_marker_token_matches_a_whole_token_only() -> None:
    registry = LanguageRegistry.from_profiles(
        [make_profile("en", name="English"), make_profile("enm", name="Middle English")]
    )

    assert registry.tags_for_marker("en") == ("en",)
    assert registry.tags_for_marker("ENM") == ("enm",)
    assert registry.tags_for_marker("engl") == ()


def test_two_profiles_sharing_a_name_are_reported_as_ambiguous() -> None:
    registry = LanguageRegistry.from_profiles(
        [
            make_profile("zh-hant", name="Chinese"),
            make_profile("yue", name="Chinese", aliases=("chi",)),
        ]
    )

    assert registry.tags_for_marker("chinese") == ("yue", "zh-hant")
    assert registry.tags_for_marker("zh-hant") == ("zh-hant",)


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


def test_load_pair_refuses_a_language_that_cannot_take_its_role() -> None:
    with pytest.raises(ProfileError, match="source"):
        load_pair("en", "en")
