"""The registry resolves shipped profile tags, aliases and whisper tokens to language tags.

The shipped languages are discovered from the package rather than listed as data here,
and `load_pair` checks the role fragments a pair needs before a job can use it.
"""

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
    target_rules: str = "Write plainly.",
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


def test_every_shipped_profile_is_registered_and_folds_case() -> None:
    for tag in SHIPPED:
        assert REGISTRY.profile(tag).tag == tag
        assert REGISTRY.profile(tag.upper()).tag == tag


def test_an_unknown_alias_matches_nothing() -> None:
    assert REGISTRY.tags_for_alias("not-a-code") == ()
    assert REGISTRY.tags_for_alias("  ") == ()


def test_an_unknown_tag_is_refused() -> None:
    with pytest.raises(ProfileError, match="zz"):
        REGISTRY.profile("zz")


def test_a_deprecated_tag_is_refused_with_its_replacement() -> None:
    with pytest.raises(ProfileError, match="jv"):
        REGISTRY.profile("jw")


def test_two_profiles_claiming_one_alias_are_reported_as_ambiguous() -> None:
    registry = LanguageRegistry.from_profiles(
        [
            make_profile("zh-hant", name="Chinese (Traditional)", aliases=("chi", "zho")),
            make_profile("yue", name="Cantonese", aliases=("chi",)),
        ]
    )

    assert registry.tags_for_alias("chi") == ("yue", "zh-hant")
    assert registry.tags_for_alias("zho") == ("zh-hant",)


def test_load_pair_resolves_both_sides() -> None:
    pair = load_pair("ko", "en")

    assert pair.source.tag == "ko"
    assert pair.target.tag == "en"
    assert isinstance(pair.source.attribution, WordAttribution)


def test_load_pair_resolves_a_same_language_pair() -> None:
    for tag in SHIPPED:
        pair = load_pair(tag, tag)

        assert pair.source.tag == tag
        assert pair.target.tag == tag


def test_every_shipped_profile_carries_both_prompt_fragments_and_pairs_either_way() -> None:
    for tag in SHIPPED:
        profile = REGISTRY.profile(tag)
        assert profile.prompt.source_rules.strip(), tag
        assert profile.prompt.target_rules.strip(), tag
    for source in SHIPPED:
        for target in SHIPPED:
            if source == target:
                continue
            pair = load_pair(source, target)
            prompt = compose_prompt(pair.source, pair.target)
            assert "## Source language:" in prompt
            assert "## Target language:" in prompt


def test_a_profile_missing_a_prompt_fragment_is_refused_at_load_naming_tag_and_field() -> None:
    for field in ("source_rules", "target_rules"):
        rules = {"source_rules": "Keep honorifics.", "target_rules": "Write plainly."}
        rules[field] = ""
        profile = make_profile("aa", source_rules=rules["source_rules"])
        profile = profile.model_copy(
            update={
                "prompt": PromptRules(
                    source_rules=rules["source_rules"], target_rules=rules["target_rules"]
                )
            }
        )
        with pytest.raises(ProfileError, match=rf"aa has no prompt\.{field}"):
            LanguageRegistry.from_profiles([profile])


def test_japanese_can_now_be_a_target_as_well_as_a_source() -> None:
    pair = load_pair("ja", "en")

    assert "## Source language: Japanese [ja]" in compose_prompt(pair.source, pair.target)
    for source in ("en", "ko"):
        into_japanese = load_pair(source, "ja")
        assert "## Target language: Japanese [ja]" in compose_prompt(
            into_japanese.source, into_japanese.target
        )
    same = load_pair("ja", "ja")
    assert not same.translates


def test_a_detected_token_resolves_through_the_registry_to_the_profile_tag() -> None:
    assert REGISTRY.tag_for_whisper("ja") == "ja"
    assert REGISTRY.tag_for_whisper(" JA ") == "ja"
    assert REGISTRY.tag_for_whisper("xx") is None

    # A language can recognise under a token other than its tag; the registry answers with
    # the shipped tag so a dropped span is named by the tag a profile is keyed by.
    profile = make_profile("nb")
    profile = profile.model_copy(update={"codes": Codes(whisper="no")})
    registry = LanguageRegistry.from_profiles([profile])
    assert registry.tag_for_whisper("no") == "nb"
    assert registry.tag_for_whisper("nb") == "nb"
    assert registry.tag_for_whisper("nn") is None
