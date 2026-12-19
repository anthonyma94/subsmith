"""A profile is a validated object: identity from the module, values from the model.

These tests assert the model's contract, not the content of a shipped profile. Wording or
numbers in `profiles/*.py` may change and keep them green; a change to how a profile is
validated still fails. Language rules that need code are covered in `test_attribution.py`.
"""

import pytest
from pydantic import ValidationError

from subsmith.languages.attribution import WordAttribution
from subsmith.languages.profile import (
    Codes,
    CueSettings,
    LanguagePair,
    LanguageProfile,
    OnscreenOcr,
    ProfileError,
    PromptRules,
    require_role_fragments,
)
from subsmith.languages.profiles._defaults import CUE_DEFAULTS
from subsmith.languages.script import LATIN
from subsmith.languages.tags import Tag

WORDS = ("Photo", "Credit")


def make_profile(
    tag: str = "aa",
    *,
    name: str = "Source",
    source_rules: str = "Keep honorifics.",
    target_rules: str = "",
    cue: CueSettings | None = None,
    codes: Codes | None = None,
    attribution: WordAttribution | None = None,
) -> LanguageProfile:
    return LanguageProfile(
        tag=Tag(tag),
        name=name,
        prompt=PromptRules(source_rules=source_rules, target_rules=target_rules),
        cue=cue or CUE_DEFAULTS,
        codes=codes or Codes(),
        script=LATIN,
        attribution=attribution,
        onscreen=OnscreenOcr(recognisers=()),
    )


def test_a_profile_carries_the_values_it_was_built_with() -> None:
    profile = make_profile("aa", name="Source (demo)", source_rules="Mark every honorific.")

    assert profile.tag == "aa"
    assert profile.name == "Source (demo)"
    assert profile.prompt.source_rules == "Mark every honorific."
    assert profile.cue == CUE_DEFAULTS


@pytest.mark.parametrize("name", ["", "   "])
def test_a_blank_name_is_refused(name: str) -> None:
    with pytest.raises(ValidationError, match="name"):
        make_profile(name=name)


def test_an_unknown_field_is_refused() -> None:
    with pytest.raises(ValidationError, match="colour"):
        LanguageProfile(
            tag=Tag("aa"),
            name="Source",
            prompt=PromptRules(),
            cue=CUE_DEFAULTS,
            codes=Codes(),
            script=LATIN,
            attribution=None,
            onscreen=OnscreenOcr(recognisers=()),
            colour="blue",  # type: ignore[call-arg]  # the refusal is the point
        )


def test_an_omitted_attribution_slot_is_refused() -> None:
    """The slot is required so a new language cannot forget it and lose the rule."""
    with pytest.raises(ValidationError, match="attribution"):
        LanguageProfile(  # type: ignore[call-arg]  # the omission is the point
            tag=Tag("aa"),
            name="Source",
            prompt=PromptRules(),
            cue=CUE_DEFAULTS,
            codes=Codes(),
            script=LATIN,
            onscreen=OnscreenOcr(recognisers=()),
        )


def test_an_omitted_script_slot_is_refused() -> None:
    with pytest.raises(ValidationError, match="script"):
        LanguageProfile(  # type: ignore[call-arg]  # the omission is the point
            tag=Tag("aa"),
            name="Source",
            prompt=PromptRules(),
            cue=CUE_DEFAULTS,
            codes=Codes(),
            attribution=None,
            onscreen=OnscreenOcr(recognisers=()),
        )


def test_a_recogniser_that_is_not_a_model_id_is_refused() -> None:
    with pytest.raises(ValidationError, match="model id"):
        OnscreenOcr(recognisers=("Korean_Mobile",))


def test_a_duplicate_recogniser_is_refused() -> None:
    with pytest.raises(ValidationError, match="listed twice"):
        OnscreenOcr(recognisers=("korean_mobile", "korean_mobile"))


def test_cue_numbers_must_be_ordered() -> None:
    with pytest.raises(ValidationError, match="min_duration_ms"):
        CueSettings(max_chars_per_line=42, max_cps=21.0, min_duration_ms=9000, max_duration_ms=7000)


def test_a_line_count_in_a_cue_table_is_refused() -> None:
    with pytest.raises(ValidationError, match="max_lines"):
        CueSettings(
            max_chars_per_line=42,
            max_cps=21.0,
            min_duration_ms=800,
            max_duration_ms=7000,
            max_lines=2,  # type: ignore[call-arg]  # the refusal is the point
        )


@pytest.mark.parametrize("marks", [(), ("..",), (" ",)])
def test_a_clause_mark_must_be_one_non_blank_character(marks: tuple[str, ...]) -> None:
    with pytest.raises(ValidationError, match="clause_marks"):
        CueSettings(
            max_chars_per_line=42,
            max_cps=21.0,
            min_duration_ms=800,
            max_duration_ms=7000,
            clause_marks=marks,
        )


def test_cue_settings_default_to_the_script_neutral_clause_marks() -> None:
    cue = CueSettings(
        max_chars_per_line=42,
        max_cps=21.0,
        min_duration_ms=800,
        max_duration_ms=7000,
    )

    assert cue.clause_marks == (",", ";", ":", ".", "!", "?", "…")


@pytest.mark.parametrize("token", ["korean", "k", "ko-KR"])
def test_a_whisper_token_must_be_two_or_three_letters(token: str) -> None:
    with pytest.raises(ValidationError, match="whisper"):
        Codes(whisper=token)


@pytest.mark.parametrize(
    ("tag", "token", "expected"),
    [("ko", None, "ko"), ("zh-hant", None, "zh"), ("yue", "yue", "yue"), ("ko", "KOR", "kor")],
)
def test_whisper_defaults_to_the_language_subtag(
    tag: str, token: str | None, expected: str
) -> None:
    """A profile stores the token only when it differs from the subtag."""
    profile = make_profile(tag, codes=Codes(whisper=token))

    assert profile.whisper == expected


def test_a_profile_stores_its_iso_639_2b_code() -> None:
    """The bibliographic code cannot be derived from the subtag, so the profile stores it."""
    profile = make_profile("aa", codes=Codes(iso_639_2b="kor"))

    assert profile.codes.iso_639_2b == "kor"
    assert make_profile().codes.iso_639_2b is None


@pytest.mark.parametrize("code", ["ko", "korean", "k0r", "kor-"])
def test_an_iso_639_2b_code_must_be_three_letters(code: str) -> None:
    with pytest.raises(ValidationError, match="ISO 639-2/B"):
        Codes(iso_639_2b=code)


def test_an_iso_639_2b_code_is_lowercased() -> None:
    assert Codes(iso_639_2b="KOR").iso_639_2b == "kor"


@pytest.mark.parametrize(
    ("aliases", "expected"),
    [
        ((), ()),
        (("kor",), ("kor",)),
        (("KOR",), ("kor",)),
        (("zho", "kor"), ("kor", "zho")),
        (("zho-tw",), ("zho-tw",)),
        (("ZHO-TW",), ("zho-tw",)),
        (("zho-tw", "kor"), ("kor", "zho-tw")),
    ],
)
def test_aliases_are_lowercased_and_sorted(
    aliases: tuple[str, ...], expected: tuple[str, ...]
) -> None:
    assert Codes(aliases=aliases).aliases == expected


@pytest.mark.parametrize(("aliases",), [(("kor", "KOR"),), (("zho-tw", "ZHO-TW"),)])
def test_an_alias_listed_twice_is_refused(aliases: tuple[str, ...]) -> None:
    with pytest.raises(ValidationError, match="twice"):
        Codes(aliases=aliases)


@pytest.mark.parametrize("alias", ["korean", "k", "ko_KR", "zho-hant", "eng-", "kore"])
def test_an_alias_that_is_not_an_iso_code_is_refused(alias: str) -> None:
    with pytest.raises(ValidationError, match="ISO 639"):
        Codes(aliases=(alias,))


def test_a_profile_without_an_attribution_rule_is_valid() -> None:
    assert make_profile().attribution is None


def test_an_attribution_rule_rides_on_the_profile() -> None:
    rules = WordAttribution(words=WORDS)

    profile = make_profile(attribution=rules)

    assert profile.attribution is rules
    assert profile.attribution is not None
    assert profile.attribution.check_attribution("Photo Credit: Jane Doe") is True


@pytest.mark.parametrize(
    ("source_rules", "target_rules", "match"),
    [("", "Write English.", "source_rules"), ("Keep honorifics.", "", "target_rules")],
)
def test_a_pair_needs_the_fragment_for_its_role(
    source_rules: str, target_rules: str, match: str
) -> None:
    source = make_profile("aa", source_rules=source_rules)
    target = make_profile("bb", target_rules=target_rules)

    with pytest.raises(ProfileError, match=match):
        require_role_fragments(LanguagePair(source=source, target=target))


def test_a_pair_with_both_fragments_is_accepted() -> None:
    source = make_profile("aa")
    target = make_profile("bb", source_rules="", target_rules="Write English.")

    require_role_fragments(LanguagePair(source=source, target=target))


def test_a_same_language_pair_resolves_a_profile_carrying_neither_fragment() -> None:
    """No prompt is composed for a same-language pair, so neither role asks for one."""
    profile = make_profile("aa", source_rules="", target_rules="")

    require_role_fragments(LanguagePair(source=profile, target=profile))


def test_a_source_only_profile_is_still_refused_as_the_target_of_another_language() -> None:
    source = make_profile("aa", source_rules="Keep honorifics.", target_rules="")
    target = make_profile("bb", source_rules="Write Korean.", target_rules="")

    with pytest.raises(ProfileError, match=r"bb has no prompt\.target_rules"):
        require_role_fragments(LanguagePair(source=source, target=target))
