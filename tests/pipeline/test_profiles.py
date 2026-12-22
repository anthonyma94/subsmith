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


def test_a_recogniser_that_is_not_a_model_id_is_refused() -> None:
    with pytest.raises(ValidationError, match="model id"):
        OnscreenOcr(recognisers=("Korean_Mobile",))


def test_a_whisper_token_must_be_two_or_three_letters() -> None:
    for token in ("korean", "k", "ko-KR"):
        with pytest.raises(ValidationError, match="whisper"):
            Codes(whisper=token)


def test_an_alias_that_is_not_an_iso_code_is_refused() -> None:
    for alias in ["korean", "k", "ko_KR", "zho-hant", "eng-", "kore"]:
        with pytest.raises(ValidationError, match="ISO 639"):
            Codes(aliases=(alias,))


def test_a_pair_needs_the_fragment_for_its_role() -> None:
    cases = [
        ("", "Write English.", "source_rules"),
        ("Keep honorifics.", "", r"bb has no prompt\.target_rules"),
    ]
    for source_rules, target_rules, match in cases:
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
