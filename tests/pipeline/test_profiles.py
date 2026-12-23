"""Language pairs: the prompt fragments each role needs, and the same-language exception.

A cross-language pair must provide the source and target prompt fragments its roles
use; a same-language pair composes no prompt and needs neither.
"""

import pytest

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
