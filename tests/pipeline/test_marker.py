"""The marker resolver: free text from a filename or a track, resolved against a profile.

The profiles here are built inline and none of the languages below is shipped, which is the
invariant under test as much as the verdicts are: the resolver holds no vocabulary of its
own and answers only from the profile it is handed (LG11.6). The markers are the spellings
real files carry, from the design's table: `eng`, `en`, `und`, `English SDH`, `pt-br`,
`enm`, an empty title, and the sidecar forms with stacked qualifiers.
"""

import pytest

from subsmith.languages.marker import MarkerVerdict, resolve_marker
from subsmith.languages.profile import Codes, LanguageProfile, OnscreenOcr, PromptRules
from subsmith.languages.profiles._defaults import CUE_DEFAULTS
from subsmith.languages.tags import Tag


def make_profile(
    tag: str,
    *,
    name: str,
    aliases: tuple[str, ...] = (),
) -> LanguageProfile:
    return LanguageProfile(
        tag=Tag(tag),
        name=name,
        prompt=PromptRules(),
        cue=CUE_DEFAULTS,
        codes=Codes(aliases=aliases),
        attribution=None,
        onscreen=OnscreenOcr(recognisers=()),
    )


EN = make_profile("en", name="English", aliases=("eng",))
FR = make_profile("fr", name="French", aliases=("fre", "fra"))
KO = make_profile("ko", name="Korean", aliases=("kor",))
JV = make_profile("jv", name="Javanese", aliases=("jav", "jw"))
PT_BR = make_profile("pt-br", name="Portuguese (Brazil)", aliases=("pob", "por", "por-pt"))
ZH_HANT = make_profile("zh-hant", name="Chinese (Traditional)", aliases=("zho", "zho-tw"))


@pytest.mark.parametrize(
    ("marker", "target"),
    [
        ("en", EN),  # the tag's own language subtag
        ("EN", EN),  # a container that shouted
        ("eng", EN),  # a declared alias, ISO 639-2/B
        ("en-US", EN),  # a region on a target that carries none
        ("English SDH", EN),  # the English name after a qualifier
        ("English (SDH)", EN),  # the name with a parenthesised qualifier
        ("en.forced", EN),  # a filename with a stacked qualifier
        ("eng.sdh", EN),  # an alias with a qualifier
        ("ko", KO),
        ("kor", KO),
        ("fre", FR),  # 639-2/B
        ("fra", FR),  # 639-2/T
        ("jw", JV),  # a deprecated tag, which is what an old muxer wrote
        ("jav", JV),
        ("pt-br", PT_BR),  # the exact tag
        ("pt_br", PT_BR),  # a filename separator
        ("Portuguese (Brazil)", PT_BR),  # the profile's full name
        ("zho-tw", ZH_HANT),  # a declared alias that pins the target's own region
        ("zh-hant", ZH_HANT),
        ("zh-Hant", ZH_HANT),  # script in the tag's case convention
        ("Chinese (Traditional)", ZH_HANT),
    ],
)
def test_a_marker_that_names_the_target_matches(marker: str, target: LanguageProfile) -> None:
    assert resolve_marker(marker, target) is MarkerVerdict.MATCH


@pytest.mark.parametrize(
    ("marker", "target"),
    [
        ("pt", PT_BR),  # a bare language for a regional target
        ("por", PT_BR),  # a bare alias for a regional target
        ("por-pt", PT_BR),  # a declared alias that pins someone else's region
        ("Portuguese", PT_BR),  # the name without the qualifier that names the variety
        ("pt-pt", PT_BR),  # the wrong region
        ("zh", ZH_HANT),  # the language without the script the target carries
        ("zh-hans", ZH_HANT),  # the other script
        ("Chinese", ZH_HANT),
    ],
)
def test_a_marker_that_does_not_carry_the_target_s_variety_near_misses(
    marker: str, target: LanguageProfile
) -> None:
    assert resolve_marker(marker, target) is MarkerVerdict.NEAR_MISS


@pytest.mark.parametrize(
    ("marker", "target"),
    [
        ("", EN),
        ("   ", EN),
        (".", EN),
        ("forced", EN),  # qualifiers with nothing left to qualify
        ("und", EN),  # a muxer refusing to say
        ("enm", EN),  # a whole token, so `en` must not match inside it
        ("english", FR),  # another profile's name
        ("kor", EN),  # another profile's alias
        ("jw", EN),  # a deprecated tag no profile claims, which must not raise
        ("not a language", EN),
    ],
)
def test_a_marker_that_names_nothing_does_not_match(marker: str, target: LanguageProfile) -> None:
    assert resolve_marker(marker, target) is MarkerVerdict.NO_MATCH


def test_a_clearly_matching_token_wins_over_a_near_miss() -> None:
    """A filename carries the whole marker, so one bad token must not sink a good one."""
    assert resolve_marker("ep03.pt-br.sdh", PT_BR) is MarkerVerdict.MATCH


def test_the_resolver_reads_the_profile_and_not_a_shipped_language() -> None:
    """The same marker resolves differently for two profiles, which no table here could do."""
    assert resolve_marker("pt-br", PT_BR) is MarkerVerdict.MATCH
    assert resolve_marker("pt-br", EN) is MarkerVerdict.NO_MATCH
