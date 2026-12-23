"""The marker resolver: free text from a filename or a track, resolved against a profile.

The profiles here are built inline: `en` and `ko` are the shipped tags, the other four do
not ship at all. That is the invariant under test as much as the verdicts are: the
resolver holds no vocabulary of its own and answers only from the profile it is handed.
The markers are the spellings real files carry: `eng`, `en`, `und`, `English SDH`,
`por-br`, `enm`, a qualifier-only title, the sidecar forms with stacked qualifiers, and the
track titles that name only part of the dialogue (`Korean (Forced)`, `Korean Commentary`).
"""

import pytest

from subsmith.languages.marker import MarkerSource, MarkerVerdict, resolve_marker
from subsmith.languages.profile import Codes, LanguageProfile, OnscreenOcr, PromptRules
from subsmith.languages.profiles import REGISTRY
from subsmith.languages.profiles._defaults import CUE_DEFAULTS
from subsmith.languages.script import LATIN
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
        script=LATIN,
        attribution=None,
        onscreen=OnscreenOcr(recognisers=()),
    )


EN = make_profile("en", name="English", aliases=("eng",))
FR = make_profile("fr", name="French", aliases=("fre", "fra"))
KO = make_profile("ko", name="Korean", aliases=("kor",))
JV = make_profile("jv", name="Javanese", aliases=("jav", "jw"))
PT_BR = make_profile("pt-br", name="Portuguese (Brazil)", aliases=("pob", "por", "por-pt"))
ZH_HANT = make_profile("zh-hant", name="Chinese (Traditional)", aliases=("zho", "zho-tw"))
# A profile may declare only the region-qualified spelling a container writes, without the
# bare code beside it; the alias still has to be read as a whole.
EN_ALIAS = make_profile("en", name="English", aliases=("eng-us",))
ZH_HANT_ALIAS = make_profile("zh-hant", name="Chinese (Traditional)", aliases=("zho-tw",))


@pytest.mark.parametrize(
    ("marker", "target"),
    [
        ("en", EN),  # the tag's own language subtag
        ("EN", EN),  # a container that shouted
        ("eng", EN),  # a declared alias, ISO 639-2/B
        ("English SDH", EN),  # the English name after a qualifier
        ("fre", FR),  # 639-2/B
        ("jw", JV),  # a deprecated tag, which is what an old muxer wrote
        ("por-br", PT_BR),  # a declared alias with the target's own region
        ("eng-us", EN_ALIAS),  # a declared alias that carries a region and no bare base
        ("Portuguese (Brazil)", PT_BR),  # the profile's full name
        ("zh-Hant", ZH_HANT),  # script in the tag's case convention
    ],
)
def test_a_marker_that_names_the_target_matches(marker: str, target: LanguageProfile) -> None:
    assert resolve_marker(marker, target) is MarkerVerdict.MATCH


@pytest.mark.parametrize(
    ("marker", "target"),
    [
        ("pt", PT_BR),  # a bare language for a regional target
        ("por-pt", PT_BR),  # a declared alias that pins someone else's region
        ("zh", ZH_HANT),  # the language without the script the target carries
        ("zho", ZH_HANT),  # a declared alias carries no script at all
        ("zho-tw", ZH_HANT_ALIAS),  # the whole declared alias, still without the script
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
        ("forced", EN),  # qualifiers with nothing left to qualify
        ("und", EN),  # a muxer refusing to say
        ("enm", EN),  # a whole token, so `en` must not match inside it
        ("kor", EN),  # another profile's alias
        ("jw", EN),  # a deprecated tag no profile claims, which must not raise
        ("not a language", EN),
    ],
)
def test_a_marker_that_names_nothing_does_not_match(marker: str, target: LanguageProfile) -> None:
    assert resolve_marker(marker, target) is MarkerVerdict.NO_MATCH


def test_a_forced_or_commentary_track_does_not_satisfy() -> None:
    """Those tracks carry only the foreign lines or the talk over them, not the dialogue."""
    for marker in ("Korean (Forced)", "Korean forced", "Korean Commentary"):
        assert resolve_marker(marker, KO) is MarkerVerdict.NO_MATCH, marker


@pytest.mark.parametrize(
    ("fields", "verdict"),
    [
        (("ko", "Korean (Forced)"), MarkerVerdict.NO_MATCH),  # the title refuses the track
        (("ko", "Commentary"), MarkerVerdict.NO_MATCH),
        (("ko", "Main"), MarkerVerdict.MATCH),  # an unreadable title is not a refusal
        (("ko", "Korean SDH"), MarkerVerdict.MATCH),
    ],
)
def test_a_track_is_refused_when_any_of_its_fields_is_forced_or_commentary(
    fields: tuple[str, ...], verdict: MarkerVerdict
) -> None:
    """A track passes its candidate fields together, so a forced title refuses a ko language."""
    assert resolve_marker(fields, KO) is verdict


def test_the_track_reading_is_the_default() -> None:
    """A caller that does not say where the words came from must not skip on a forced track."""
    assert resolve_marker("Korean (Forced)", KO) is MarkerVerdict.NO_MATCH
    assert (
        resolve_marker("Korean (Forced)", KO, source=MarkerSource.TRACK) is MarkerVerdict.NO_MATCH
    )


def test_a_sidecar_accepts_forced_and_refuses_commentary() -> None:
    """A subtitle file is the whole dialogue; commentary is still the talk over the film."""
    assert resolve_marker("en.forced", EN, source=MarkerSource.SIDECAR) is MarkerVerdict.MATCH
    assert resolve_marker("ko.forced", KO, source=MarkerSource.SIDECAR) is MarkerVerdict.MATCH
    assert (
        resolve_marker("ko.commentary", KO, source=MarkerSource.SIDECAR) is MarkerVerdict.NO_MATCH
    )


def test_a_clearly_matching_token_wins_over_a_near_miss() -> None:
    """A filename carries the whole marker, so one bad token must not sink a good one."""
    assert resolve_marker("ep03.pt-br.sdh", PT_BR) is MarkerVerdict.MATCH


def test_the_resolver_reads_the_profile_and_not_a_shipped_language() -> None:
    """The same marker resolves differently for two profiles, which no table here could do."""
    assert resolve_marker("pt-br", PT_BR) is MarkerVerdict.MATCH
    assert resolve_marker("pt-br", EN) is MarkerVerdict.NO_MATCH


def test_the_shipped_profiles_answer_their_container_aliases_and_names() -> None:
    """The shipped modules themselves have to answer the spellings real containers write."""
    assert resolve_marker("eng", REGISTRY.profile("en")) is MarkerVerdict.MATCH
    japanese = REGISTRY.profile("ja")
    for marker in ("ja", "jpn", "Japanese"):
        assert resolve_marker(marker, japanese) is MarkerVerdict.MATCH, marker
