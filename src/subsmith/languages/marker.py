"""The marker resolver: one answer for a sidecar filename and an embedded track's metadata.

An embedded track and a sidecar filename both carry free text where a language should be,
so one resolver answers either and the skip rule trusts only its answer. The vocabulary it
compares against comes from the profile it is handed: the tag's language subtag, the
declared aliases and the English name. Nothing in this module names a language, which is
the same invariant the attribution slot follows.

Matching is on a whole token after normalisation, so `en` never matches `enm`. A target that
carries a script or a region is satisfied only by a marker that carries the same one; a
marker naming the language without that variety is a near miss, which the caller logs and
never treats as a skip. Anything else matches nothing, so recognition runs.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from enum import StrEnum

from subsmith.languages.profile import LanguageProfile
from subsmith.languages.tags import Tag, TagError

# Words a muxer, a release name or a subtitle folder stacks around the language marker.
QUALIFIERS = frozenset({"cc", "default", "forced", "full", "sdh", "sub", "subs"})

_PARENTHESISED = re.compile(r"[(\[][^)\]]*[)\]]")
_SEPARATORS = re.compile(r"[._\-\s]+")
_BRACKETS = str.maketrans({character: " " for character in "()[]"})


class MarkerVerdict(StrEnum):
    """What one marker says about one target: it names it, nearly names it, or neither."""

    MATCH = "match"
    NEAR_MISS = "near_miss"
    NO_MATCH = "no_match"


def resolve_marker(marker: str, target: LanguageProfile) -> MarkerVerdict:
    """Resolve free text from a filename or a track against one target profile.

    The whole marker is read, not its first token: a filename carries a stem and stacked
    qualifiers, so any run of adjacent tokens that names the target matches, and a run that
    only names its language is a near miss that a later run may improve on.
    """
    verdict = MarkerVerdict.NO_MATCH
    for candidate in _candidates(marker):
        found = _code_verdict(candidate, target)
        if found is MarkerVerdict.NO_MATCH:
            found = _name_verdict(candidate, target)
        if found is MarkerVerdict.MATCH:
            return found
        if found is MarkerVerdict.NEAR_MISS:
            verdict = found
    return verdict


def _tokens(text: str, *, keep_parenthesised: bool = False) -> tuple[str, ...]:
    """The marker's tokens, lowercased, without qualifiers or decorations.

    Parenthesised and bracketed text is decoration on a filename (`English (SDH)`) and the
    variety on a track title (`Portuguese (Brazil)`), so both readings are produced: the
    caller tries the dropped one and then the kept one.
    """
    lowered = text.lower()
    body = lowered if keep_parenthesised else _PARENTHESISED.sub(" ", lowered)
    parts = _SEPARATORS.split(body.translate(_BRACKETS))
    return tuple(part for part in parts if part and part not in QUALIFIERS)


def _runs(tokens: tuple[str, ...]) -> Iterator[str]:
    """Every run of adjacent tokens, written as a tag and as a name."""
    for start in range(len(tokens)):
        for stop in range(start + 1, len(tokens) + 1):
            run = tokens[start:stop]
            yield "-".join(run)
            if stop - start > 1:
                yield " ".join(run)


def _candidates(marker: str) -> tuple[str, ...]:
    """The strings to try, in order: the marker with its decorations dropped, then kept."""
    dropped = _runs(_tokens(marker))
    kept = _runs(_tokens(marker, keep_parenthesised=True))
    return tuple(dict.fromkeys((*dropped, *kept)))


def _code_verdict(candidate: str, target: LanguageProfile) -> MarkerVerdict:
    """What the candidate says as a code: the tag, a region on it, or a declared alias."""
    if candidate in target.codes.aliases:
        # An alias is the profile's own claim about a spelling other software writes, so it
        # names this profile unless it pins a different region. Deprecated spellings (`jw`)
        # are exactly what an old muxer wrote, so they are read here rather than through
        # `Tag`, which refuses them, and an alias never carries a script.
        _, _, region = candidate.partition("-")
        if target.tag.region is None or region == target.tag.region:
            return MarkerVerdict.MATCH
        return MarkerVerdict.NEAR_MISS
    try:
        marker = Tag(candidate)
    except TagError:
        return MarkerVerdict.NO_MATCH
    if marker.language != target.tag.language:
        return MarkerVerdict.NO_MATCH
    return _covers(target, marker.script, marker.region)


def _covers(target: LanguageProfile, script: str | None, region: str | None) -> MarkerVerdict:
    """Whether a tag carrying this script and region satisfies the target.

    A target without a region accepts any region of its language, because `en-GB` is still
    evidence of English. A target with one accepts only its own, and a marker that carries
    no region is a near miss rather than a skip: a bare `pt` file is not evidence of `pt-BR`.
    A marker that carries no script does not satisfy a target that needs one, for the same
    reason: `zh` is not evidence of `zh-Hant`.
    """
    if target.tag.script is not None and script != target.tag.script:
        return MarkerVerdict.NEAR_MISS
    if target.tag.region is not None and region != target.tag.region:
        return MarkerVerdict.NEAR_MISS
    return MarkerVerdict.MATCH


def _name_verdict(candidate: str, target: LanguageProfile) -> MarkerVerdict:
    """What the candidate says as the profile's English name.

    The full name carries the variety (`Portuguese (Brazil)`), and the shortened one does
    not, so the shortened name is a near miss exactly when the target carries a variety.
    """
    full = " ".join(_tokens(target.name, keep_parenthesised=True))
    if not full:
        return MarkerVerdict.NO_MATCH
    if candidate == full:
        return MarkerVerdict.MATCH
    shortened = " ".join(_tokens(target.name))
    if shortened and shortened != full and candidate == shortened:
        return _covers(target, script=None, region=None)
    return MarkerVerdict.NO_MATCH


__all__ = ["QUALIFIERS", "MarkerVerdict", "resolve_marker"]
