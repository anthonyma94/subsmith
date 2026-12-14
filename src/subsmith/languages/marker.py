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

Which source the words came from is part of the question. A `.forced` sidecar is an accepted
style because a subtitle file is the whole dialogue even when it only covers foreign lines in
the video, while a track whose title says forced or commentary is refused: it carries part of
the dialogue and skipping on it would leave the main dialogue unsubtitled.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from enum import StrEnum

from subsmith.languages.profile import LanguageProfile
from subsmith.languages.tags import Tag, TagError

# Words a muxer, a release name or a subtitle folder stacks around the language marker.
QUALIFIERS = frozenset({"cc", "default", "forced", "full", "sdh", "sub", "subs"})

_PARENTHESISED = re.compile(r"[(\[][^)\]]*[)\]]")
_SEPARATORS = re.compile(r"[._\-\s]+")
_REGION = re.compile(r"[a-z]{2}|[0-9]{3}")
_BRACKETS = str.maketrans({character: " " for character in "()[]"})


class MarkerSource(StrEnum):
    """Where the marker was read: a sidecar's file name or an embedded track's metadata."""

    SIDECAR = "sidecar"
    TRACK = "track"


class MarkerVerdict(StrEnum):
    """What one marker says about one target: it names it, nearly names it, or neither."""

    MATCH = "match"
    NEAR_MISS = "near_miss"
    NO_MATCH = "no_match"


# Words that mark only part of the dialogue. A sidecar's `.forced` is an accepted filename
# style, so only a track is refused for it; a commentary is never the dialogue, wherever the
# words were read.
_REFUSALS: dict[MarkerSource, frozenset[str]] = {
    MarkerSource.SIDECAR: frozenset({"commentary"}),
    MarkerSource.TRACK: frozenset({"forced", "commentary"}),
}


def resolve_marker(
    marker: str | Sequence[str],
    target: LanguageProfile,
    *,
    source: MarkerSource = MarkerSource.TRACK,
) -> MarkerVerdict:
    """Resolve free text from a filename or a track against one target profile.

    The whole marker is read, not its first token: a filename carries a stem and stacked
    qualifiers, so any run of adjacent tokens that names the target matches, and a run that
    only names its language is a near miss that a later run may improve on. The source
    decides whether a forced or commentary word is still the dialogue.

    A track carries several candidate fields (its IETF tag, its `language` element and its
    title), so it passes them together as a sequence in that order. The refusal is a rule
    about the whole track, not about one field: a forced or commentary label on any field
    refuses the track even when another field names the target. A single string is one
    field, which is what a sidecar filename is.

    The default is the track reading: refusing too much only costs a job that regenerates an
    existing subtitle, while skipping on a forced track loses the dialogue.
    """
    fields = (marker,) if isinstance(marker, str) else tuple(marker)
    if any(_refuses(field, source) for field in fields):
        return MarkerVerdict.NO_MATCH
    verdict = MarkerVerdict.NO_MATCH
    for field in fields:
        for candidate in _candidates(field):
            found = _code_verdict(candidate, target)
            if found is MarkerVerdict.NO_MATCH:
                found = _name_verdict(candidate, target)
            if found is MarkerVerdict.MATCH:
                return found
            if found is MarkerVerdict.NEAR_MISS:
                verdict = found
    return verdict


def _refuses(marker: str, source: MarkerSource) -> bool:
    """Whether the marker says it carries only part of the dialogue for this source.

    The parenthesised reading is checked because a track title states the qualifier that
    way (`Korean (Forced)`), and it includes every word the dropped reading has.
    """
    refused = _REFUSALS[source]
    return any(word in refused for word in _words(marker, keep_parenthesised=True))


def _words(text: str, *, keep_parenthesised: bool = False) -> tuple[str, ...]:
    """Every word the text carries, lowercased and split, qualifiers included."""
    lowered = text.lower()
    body = lowered if keep_parenthesised else _PARENTHESISED.sub(" ", lowered)
    parts = _SEPARATORS.split(body.translate(_BRACKETS))
    return tuple(part for part in parts if part)


def _tokens(text: str, *, keep_parenthesised: bool = False) -> tuple[str, ...]:
    """The marker's tokens, lowercased, without qualifiers or decorations.

    Parenthesised and bracketed text is decoration on a filename (`English (SDH)`) and the
    variety on a track title (`Portuguese (Brazil)`), so both readings are produced: the
    caller tries the dropped one and then the kept one.
    """
    return tuple(
        word
        for word in _words(text, keep_parenthesised=keep_parenthesised)
        if word not in QUALIFIERS
    )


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
    """What the candidate says as a code: the tag, a region on it, or a declared alias.

    A declared alias is a claim about a spelling other software writes, so it is read for
    the profile it belongs to and then goes through the same variety rule a tag does. It
    never carries a script, so a script-bearing target is a near miss rather than a skip.
    Deprecated spellings (`jw`) are read here rather than through `Tag`, which refuses them.
    A profile may declare only the region-qualified spelling (`eng-us`), so a whole
    candidate is looked up in the aliases before its base is.
    """
    base, _, suffix = candidate.partition("-")
    if base in target.codes.aliases and (not suffix or _REGION.fullmatch(suffix)):
        return _covers(target, script=None, region=suffix or None)
    if candidate in target.codes.aliases:
        _, _, region = candidate.partition("-")
        return _covers(target, script=None, region=region or None)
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


__all__ = ["QUALIFIERS", "MarkerSource", "MarkerVerdict", "resolve_marker"]
