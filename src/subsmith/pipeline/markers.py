"""Reading the language marker one track carries.

A container writes free text where a language should be: an ISO 639 spelling in the
`language` element, a BCP 47 tag in the IETF element, and a human name in the track's
title (`Korean (Forced)`, `English SDH`). One resolver reads all three, so the
skip-recognition path and the watch skip rule cannot decide the same track differently.

The normalisation is the marker rule's: lowercase, split on `.`, `_`, `-` and space, drop
parenthesised and bracketed text, then drop the qualifier tokens. A dropped qualifier is
still evidence: `forced` and `commentary` mean the track is not the dialogue, while `sdh`
and `cc` only say how it is set. The vocabulary this module holds is the marker's own,
never a language: a token is resolved through a lookup the language package supplies.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from subsmith.pipeline.types import Stream

# Qualifier words a track's name or file name may carry. They are dropped before the
# language word is read, so `English SDH` resolves to English.
QUALIFIER_TOKENS: tuple[str, ...] = ("sdh", "cc", "forced", "default", "full", "sub", "subs")

# A container spelling to the language tags it could mean, possibly none or several.
MarkerLookup = Callable[[str], Sequence[str]]

_SEPARATORS = re.compile(r"[\s._\-()\[\]{}]+")
_PARENTHESISED = re.compile(r"\([^()]*\)|\[[^\[\]]*\]|\{[^{}]*\}")


def _words(text: str) -> tuple[str, ...]:
    """Every word the marker text carries, lowercased, with the brackets read as breaks."""
    return tuple(word for word in _SEPARATORS.split(text.lower()) if word)


def language_words(text: str) -> tuple[str, ...]:
    """The words a language is read from: bracketed text and qualifiers dropped."""
    cleaned = _PARENTHESISED.sub(" ", text)
    return tuple(word for word in _words(cleaned) if word not in QUALIFIER_TOKENS)


@dataclass(frozen=True, slots=True)
class StreamMarker:
    """What one track's own text says: the language it names and the qualifiers it carries.

    `texts` holds every field the track carries, in the order the language candidates are
    tried, so a qualifier in the title is found even when the language was read from a tag
    element. `element`, `raw`, `token` and `tags` describe the candidate that resolved;
    they are None or empty when the track names no language at all.
    """

    texts: tuple[tuple[str, str], ...] = ()
    element: str | None = None
    raw: str | None = None
    token: str | None = None
    tags: tuple[str, ...] = ()

    def qualifiers(self) -> tuple[str, ...]:
        """The qualifier tokens the track carries, in the rule's own order."""
        found = {word for _, text in self.texts for word in _words(text)}
        return tuple(name for name in QUALIFIER_TOKENS if name in found)

    def carries(self, token: str) -> bool:
        """Whether any field of the track carries this word."""
        return any(token in _words(text) for _, text in self.texts)

    def label_for(self, token: str) -> str:
        """Name the field carrying a word, e.g. `title "Korean (Forced)"`."""
        for element, text in self.texts:
            if token in _words(text):
                return f'{element} "{text}"'
        return ""

    def resolves_to(self, tag: str) -> bool:
        """Whether the marker names this language tag."""
        return tag.strip().lower() in self.tags


def read_stream_marker(stream: Stream, *, tags_for_marker: MarkerLookup) -> StreamMarker:
    """The marker one subtitle track carries, read in the rule's candidate order.

    The IETF tag element comes first, then the `language` element, then the leading
    language word of the title. A candidate the lookup cannot resolve falls through to the
    next one, which is what makes a track tagged `und` with a usable title the case the
    rule exists for.
    """
    texts = tuple(
        (element, text)
        for element, text in (
            ("language-ietf", stream.language_ietf),
            ("language", stream.language),
            ("title", stream.title),
        )
        if text is not None and text.strip()
    )
    for element, text in texts:
        for token in language_words(text):
            tags = tuple(tag.strip().lower() for tag in tags_for_marker(token))
            if tags:
                return StreamMarker(texts=texts, element=element, raw=text, token=token, tags=tags)
    return StreamMarker(texts=texts)


__all__ = [
    "QUALIFIER_TOKENS",
    "MarkerLookup",
    "StreamMarker",
    "language_words",
    "read_stream_marker",
]
