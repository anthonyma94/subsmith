"""OS10.3: a fragment that repeats what the recogniser heard is not a card.

Case, spaces and punctuation are dropped on both sides before comparing, because OCR and
speech recognition disagree about exactly those and almost never about the words. A
fragment equal to the speech heard in the same second is a dialogue caption and is
discarded: speech recognition already carries that text. A fragment whose words merely appear inside
a longer segment is on-screen content of its own, so it stays.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from subsmith.onscreen.types import ATTRIBUTION_WORDS, Fragment
from subsmith.pipeline.types import Segment

# The window a fragment is judged against: the second it was sampled in.
SAMPLE_WINDOW_MS = 1000

# One character is not evidence of a caption; a two-character fragment can be.
MIN_MATCH_CHARS = 2

# `\W` keeps Hangul, Latin and digits and drops punctuation; `_` is a word character in
# the regex engine but punctuation in a caption.
_NON_WORD = re.compile(r"[\W_]+", re.UNICODE)

# Bullets, dashes, quotes and spaces a real card carries before its first word.
_DECORATION = re.compile(r"^[\W_]+", re.UNICODE)


def _credit_word(word: str) -> str:
    """A credit word as a regex: Latin labels take a plural `s` (`Photos:`), Korean none."""
    return re.escape(word) + ("s?" if word.isascii() else "")


_CREDIT = "|".join(_credit_word(word) for word in sorted(ATTRIBUTION_WORDS, key=len, reverse=True))

# One credit label is up to three credit words in sequence, so `Photo Credit`,
# `Image Source`, `자료 출처` and the Korean compound `사진제공` are a single label.
_LABEL = re.compile(rf"(?:{_CREDIT})(?:\s*(?:{_CREDIT})){{0,2}}", re.IGNORECASE)

# A label marks a credit only when the credited party follows it: after a separator,
# after `by`, or at the end of the card. A word inside a longer caption ("Resource
# Center", "Photo Zone") is not a credit. The fullwidth colon is escaped so the linter
# does not read it as a typo.
_SEPARATOR = re.compile(r"^\s*(?:[:\uff1a-]|by\b)", re.IGNORECASE)

# Korean credit lines often write no colon at all (`출처 MBC 뉴스`), so a label ending in
# one of these credit nouns also counts when the credited party follows a space. A card
# that merely opens with a qualifier (`영상 통화 중`, `사진 잘 찍었네`) is still a caption.
_SPACE_SEPARATED_LABELS: tuple[str, ...] = ("출처", "제공")


def normalise(text: str) -> str:
    """Case, spaces and punctuation removed; the words and their order kept."""
    return _NON_WORD.sub("", text).casefold()


def speech_in_second(
    segments: Sequence[Segment],
    sample_ms: int,
    *,
    window_ms: int = SAMPLE_WINDOW_MS,
) -> tuple[str, ...]:
    """The normalised text the recogniser heard in `[sample_ms, sample_ms + window_ms)`."""
    end_ms = sample_ms + window_ms
    heard = (
        normalise(segment.text)
        for segment in segments
        if segment.start_ms < end_ms and segment.end_ms > sample_ms
    )
    return tuple(text for text in heard if text)


def is_dialogue_caption(
    fragment: Fragment,
    segments: Sequence[Segment],
    sample_ms: int,
) -> bool:
    """True when `fragment` repeats speech from the second it was sampled in.

    Equality after normalisation, not containment: a nameplate `Kim` is not the caption of
    a segment saying `Kim arrived at the station.`. A caption line the recogniser split
    into two segments still matches, because the segments of the second are joined and
    compared as one string as well.
    """
    needle = normalise(fragment.text)
    if len(needle) < MIN_MATCH_CHARS:
        return False
    heard = speech_in_second(segments, sample_ms)
    if needle in heard:
        return True
    return len(heard) > 1 and needle == "".join(heard)


def is_attribution(text: str) -> bool:
    """True when the card opens with a credit label, not when it merely contains one.

    `Resource Center` and `Photo Zone` are graphics: after the label the card must go on
    with a separator, `by`, the end of the card, or, for a Korean credit noun such as
    `출처`, the credited party after a space. A chain of credit words (`Photo Credit:`,
    `Image Source:`) and leading decoration (`• `) are part of the label, because real
    cards carry both.
    """
    card = _DECORATION.sub("", text)
    label = _LABEL.match(card)
    if label is None:
        return False
    rest = card[label.end() :]
    if not rest.strip() or _SEPARATOR.match(rest):
        return True
    return rest[0].isspace() and label.group().endswith(_SPACE_SEPARATED_LABELS)
