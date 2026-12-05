"""OS10.3: a fragment that repeats what the recogniser heard is not a card.

Case, spaces and punctuation are dropped on both sides before comparing, because OCR and
speech recognition disagree about exactly those and almost never about the words. A
fragment that lands inside the speech heard in the same second is a dialogue caption and
is discarded: lane 02 already carries that text. Everything else is on-screen content.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from subsmith.onscreen.types import ATTRIBUTION_MARKERS, Fragment
from subsmith.pipeline.types import Segment

# The window a fragment is judged against: the second it was sampled in.
SAMPLE_WINDOW_MS = 1000

# One character is not evidence of a caption; a two-character fragment can be.
MIN_MATCH_CHARS = 2

# `\W` keeps Hangul, Latin and digits and drops punctuation; `_` is a word character in
# the regex engine but punctuation in a caption.
_NON_WORD = re.compile(r"[\W_]+", re.UNICODE)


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
    """True when `fragment` only repeats speech from the second it was sampled in.

    A caption line that the recogniser split into two segments still matches, because the
    segments of the second are joined and searched as one string as well.
    """
    needle = normalise(fragment.text)
    if len(needle) < MIN_MATCH_CHARS:
        return False
    heard = speech_in_second(segments, sample_ms)
    if any(needle in text for text in heard):
        return True
    return len(heard) > 1 and needle in "".join(heard)


def is_attribution(text: str) -> bool:
    """True for a credit line: `출처`, `Source`, `Credit`, `Photo`, `Video:` (OS10.9)."""
    folded = text.casefold()
    return any(marker.casefold() in folded for marker in ATTRIBUTION_MARKERS)
