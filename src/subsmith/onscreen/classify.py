"""OS10.3: a fragment that repeats what the recogniser heard is not a card.

Case, spaces and punctuation are dropped on both sides before comparing, because OCR and
speech recognition disagree about exactly those and almost never about the words. A
fragment equal to the speech heard in the same second is a dialogue caption and is
discarded: speech recognition already carries that text. A fragment whose words merely appear inside
a longer segment is on-screen content of its own, so it stays.

Attribution is the other side of the same question (OS10.9): a card that credits someone.
What counts as a credit is language data, so the rule comes from the source profile and
this module holds no vocabulary of its own.
"""

import re
from collections.abc import Sequence

from subsmith.languages.attribution import Attribution
from subsmith.onscreen.types import Fragment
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


def is_attribution(text: str, rules: Attribution | None) -> bool:
    """True when the card opens with a credit label from the source profile (OS10.9).

    A source language with no attribution rule has no credits to set aside, so every card
    is content. The rule itself, and the vocabulary behind it, lives with the profile.
    """
    return rules is not None and rules.check_attribution(text)
