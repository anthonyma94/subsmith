"""OS10.2 and OS10.4: identical text on consecutive frames becomes one held card.

Consecutive means the next sample, not the next sample that happens to carry the text: a
card that disappears for a second and comes back is two cards, so a blinking caption is
not glued into one long one.

A card starts at the time of its first frame. It would end at its last frame, is held to
at least 2200 ms, is never held past 8000 ms, and stops 100 ms before a later card starts
when the two would collide. Cards that start on the same frame are on screen together, so
the collision stop does not apply between them, though each of them still stops before a
card that starts later.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass

from subsmith.languages.attribution import Attribution
from subsmith.onscreen.classify import is_attribution, normalise
from subsmith.onscreen.types import Box, Card, CardKind, FieldError, Fragment

HOLD_MIN_MS = 2200
HOLD_MAX_MS = 8000
COLLISION_GAP_MS = 100


def _index(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FieldError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise FieldError(f"{name} must not be negative, got {value}")
    return value


@dataclass(frozen=True, slots=True)
class FrameRead:
    """One sampled frame and the fragments classification let through."""

    index: int
    time_ms: int
    fragments: tuple[Fragment, ...] = ()

    def __post_init__(self) -> None:
        _index(self.index, "read.index")
        _index(self.time_ms, "read.time_ms")
        if not isinstance(self.fragments, tuple | list):
            raise FieldError("read.fragments must be a sequence of Fragment")
        fragments = tuple(self.fragments)
        for fragment in fragments:
            if not isinstance(fragment, Fragment):
                raise FieldError(
                    f"read.fragments must contain Fragment values, got {type(fragment).__name__}"
                )
        object.__setattr__(self, "fragments", fragments)


@dataclass(slots=True)
class _OpenCard:
    """A card being built: a text, where it first appeared, and where it was last seen."""

    text: str
    confidence: float
    box: Box
    start_ms: int
    first_frame: int
    last_frame: int
    last_ms: int


def _held_end(card: _OpenCard) -> int:
    end_ms = max(card.last_ms, card.start_ms + HOLD_MIN_MS)
    return min(end_ms, card.start_ms + HOLD_MAX_MS)


def group_cards(
    reads: Sequence[FrameRead], attribution: Attribution | None = None
) -> tuple[Card, ...]:
    """Turn per-frame fragments into cards, applying the grouping and hold rules."""
    previous_time = -1
    opened: list[_OpenCard] = []
    active: dict[str, _OpenCard] = {}
    for read in reads:
        if read.time_ms < previous_time:
            raise FieldError(f"frame reads are out of order: {read.time_ms} after {previous_time}")
        previous_time = read.time_ms
        following: dict[str, _OpenCard] = {}
        for fragment in read.fragments:
            key = normalise(fragment.text)
            if not key:
                # Punctuation only: there is no text to put on a card.
                continue
            card = active.get(key)
            if card is None:
                card = _OpenCard(
                    text=fragment.text,
                    confidence=fragment.confidence,
                    box=fragment.box,
                    start_ms=read.time_ms,
                    first_frame=read.index,
                    last_frame=read.index,
                    last_ms=read.time_ms,
                )
                opened.append(card)
            else:
                card.last_frame = read.index
                card.last_ms = read.time_ms
                if fragment.confidence > card.confidence:
                    card.confidence = fragment.confidence
            following[key] = card
        active = following

    ends = [_held_end(card) for card in opened]
    # A card stops before the next card that starts strictly later. Several cards can
    # share a start frame: they are on screen together, so none is clamped against another
    # of the same frame, and all of them stop before a card that starts later.
    starts = sorted({card.start_ms for card in opened})
    for position, card in enumerate(opened):
        later_index = bisect_right(starts, card.start_ms)
        if later_index == len(starts):
            continue
        next_start = starts[later_index]
        if next_start - COLLISION_GAP_MS > card.start_ms:
            ends[position] = min(ends[position], next_start - COLLISION_GAP_MS)

    cards: list[Card] = []
    for card, end_ms in zip(opened, ends, strict=True):
        kind: CardKind = "attribution" if is_attribution(card.text, attribution) else "graphic"
        cards.append(
            Card(
                start_ms=card.start_ms,
                end_ms=end_ms,
                text=card.text,
                confidence=card.confidence,
                box=card.box,
                first_frame=card.first_frame,
                last_frame=card.last_frame,
                kind=kind,
            )
        )
    return tuple(cards)
