"""Repair of flagged lines: re-transcribe the sentence with a longer clip, pick by meaning.

A line the localization check flagged is decoded again from a window that reaches one
voice-activity clip back and one forward (never further; the 30 s encoder read caps it),
in the language the extended window detects, at temperature 0, with the window's hotwords
plus the flag's own term. The candidates (the original and each extension) are then
compared: when they differ, a picker chooses the one more likely to be what was said,
judged by meaning against the scene context and hotwords, not by fluency. A repair is
accepted only when the chosen text differs from the original; otherwise the original
stands and the flag stays in `qa.json`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Protocol

from subsmith.pipeline.concurrency import DecodeGate, decode_section
from subsmith.pipeline.localization import LineFlag
from subsmith.pipeline.types import Segment, Word

# A repair is offered to the picker and sent back to the localizer; a line still flagged
# after this many tries stays flagged as an unfixed meaning defect for the rescue tool.
REPAIR_RETRY_LIMIT = 3


@dataclass(frozen=True, slots=True)
class RepairCandidate:
    """One decode of the flagged line: its text, language, span and where it came from."""

    text: str
    language: str
    start_ms: int
    end_ms: int
    words: tuple[Word, ...] = ()
    origin: str = "original"


@dataclass(frozen=True, slots=True)
class RepairOutcome:
    """What the repair did for one flagged line, recorded in `qa.json`."""

    line_id: int
    chosen: str
    text: str
    reason: str = ""

    def to_dict(self) -> dict[str, object]:
        return {"id": self.line_id, "chosen": self.chosen, "text": self.text}


class Repairer(Protocol):
    """Produces the candidate decodes for one flagged line."""

    def candidates(
        self,
        segment: Segment,
        *,
        hotwords: Sequence[str],
        flag: LineFlag,
    ) -> Sequence[RepairCandidate]:
        """The original plus one candidate per extended window, in that order."""
        ...


class MeaningPicker(Protocol):
    """Chooses among candidate transcripts of one line by meaning, not fluency."""

    def pick(
        self,
        segment: Segment,
        candidates: Sequence[RepairCandidate],
        *,
        context: str = "",
        hotwords: Sequence[str] = (),
    ) -> int | None:
        """The index of the chosen candidate, or None when nothing differs."""
        ...


def repair_flagged(
    segment: Segment,
    *,
    flag: LineFlag,
    repairer: Repairer,
    picker: MeaningPicker | None,
    context: str = "",
    hotwords: Sequence[str] = (),
    decode_gate: DecodeGate | None = None,
) -> tuple[Segment, RepairOutcome | None]:
    """Try to repair one flagged line; return the segment to keep and the outcome.

    With no differing candidate the original stands and the outcome is None (nothing
    changed). With differing candidates and a picker, the picker's choice is accepted only
    if it differs from the original text. With differing candidates and no picker, the
    original stands too: a repair without a meaning check is not accepted. `decode_gate`
    serialises the candidate decodes on the shared model while another line's gateway
    calls overlap.
    """
    try:
        with decode_section(decode_gate):
            candidates = tuple(repairer.candidates(segment, hotwords=hotwords, flag=flag))
    except Exception:
        return segment, None
    if not candidates:
        return segment, None
    distinct = {candidate.text.strip() for candidate in candidates}
    if len(distinct) <= 1:
        return segment, None
    if picker is None:
        return segment, None
    try:
        chosen = picker.pick(segment, candidates, context=context, hotwords=hotwords)
    except Exception:
        return segment, None
    if chosen is None or chosen < 0 or chosen >= len(candidates):
        return segment, None
    candidate = candidates[chosen]
    if candidate.text.strip() == segment.text.strip():
        return segment, None
    repaired = replace(
        segment,
        text=candidate.text,
        words=words_within(candidate.words, segment.start_ms, segment.end_ms),
        language=candidate.language or segment.language,
    )
    return repaired, RepairOutcome(
        line_id=segment.id,
        chosen=candidate.origin,
        text=candidate.text,
        reason=flag.reason,
    )


def words_within(words: Sequence[Word], start_ms: int, end_ms: int) -> tuple[Word, ...]:
    """The candidate's words that fall inside the line's span, clamped to it.

    A repaired candidate was decoded from a longer window, so its word times reach past
    the flagged line. Words outside the span are dropped (they belong to neighbouring
    lines) and a word that straddles an edge is clamped; the line keeps its own span.
    """
    out: list[Word] = []
    for word in words:
        if word.end_ms <= start_ms or word.start_ms >= end_ms:
            continue
        a = max(start_ms, word.start_ms)
        b = min(end_ms, word.end_ms)
        if b <= a:
            continue
        out.append(Word(text=word.text, start_ms=a, end_ms=b))
    return tuple(out)


__all__ = [
    "REPAIR_RETRY_LIMIT",
    "MeaningPicker",
    "RepairCandidate",
    "RepairOutcome",
    "Repairer",
    "repair_flagged",
    "words_within",
]
