"""Fit: translated text plus word times becomes cues a person can read.

The fit stage is pure. It takes segments (word times from recognition), a map of translated
text, and one `CuePolicy`; it returns final cues plus the log of every decision. Nothing
here knows a language, reads a file, starts a process or looks at a clock.

Order of work, per the design: a cue that already fits is kept; otherwise split inside a
real pause, extend into following silence, condense through the injected hook, and only
then trim the text. Every one of those decisions is recorded as an `Adjustment` with the
cue id, because a silent truncation is the failure this project exists to prevent.

FT5.1  no two cues overlap and every cue has end_ms > start_ms
FT5.2  every cue is inside the profile's line budget, or carries a logged trim
FT5.3  a merge takes the earliest contained word start and latest contained word end
FT5.4  an untouched cue stays within 200 ms of its first and last word
FT5.7  the display offset is never applied here; it belongs to the writer
FT5.10 a cue holding two speakers is one line per speaker, later lines marked `» `
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace

from subsmith.pipeline.types import (
    MAX_DIALOGUE_LINES,
    Adjustment,
    AdjustmentKind,
    Cue,
    FieldError,
    Segment,
    Word,
)

# A condense request for exactly one cue: the current text and the policy it must meet.
# The hook owns context, glossary and the network; this stage only judges the answer.
CondenseHook = Callable[[str, "CuePolicy"], str | None]

# Characters that end a clause in the target text. Punctuation is not a language rule:
# every script the pipeline can emit uses at least one of these marks.
CLAUSE_MARKS = ",;:.!?…"

# A number as it is written in the text: 42, 1,000, 3.14. A condense may not lose one.
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")

# The turn marker (FT5.10). Two characters, counted inside the line's own budget.
DIALOGUE_PREFIX = "» "


class FitError(ValueError):
    """The fit stage cannot turn this input into a valid cue."""


@dataclass(frozen=True, slots=True)
class CuePolicy:
    """The target language profile's cue policy, as data.

    Nothing in this module supplies a language's numbers: a profile loads the four values
    from its own file. The line count is not here: two dialogue lines is a screen rule the
    whole app shares (FT5.9), so it comes from `types.MAX_DIALOGUE_LINES`.
    `split_gap_ms` and `extend_gap_ms` are timing rules rather than language rules, so they
    carry the design's numbers as defaults.
    """

    max_chars_per_line: int
    max_cps: float
    min_duration_ms: int
    max_duration_ms: int
    split_gap_ms: int = 120
    extend_gap_ms: int = 40

    def __post_init__(self) -> None:
        for name in (
            "max_chars_per_line",
            "min_duration_ms",
            "max_duration_ms",
            "split_gap_ms",
            "extend_gap_ms",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise FieldError(f"cue policy {name} must be a positive int, got {value!r}")
        if (
            isinstance(self.max_cps, bool)
            or not isinstance(self.max_cps, int | float)
            or self.max_cps <= 0
        ):
            raise FieldError(f"cue policy max_cps must be positive, got {self.max_cps!r}")
        if self.min_duration_ms > self.max_duration_ms:
            raise FieldError(
                f"cue policy min_duration_ms {self.min_duration_ms} is longer than"
                f" max_duration_ms {self.max_duration_ms}"
            )


@dataclass(frozen=True, slots=True)
class CueTurn:
    """One speaker's turn inside a cue: who said it and what they said.

    A turn is the unit the `»` prefix marks (FT5.10). A `None` speaker means the turn
    identity is unknown, which is a normal input: it joins its neighbour instead of
    starting a marked line.
    """

    text: str
    speaker: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise FieldError("cue turn text must be a non-blank str")
        if self.speaker is not None:
            if not isinstance(self.speaker, str):
                raise FieldError(
                    f"cue turn speaker must be a str, got {type(self.speaker).__name__}"
                )
            if not self.speaker.strip():
                raise FieldError("cue turn speaker must not be blank")
        object.__setattr__(self, "text", " ".join(self.text.split()))


def _coalesce_turns(turns: Sequence[CueTurn]) -> tuple[CueTurn, ...]:
    """Join neighbouring turns that do not mark a speaker change.

    Two turns stay separate only when both name a speaker and the names differ. A missing
    speaker therefore never creates a boundary, which is how a segment without a turn
    identity keeps today's single-block behaviour and never gains a `»` prefix.
    """
    merged: list[CueTurn] = []
    for turn in turns:
        if merged:
            previous = merged[-1]
            if previous.speaker is None or turn.speaker is None or previous.speaker == turn.speaker:
                merged[-1] = CueTurn(text=f"{previous.text} {turn.text}", speaker=previous.speaker)
                continue
        merged.append(turn)
    return tuple(merged)


@dataclass(frozen=True, slots=True)
class CueDraft:
    """A cue while it is being fitted: its turns, their words, and one span.

    `text` is the turns joined by a single space, kept as the single normalized line the
    fit chain measures and rewrites. `turns` carries the speaker identity each display
    line comes from; when it holds more than one entry, finalization renders one line per
    turn and marks every line after the first with `» ` (FT5.10). `start_ms` and `end_ms`
    may reach past the first and last word: that is what extending into silence is, and
    the adjustment says so.
    """

    id: int
    start_ms: int
    end_ms: int
    text: str
    words: tuple[Word, ...]
    adjustments: tuple[Adjustment, ...] = ()
    speaker: str | None = None
    turns: tuple[CueTurn, ...] = ()

    def __post_init__(self) -> None:
        for name in ("id", "start_ms", "end_ms"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise FieldError(f"cue draft {name} must be a non-negative int, got {value!r}")
        if self.end_ms <= self.start_ms:
            raise FieldError(
                f"cue draft {self.id} ends at {self.end_ms}, not after its start {self.start_ms}"
            )
        if not isinstance(self.text, str) or not self.text.strip():
            raise FieldError(f"cue draft {self.id} has no text")
        if self.speaker is not None and (
            not isinstance(self.speaker, str) or not self.speaker.strip()
        ):
            raise FieldError(f"cue draft {self.id} has a blank speaker")
        words = tuple(self.words)
        if not words:
            raise FieldError(f"cue draft {self.id} has no word times")
        for item in words:
            if not isinstance(item, Word):
                raise FieldError(
                    f"cue draft {self.id} words must be Word values, got {type(item).__name__}"
                )
        for earlier, later in itertools.pairwise(words):
            if later.start_ms < earlier.start_ms:
                raise FieldError(f"cue draft {self.id} has words out of order")
        object.__setattr__(self, "words", words)
        adjustments = tuple(self.adjustments)
        for adjustment in adjustments:
            if not isinstance(adjustment, Adjustment):
                raise FieldError(
                    f"cue draft {self.id} adjustments must be Adjustment values,"
                    f" got {type(adjustment).__name__}"
                )
        object.__setattr__(self, "adjustments", adjustments)
        turns = tuple(self.turns)
        if turns:
            for turn in turns:
                if not isinstance(turn, CueTurn):
                    raise FieldError(
                        f"cue draft {self.id} turns must be CueTurn values,"
                        f" got {type(turn).__name__}"
                    )
            if turns[0].speaker != self.speaker:
                raise FieldError(
                    f"cue draft {self.id} speaker {self.speaker!r} does not match its"
                    f" first turn {turns[0].speaker!r}"
                )
            joined = " ".join(turn.text for turn in turns)
            if joined != normalize_text(self.text):
                raise FieldError(f"cue draft {self.id} text does not match its turns")
            turns = _coalesce_turns(turns)
        else:
            turns = (CueTurn(text=self.text, speaker=self.speaker),)
        object.__setattr__(self, "turns", turns)

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


@dataclass(frozen=True, slots=True)
class FitResult:
    """The stage's whole answer: final cues and the decisions that shaped them.

    `adjustments` repeats what each cue already carries, flattened in time order, because
    `cues.json` and the QA report both want the whole log without walking the cues.
    """

    cues: tuple[Cue, ...]
    adjustments: tuple[Adjustment, ...]

    def __post_init__(self) -> None:
        for name in ("cues", "adjustments"):
            value = tuple(getattr(self, name))
            object.__setattr__(self, name, value)


# --- text and line shape --------------------------------------------------------------


def normalize_text(text: str) -> str:
    """One line, single spaces, no leading or trailing blank."""
    return " ".join(text.split())


# The output rule (AGENTS.md): English subtitles carry no em-dash and no en-dash. The
# target profile asks the model to obey and this replaces what gets through anyway: the em
# dash, the en dash, the horizontal bar, and the ASCII double hyphen used for the same job.
DASHES = re.compile(r"\s*(?:[\u2014\u2013\u2015]+|-{2,})\s*")


def replace_dashes(text: str) -> str:
    """Replace every dash the output rule forbids with a comma, then normalize.

    The recognition path relies on the profile prompt alone; this path needs the guarantee
    because a per-cue translation can fail and fall back to the track's own text, which may
    carry the dash convention of the source language.

    The comma is inserted only where text stands on both sides of the dash. A dash at
    either edge is dropped instead, so a line that opens with one is delivered as
    `that is what I said` rather than `, that is what I said`, and a text that is nothing
    but dashes reduces to an empty string, which the shaping pass treats as undeliverable.
    """
    pieces: list[str] = []
    cursor = 0
    for match in DASHES.finditer(text):
        before = text[cursor : match.start()]
        after = text[match.end() :]
        pieces.append(before)
        if before.strip() and after.strip():
            pieces.append(", ")
        cursor = match.end()
    pieces.append(text[cursor:])
    return normalize_text("".join(pieces))


def wrap_text_width(text: str, width: int) -> tuple[str, ...]:
    """Greedy word wrap at an explicit width; a token wider than a line is cut at it."""
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise FitError(f"a line width must be a positive int, got {width!r}")
    normalized = normalize_text(text)
    if not normalized:
        raise FitError("cannot wrap blank text")
    lines: list[str] = []
    current = ""
    for token in normalized.split(" "):
        while len(token) > width:
            if current:
                lines.append(current)
                current = ""
            lines.append(token[:width])
            token = token[width:]
        if not token:
            continue
        candidate = token if not current else f"{current} {token}"
        if len(candidate) <= width:
            current = candidate
        else:
            lines.append(current)
            current = token
    if current:
        lines.append(current)
    return tuple(lines)


def wrap_text(text: str, policy: CuePolicy) -> tuple[str, ...]:
    """Greedy word wrap at the profile width; a token wider than a line is cut at it.

    Cutting a token is the only language-neutral answer to a script without spaces between
    words; it never happens to a token that fits, and the trim that follows a failed fit is
    the operation that is logged.
    """
    return wrap_text_width(text, policy.max_chars_per_line)


def wrap_turns(turns: Sequence[CueTurn], policy: CuePolicy) -> tuple[str, ...]:
    """The display lines for a cue's turns, prefixing every line after the first.

    The marker `» ` is two characters and counts inside the profile width, so a marked
    turn wraps at `max_chars_per_line - 2` (FT5.10). One turn is the ordinary block and
    gets no marker; a missing speaker never marks a line.
    """
    ordered = tuple(turns)
    if not ordered:
        raise FitError("cannot wrap a cue without a turn")
    if len(ordered) == 1:
        return wrap_text(ordered[0].text, policy)
    lines: list[str] = []
    for position, turn in enumerate(ordered):
        previous = ordered[position - 1] if position else None
        marked = (
            previous is not None
            and previous.speaker is not None
            and turn.speaker is not None
            and previous.speaker != turn.speaker
        )
        prefix = DIALOGUE_PREFIX if marked else ""
        width = policy.max_chars_per_line - len(prefix)
        if width < 1:
            raise FitError(
                f"the {prefix!r} marker leaves no room on a"
                f" {policy.max_chars_per_line} character line"
            )
        lines.extend(f"{prefix}{line}" for line in wrap_text_width(turn.text, width))
    return tuple(lines)


def characters_per_second(text: str, duration_ms: int) -> float:
    """Visible characters over the cue's own span, in characters per second."""
    if duration_ms <= 0:
        return math.inf
    return len(normalize_text(text)) * 1000.0 / duration_ms


def line_shape_ok(text: str, policy: CuePolicy) -> bool:
    """True when the wrapped text stays inside the screen's dialogue budget."""
    return len(wrap_text(text, policy)) <= MAX_DIALOGUE_LINES


def text_fits(text: str, duration_ms: int, policy: CuePolicy) -> bool:
    """The text half of a fit: line budget and reading speed, no timing decisions."""
    return (
        line_shape_ok(text, policy) and characters_per_second(text, duration_ms) <= policy.max_cps
    )


def _turns_fit(turns: Sequence[CueTurn], text: str, duration_ms: int, policy: CuePolicy) -> bool:
    """The text half of a fit, counting the turn markers inside each line (FT5.10)."""
    if duration_ms <= 0 or characters_per_second(text, duration_ms) > policy.max_cps:
        return False
    try:
        lines = wrap_turns(turns, policy)
    except FitError:
        return False
    return len(lines) <= MAX_DIALOGUE_LINES


def _fits(item: CueDraft, policy: CuePolicy) -> bool:
    """A cue is done when its text fits its span and the span is not past the maximum."""
    return item.duration_ms <= policy.max_duration_ms and _turns_fit(
        item.turns, item.text, item.duration_ms, policy
    )


def _duration_for_cps(text: str, policy: CuePolicy) -> int:
    """The shortest span at which the text reads no faster than the profile allows."""
    return math.ceil(len(normalize_text(text)) * 1000.0 / policy.max_cps)


# --- building -------------------------------------------------------------------------


def build_drafts(
    segments: Sequence[Segment], translations: Mapping[int, str]
) -> tuple[CueDraft, ...]:
    """Pair each segment's translation with its word times, in time order.

    A missing or blank translation falls back to the segment's source text (XL4.6); the
    cue is still made, and the QA report can tell from the text which ones were not
    translated. A segment without words is refused, because a cue edge that does not come
    from a word is the drift FT5.4 measures.

    Overlapping source spans are resolved by moving only the earlier cue's end. If that
    would leave it no time at all, the two are merged, which keeps both texts and the
    outer edges of the pair.
    """
    ordered = sorted(
        segments,
        key=lambda segment: (
            segment.words[0].start_ms if segment.words else segment.start_ms,
            segment.id,
        ),
    )
    ids: set[int] = set()
    drafts: list[CueDraft] = []
    for segment in ordered:
        if segment.id in ids:
            raise FitError(f"segment id {segment.id} appears more than once")
        ids.add(segment.id)
        if not segment.words:
            raise FitError(f"segment {segment.id} has no word times; cue edges come from words")
        text = normalize_text(str(translations.get(segment.id, ""))) or normalize_text(segment.text)
        if not text:
            raise FitError(f"segment {segment.id} has no text to show")
        drafts.append(
            CueDraft(
                id=segment.id,
                start_ms=segment.words[0].start_ms,
                end_ms=segment.words[-1].end_ms,
                text=text,
                words=segment.words,
                speaker=segment.speaker,
            )
        )
    return _resolve_overlaps(drafts)


def _resolve_overlaps(drafts: Sequence[CueDraft]) -> tuple[CueDraft, ...]:
    resolved: list[CueDraft] = []
    for item in drafts:
        if not resolved:
            resolved.append(item)
            continue
        previous = resolved[-1]
        if item.start_ms >= previous.end_ms:
            resolved.append(item)
            continue
        if item.start_ms <= previous.start_ms:
            if not can_merge(previous, item):
                raise FitError(
                    f"cues {previous.id} and {item.id} overlap at their starts and would"
                    " need more than two speaker lines to merge"
                )
            resolved[-1] = merge(previous, item)
            continue
        limit = item.start_ms
        clamped = replace(
            previous,
            end_ms=limit,
            adjustments=(
                *previous.adjustments,
                Adjustment(
                    kind="trim",
                    cue_id=previous.id,
                    detail=f"end {previous.end_ms} -> {limit} ms to clear the next cue",
                ),
            ),
        )
        resolved[-1] = clamped
        resolved.append(item)
    return tuple(resolved)


def _with_adjustment(item: CueDraft, kind: AdjustmentKind, detail: str) -> CueDraft:
    return replace(
        item,
        adjustments=(
            *item.adjustments,
            Adjustment(kind=kind, cue_id=item.id, detail=detail),
        ),
    )


# --- merge ----------------------------------------------------------------------------


def can_merge(left: CueDraft, right: CueDraft) -> bool:
    """True when the pair still fits the two-line dialogue budget (FT5.10)."""
    return len(_coalesce_turns(left.turns + right.turns)) <= 2


def merge(left: CueDraft, right: CueDraft) -> CueDraft:
    """Join two neighbouring cues, taking the outer word edges (FT5.3).

    The surviving id is the earlier cue's, so every adjustment the pair carried keeps
    pointing at a cue that still exists. The new merge decision is logged last. Turns of
    the same speaker coalesce; two speakers stay two turns and will render as two marked
    lines. A third turn is refused instead of growing a third line: two lines is the
    dialogue ceiling, so the caller keeps the pair split (FT5.10).
    """
    if right.start_ms < left.start_ms:
        raise FitError(f"merge needs the earlier cue first: {right.id} starts before {left.id}")
    turns = _coalesce_turns(left.turns + right.turns)
    if len(turns) > 2:
        raise FitError(
            f"cue {left.id} would hold {len(turns)} speaker turns; the dialogue budget is two lines"
        )
    words = left.words + right.words
    start_ms = min(item.start_ms for item in words)
    end_ms = max(item.end_ms for item in words)
    carried = tuple(replace(adjustment, cue_id=left.id) for adjustment in right.adjustments)
    detail = f"joined {len(normalize_text(right.text))} chars from cue {right.id}"
    return CueDraft(
        id=left.id,
        start_ms=start_ms,
        end_ms=end_ms,
        text=normalize_text(" ".join(turn.text for turn in turns)),
        words=words,
        adjustments=(
            *left.adjustments,
            *carried,
            Adjustment(kind="merge", cue_id=left.id, detail=detail),
        ),
        speaker=left.speaker,
        turns=turns,
    )


# --- split ----------------------------------------------------------------------------


def _boundaries(text: str, share: float) -> tuple[int, ...]:
    """Every place this text may be cut, best first.

    Clause marks come before plain word boundaries; within a group the one nearest the
    proportional point comes first. The split plan then tries them in order, so a clause
    that would not fit loses to a word boundary that does.
    """
    target = round(len(text) * share)
    marks = [
        index + 1
        for index, character in enumerate(text)
        if character in CLAUSE_MARKS and 0 < index + 1 < len(text)
    ]
    spaces = [index for index, character in enumerate(text) if character.isspace()]
    ordered: list[int] = []
    for group in (marks, spaces):
        usable = [
            index
            for index in group
            if 0 < index < len(text) and text[:index].strip() and text[index:].strip()
        ]
        ordered.extend(sorted(usable, key=lambda index: (abs(index - target), index)))
    return tuple(dict.fromkeys(ordered))


def split_candidates(item: CueDraft, policy: CuePolicy) -> tuple[tuple[int, int], ...]:
    """Every (word index, text boundary) where this cue could be divided.

    In word order, so the leftmost usable pause wins. Within one pause the boundary
    nearest the proportional point comes first. A gap shorter than the profile's minimum is
    not a pause, and a half shorter than the minimum duration is not a cue; both are
    filtered here.
    """
    candidates: list[tuple[int, int]] = []
    for index in range(1, len(item.words)):
        gap_ms = item.words[index].start_ms - item.words[index - 1].end_ms
        if gap_ms < policy.split_gap_ms:
            continue
        left_duration = item.words[index - 1].end_ms - item.words[0].start_ms
        right_duration = item.words[-1].end_ms - item.words[index].start_ms
        if left_duration < policy.min_duration_ms or right_duration < policy.min_duration_ms:
            continue
        for boundary in _boundaries(item.text, index / len(item.words)):
            candidates.append((index, boundary))
    return tuple(candidates)


def _slice_turns(
    turns: Sequence[CueTurn], cut: int
) -> tuple[tuple[CueTurn, ...], tuple[CueTurn, ...]]:
    """Divide turns at a character offset, keeping each side's speaker identities."""
    left: list[CueTurn] = []
    right: list[CueTurn] = []
    offset = 0
    for turn in turns:
        start = offset
        end = offset + len(turn.text)
        offset = end + 1
        if end <= cut:
            left.append(turn)
        elif start >= cut:
            right.append(turn)
        else:
            head = normalize_text(turn.text[: cut - start])
            tail = normalize_text(turn.text[cut - start :])
            if head:
                left.append(CueTurn(text=head, speaker=turn.speaker))
            if tail:
                right.append(CueTurn(text=tail, speaker=turn.speaker))
    return _coalesce_turns(left), _coalesce_turns(right)


def split(
    item: CueDraft, index: int, *, right_id: int, boundary: int | None = None
) -> tuple[CueDraft, CueDraft]:
    """Divide a cue at a word boundary inside a pause.

    The left half keeps the id and the adjustment log; the right half is a new cue with a
    fresh id. The text is cut at `boundary` (or the nearest clause or word boundary when
    none is given) and both times come from the words each half covers. Each half keeps
    only the turns that survive on its side of the cut (FT5.10).
    """
    if not 1 <= index < len(item.words):
        raise FitError(f"cue {item.id} cannot be split at word {index} of {len(item.words)}")
    if right_id == item.id:
        raise FitError(f"cue {item.id} needs a new id for its right half")
    if boundary is None:
        boundaries = _boundaries(item.text, index / len(item.words))
        if not boundaries:
            raise FitError(f"cue {item.id} has no boundary to split at")
        cut = boundaries[0]
    else:
        cut = boundary
    if not 0 < cut < len(item.text):
        raise FitError(f"cue {item.id} has no boundary to split at")
    left_text = normalize_text(item.text[:cut])
    right_text = normalize_text(item.text[cut:])
    if not left_text or not right_text:
        raise FitError(f"cue {item.id} would lose text in a split at {cut}")
    left_turns, right_turns = _slice_turns(item.turns, cut)
    if not left_turns or not right_turns:
        raise FitError(f"cue {item.id} would lose a speaker in a split at {cut}")
    left_words = item.words[:index]
    right_words = item.words[index:]
    gap_ms = right_words[0].start_ms - left_words[-1].end_ms
    left = replace(
        item,
        end_ms=left_words[-1].end_ms,
        text=left_text,
        words=left_words,
        speaker=left_turns[0].speaker,
        turns=left_turns,
        adjustments=(
            *item.adjustments,
            Adjustment(
                kind="split",
                cue_id=item.id,
                detail=f"split after word {index} of {len(item.words)}, {gap_ms} ms pause",
            ),
        ),
    )
    right = CueDraft(
        id=right_id,
        start_ms=right_words[0].start_ms,
        end_ms=right_words[-1].end_ms,
        text=right_text,
        words=right_words,
        speaker=right_turns[0].speaker,
        turns=right_turns,
    )
    return left, right


def split_at_turns(item: CueDraft, index: int, *, right_id: int) -> tuple[CueDraft, CueDraft]:
    """Split a multi-turn draft before turn `index`, because a third line cannot exist.

    A cue holds at most two speaker turns (two dialogue lines). The word index is taken at
    the same proportional place the clause splitter uses, since translated text and source
    word times are not character-aligned.
    """
    if not 1 <= index < len(item.turns):
        raise FitError(f"cue {item.id} cannot be split at turn {index} of {len(item.turns)}")
    cut = sum(len(turn.text) + 1 for turn in item.turns[:index])
    if not 0 < cut < len(item.text):
        raise FitError(f"cue {item.id} has no turn boundary to split at")
    word_index = round(len(item.words) * cut / len(item.text))
    word_index = max(1, min(len(item.words) - 1, word_index))
    return split(item, word_index, right_id=right_id, boundary=cut)


def _split_plan(item: CueDraft, policy: CuePolicy) -> tuple[int, int] | None:
    """The first split whose two halves would each fit on their own.

    A split that hands the next step an overflowing half is not a fit; the chain moves on
    to extending, condensing and trimming instead.
    """
    for index, boundary in split_candidates(item, policy):
        left_text = normalize_text(item.text[:boundary])
        right_text = normalize_text(item.text[boundary:])
        if not left_text or not right_text:
            continue
        left_duration = item.words[index - 1].end_ms - item.words[0].start_ms
        right_duration = item.words[-1].end_ms - item.words[index].start_ms
        if text_fits(left_text, left_duration, policy) and text_fits(
            right_text, right_duration, policy
        ):
            return index, boundary
    return None


# --- extend ---------------------------------------------------------------------------


def extend(
    item: CueDraft,
    *,
    next_start_ms: int | None,
    policy: CuePolicy,
    target_duration_ms: int | None = None,
) -> CueDraft:
    """Grow the end into following silence, never moving the start.

    The target is the profile minimum unless the caller needs a longer span to slow the
    reading speed. The growth stops one `extend_gap_ms` before the next cue and at the
    profile maximum, and it never shortens a cue that already ends later.
    """
    target = policy.min_duration_ms if target_duration_ms is None else target_duration_ms
    desired_end = max(item.end_ms, item.start_ms + target)
    cap = item.start_ms + policy.max_duration_ms
    if next_start_ms is not None:
        cap = min(cap, next_start_ms - policy.extend_gap_ms)
    new_end = min(desired_end, cap)
    if new_end <= item.end_ms:
        return item
    return _with_adjustment(
        replace(item, end_ms=new_end),
        "extend",
        f"end {item.end_ms} -> {new_end} ms into silence",
    )


def _extend_for_fit(item: CueDraft, policy: CuePolicy, next_start_ms: int | None) -> CueDraft:
    """Extend only as far as this cue actually needs, minimum duration or reading speed."""
    target = max(policy.min_duration_ms, _duration_for_cps(item.text, policy))
    return extend(item, next_start_ms=next_start_ms, policy=policy, target_duration_ms=target)


# --- condense -------------------------------------------------------------------------


def _keeps_numbers(before: str, after: str) -> bool:
    return all(match.group(0) in after for match in NUMBER.finditer(before))


def _keeps_terms(before: str, after: str, glossary: Sequence[str]) -> bool:
    lowered_before = before.casefold()
    lowered_after = after.casefold()
    return all(
        term.casefold() not in lowered_before or term.casefold() in lowered_after
        for term in glossary
    )


def condense(
    item: CueDraft, replacement: str | None, *, glossary: Sequence[str] = ()
) -> CueDraft | None:
    """Accept a one-cue condense only when it is shorter and keeps every number and term.

    `None` is the rejection: the chain keeps the previous candidate and moves on. The
    times are untouched, because a condense rewrites text and never timing.
    """
    if replacement is None:
        return None
    if len(item.turns) > 1:
        # A condense rewrites the whole text; keeping two speaker lines through that is
        # guesswork, so a two-turn cue is split instead of silently collapsing its turns.
        return None
    candidate = normalize_text(replacement)
    if not candidate or candidate == item.text:
        return None
    if len(candidate) >= len(item.text):
        return None
    if not _keeps_numbers(item.text, candidate):
        return None
    if not _keeps_terms(item.text, candidate, glossary):
        return None
    return _with_adjustment(
        replace(
            item,
            text=candidate,
            turns=(CueTurn(text=candidate, speaker=item.speaker),),
        ),
        "condense",
        f"{len(item.text)} -> {len(candidate)} chars",
    )


# --- trim -----------------------------------------------------------------------------


def _hard_trim(text: str, policy: CuePolicy, duration_ms: int) -> str:
    """Cut inside the last remaining token when dropping words cannot make it fit."""
    characters = max(1, math.floor(policy.max_cps * duration_ms / 1000.0))
    capacity = MAX_DIALOGUE_LINES * policy.max_chars_per_line
    return normalize_text(text[: min(characters, capacity)])


def _turns_prefix(turns: Sequence[CueTurn], length: int) -> tuple[CueTurn, ...]:
    """The turns that survive when the joined text is cut to `length` characters."""
    kept: list[CueTurn] = []
    offset = 0
    for turn in turns:
        start = offset
        end = offset + len(turn.text)
        offset = end + 1
        if start >= length:
            break
        piece = normalize_text(turn.text[: max(0, length - start)])
        if piece:
            kept.append(CueTurn(text=piece, speaker=turn.speaker))
    return _coalesce_turns(kept)


def trim(item: CueDraft, policy: CuePolicy) -> CueDraft:
    """The last resort: shorten the text until it fits, keeping both times.

    Whole words go first, so a cut lands on a word boundary whenever one exists. The
    original and final lengths are logged; nothing is cut silently (FT5.2). A turn
    boundary survives the cut for as long as its text does (FT5.10).
    """
    before = len(item.text)
    text = item.text
    while True:
        turns = _turns_prefix(item.turns, len(text))
        if not turns:
            raise FitError(f"cue {item.id} has nothing left after trimming")
        if _turns_fit(turns, text, item.duration_ms, policy):
            break
        tokens = text.split(" ")
        if len(tokens) <= 1:
            text = _hard_trim(text, policy, item.duration_ms)
            break
        text = " ".join(tokens[:-1])
    text = normalize_text(text)
    if not text:
        raise FitError(f"cue {item.id} has nothing left after trimming")
    turns = _turns_prefix(item.turns, len(text))
    if not turns:
        turns = (CueTurn(text=text, speaker=item.speaker),)
    if text == item.text and turns == item.turns:
        return item
    return _with_adjustment(
        replace(item, text=text, speaker=turns[0].speaker, turns=turns),
        "trim",
        f"{before} -> {len(text)} chars",
    )


# --- the fit chain --------------------------------------------------------------------


def _fit_one(
    item: CueDraft,
    policy: CuePolicy,
    next_start_ms: int | None,
    condenser: CondenseHook | None,
    glossary: Sequence[str],
    new_id: Callable[[], int],
) -> list[CueDraft]:
    # A cue below the minimum can never be split into two halves that clear it, so the
    # minimum-duration extension runs before the split attempt; it only lengthens.
    if item.duration_ms < policy.min_duration_ms:
        item = extend(item, next_start_ms=next_start_ms, policy=policy)
    # Two dialogue lines is the ceiling, so more than two turns (or two turns that cannot
    # share two lines) are divided at a turn boundary instead of growing a third line.
    if len(item.turns) > 2:
        left, right = split_at_turns(item, 2, right_id=new_id())
        return _fit_one(left, policy, right.start_ms, condenser, glossary, new_id) + _fit_one(
            right, policy, next_start_ms, condenser, glossary, new_id
        )
    if len(item.turns) == 2 and not _fits(item, policy):
        left, right = split_at_turns(item, 1, right_id=new_id())
        return _fit_one(left, policy, right.start_ms, condenser, glossary, new_id) + _fit_one(
            right, policy, next_start_ms, condenser, glossary, new_id
        )
    if _fits(item, policy):
        return [item]
    plan = _split_plan(item, policy)
    if plan is not None:
        index, boundary = plan
        left, right = split(item, index, right_id=new_id(), boundary=boundary)
        return _fit_one(left, policy, right.start_ms, condenser, glossary, new_id) + _fit_one(
            right, policy, next_start_ms, condenser, glossary, new_id
        )
    item = _extend_for_fit(item, policy, next_start_ms)
    if _fits(item, policy):
        return [item]
    if condenser is not None:
        candidate = condense(item, condenser(item.text, policy), glossary=glossary)
        if candidate is not None and _fits(candidate, policy):
            return [candidate]
    return [trim(item, policy)]


def _clamp_ends(drafts: Sequence[CueDraft]) -> list[CueDraft]:
    """Final safety net: an end may be pulled back, a start never moves."""
    ordered = sorted(drafts, key=lambda item: (item.start_ms, item.end_ms, item.id))
    clamped: list[CueDraft] = []
    for item in ordered:
        if clamped and item.start_ms < clamped[-1].end_ms:
            limit = item.start_ms
            previous = clamped[-1]
            if limit <= previous.start_ms:
                raise FitError(
                    f"cues {previous.id} and {item.id} start at the same millisecond;"
                    " no shape can give both a duration"
                )
            clamped[-1] = _with_adjustment(
                replace(previous, end_ms=limit),
                "trim",
                f"end {previous.end_ms} -> {limit} ms to clear the next cue",
            )
        clamped.append(item)
    return clamped


def _finalize(drafts: Sequence[CueDraft], policy: CuePolicy) -> FitResult:
    ordered = _clamp_ends(drafts)
    mapping = {item.id: position + 1 for position, item in enumerate(ordered)}
    cues: list[Cue] = []
    for position, item in enumerate(ordered):
        lines = wrap_turns(item.turns, policy)
        if len(lines) > MAX_DIALOGUE_LINES:
            raise FitError(
                f"cue {item.id} still needs {len(lines)} lines after shaping;"
                f" the screen budget allows {MAX_DIALOGUE_LINES}"
            )
        adjustments = tuple(
            replace(adjustment, cue_id=mapping[adjustment.cue_id])
            for adjustment in item.adjustments
        )
        cues.append(
            Cue(
                id=position + 1,
                start_ms=item.start_ms,
                end_ms=item.end_ms,
                lines=lines,
                adjustments=adjustments,
            )
        )
    flat = tuple(adjustment for cue in cues for adjustment in cue.adjustments)
    return FitResult(cues=tuple(cues), adjustments=flat)


def fit_cues(
    segments: Sequence[Segment],
    translations: Mapping[int, str],
    policy: CuePolicy,
    *,
    condenser: CondenseHook | None = None,
    glossary: Sequence[str] = (),
) -> FitResult:
    """Turn segments plus translations into final cues, in time order.

    The condense hook is called at most once per cue that needs it and only after a split
    and an extension have been tried. Its answer is judged here, not trusted: a shorter
    text that drops a number or a glossary term is rejected and the next step runs.
    """
    drafts = build_drafts(segments, translations)
    counter: Iterator[int] = itertools.count(max((item.id for item in drafts), default=0) + 1)

    def new_id() -> int:
        return next(counter)

    fitted: list[CueDraft] = []
    index = 0
    while index < len(drafts):
        item = drafts[index]
        next_start_ms = drafts[index + 1].start_ms if index + 1 < len(drafts) else None
        pieces = _fit_one(item, policy, next_start_ms, condenser, glossary, new_id)
        if (
            len(pieces) == 1
            and pieces[0].duration_ms < policy.min_duration_ms
            and index + 1 < len(drafts)
            and can_merge(pieces[0], drafts[index + 1])
        ):
            joined = merge(pieces[0], drafts[index + 1])
            if _fits(joined, policy):
                fitted.append(joined)
                index += 2
                continue
        fitted.extend(pieces)
        index += 1
    return _finalize(fitted, policy)


__all__ = [
    "DIALOGUE_PREFIX",
    "CondenseHook",
    "CueDraft",
    "CuePolicy",
    "CueTurn",
    "FitError",
    "FitResult",
    "build_drafts",
    "can_merge",
    "characters_per_second",
    "condense",
    "extend",
    "fit_cues",
    "line_shape_ok",
    "merge",
    "normalize_text",
    "replace_dashes",
    "split",
    "split_at_turns",
    "split_candidates",
    "text_fits",
    "trim",
    "wrap_text",
    "wrap_text_width",
    "wrap_turns",
]
