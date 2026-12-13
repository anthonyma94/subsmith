"""The embedded-track path: the container's own cues become the delivered cues (IN1.3).

Ingest converts a matching text track to `source.srt` and says so on its result
(`IngestResult.skips_recognition`). This module is the other half of that path: it reads
the converted file back, turns each cue into a segment so the translate stage can key its
answers by id, and shapes the answers into the cues the writer delivers.

Nothing here invents time. The author of an embedded track already cut its cues, so every
edge in the delivered file is the track's own and no duration is recalculated. The
operations are the ones a span alone can settle: at most two dialogue lines at the
profile's width, no dash (em, en, horizontal bar or double hyphen), no overlap, no cue
without a positive duration. A cue too long for two lines is trimmed rather than split,
because a split needs a word boundary this path does not carry; extending would move the
track's end. The fit stage's reading-speed and duration rules therefore do not run here,
which is also why its assertions are proven against generated cues and not against this
path.

The display offset is not applied. ffmpeg writes the converted track relative to the
container's own start time, which is the timeline an external subtitle is placed on, so
the delivered file keeps the times the track carries. `probe.start_offset_ms` maps
recognized word times, which are relative to the extracted audio, back onto that timeline;
it has nothing to add to a cue that is already on it.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from subsmith.pipeline.cues import CuePolicy, normalize_text, replace_dashes, wrap_text
from subsmith.pipeline.types import MAX_DIALOGUE_LINES, Adjustment, Cue, Segment

# The share of the audio's own duration a converted track has to cover before it stands in
# for the dialogue (IN1.3). A cue count cannot answer "does this track carry the episode":
# ten cues over twenty-four minutes is a signs or forced-narrative track, while twenty
# over thirty seconds is a conversation. Coverage of the audio's own duration can, and a
# source track covers at least half of it.
SOURCE_COVERAGE_FLOOR = 0.5

# One SRT timing line, in the form ffmpeg's muxer writes it. The fraction is accepted at
# one to three digits because other writers emit `,1` for a tenth of a second, and hours
# are unbounded (OUT6.6).
_TIMING = re.compile(
    r"^(?P<start_h>\d+):(?P<start_m>\d{1,2}):(?P<start_s>\d{1,2})[,.](?P<start_f>\d{1,3})"
    r"\s*-->\s*"
    r"(?P<end_h>\d+):(?P<end_m>\d{1,2}):(?P<end_s>\d{1,2})[,.](?P<end_f>\d{1,3})"
)


class EmbeddedError(ValueError):
    """The converted track cannot become cues the writer may deliver, and says why."""


@dataclass(frozen=True, slots=True)
class TrackCue:
    """One cue of the converted track: its own span, and the dialogue inside it.

    `folded_at` carries the start time of every track cue whose dialogue was joined into
    this one because it had no display time; the shaping pass turns each into a logged
    merge. A start time rather than the absorbed cue's ordinal, because `fold_empty_cues`
    renumbers the survivors: the old ordinal would name a different delivered cue.
    """

    id: int
    start_ms: int
    end_ms: int
    text: str
    folded_at: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        for name in ("id", "start_ms", "end_ms"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise EmbeddedError(f"track cue {name} is a non-negative int, got {value!r}")
        if self.end_ms < self.start_ms:
            raise EmbeddedError(
                f"track cue {self.id} ends at {self.end_ms}, before its start {self.start_ms}"
            )
        if not isinstance(self.text, str) or not self.text.strip():
            raise EmbeddedError(f"track cue {self.id} carries no text")
        folded_at = tuple(self.folded_at)
        for started_ms in folded_at:
            if isinstance(started_ms, bool) or not isinstance(started_ms, int) or started_ms < 0:
                raise EmbeddedError(
                    f"track cue {self.id} folded_at must be non-negative start times,"
                    f" got {started_ms!r}"
                )
        object.__setattr__(self, "folded_at", folded_at)

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


def _milliseconds(groups: Mapping[str, str], side: str) -> int:
    hours = int(groups[f"{side}_h"])
    minutes = int(groups[f"{side}_m"])
    seconds = int(groups[f"{side}_s"])
    fraction = int(groups[f"{side}_f"].ljust(3, "0"))
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + fraction


def _blocks(text: str) -> list[list[str]]:
    """Split an SRT into blocks of non-empty lines, tolerating CRLF and a BOM."""
    blocks: list[list[str]] = []
    current: list[str] = []
    for raw in text.lstrip("\ufeff").splitlines():
        line = raw.rstrip("\r")
        if line.strip():
            current.append(line)
            continue
        if current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    return blocks


def parse_track_cues(text: str, *, where: str = "the converted track") -> tuple[TrackCue, ...]:
    """Read the cues of a converted track, in file order, with their own times.

    The block index is not trusted: ids are assigned here from one, so a track whose
    numbering restarts or repeats still keys the translate stage by a unique id. A block
    that carries no timing line is refused rather than skipped, because a misparse that
    drops dialogue is silent; a cue with no text is skipped, because it carries nothing.
    """
    cues: list[TrackCue] = []
    for number, block in enumerate(_blocks(text), start=1):
        if block[0].strip().isdigit():
            block = block[1:]
        if not block:
            continue
        match = _TIMING.match(block[0].strip())
        if match is None:
            raise EmbeddedError(
                f"{where}: block {number} has no timing line, got {block[0].strip()!r}"
            )
        dialogue = normalize_text(" ".join(block[1:]))
        if not dialogue:
            continue
        cues.append(
            TrackCue(
                id=len(cues) + 1,
                start_ms=_milliseconds(match.groupdict(), "start"),
                end_ms=_milliseconds(match.groupdict(), "end"),
                text=dialogue,
            )
        )
    if not cues:
        raise EmbeddedError(f"{where} holds no cue with dialogue")
    return tuple(cues)


def read_track_cues(path: Path) -> tuple[TrackCue, ...]:
    """Read one converted track from disk; a file that is not an SRT of cues is refused."""
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8", errors="replace")
    except OSError as error:
        raise EmbeddedError(f"cannot read the converted track {source}: {error}") from error
    return parse_track_cues(text, where=str(source))


def fold_empty_cues(cues: Sequence[TrackCue]) -> tuple[TrackCue, ...]:
    """Join a cue that carries no display time to its nearest neighbour, then renumber.

    A source cue whose end is not after its start cannot be delivered (every cue needs a
    positive duration), and it still carries real dialogue, so the text is joined to
    whichever neighbour is nearer in time: the previous cue when it ends closer to the cue
    than the next one starts, the next cue otherwise. The survivor keeps its own edges,
    because a cue with no display time has no edge to contribute; taking its start or end
    would stretch the surviving cue over time nobody timed it for. Each joined cue's own
    start time is recorded on the survivor's `folded_at`, so the shaping pass can log the
    merge without quoting an ordinal the renumbering below invalidates.
    """
    ordered = sorted(cues, key=lambda cue: (cue.start_ms, cue.end_ms, cue.id))
    standing = [cue for cue in ordered if cue.end_ms > cue.start_ms]
    if not standing:
        raise EmbeddedError("the converted track has no cue with a positive duration")
    before: dict[int, list[TrackCue]] = {cue.id: [] for cue in standing}
    after: dict[int, list[TrackCue]] = {cue.id: [] for cue in standing}
    for cue in ordered:
        if cue.end_ms > cue.start_ms:
            continue
        previous = next(
            (item for item in reversed(standing) if item.start_ms <= cue.start_ms), None
        )
        following = next((item for item in standing if item.start_ms > cue.start_ms), None)
        if previous is None:
            target, goes_before = following, True
        elif following is None or (
            cue.start_ms - previous.end_ms <= following.start_ms - cue.start_ms
        ):
            target, goes_before = previous, False
        else:
            target, goes_before = following, True
        assert target is not None  # `standing` is non-empty, so a neighbour exists
        (before if goes_before else after)[target.id].append(cue)
    folded: list[TrackCue] = []
    for cue in standing:
        leading = before[cue.id]
        trailing = after[cue.id]
        folded.append(
            TrackCue(
                id=cue.id,
                start_ms=cue.start_ms,
                end_ms=cue.end_ms,
                text=" ".join([item.text for item in (*leading, cue, *trailing)]),
                folded_at=tuple(item.start_ms for item in (*leading, *trailing)),
            )
        )
    return tuple(replace(cue, id=index) for index, cue in enumerate(folded, start=1))


def covered_ms(cues: Sequence[TrackCue]) -> int:
    """The union of the cues' spans, so two cues over the same seconds count once."""
    total = 0
    cursor = 0
    for cue in sorted(cues, key=lambda cue: (cue.start_ms, cue.end_ms)):
        start = max(cue.start_ms, cursor)
        if cue.end_ms > start:
            total += cue.end_ms - start
            cursor = cue.end_ms
    return total


def source_is_usable(cues: Sequence[TrackCue], duration_ms: int) -> tuple[bool, str]:
    """IN1.3's quality half: does this track carry the dialogue, or only a few lines?

    A declined answer comes with the reason, so the job can record why it stayed on the
    recognition path instead of using a track it has on disk.
    """
    if not cues:
        return False, "the converted track holds no cue"
    if duration_ms <= 0:
        return True, ""
    ratio = covered_ms(cues) / duration_ms
    if ratio < SOURCE_COVERAGE_FLOOR:
        return False, (
            f"the embedded track covers {ratio * 100:.0f}% of the {duration_ms} ms of audio;"
            f" a source track carries the dialogue and covers at least"
            f" {SOURCE_COVERAGE_FLOOR * 100:.0f}%"
        )
    return True, ""


def segments_for_translation(cues: Sequence[TrackCue]) -> tuple[Segment, ...]:
    """One wordless segment per cue, so the translate stage keys its answers by id.

    A segment without words is a valid segment, and this path never has words: an embedded
    cue is a sentence with no per-word timing, and inventing one would let the fit stage
    cut a cue at a boundary nobody spoke.
    """
    return tuple(
        Segment(id=cue.id, start_ms=cue.start_ms, end_ms=cue.end_ms, text=cue.text) for cue in cues
    )


@dataclass(frozen=True, slots=True)
class _Draft:
    """A cue while the shaping pass works on it: its lines and its decision log."""

    id: int
    start_ms: int
    end_ms: int
    text: str
    lines: tuple[str, ...]
    adjustments: tuple[Adjustment, ...] = ()


def _shape_text(text: str, policy: CuePolicy) -> tuple[str, tuple[str, ...], int]:
    """Wrap at the profile width and cut whole words until two lines hold the text.

    The third value is how many characters were dropped, so the caller can log a trim.
    Trimming is the only lever a cue without word times has left: splitting needs a word
    boundary the track does not carry, and extending would move the track's own end.
    """
    shaped = replace_dashes(text)
    if not shaped:
        raise EmbeddedError("a cue would be delivered with no text")
    lines = wrap_text(shaped, policy)
    while len(lines) > MAX_DIALOGUE_LINES:
        tokens = shaped.split(" ")
        if len(tokens) <= 1:
            shaped = shaped[: policy.max_chars_per_line * MAX_DIALOGUE_LINES]
        else:
            shaped = " ".join(tokens[:-1])
        shaped = normalize_text(shaped)
        if not shaped:
            raise EmbeddedError("a cue would be delivered with no text")
        lines = wrap_text(shaped, policy)
    return shaped, lines, len(replace_dashes(text)) - len(shaped)


def _trimmed(item_id: int, dropped: int) -> Adjustment:
    return Adjustment(
        kind="trim", cue_id=item_id, detail=f"dropped {dropped} characters to keep two lines"
    )


def _folded(item: TrackCue) -> tuple[Adjustment, ...]:
    """The merges `fold_empty_cues` made on this cue, in the log the writer and QA read.

    The absorbed cue is named by the start time it had on the track, not by its ordinal:
    the fold renumbers the survivors, so a number from the track's own sequence would
    name a different, present cue in `cues.json`.
    """
    return tuple(
        Adjustment(
            kind="merge",
            cue_id=item.id,
            detail=f"joined a cue starting at {started_ms} ms, which had no display time",
        )
        for started_ms in item.folded_at
    )


def _join(left: _Draft, right: _Draft, policy: CuePolicy) -> _Draft:
    """Join a cue the next one starts inside, keeping both texts and the outer edges."""
    text, lines, dropped = _shape_text(f"{left.text} {right.text}", policy)
    carried = tuple(replace(adjustment, cue_id=left.id) for adjustment in right.adjustments)
    adjustments = (
        *left.adjustments,
        *carried,
        Adjustment(
            kind="merge",
            cue_id=left.id,
            detail=f"joined cue {right.id}, which starts inside it",
        ),
    )
    if dropped:
        adjustments = (*adjustments, _trimmed(left.id, dropped))
    return _Draft(
        id=left.id,
        start_ms=left.start_ms,
        end_ms=max(left.end_ms, right.end_ms),
        text=text,
        lines=lines,
        adjustments=adjustments,
    )


def _clamp_end(item: _Draft, limit_ms: int) -> _Draft:
    """Pull a cue's end back to the next cue's start; the only edge this path moves."""
    return replace(
        item,
        end_ms=limit_ms,
        adjustments=(
            *item.adjustments,
            Adjustment(
                kind="trim",
                cue_id=item.id,
                detail=f"end {item.end_ms} -> {limit_ms} ms to clear the next cue",
            ),
        ),
    )


def shape_cues(
    cues: Sequence[TrackCue],
    translations: Mapping[int, str],
    policy: CuePolicy,
) -> tuple[Cue, ...]:
    """The delivered cues: the track's own times, with the translation inside them.

    A missing or blank translation falls back to the source text, as the generated path
    does, so the cue is still made and the QA report can tell from the text which ones
    were not translated. A translation that is nothing but dashes is treated as blank for
    the same reason, and a cue whose own text is nothing but dashes is not delivered at
    all: it carries no word, and a lone comma is not dialogue. A cue that absorbed one with
    no display time carries that merge in its adjustment log. Two cues that overlap are
    joined when the later one starts at or before the earlier one, and otherwise the
    earlier cue's end is pulled back to the later one's start, so the written file never
    overlaps (OUT6.2) and no cue loses its whole span.
    """
    ordered = sorted(cues, key=lambda cue: (cue.start_ms, cue.id))
    drafts: list[_Draft] = []
    for cue in ordered:
        text = normalize_text(str(translations.get(cue.id, "")))
        if not replace_dashes(text):
            text = cue.text
        if not replace_dashes(text):
            # The cue carries no word once the forbidden dashes are gone, so there is
            # nothing to put on screen. It is dropped the way `parse_track_cues` drops a
            # block with no dialogue; a lone comma is not text.
            continue
        shaped, lines, dropped = _shape_text(text, policy)
        adjustments = _folded(cue)
        if dropped:
            adjustments = (*adjustments, _trimmed(cue.id, dropped))
        item = _Draft(
            id=cue.id,
            start_ms=cue.start_ms,
            end_ms=cue.end_ms,
            text=shaped,
            lines=lines,
            adjustments=adjustments,
        )
        if drafts and item.start_ms < drafts[-1].end_ms:
            previous = drafts[-1]
            if item.start_ms <= previous.start_ms:
                drafts[-1] = _join(previous, item, policy)
                continue
            drafts[-1] = _clamp_end(previous, item.start_ms)
        drafts.append(item)

    mapping = {item.id: position for position, item in enumerate(drafts, start=1)}
    delivered: list[Cue] = []
    for position, item in enumerate(drafts, start=1):
        delivered.append(
            Cue(
                id=position,
                start_ms=item.start_ms,
                end_ms=item.end_ms,
                lines=item.lines,
                adjustments=tuple(
                    replace(adjustment, cue_id=mapping[adjustment.cue_id])
                    for adjustment in item.adjustments
                ),
            )
        )
    return tuple(delivered)


__all__ = [
    "SOURCE_COVERAGE_FLOOR",
    "EmbeddedError",
    "TrackCue",
    "covered_ms",
    "fold_empty_cues",
    "parse_track_cues",
    "read_track_cues",
    "segments_for_translation",
    "shape_cues",
    "source_is_usable",
]
