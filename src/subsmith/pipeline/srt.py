"""SRT output: the file a person actually keeps.

Numbering is sequential from one, times are `HH:MM:SS,mmm` with unbounded hours, blocks
are separated by one blank line, and the file ends with a newline. Writing is atomic: the
new bytes go to a temporary file in the same directory and are renamed into place, so a
crash leaves either the old file or the new one, never half of each.

An existing file is never replaced unless the caller says so; with the flag, the old file
is preserved as `.bak` first (OUT6.3). The display offset is applied to the written copy
only (FT5.7); the cues passed in are never mutated.

Reading is limited on purpose. `count_cues` answers one question a caller actually asks
(is this file a subtitle track, or an empty conversion?), and nothing here parses an SRT
back into cues: a rewritten subtitle is not a source again.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from subsmith.pipeline.atomic import write_text_atomic
from subsmith.pipeline.types import Cue, FieldError

# One cue's timing line, in the form every SRT writer produces. Both stamps are
# `HH:MM:SS,mmm` with hours unbounded (OUT6.6), and the arrow is space padded.
_TIMING_LINE = re.compile(r"^\d+:\d{2}:\d{2},\d{3} --> \d+:\d{2}:\d{2},\d{3}$")


class SrtError(ValueError):
    """The cue list cannot be written as a well-formed SRT."""


class SrtExistsError(SrtError):
    """The target exists and the caller did not pass `overwrite=True` (OUT6.3)."""

    def __init__(self, path: Path) -> None:
        super().__init__(f"{path} already exists; pass overwrite=True to replace it")
        self.path = path


def format_timestamp(ms: int) -> str:
    """`HH:MM:SS,mmm`; hours are unbounded and keep at least two digits (OUT6.6)."""
    if isinstance(ms, bool) or not isinstance(ms, int) or ms < 0:
        raise SrtError(f"a timestamp is a non-negative int of milliseconds, got {ms!r}")
    hours, remainder = divmod(ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def _shifted(cues: Sequence[Cue], offset_ms: int) -> tuple[Cue, ...]:
    try:
        return tuple(cue.shift(offset_ms) for cue in cues)
    except FieldError as error:
        raise SrtError(
            f"display offset {offset_ms} ms would write a cue before zero: {error}"
        ) from error


def render_srt(cues: Sequence[Cue], *, offset_ms: int = 0) -> str:
    """The full file as text, with every cue shifted by the display offset.

    Overlapping or out-of-order cues are refused here rather than written: OUT6.2 says the
    written times increase with no overlap, and this is the last boundary that can enforce
    it without silently reordering a user's subtitles.
    """
    shifted = _shifted(tuple(cues), offset_ms)
    previous: Cue | None = None
    for cue in shifted:
        if previous is not None:
            if cue.start_ms < previous.start_ms:
                raise SrtError(
                    f"cue {cue.id} starts at {cue.start_ms} ms, before cue"
                    f" {previous.id} at {previous.start_ms} ms; sort the cues before writing"
                )
            if cue.start_ms < previous.end_ms:
                raise SrtError(
                    f"cue {cue.id} starts at {cue.start_ms} ms, inside cue"
                    f" {previous.id} which ends at {previous.end_ms} ms"
                )
        previous = cue
    blocks = [
        f"{index}\n"
        f"{format_timestamp(cue.start_ms)} --> {format_timestamp(cue.end_ms)}\n"
        f"{cue.text}\n"
        for index, cue in enumerate(shifted, start=1)
    ]
    return "\n".join(blocks)


def write_srt(
    cues: Sequence[Cue],
    path: Path,
    *,
    offset_ms: int = 0,
    overwrite: bool = False,
) -> Path:
    """Write the cues to `path` atomically and return the path.

    The text is rendered (and therefore validated) before the destination is touched, so
    a bad cue list never disturbs an existing file. With `overwrite=True` the previous
    file is renamed to `<name>.bak` before the new one is moved into place.
    """
    destination = Path(path)
    text = render_srt(cues, offset_ms=offset_ms)
    return write_text_atomic(
        destination,
        text,
        overwrite=overwrite,
        on_exists=SrtExistsError,
    )


def count_cues(text: str) -> int:
    """How many cues a subtitle text holds, counted by its own timing lines.

    Ingest uses this to tell a real embedded track from a conversion that produced an
    empty file (IN1.3). Counting timing lines rather than blocks means a caption line
    that happens to look like a block number is never mistaken for a cue.
    """
    return sum(1 for line in text.splitlines() if _TIMING_LINE.match(line.rstrip("\r")))


__all__ = [
    "SrtError",
    "SrtExistsError",
    "count_cues",
    "format_timestamp",
    "render_srt",
    "write_srt",
]
