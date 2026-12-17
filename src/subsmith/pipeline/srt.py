"""SRT output: the file a person actually keeps.

Numbering is sequential from one, times are `HH:MM:SS,mmm` with unbounded hours, blocks
are separated by one blank line, and the file ends with a newline. Writing is atomic: the
new bytes go to a temporary file in the same directory and are renamed into place, so a
crash leaves either the old file or the new one, never half of each. Cue edges round onto
the 10 ms grid the ASS writer carries, so the two deliverables agree on every event time.

An existing file is never replaced unless the caller says so; with the flag, the old file
is preserved as `.bak` first. The display offset is applied to the written copy
only; the cues passed in are never mutated.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from subsmith.pipeline.atomic import write_text_atomic
from subsmith.pipeline.types import SHARED_TIME_STEP_MS, Cue, FieldError, shared_time_ms


class SrtError(ValueError):
    """The cue list cannot be written as a well-formed SRT."""


class SrtExistsError(SrtError):
    """The target exists and the caller did not pass `overwrite=True`."""

    def __init__(self, path: Path) -> None:
        super().__init__(f"{path} already exists; pass overwrite=True to replace it")
        self.path = path


def format_timestamp(ms: int) -> str:
    """`HH:MM:SS,mmm`; hours are unbounded and keep at least two digits."""
    if isinstance(ms, bool) or not isinstance(ms, int) or ms < 0:
        raise SrtError(f"a timestamp is a non-negative int of milliseconds, got {ms!r}")
    hours, remainder = divmod(ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1_000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def _shifted(cues: Sequence[Cue], offset_ms: int) -> tuple[tuple[Cue, int, int], ...]:
    try:
        shifted = tuple(cue.shift(offset_ms) for cue in cues)
    except FieldError as error:
        raise SrtError(
            f"display offset {offset_ms} ms would write a cue before zero: {error}"
        ) from error
    return tuple((cue, shared_time_ms(cue.start_ms), shared_time_ms(cue.end_ms)) for cue in shifted)


def render_srt(cues: Sequence[Cue], *, offset_ms: int = 0) -> str:
    """The full file as text, with every cue shifted by the display offset.

    Overlapping or out-of-order cues are refused here rather than written: the written
    times have to increase with no overlap, and this is the last boundary that can enforce
    it without silently reordering a user's subtitles. Every edge is rounded onto the
    10 ms grid the ASS writer carries, so the two files agree on every event time; a cue
    too short to survive the grid is refused instead of written as a zero-length event.
    """
    written = _shifted(tuple(cues), offset_ms)
    previous: tuple[Cue, int, int] | None = None
    for cue, start, end in written:
        if end <= start:
            raise SrtError(
                f"cue {cue.id} spans {cue.duration_ms} ms, shorter than the"
                f" {SHARED_TIME_STEP_MS} ms grid the SRT and ASS writers share"
            )
        if previous is not None:
            previous_cue, previous_start, previous_end = previous
            if start < previous_start:
                raise SrtError(
                    f"cue {cue.id} starts at {start} ms, before cue"
                    f" {previous_cue.id} at {previous_start} ms; sort the cues before writing"
                )
            if start < previous_end:
                raise SrtError(
                    f"cue {cue.id} starts at {start} ms, inside cue"
                    f" {previous_cue.id} which ends at {previous_end} ms"
                )
        previous = (cue, start, end)
    blocks = [
        f"{index}\n{format_timestamp(start)} --> {format_timestamp(end)}\n{cue.text}\n"
        for index, (cue, start, end) in enumerate(written, start=1)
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


__all__ = [
    "SrtError",
    "SrtExistsError",
    "format_timestamp",
    "render_srt",
    "write_srt",
]
