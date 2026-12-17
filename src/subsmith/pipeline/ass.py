"""ASS output: the copy that keeps graphics and dialogue apart on screen.

The SRT is the portable file; this one carries the difference. One event per cue, with
the graphics lines first and the dialogue lines after them, exactly as they sit in the
cue. A cue that is all graphics uses the `ScreenText` style. A cue that mixes the
two uses `Dialogue` and wraps only its graphics lines in an inline override, because ASS
styles apply to an event and the distinction here is per line.

Times are `H:MM:SS.cc`, centiseconds, hours unbounded; milliseconds round half up to the
nearest centisecond, and the SRT writer rounds its cue edges onto the same 10 ms grid so
the two files name the same millisecond for every event. Writes are atomic and an existing
file is kept unless the caller asks for the overwrite, matching the SRT writer.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from subsmith.pipeline.atomic import write_text_atomic
from subsmith.pipeline.types import SHARED_TIME_STEP_MS, Cue, FieldError, shared_time_ms


class AssError(ValueError):
    """The cue list cannot be written as a well-formed ASS script."""


class AssExistsError(AssError):
    """The target exists and the caller did not pass `overwrite=True`."""

    def __init__(self, path: Path) -> None:
        super().__init__(f"{path} already exists; pass overwrite=True to replace it")
        self.path = path


@dataclass(frozen=True, slots=True)
class AssStyle:
    """One row of the V4+ styles block, with the numbers this project ships."""

    name: str
    font: str = "Arial"
    size: int = 54
    primary: str = "&H00FFFFFF"
    secondary: str = "&H000000FF"
    outline_colour: str = "&H00000000"
    back_colour: str = "&H78000000"
    bold: int = 0
    italic: int = 0
    border_style: int = 1
    outline: int = 2
    shadow: int = 0
    alignment: int = 2
    margin_l: int = 60
    margin_r: int = 60
    margin_v: int = 40
    encoding: int = 1

    def row(self) -> str:
        """The style as a `Style:` line, in the field order ASS requires."""
        fields = (
            self.name,
            self.font,
            str(self.size),
            self.primary,
            self.secondary,
            self.outline_colour,
            self.back_colour,
            str(self.bold),
            str(self.italic),
            "0",
            "0",
            "100",
            "100",
            "0",
            "0",
            str(self.border_style),
            str(self.outline),
            str(self.shadow),
            str(self.alignment),
            str(self.margin_l),
            str(self.margin_r),
            str(self.margin_v),
            str(self.encoding),
        )
        return "Style: " + ",".join(fields)


# Dialogue is the normal subtitle; ScreenText is smaller, italic, and a different colour,
# with a translucent plate behind it so it stays readable over the picture.
DIALOGUE_STYLE = AssStyle(name="Dialogue")
SCREEN_TEXT_STYLE = AssStyle(
    name="ScreenText",
    size=42,
    primary="&H00D7F0FF",
    italic=1,
    border_style=3,
    margin_l=80,
    margin_r=80,
)
DEFAULT_STYLES: tuple[AssStyle, AssStyle] = (DIALOGUE_STYLE, SCREEN_TEXT_STYLE)

STYLE_FIELDS = (
    "Name",
    "Fontname",
    "Fontsize",
    "PrimaryColour",
    "SecondaryColour",
    "OutlineColour",
    "BackColour",
    "Bold",
    "Italic",
    "Underline",
    "StrikeOut",
    "ScaleX",
    "ScaleY",
    "Spacing",
    "Angle",
    "BorderStyle",
    "Outline",
    "Shadow",
    "Alignment",
    "MarginL",
    "MarginR",
    "MarginV",
    "Encoding",
)

EVENT_FIELDS = (
    "Layer",
    "Start",
    "End",
    "Style",
    "Name",
    "MarginL",
    "MarginR",
    "MarginV",
    "Effect",
    "Text",
)


def format_ass_time(ms: int) -> str:
    """`H:MM:SS.cc`; milliseconds round half up to centiseconds, hours are unbounded."""
    if isinstance(ms, bool) or not isinstance(ms, int) or ms < 0:
        raise AssError(f"a timestamp is a non-negative int of milliseconds, got {ms!r}")
    total_centiseconds = (ms + 5) // 10
    hours, remainder = divmod(total_centiseconds, 360_000)
    minutes, remainder = divmod(remainder, 6_000)
    seconds, centiseconds = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{seconds:02d}.{centiseconds:02d}"


def _by_name(styles: Sequence[AssStyle]) -> tuple[AssStyle, AssStyle]:
    names = {style.name: style for style in styles}
    try:
        return names["Dialogue"], names["ScreenText"]
    except KeyError as error:
        raise AssError(
            f"the styles block needs both Dialogue and ScreenText, missing {error}"
        ) from error


def _escape(text: str) -> str:
    """Braces open override blocks in ASS, so they cannot survive as text."""
    return text.replace("{", "").replace("}", "")


def _event_text(cue: Cue, dialogue: AssStyle, screen: AssStyle) -> tuple[str, str]:
    """The style name and the event text for one cue."""
    if cue.graphics_count == 0:
        return dialogue.name, "\\N".join(_escape(line) for line in cue.lines)
    if cue.graphics_count == len(cue.lines):
        return screen.name, "\\N".join(_escape(line) for line in cue.lines)
    override = f"{{\\i1\\c{screen.primary}&}}"
    reset = f"{{\\i0\\c{dialogue.primary}&}}"
    parts: list[str] = []
    for index, line in enumerate(cue.lines):
        body = _escape(line)
        parts.append(f"{override}{body}{reset}" if index < cue.graphics_count else body)
    return dialogue.name, "\\N".join(parts)


def render_ass(
    cues: Sequence[Cue],
    *,
    offset_ms: int = 0,
    styles: Sequence[AssStyle] = DEFAULT_STYLES,
    play_res_x: int = 1920,
    play_res_y: int = 1080,
) -> str:
    """The whole script as text, with every cue shifted by the display offset."""
    dialogue, screen = _by_name(styles)
    try:
        shifted = tuple(cue.shift(offset_ms) for cue in cues)
    except FieldError as error:
        raise AssError(
            f"display offset {offset_ms} ms would write a cue before zero: {error}"
        ) from error
    written = tuple(
        (cue, shared_time_ms(cue.start_ms), shared_time_ms(cue.end_ms)) for cue in shifted
    )
    previous: tuple[Cue, int, int] | None = None
    for cue, start, end in written:
        if end <= start:
            raise AssError(
                f"cue {cue.id} spans {cue.duration_ms} ms, shorter than the"
                f" {SHARED_TIME_STEP_MS} ms grid the SRT and ASS writers share"
            )
        if previous is not None:
            previous_cue, previous_start, previous_end = previous
            if start < previous_start:
                raise AssError(
                    f"cue {cue.id} starts at {start} ms, before cue"
                    f" {previous_cue.id} at {previous_start} ms; sort the cues before writing"
                )
            if start < previous_end:
                raise AssError(
                    f"cue {cue.id} starts at {start} ms, inside cue"
                    f" {previous_cue.id} which ends at {previous_end} ms"
                )
        previous = (cue, start, end)
    head = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {play_res_x}",
        f"PlayResY: {play_res_y}",
        "WrapStyle: 0",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: " + ", ".join(STYLE_FIELDS),
        *(style.row() for style in styles),
        "",
        "[Events]",
        "Format: " + ", ".join(EVENT_FIELDS),
    ]
    events: list[str] = []
    for cue, start, end in written:
        style_name, text = _event_text(cue, dialogue, screen)
        events.append(
            f"Dialogue: 0,{format_ass_time(start)},{format_ass_time(end)},"
            f"{style_name},,0,0,0,,{text}"
        )
    return "\n".join([*head, *events]) + "\n"


def write_ass(
    cues: Sequence[Cue],
    path: Path,
    *,
    offset_ms: int = 0,
    styles: Sequence[AssStyle] = DEFAULT_STYLES,
    play_res_x: int = 1920,
    play_res_y: int = 1080,
    overwrite: bool = False,
) -> Path:
    """Write the cues to `path` atomically and return the path."""
    destination = Path(path)
    text = render_ass(
        cues,
        offset_ms=offset_ms,
        styles=styles,
        play_res_x=play_res_x,
        play_res_y=play_res_y,
    )
    return write_text_atomic(
        destination,
        text,
        overwrite=overwrite,
        on_exists=AssExistsError,
    )


__all__ = [
    "DEFAULT_STYLES",
    "DIALOGUE_STYLE",
    "SCREEN_TEXT_STYLE",
    "AssError",
    "AssExistsError",
    "AssStyle",
    "format_ass_time",
    "render_ass",
    "write_ass",
]
