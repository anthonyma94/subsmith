"""ASS output: the copy that keeps graphics and dialogue apart on screen.

The SRT is the portable file; this one carries the difference. One event per cue, with
the graphics lines first and the dialogue lines after them, exactly as they sit in the
cue (FT5.11). A cue that is all graphics uses the `ScreenText` style. A cue that mixes the
two uses `Dialogue` and wraps only its graphics lines in an inline override, because ASS
styles apply to an event and the distinction here is per line.

Times are `H:MM:SS.cc`, centiseconds, hours unbounded. Writes are atomic and an existing
file is kept unless the caller asks for the overwrite, matching the SRT writer (OUT6.3).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from subsmith.pipeline.atomic import write_text_atomic
from subsmith.pipeline.types import Cue, FieldError


class AssError(ValueError):
    """The cue list cannot be written as a well-formed ASS script."""


class AssExistsError(AssError):
    """The target exists and the caller did not pass `overwrite=True` (OUT6.3)."""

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
# with a translucent plate behind it so it stays readable over the picture (OUT6.9).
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
    """`H:MM:SS.cc`; centiseconds truncate, hours are unbounded (OUT6.6)."""
    if isinstance(ms, bool) or not isinstance(ms, int) or ms < 0:
        raise AssError(f"a timestamp is a non-negative int of milliseconds, got {ms!r}")
    hours, remainder = divmod(ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, millis = divmod(remainder, 1_000)
    return f"{hours}:{minutes:02d}:{seconds:02d}.{millis // 10:02d}"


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
    shifted = tuple(cue.shift(offset_ms) for cue in cues)
    previous: Cue | None = None
    for cue in shifted:
        if previous is not None:
            if cue.start_ms < previous.start_ms:
                raise AssError(
                    f"cue {cue.id} starts at {cue.start_ms} ms, before cue"
                    f" {previous.id} at {previous.start_ms} ms; sort the cues before writing"
                )
            if cue.start_ms < previous.end_ms:
                raise AssError(
                    f"cue {cue.id} starts at {cue.start_ms} ms, inside cue"
                    f" {previous.id} which ends at {previous.end_ms} ms"
                )
        previous = cue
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
    for cue in shifted:
        style_name, text = _event_text(cue, dialogue, screen)
        events.append(
            f"Dialogue: 0,{format_ass_time(cue.start_ms)},{format_ass_time(cue.end_ms)},"
            f"{style_name},,0,0,0,,{text}"
        )
    try:
        return "\n".join([*head, *events]) + "\n"
    except FieldError as error:  # pragma: no cover - shift already validates
        raise AssError(str(error)) from error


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
