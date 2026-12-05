"""ASS output: structure, the graphics/dialogue split, and the write rules."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from subsmith.pipeline.ass import (
    DIALOGUE_STYLE,
    SCREEN_TEXT_STYLE,
    AssError,
    AssExistsError,
    format_ass_time,
    render_ass,
    write_ass,
)
from subsmith.pipeline.types import Cue


def cue(
    cue_id: int = 1,
    start: int = 1_000,
    end: int = 3_000,
    lines: tuple[str, ...] = ("hello there",),
    graphics_count: int = 0,
) -> Cue:
    return Cue(
        id=cue_id,
        start_ms=start,
        end_ms=end,
        lines=lines,
        graphics_count=graphics_count,
    )


def events(script: str) -> list[str]:
    return [line for line in script.splitlines() if line.startswith("Dialogue:")]


@pytest.mark.parametrize(
    ("ms", "expected"),
    [
        (0, "0:00:00.00"),
        (3_723_450, "1:02:03.45"),
        # OUT6.6: hours are unbounded.
        (360_000_000, "100:00:00.00"),
    ],
)
def test_format_ass_time_uses_centiseconds(ms: int, expected: str) -> None:
    assert format_ass_time(ms) == expected


@pytest.mark.parametrize(
    ("lines", "graphics_count", "style"),
    [
        (("first line", "second line"), 0, "Dialogue"),
        (("A CARD", "AND A SECOND"), 2, "ScreenText"),
    ],
    ids=["dialogue-only", "graphics-only"],
)
def test_a_cue_without_a_mix_uses_one_style(
    lines: tuple[str, ...], graphics_count: int, style: str
) -> None:
    script = render_ass([cue(lines=lines, graphics_count=graphics_count)])
    (event,) = events(script)
    assert f",{style}," in event
    assert "\\i1" not in event
    assert event.endswith("\\N".join(lines))


def test_a_mixed_cue_overrides_only_its_graphics_lines() -> None:
    script = render_ass(
        [cue(lines=("A CARD", "what he said"), graphics_count=1)],
    )
    (event,) = events(script)
    assert ",Dialogue," in event
    graphics, dialogue = event.rsplit(",,", 1)[1].split("\\N")
    assert graphics.startswith("{\\i1")
    assert "A CARD" in graphics
    assert "{\\i0" in graphics
    # The override carries the screen style's colour, the reset the dialogue colour.
    assert SCREEN_TEXT_STYLE.primary in graphics
    assert DIALOGUE_STYLE.primary in graphics
    assert dialogue == "what he said"


def test_the_script_declares_both_styles_and_the_event_format() -> None:
    script = render_ass([cue()])
    assert "[Script Info]" in script
    assert "[V4+ Styles]" in script
    assert re.search(r"^Style: Dialogue,", script, re.MULTILINE)
    assert re.search(r"^Style: ScreenText,", script, re.MULTILINE)
    assert re.search(r"^Format: Layer, Start, End, Style,", script, re.MULTILINE)
    assert script.endswith("\n")


def test_the_offset_moves_written_times_only() -> None:
    original = cue(start=1_000, end=3_000)
    script = render_ass([original], offset_ms=500)
    (event,) = events(script)
    assert "0:00:01.50,0:00:03.50" in event
    assert original.start_ms == 1_000


def test_overlapping_cues_are_refused() -> None:
    with pytest.raises(AssError):
        render_ass([cue(1, 0, 2_000), cue(2, 1_500, 3_000)])


def test_write_refuses_to_clobber_and_then_backs_up(tmp_path: Path) -> None:
    target = tmp_path / "out.ass"
    write_ass([cue()], target)
    with pytest.raises(AssExistsError):
        write_ass([cue(lines=("changed",))], target)
    assert "hello there" in target.read_text(encoding="utf-8")
    write_ass([cue(lines=("changed",))], target, overwrite=True)
    assert "changed" in target.read_text(encoding="utf-8")
    assert (tmp_path / "out.ass.bak").is_file()
