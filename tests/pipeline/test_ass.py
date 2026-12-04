"""ASS output: structure, the graphics/dialogue split, and the write rules."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from subsmith.pipeline.ass import (
    AssError,
    AssExistsError,
    format_ass_time,
    render_ass,
    write_ass,
)
from subsmith.pipeline.srt import render_srt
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


def test_format_ass_time_uses_centiseconds() -> None:
    assert format_ass_time(0) == "0:00:00.00"
    assert format_ass_time(3_723_450) == "1:02:03.45"


def test_format_ass_time_survives_hours_past_99() -> None:
    assert format_ass_time(360_000_000) == "100:00:00.00"


def test_format_ass_time_refuses_bad_values() -> None:
    for bad in (-1, 1.5, True):
        with pytest.raises(AssError):
            format_ass_time(bad)  # type: ignore[arg-type]


def test_a_dialogue_only_cue_uses_the_dialogue_style() -> None:
    script = render_ass([cue(lines=("first line", "second line"))])
    (event,) = events(script)
    assert ",Dialogue," in event
    assert event.endswith("first line\\Nsecond line")
    assert "\\i1" not in event


def test_a_mixed_cue_overrides_only_its_graphics_lines() -> None:
    script = render_ass(
        [cue(lines=("A CARD", "what he said"), graphics_count=1)],
    )
    (event,) = events(script)
    assert ",Dialogue," in event
    text = event.rsplit(",,", 1)[1]
    graphics, dialogue = text.split("\\N")
    assert graphics.startswith("{\\i1\\c&H00D7F0FF&}")
    assert graphics.endswith("{\\i0\\c&H00FFFFFF&}")
    assert dialogue == "what he said"


def test_a_graphics_only_cue_uses_the_screen_text_style() -> None:
    script = render_ass([cue(lines=("A CARD", "AND A SECOND"), graphics_count=2)])
    (event,) = events(script)
    assert ",ScreenText," in event
    assert "{\\i1" not in event


def test_graphics_precede_dialogue_in_both_writers() -> None:
    mixed = [cue(lines=("A CARD", "what he said"), graphics_count=1)]
    ass_event = events(render_ass(mixed))[0]
    assert ass_event.index("A CARD") < ass_event.index("what he said")
    srt_block = render_srt(mixed).splitlines()
    assert srt_block.index("A CARD") < srt_block.index("what he said")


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
    with pytest.raises(AssError, match="inside cue 1"):
        render_ass([cue(1, 0, 2_000), cue(2, 1_500, 3_000)])


def test_a_missing_style_is_named_in_the_error() -> None:
    from subsmith.pipeline.ass import DIALOGUE_STYLE

    with pytest.raises(AssError, match="ScreenText"):
        render_ass([cue()], styles=(DIALOGUE_STYLE,))


def test_write_refuses_to_clobber_and_then_backs_up(tmp_path: Path) -> None:
    target = tmp_path / "out.ass"
    write_ass([cue()], target)
    with pytest.raises(AssExistsError):
        write_ass([cue(lines=("changed",))], target)
    assert "hello there" in target.read_text(encoding="utf-8")
    write_ass([cue(lines=("changed",))], target, overwrite=True)
    assert "changed" in target.read_text(encoding="utf-8")
    assert (tmp_path / "out.ass.bak").is_file()
