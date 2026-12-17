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


def ass_ms(stamp: str) -> int:
    hours, minutes, seconds = stamp.split(":")
    whole, centiseconds = seconds.split(".")
    return ((int(hours) * 60 + int(minutes)) * 60 + int(whole)) * 1000 + int(centiseconds) * 10


def event_times(script: str) -> list[tuple[int, int]]:
    return [
        (ass_ms(stamp), ass_ms(end))
        for _, stamp, end, *_ in (line.split(",", 3) for line in events(script))
    ]


def srt_times(text: str) -> list[tuple[int, int]]:
    parsed: list[tuple[int, int]] = []
    for line in text.splitlines():
        if " --> " not in line:
            continue
        start, end = line.split(" --> ")
        parsed.append((srt_ms(start), srt_ms(end)))
    return parsed


def srt_ms(stamp: str) -> int:
    hours, minutes, seconds = stamp.split(":")
    whole, millis = seconds.split(",")
    return ((int(hours) * 60 + int(minutes)) * 60 + int(whole)) * 1000 + int(millis)


@pytest.mark.parametrize(
    ("ms", "expected"),
    [
        (0, "0:00:00.00"),
        (3_723_450, "1:02:03.45"),
        # Milliseconds round half up onto the centisecond grid.
        (1_234, "0:00:01.23"),
        (1_235, "0:00:01.24"),
        (59_995, "0:01:00.00"),
        # Hours are unbounded.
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


def test_the_script_parses_with_one_info_block_both_styles_and_ordered_events() -> None:
    script = render_ass(
        [
            cue(1, 1_000, 3_000),
            cue(2, 4_000, 5_500, lines=("A CARD", "what he said"), graphics_count=1),
        ]
    )
    headers = [line for line in script.splitlines() if line.startswith("[") and line.endswith("]")]
    assert headers == ["[Script Info]", "[V4+ Styles]", "[Events]"]
    styles = [
        line.removeprefix("Style: ").split(",", 1)[0]
        for line in script.splitlines()
        if line.startswith("Style: ")
    ]
    assert styles == ["Dialogue", "ScreenText"]
    parsed = event_times(script)
    assert len(parsed) == 2
    assert all(start < end for start, end in parsed)


def test_a_cue_shorter_than_the_shared_precision_is_refused() -> None:
    with pytest.raises(AssError, match="10 ms"):
        render_ass([cue(1, 1_001, 1_004)])


def test_srt_and_ass_events_agree_on_the_millisecond_for_the_same_cues_and_offset() -> None:
    cues = [cue(1, 1_234, 2_740), cue(2, 3_333, 4_007)]

    srt = render_srt(cues, offset_ms=123)
    script = render_ass(cues, offset_ms=123)

    expected = [(1_360, 2_860), (3_460, 4_130)]
    assert srt_times(srt) == expected
    assert event_times(script) == expected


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
