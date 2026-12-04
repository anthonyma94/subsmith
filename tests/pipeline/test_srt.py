"""SRT output: atomic, sequential, well-formed, and never silently overwritten.

Named after the acceptance assertion each test protects: OUT6.1 a strict reader accepts
every block, OUT6.2 sequential indices and strictly increasing times, OUT6.3 the existing
file and its `.bak`, OUT6.6 hours past 99, plus FT5.7 (the display offset applies to the
written copy only) and the atomic-write promise from the design doc.

Every test writes only inside pytest's `tmp_path`.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

from subsmith.pipeline.srt import (
    SrtError,
    SrtExistsError,
    format_timestamp,
    render_srt,
    write_srt,
)
from subsmith.pipeline.types import Cue

# A strict reader: indices are bare integers, the time line has exactly one arrow, hours
# are two or more digits, and every block carries at least one non-blank text line.
BLOCK = re.compile(
    r"^(?P<index>\d+)\n"
    r"(?P<start>\d{2,}:\d{2}:\d{2},\d{3}) --> (?P<end>\d{2,}:\d{2}:\d{2},\d{3})\n"
    r"(?P<text>(?:[^\n]+\n)+)$"
)

EXPECTED = """\
1
00:00:01,240 --> 00:00:02,740
You came early.

2
00:00:03,400 --> 00:00:04,860
Is something
going on?
"""


def cue(id: int, start_ms: int, end_ms: int, *lines: str) -> Cue:
    return Cue(id=id, start_ms=start_ms, end_ms=end_ms, lines=lines)


def parse_srt(text: str) -> list[tuple[int, str, str, list[str]]]:
    """Parse with BLOCK only: a malformed index, arrow or empty text fails here."""
    assert text.endswith("\n"), "an SRT file ends with a newline"
    blocks = text[:-1].split("\n\n")
    parsed: list[tuple[int, str, str, list[str]]] = []
    for block in blocks:
        match = BLOCK.match(block + "\n")
        assert match is not None, f"block does not parse as SRT: {block!r}"
        body = [line for line in match.group("text").split("\n") if line]
        assert all(line.strip() for line in body), "a cue has a blank display line"
        parsed.append((int(match.group("index")), match.group("start"), match.group("end"), body))
    return parsed


def test_format_timestamp_pads_each_field() -> None:
    assert format_timestamp(0) == "00:00:00,000"
    assert format_timestamp(61_001) == "00:01:01,001"
    assert format_timestamp(3_600_000) == "01:00:00,000"


def test_format_timestamp_keeps_hours_past_99() -> None:
    # OUT6.6: a 100 hour cue is 360,000,000 ms and must not be wrapped or truncated.
    assert format_timestamp(360_000_000) == "100:00:00,000"
    assert format_timestamp(360_000_000 + 2_345) == "100:00:02,345"


def test_render_writes_the_expected_bytes() -> None:
    cues = [
        cue(1, 1_240, 2_740, "You came early."),
        cue(2, 3_400, 4_860, "Is something", "going on?"),
    ]
    assert render_srt(cues) == EXPECTED


def test_rendered_blocks_pass_a_strict_reader() -> None:
    # OUT6.1
    blocks = parse_srt(render_srt([cue(1, 1_240, 2_740, "You came early.")]))
    assert len(blocks) == 1
    assert blocks[0][0] == 1


def test_indices_are_sequential_from_one_and_times_never_overlap() -> None:
    # OUT6.2. Cue ids are not the index; the writer numbers blocks itself.
    cues = [
        cue(10, 0, 1_000, "first"),
        cue(20, 1_000, 2_000, "second"),
        cue(30, 2_500, 3_000, "third"),
    ]
    blocks = parse_srt(render_srt(cues))
    assert [block[0] for block in blocks] == [1, 2, 3]
    assert [block[1] for block in blocks] == [
        "00:00:00,000",
        "00:00:01,000",
        "00:00:02,500",
    ]
    assert [block[2] for block in blocks] == [
        "00:00:01,000",
        "00:00:02,000",
        "00:00:03,000",
    ]


def test_hours_past_99_render_and_parse() -> None:
    # OUT6.6: the synthetic 100 hour cue from the spec.
    blocks = parse_srt(render_srt([cue(1, 360_000_000, 360_002_000, "still here")]))
    assert blocks[0][1] == "100:00:00,000"
    assert blocks[0][2] == "100:00:02,000"


def test_display_offset_shifts_the_written_copy_only() -> None:
    # FT5.7: the stored cue keeps its unshifted values.
    original = cue(1, 1_000, 2_000, "shifted at write")
    text = render_srt([original], offset_ms=500)
    assert original.start_ms == 1_000
    assert original.end_ms == 2_000
    assert "00:00:01,500 --> 00:00:02,500" in text


def test_offset_that_would_put_a_cue_before_zero_is_refused() -> None:
    with pytest.raises(SrtError):
        render_srt([cue(1, 200, 1_000, "too early")], offset_ms=-500)


def test_render_refuses_cues_that_overlap() -> None:
    with pytest.raises(SrtError):
        render_srt([cue(1, 0, 2_000, "first"), cue(2, 1_500, 3_000, "second")])


def test_render_refuses_cues_out_of_order() -> None:
    with pytest.raises(SrtError):
        render_srt([cue(1, 5_000, 6_000, "later"), cue(2, 0, 1_000, "earlier")])


def test_empty_cue_list_renders_nothing() -> None:
    assert render_srt([]) == ""


def test_write_creates_one_file_and_leaves_no_temporary(tmp_path: Path) -> None:
    target = tmp_path / "episode.en.srt"
    returned = write_srt([cue(1, 0, 1_000, "hello")], target)
    assert returned == target
    assert target.read_text(encoding="utf-8") == "1\n00:00:00,000 --> 00:00:01,000\nhello\n"
    assert [entry.name for entry in tmp_path.iterdir()] == [target.name]


def test_write_keeps_utf8_text_intact(tmp_path: Path) -> None:
    target = tmp_path / "episode.en.srt"
    write_srt([cue(1, 1_240, 2_740, "오늘은 일찍 왔네요.")], target)
    assert "오늘은 일찍 왔네요." in target.read_text(encoding="utf-8")


def test_existing_file_is_not_overwritten_without_the_flag(tmp_path: Path) -> None:
    # OUT6.3. The refusal comes before anything is written, and no `.bak` appears.
    target = tmp_path / "episode.en.srt"
    target.write_text("keep me\n", encoding="utf-8")
    with pytest.raises(SrtExistsError):
        write_srt([cue(1, 0, 1_000, "new")], target)
    assert target.read_text(encoding="utf-8") == "keep me\n"
    assert not (tmp_path / "episode.en.srt.bak").exists()
    assert [entry.name for entry in tmp_path.iterdir()] == [target.name]


def test_overwrite_keeps_the_previous_file_as_bak(tmp_path: Path) -> None:
    # OUT6.3. The old bytes survive in `.bak`, the new cue set is in the target.
    target = tmp_path / "episode.en.srt"
    target.write_text("old bytes\n", encoding="utf-8")
    write_srt([cue(1, 0, 1_000, "new")], target, overwrite=True)
    assert (tmp_path / "episode.en.srt.bak").read_text(encoding="utf-8") == "old bytes\n"
    assert "new" in target.read_text(encoding="utf-8")


def test_failed_replace_removes_the_temporary_and_leaves_the_target_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "episode.en.srt"

    def refuse(source: object, destination: object) -> None:
        raise OSError("simulated rename failure")

    monkeypatch.setattr("subsmith.pipeline.atomic.os.replace", refuse)
    with pytest.raises(OSError):
        write_srt([cue(1, 0, 1_000, "hello")], target)
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_failed_overwrite_puts_the_old_file_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "episode.en.srt"
    target.write_text("old bytes\n", encoding="utf-8")
    real_replace = os.replace
    calls = 0

    def fail_second(source: object, destination: object) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("simulated rename failure")
        real_replace(source, destination)  # type: ignore[arg-type]

    monkeypatch.setattr("subsmith.pipeline.atomic.os.replace", fail_second)
    with pytest.raises(OSError):
        write_srt([cue(1, 0, 1_000, "new")], target, overwrite=True)
    assert target.read_text(encoding="utf-8") == "old bytes\n"
    assert [entry.name for entry in tmp_path.iterdir()] == [target.name]


def test_overwrite_renames_the_old_file_before_the_new_one_lands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "episode.en.srt"
    target.write_text("old bytes\n", encoding="utf-8")
    calls: list[tuple[str, str]] = []
    real_replace = os.replace

    def record(source: object, destination: object) -> None:
        calls.append((str(source), str(destination)))
        real_replace(source, destination)  # type: ignore[arg-type]

    monkeypatch.setattr("subsmith.pipeline.atomic.os.replace", record)
    write_srt([cue(1, 0, 1_000, "new")], target, overwrite=True)
    assert calls[-2][1].endswith(".bak")
    assert calls[-1][1] == str(target)
