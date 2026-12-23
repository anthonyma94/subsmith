"""SRT output: atomic, sequential, well-formed, and never silently overwritten.

Each test is named after the behaviour it protects: a strict reader accepts every block;
sequential indices and strictly increasing times; the existing file and its `.bak`; hours
past 99; the display offset applying to the written copy only; and the atomic write that
never leaves a half-written file behind.

Every test writes only inside pytest's `tmp_path`.
"""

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


@pytest.mark.parametrize(
    ("ms", "expected"),
    [
        (0, "00:00:00,000"),
        (61_001, "00:01:01,001"),
        # A 100 hour cue is 360,000,000 ms and must not be wrapped or truncated.
        (360_002_345, "100:00:02,345"),
    ],
)
def test_format_timestamp_pads_each_field(ms: int, expected: str) -> None:
    assert format_timestamp(ms) == expected


def test_render_writes_the_expected_bytes() -> None:
    cues = [
        cue(1, 1_240, 2_740, "You came early."),
        cue(2, 3_400, 4_860, "Is something", "going on?"),
    ]
    assert render_srt(cues) == EXPECTED


def test_indices_are_sequential_from_one_and_times_never_overlap() -> None:
    # Cue ids are not the index; the writer numbers blocks itself.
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


def test_display_offset_shifts_the_written_copy_only_and_refuses_a_negative_result() -> None:
    # The stored cue keeps its unshifted values.
    original = cue(1, 1_000, 2_000, "shifted at write")
    text = render_srt([original], offset_ms=500)
    assert original.start_ms == 1_000
    assert original.end_ms == 2_000
    assert "00:00:01,500 --> 00:00:02,500" in text

    with pytest.raises(SrtError):
        render_srt([cue(1, 200, 1_000, "too early")], offset_ms=-500)


def test_cue_edges_round_to_the_shared_centisecond_grid() -> None:
    # The ASS format carries centiseconds, so the SRT rounds to the same 10 ms grid
    # and the two files name the same millisecond for every event.
    text = render_srt([cue(1, 1_124, 2_646, "rounded")])
    assert "00:00:01,120 --> 00:00:02,650" in text


def test_render_refuses_cues_that_overlap_or_are_out_of_order() -> None:
    cases = [
        [cue(1, 0, 2_000, "first"), cue(2, 1_500, 3_000, "second")],
        [cue(1, 5_000, 6_000, "later"), cue(2, 0, 1_000, "earlier")],
    ]
    for cues in cases:
        with pytest.raises(SrtError):
            render_srt(cues)


def test_empty_cue_list_renders_nothing() -> None:
    assert render_srt([]) == ""


def test_write_creates_one_utf8_file_and_leaves_no_temporary(tmp_path: Path) -> None:
    target = tmp_path / "episode.en.srt"
    returned = write_srt(
        [cue(1, 0, 1_000, "hello"), cue(2, 1_500, 2_500, "오늘은 일찍 왔네요.")],
        target,
    )
    assert returned == target
    assert target.read_text(encoding="utf-8") == (
        "1\n00:00:00,000 --> 00:00:01,000\nhello\n\n"
        "2\n00:00:01,500 --> 00:00:02,500\n오늘은 일찍 왔네요.\n"
    )
    assert [entry.name for entry in tmp_path.iterdir()] == [target.name]


def test_write_refuses_to_clobber_and_then_keeps_a_bak(tmp_path: Path) -> None:
    target = tmp_path / "episode.en.srt"
    target.write_text("old bytes\n", encoding="utf-8")
    with pytest.raises(SrtExistsError):
        write_srt([cue(1, 0, 1_000, "new")], target)
    assert target.read_text(encoding="utf-8") == "old bytes\n"
    assert not (tmp_path / "episode.en.srt.bak").exists()
    assert [entry.name for entry in tmp_path.iterdir()] == [target.name]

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
