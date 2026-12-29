"""Frames from the video: one ffmpeg pass, stills read off its PPM stream.

Every test answers from a built PPM payload and scripted showinfo lines through a fake
process, so none of them starts ffmpeg or needs a video file. The argv is asserted from
the outside, the way the stage's sampling rule is: one pass for the whole video, no seek.
"""

import io
import subprocess
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import BinaryIO

import pytest

from subsmith.onscreen.frames import (
    FfmpegFrameSource,
    FrameError,
    SubprocessOpen,
    pass_argv,
    read_ppm,
)

WIDTH = 3
HEIGHT = 2
BODY = bytes([0x11, 0x22, 0x33]) * (WIDTH * HEIGHT)


def ppm(*, width: int = WIDTH, height: int = HEIGHT, header: bytes = b"") -> bytes:
    """A binary PPM still with `header` spliced in, as ffmpeg writes one."""
    return b"P6\n" + header + b"%d %d\n255\n" % (width, height) + BODY


def showinfo(pts_time: float) -> str:
    """One selected frame's showinfo line as ffmpeg prints it at info level."""
    return (
        "[Parsed_showinfo_1 @ 0x0] n:   0 pts: 0 "
        f"pts_time:{pts_time} duration: 1 fmt:rgb24 s:3x2 i:P iskey:1 type:I checksum:0"
    )


class FakeProcess:
    """A scripted decoder process: fixed stdout bytes, stderr lines and exit code."""

    def __init__(self, stdout: bytes, stderr: Sequence[str], *, code: int = 0) -> None:
        self.stdout: BinaryIO = io.BytesIO(stdout)
        self.stderr: BinaryIO = io.BytesIO(("".join(line + "\n" for line in stderr)).encode())
        self.code = code
        self.terminated = False
        self.killed = False
        self._ended = False

    def wait(self) -> int:
        self._ended = True
        return self.code

    def poll(self) -> int | None:
        return self.code if self._ended else None

    def terminate(self) -> None:
        self.terminated = True
        self._ended = True

    def kill(self) -> None:
        self.killed = True
        self._ended = True


class FakeOpen:
    """Hands out one scripted process and records the command it was asked to run."""

    def __init__(self, process: FakeProcess) -> None:
        self.process = process
        self.argvs: list[list[str]] = []

    def __call__(self, argv: Sequence[str]) -> FakeProcess:
        self.argvs.append(list(argv))
        return self.process


class SequenceOpen:
    """Hands out one scripted process per call, in order, recording each command."""

    def __init__(self, *processes: FakeProcess) -> None:
        self.processes = list(processes)
        self.argvs: list[list[str]] = []

    def __call__(self, argv: Sequence[str]) -> FakeProcess:
        self.argvs.append(list(argv))
        return self.processes.pop(0)


def test_the_pass_asks_for_first_frames_after_every_second_without_seeking(
    tmp_path: Path,
) -> None:
    argv = pass_argv(tmp_path / "input.mkv")

    assert "-ss" not in argv
    assert argv[argv.index("-i") + 1] == str(tmp_path / "input.mkv")
    assert argv[argv.index("-f") + 1] == "image2pipe"
    assert argv[argv.index("-vcodec") + 1] == "ppm"
    assert argv[argv.index("-pix_fmt") + 1] == "rgb24"
    assert argv[argv.index("-fps_mode") + 1] == "passthrough"
    for flag in ("-an", "-sn", "-dn"):
        assert flag in argv
    graph = argv[argv.index("-vf") + 1]
    assert graph == "select='isnan(prev_selected_t)+gte(t,floor(prev_selected_t)+1)',showinfo"


def test_a_restarted_pass_seeks_before_the_input(tmp_path: Path) -> None:
    argv = pass_argv(tmp_path / "input.mkv", start_ms=2000)

    assert argv[argv.index("-ss") + 1] == "2.000"
    assert argv.index("-ss") < argv.index("-i")


def test_stills_are_stamped_by_the_time_ffmpeg_reports(tmp_path: Path) -> None:
    process = FakeProcess(ppm() + ppm(), [showinfo(0.059), showinfo(1.027)])
    opener = FakeOpen(process)
    source = FfmpegFrameSource(tmp_path / "input.mkv", open=opener)

    frames = list(source.frames([0, 1000]))

    assert [frame.time_ms for frame in frames] == [0, 1000]
    assert [(frame.width, frame.height, frame.pixels) for frame in frames] == [
        (WIDTH, HEIGHT, BODY),
        (WIDTH, HEIGHT, BODY),
    ]
    assert opener.argvs == [pass_argv(tmp_path / "input.mkv")]
    assert process.killed is True


def test_a_second_without_a_still_is_absent_from_the_stream(tmp_path: Path) -> None:
    process = FakeProcess(ppm() + ppm(), [showinfo(0.0), showinfo(2.028)])
    source = FfmpegFrameSource(tmp_path / "input.mkv", open=FakeOpen(process))

    frames = list(source.frames([0, 1000, 2000]))

    assert [frame.time_ms for frame in frames] == [0, 2000]


def test_a_stream_shorter_than_the_samples_ends_cleanly(tmp_path: Path) -> None:
    process = FakeProcess(ppm(), [showinfo(0.0)], code=0)
    source = FfmpegFrameSource(tmp_path / "input.mkv", open=FakeOpen(process))

    frames = list(source.frames([0, 1000]))

    assert [frame.time_ms for frame in frames] == [0]


def test_stills_after_the_last_sample_are_not_read(tmp_path: Path) -> None:
    process = FakeProcess(ppm() * 3, [showinfo(0.0), showinfo(1.0), showinfo(2.0)])
    source = FfmpegFrameSource(tmp_path / "input.mkv", open=FakeOpen(process))

    frames = list(source.frames([0, 1000]))

    assert [frame.time_ms for frame in frames] == [0, 1000]
    assert process.killed is True


def test_a_failed_pass_restarts_before_the_sample_it_reached(tmp_path: Path) -> None:
    first = FakeProcess(
        ppm() * 6,
        [
            showinfo(0),
            showinfo(1),
            showinfo(2),
            showinfo(3),
            showinfo(4),
            showinfo(5),
            "Invalid data found",
        ],
        code=1,
    )
    second = FakeProcess(
        ppm() * 5,
        [showinfo(0), showinfo(1), showinfo(2), showinfo(3), showinfo(4)],
        code=0,
    )
    opener = SequenceOpen(first, second)
    source = FfmpegFrameSource(tmp_path / "input.mkv", open=opener)

    frames = list(source.frames([0, 1000, 2000, 3000, 4000, 5000, 6000]))

    assert [frame.time_ms for frame in frames] == [0, 1000, 2000, 3000, 4000, 5000, 6000]
    assert len(opener.argvs) == 2
    assert opener.argvs[1][opener.argvs[1].index("-ss") + 1] == "2.000"
    assert any(
        "failed at the 5000 ms sample" in note
        and "Invalid data found" in note
        and "restarted from 2000 ms" in note
        for note in source.notes
    )


def test_a_stream_that_fails_again_without_progress_stops_retrying(tmp_path: Path) -> None:
    first = FakeProcess(ppm() * 2, [showinfo(0), showinfo(1), "corrupt packet"], code=1)
    second = FakeProcess(b"", ["still broken"], code=1)
    opener = SequenceOpen(first, second)
    source = FfmpegFrameSource(tmp_path / "input.mkv", open=opener)

    with pytest.raises(FrameError, match=r"exit 1\): still broken"):
        list(source.frames([0, 1000, 2000]))

    assert len(opener.argvs) == 2
    assert "stopped retrying" in source.notes[-1]
    assert "1000 ms sample" in source.notes[-1]


def test_a_retry_that_exits_cleanly_with_no_new_still_stops_retrying(tmp_path: Path) -> None:
    first = FakeProcess(ppm() * 2, [showinfo(0), showinfo(1), "boom"], code=1)
    second = FakeProcess(ppm() * 2, [showinfo(0), showinfo(1)], code=0)
    opener = SequenceOpen(first, second)
    source = FfmpegFrameSource(tmp_path / "input.mkv", open=opener)
    seen: list[int] = []

    with pytest.raises(FrameError, match=r"exit 1\): boom"):
        for frame in source.frames([0, 1000, 2000, 3000]):
            seen.append(frame.time_ms)

    assert seen == [0, 1000]
    assert len(opener.argvs) == 2
    assert "stopped retrying" in source.notes[-1]
    assert "1000 ms sample" in source.notes[-1]
    assert "exit 1" in source.notes[-1]


def test_a_restart_before_three_seconds_clamps_to_zero_and_keeps_stamps(
    tmp_path: Path,
) -> None:
    first = FakeProcess(ppm() * 2, [showinfo(0), showinfo(1), "boom"], code=1)
    second = FakeProcess(
        ppm() * 4,
        [showinfo(0), showinfo(1), showinfo(2), showinfo(3)],
        code=0,
    )
    opener = SequenceOpen(first, second)
    source = FfmpegFrameSource(tmp_path / "input.mkv", open=opener)

    frames = list(source.frames([0, 1000, 2000, 3000]))

    assert [frame.time_ms for frame in frames] == [0, 1000, 2000, 3000]
    assert len(opener.argvs) == 2
    assert "-ss" not in opener.argvs[1]
    assert any(
        "failed at the 1000 ms sample" in note and "restarted from 0 ms" in note
        for note in source.notes
    )


def test_a_stream_that_keeps_making_progress_stops_at_the_restart_cap(tmp_path: Path) -> None:
    attempts = [
        FakeProcess(ppm() * 2, [showinfo(0), showinfo(1), "corrupt"], code=1),
        FakeProcess(ppm() * 3, [showinfo(0), showinfo(1), showinfo(2), "corrupt"], code=1),
        FakeProcess(
            ppm() * 4,
            [showinfo(0), showinfo(1), showinfo(2), showinfo(3), "corrupt"],
            code=1,
        ),
        FakeProcess(
            ppm() * 5,
            [showinfo(0), showinfo(1), showinfo(2), showinfo(3), showinfo(4), "corrupt"],
            code=1,
        ),
        FakeProcess(
            ppm() * 5,
            [showinfo(0), showinfo(1), showinfo(2), showinfo(3), showinfo(4), "corrupt"],
            code=1,
        ),
        FakeProcess(
            ppm() * 5,
            [showinfo(0), showinfo(1), showinfo(2), showinfo(3), showinfo(4), "corrupt"],
            code=1,
        ),
    ]
    opener = SequenceOpen(*attempts)
    source = FfmpegFrameSource(tmp_path / "input.mkv", open=opener)
    seen: list[int] = []

    with pytest.raises(FrameError, match=r"exit 1\): corrupt"):
        for frame in source.frames([second * 1000 for second in range(10)]):
            seen.append(frame.time_ms)

    assert seen == [second * 1000 for second in range(7)]
    assert len(opener.argvs) == 6
    assert len(source.notes) == 6
    assert "stopped retrying" in source.notes[-1]
    assert "6000 ms sample" in source.notes[-1]


def test_a_truncated_still_is_refused_after_retrying(tmp_path: Path) -> None:
    first = FakeProcess(ppm()[:-3], [showinfo(0.0)])
    second = FakeProcess(ppm()[:-3], [showinfo(0.0)])
    opener = SequenceOpen(first, second)
    source = FfmpegFrameSource(tmp_path / "input.mkv", open=opener)

    with pytest.raises(FrameError, match=r"the PPM stream ended after"):
        list(source.frames([0]))

    assert len(opener.argvs) == 2
    assert "stopped retrying" in source.notes[-1]


def test_a_still_carried_with_no_time_in_the_log_is_refused(tmp_path: Path) -> None:
    first = FakeProcess(ppm(), [])
    second = FakeProcess(ppm(), [])
    opener = SequenceOpen(first, second)
    source = FfmpegFrameSource(tmp_path / "input.mkv", open=opener)

    with pytest.raises(FrameError, match="printed no time for a still"):
        list(source.frames([0]))

    assert len(opener.argvs) == 2


def test_read_ppm_reads_stills_in_order_and_ends_cleanly() -> None:
    stream = io.BytesIO(ppm(header=b"# written by a test\n") + ppm())

    first = read_ppm(stream)
    second = read_ppm(stream)
    end = read_ppm(stream)

    assert first == (WIDTH, HEIGHT, BODY)
    assert second == (WIDTH, HEIGHT, BODY)
    assert end is None


def test_read_ppm_refuses_a_malformed_header_and_names_the_cause() -> None:
    cases = (
        (b"P3\n3 2\n255\n", "no P6 header"),
        (b"P6\nwide 2\n255\n", r"not three numbers: b'wide'"),
        (b"P6\n0 2\n255\n", "reports a 0x2 picture"),
        (b"P6\n3 2\n65535\n", "maxval is 65535, not 255"),
        (b"P6\n3 2", "header ended before its size"),
    )
    for payload, cause in cases:
        with pytest.raises(FrameError, match=cause):
            read_ppm(io.BytesIO(payload))


def test_read_ppm_refuses_a_truncated_picture() -> None:
    with pytest.raises(FrameError, match=r"the PPM stream ended after 15 of 18 pixel bytes"):
        read_ppm(io.BytesIO(ppm()[:-3]))


def test_a_missing_ffmpeg_binary_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def missing(argv: Sequence[str], **kwargs: object) -> SimpleNamespace:
        raise FileNotFoundError(2, "No such file or directory", argv[0])

    monkeypatch.setattr(subprocess, "Popen", missing)
    with pytest.raises(FrameError, match="could not be started"):
        SubprocessOpen()(pass_argv(tmp_path / "input.mkv"))
