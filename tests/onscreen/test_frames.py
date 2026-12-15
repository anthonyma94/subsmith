"""Frames from the video: one still per sampled time, read out of ffmpeg's PPM output.

Every test answers from a built PPM payload or a fake capture, so none of them starts
ffmpeg or needs a video file. The argv is asserted from the outside, the way the stage's
sampling rule is: the frame source must ask for exactly the time the sampler chose.
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest

from subsmith.onscreen.frames import (
    FfmpegFrameSource,
    FrameError,
    SubprocessCapture,
    frame_argv,
    parse_ppm,
)

WIDTH = 3
HEIGHT = 2
BODY = bytes([0x11, 0x22, 0x33]) * (WIDTH * HEIGHT)


def ppm(*, width: int = WIDTH, height: int = HEIGHT, header: bytes = b"") -> bytes:
    """A binary PPM still with `header` spliced in, as ffmpeg writes one."""
    return b"P6\n" + header + b"%d %d\n255\n" % (width, height) + BODY


class FakeCapture:
    """Answers every command with one payload and records the commands."""

    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.argvs: list[list[str]] = []

    def capture(self, argv: Sequence[str]) -> bytes:
        self.argvs.append(list(argv))
        return self.payload


def test_a_still_becomes_a_frame_with_the_size_its_header_states() -> None:
    capture = FakeCapture(ppm())

    frame = FfmpegFrameSource("input.mkv", capture=capture).frame_at(2000)

    assert (frame.time_ms, frame.width, frame.height) == (2000, WIDTH, HEIGHT)
    assert frame.pixels == BODY


def test_the_seek_asks_for_exactly_the_sampled_time(tmp_path: Path) -> None:
    capture = FakeCapture(ppm())

    FfmpegFrameSource(tmp_path / "input.mkv", capture=capture).frame_at(2500)

    argv = capture.argvs[0]
    assert argv[argv.index("-ss") + 1] == "2.500"
    assert argv[argv.index("-i") + 1] == str(tmp_path / "input.mkv")
    assert argv[argv.index("-frames:v") + 1] == "1"


def test_a_header_comment_does_not_hide_the_size() -> None:
    width, height, pixels = parse_ppm(ppm(header=b"# written by a test\n"))

    assert (width, height) == (WIDTH, HEIGHT)
    assert pixels == BODY


def test_a_short_payload_is_refused_with_both_sizes() -> None:
    with pytest.raises(FrameError, match=r"the still is 15 bytes; a 3x2 RGB picture is 18"):
        parse_ppm(ppm()[:-3])


def test_a_payload_that_is_not_a_ppm_is_refused() -> None:
    with pytest.raises(FrameError, match="no P6 header"):
        parse_ppm(b"\x89PNG\r\n\x1a\n")


def test_a_time_the_video_does_not_reach_is_refused_by_name(tmp_path: Path) -> None:
    capture = FakeCapture(b"")

    with pytest.raises(FrameError, match=r"no frame at 9000 ms from .*input.mkv"):
        FfmpegFrameSource(tmp_path / "input.mkv", capture=capture).frame_at(9000)


def test_a_failed_ffmpeg_reports_its_own_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def failed(argv: Sequence[str], **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(returncode=1, stdout=b"", stderr=b"Invalid data found\n")

    monkeypatch.setattr(subprocess, "run", failed)

    with pytest.raises(FrameError, match="Invalid data found"):
        SubprocessCapture().capture(frame_argv(tmp_path / "input.mkv", 0))


def test_a_capture_that_cannot_start_reports_a_frame_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def missing(argv: Sequence[str], **kwargs: object) -> SimpleNamespace:
        raise FileNotFoundError(2, "No such file or directory", argv[0])

    monkeypatch.setattr(subprocess, "run", missing)

    with pytest.raises(FrameError, match="could not be started"):
        SubprocessCapture().capture(frame_argv(tmp_path / "input.mkv", 0))
