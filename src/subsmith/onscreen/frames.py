"""Frames from the video itself: one still per sample, decoded by ffmpeg.

The stage samples once a second, and each sample seeks to its own time and asks for one
still rather than striding the whole file, so a two hour video costs the same per frame as
a short clip. The still arrives on stdout as a binary PPM, which carries its own width and
height in its header, so the box coordinates later stages report are already in source
pixels and nothing here has to guess the picture's size.

No frame is written to disk. The capture seam is a separate, byte-oriented protocol rather
than the text runner ingest uses, because PPM pixels are not text; the tests answer from a
built PPM payload, so no test needs ffmpeg or a video file.
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from subsmith.onscreen.run import OnscreenError
from subsmith.onscreen.types import Frame

FFMPEG = "ffmpeg"
PPM_MAGIC = b"P6"
PPM_MAXVAL = 255
CHANNELS = 3
_DETAIL_LIMIT = 400
_WHITESPACE = b" \t\r\n"


class FrameError(OnscreenError):
    """A sampled frame could not be read back, and the time it was asked for is named."""


class FrameCapture(Protocol):
    """The seam one still comes through: a command in, its standard output out."""

    def capture(self, argv: Sequence[str]) -> bytes:
        """Run one command and return stdout, raising `FrameError` if it failed."""
        ...


@dataclass(frozen=True, slots=True)
class SubprocessCapture:
    """The real capture: the only code in this module that starts a process."""

    def capture(self, argv: Sequence[str]) -> bytes:
        try:
            completed = subprocess.run(list(argv), capture_output=True, check=False)
        except OSError as error:
            raise FrameError(f"ffmpeg could not be started: {error}") from error
        if completed.returncode != 0:
            detail = completed.stderr.decode("utf-8", "replace").strip()[:_DETAIL_LIMIT]
            raise FrameError(f"ffmpeg could not read a frame: {detail or 'no error text'}")
        return completed.stdout


def frame_argv(video: Path, time_ms: int) -> list[str]:
    """One ffmpeg call that decodes the still at `time_ms` as a PPM on stdout.

    The seek sits before the input so ffmpeg jumps to the key frame and decodes forward
    from it, and the output timestamp restarts at zero, which is why the result is stamped
    with the time that was asked for rather than with anything ffmpeg reports.
    """
    return [
        FFMPEG,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{time_ms / 1000:.3f}",
        "-i",
        str(video),
        "-frames:v",
        "1",
        "-an",
        "-sn",
        "-dn",
        "-f",
        "image2pipe",
        "-vcodec",
        "ppm",
        "-pix_fmt",
        "rgb24",
        "-",
    ]


def _header_tokens(payload: bytes, wanted: int) -> tuple[tuple[bytes, ...], int]:
    """The first `wanted` header tokens, and the offset where the pixel bytes begin."""
    tokens: list[bytes] = []
    position = len(PPM_MAGIC)
    while len(tokens) < wanted:
        while position < len(payload):
            byte = payload[position : position + 1]
            if byte in _WHITESPACE:
                position += 1
            elif byte == b"#":
                newline = payload.find(b"\n", position)
                if newline < 0:
                    raise FrameError("the still's PPM header ends inside a comment")
                position = newline + 1
            else:
                break
        start = position
        while position < len(payload) and payload[position : position + 1] not in _WHITESPACE:
            position += 1
        if start == position:
            raise FrameError("the still's PPM header is missing a size")
        tokens.append(payload[start:position])
    # Exactly one whitespace byte separates the maxval from the pixels.
    return tuple(tokens), position + 1


def parse_ppm(payload: bytes) -> tuple[int, int, bytes]:
    """Width, height and packed RGB bytes from a binary PPM still.

    ffmpeg writes `P6`, the size, the maxval and then the pixels, and the pixels can hold
    any byte, so the header is read forward from the start and the body is taken as the
    rest of the payload.
    """
    if not payload.startswith(PPM_MAGIC):
        raise FrameError("the still is not a binary PPM (no P6 header)")
    (raw_width, raw_height, raw_maxval), offset = _header_tokens(payload, 3)
    try:
        width, height, maxval = int(raw_width), int(raw_height), int(raw_maxval)
    except ValueError as error:
        raise FrameError(f"the still's PPM header is not three numbers: {raw_width!r}") from error
    if width <= 0 or height <= 0:
        raise FrameError(f"the still reports a {width}x{height} picture")
    if maxval != PPM_MAXVAL:
        raise FrameError(f"the still's PPM maxval is {maxval}, not {PPM_MAXVAL}")
    pixels = payload[offset:]
    expected = width * height * CHANNELS
    if len(pixels) != expected:
        raise FrameError(
            f"the still is {len(pixels)} bytes; a {width}x{height} RGB picture is {expected}"
        )
    return width, height, pixels


class FfmpegFrameSource:
    """The `FrameSource` a job reads: one still per sampled time, decoded on demand."""

    def __init__(self, video: str | Path, *, capture: FrameCapture | None = None) -> None:
        self._video = Path(video)
        self._capture = capture if capture is not None else SubprocessCapture()

    def frame_at(self, time_ms: int) -> Frame:
        """The frame at `time_ms`, or a refusal naming the time and the file."""
        payload = self._capture.capture(frame_argv(self._video, time_ms))
        if not payload:
            raise FrameError(f"ffmpeg decoded no frame at {time_ms} ms from {self._video}")
        width, height, pixels = parse_ppm(payload)
        return Frame(time_ms=time_ms, width=width, height=height, pixels=pixels)


__all__ = [
    "CHANNELS",
    "FFMPEG",
    "PPM_MAGIC",
    "PPM_MAXVAL",
    "FfmpegFrameSource",
    "FrameCapture",
    "FrameError",
    "SubprocessCapture",
    "frame_argv",
    "parse_ppm",
]
