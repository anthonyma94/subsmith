"""Frames from the video itself: one still per sampled second, read from one ffmpeg pass.

A single ffmpeg process decodes the file once and keeps the first frame at or after every
whole second: the filter's `prev_selected_t` state selects the same frame a seek to that
second returns. The stills arrive on stdout as a sequence of binary PPM images, and each
selected frame's timestamp is read from the `showinfo` line on stderr, so a still carries
the second it belongs to instead of an ordinal. A reader thread drains stderr while the
stream is parsed, so showinfo lines never fill a pipe and stall ffmpeg.

When ffmpeg stops before the stream ends, the point it reached is recorded as a note and
the pass is restarted a few seconds before that point, skipping stills already read, so a
glitch costs a restart instead of every remaining second. The retries are bounded.

No frame is written to disk. The seam is `OpenProcess`, so tests answer from built PPM
payloads and scripted showinfo lines without starting ffmpeg or touching a video file.
"""

from __future__ import annotations

import queue
import re
import subprocess
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Protocol

from subsmith.onscreen.run import OnscreenError
from subsmith.onscreen.types import Frame

FFMPEG = "ffmpeg"
PPM_MAGIC = b"P6"
PPM_MAXVAL = 255
CHANNELS = 3
_DETAIL_LIMIT = 400
_ERROR_LINES = 8
_WHITESPACE = b" \t\r\n"
_PTS_TIME = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")

# A failed pass is restarted this many milliseconds before the last still it produced,
# so the restart overlaps what was already read instead of starting after it.
RETRY_BACK_MS = 3000
# Total restarts one run may spend on a stream that keeps failing.
MAX_RESTARTS = 5

# Keep the first frame at or after every whole second. `floor(t)` advances the threshold
# to the next second only when a frame's own second has been passed, so drift never
# accumulates and the choice matches a seek to that second.
_SELECT = "select='isnan(prev_selected_t)+gte(t,floor(prev_selected_t)+1)',showinfo"


class FrameError(OnscreenError):
    """A sampled frame could not be read back, and the time it was asked for is named."""


class ProcessStream(Protocol):
    """The pipes of one running decoder: stdout bytes, stderr lines, exit state."""

    @property
    def stdout(self) -> IO[bytes]:
        """Where the PPM stills arrive."""
        ...

    @property
    def stderr(self) -> IO[bytes]:
        """Where ffmpeg writes its log lines, showinfo included."""
        ...

    def wait(self) -> int:
        """Wait for the process and return its exit code."""
        ...

    def poll(self) -> int | None:
        """Return the exit code if the process has ended, else None."""
        ...

    def terminate(self) -> None:
        """Ask the process to stop."""
        ...

    def kill(self) -> None:
        """Stop the process immediately."""
        ...


OpenProcess = Callable[[Sequence[str]], ProcessStream]


@dataclass(frozen=True, slots=True)
class _PopenStream:
    """The real process behind `ProcessStream`, with both pipes non-optional."""

    process: subprocess.Popen[bytes]
    stdout: IO[bytes]
    stderr: IO[bytes]

    def wait(self) -> int:
        return self.process.wait()

    def poll(self) -> int | None:
        return self.process.poll()

    def terminate(self) -> None:
        self.process.terminate()

    def kill(self) -> None:
        self.process.kill()


class SubprocessOpen:
    """The real opener: one ffmpeg process with piped stdout and stderr."""

    def __call__(self, argv: Sequence[str]) -> ProcessStream:
        try:
            process = subprocess.Popen(
                list(argv),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except OSError as error:
            raise FrameError(f"ffmpeg could not be started: {error}") from error
        if process.stdout is None or process.stderr is None:  # pragma: no cover - PIPEs set
            raise FrameError("ffmpeg was started without both pipes")
        return _PopenStream(process=process, stdout=process.stdout, stderr=process.stderr)


def pass_argv(video: Path, *, start_ms: int = 0) -> list[str]:
    """One ffmpeg pass that writes the sampled stills as an RGB PPM stream on stdout.

    `start_ms` seeks the input that many milliseconds in, so a restarted pass begins
    before the second that failed; the filter's ticks are then relative to that seek and
    the caller adds the offset back. `-fps_mode passthrough` disables output frame
    duplication, so stdout carries exactly the frames the `select` filter kept; audio,
    subtitle and data streams are skipped because only the picture is read.
    """
    argv = [FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "info"]
    if start_ms > 0:
        argv += ["-ss", f"{start_ms / 1000:.3f}"]
    argv += [
        "-i",
        str(video),
        "-an",
        "-sn",
        "-dn",
        "-vf",
        _SELECT,
        "-pix_fmt",
        "rgb24",
        "-fps_mode",
        "passthrough",
        "-f",
        "image2pipe",
        "-vcodec",
        "ppm",
        "-",
    ]
    return argv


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
    """Width, height and packed RGB bytes from a binary PPM still held in memory."""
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


def _next_token(stream: IO[bytes], *, first: bool) -> bytes | None:
    """One PPM header token from `stream`, skipping whitespace and comments.

    Returns None only when the stream is already at its end before any token of a still.
    """
    while True:
        byte = stream.read(1)
        if byte == b"":
            if first:
                return None
            raise FrameError("the still's PPM header ended before its size")
        if byte in _WHITESPACE:
            continue
        if byte == b"#":
            while True:
                comment = stream.read(1)
                if comment in (b"", b"\n"):
                    break
            continue
        break
    token = bytearray()
    while byte not in _WHITESPACE:
        token.extend(byte)
        byte = stream.read(1)
        if byte == b"":
            break
    return bytes(token)


def _read_exact(stream: IO[bytes], count: int) -> bytes:
    """Read exactly `count` bytes from the stream or refuse a truncated picture."""
    chunks: list[bytes] = []
    remaining = count
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise FrameError(
                f"the PPM stream ended after {count - remaining} of {count} pixel bytes"
            )
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def read_ppm(stream: IO[bytes]) -> tuple[int, int, bytes] | None:
    """The next binary PPM still from `stream`, or None at a clean end of stream."""
    tokens: list[bytes] = []
    while len(tokens) < 4:
        token = _next_token(stream, first=not tokens)
        if token is None:
            return None
        tokens.append(token)
    if tokens[0] != PPM_MAGIC:
        raise FrameError("the still is not a binary PPM (no P6 header)")
    try:
        width, height, maxval = int(tokens[1]), int(tokens[2]), int(tokens[3])
    except ValueError as error:
        raise FrameError(f"the still's PPM header is not three numbers: {tokens[1]!r}") from error
    if width <= 0 or height <= 0:
        raise FrameError(f"the still reports a {width}x{height} picture")
    if maxval != PPM_MAXVAL:
        raise FrameError(f"the still's PPM maxval is {maxval}, not {PPM_MAXVAL}")
    pixels = _read_exact(stream, width * height * CHANNELS)
    return width, height, pixels


def _drain_stderr(
    stream: IO[bytes],
    stamps: queue.Queue[float | None],
    errors: list[str],
) -> None:
    """Read ffmpeg's stderr to its end, queueing each still's time and keeping errors."""
    try:
        for raw in stream:
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            match = _PTS_TIME.search(line) if "Parsed_showinfo" in line else None
            if match is not None:
                stamps.put(float(match.group(1)))
            elif line.strip():
                errors.append(line.strip())
                if len(errors) > _ERROR_LINES:
                    del errors[0]
    except OSError, ValueError:  # pragma: no cover - closed from the reading side
        pass
    finally:
        stamps.put(None)


class FfmpegFrameSource:
    """The `FrameSource` a job reads: one ffmpeg pass, restarted from where it failed."""

    def __init__(self, video: str | Path, *, open: OpenProcess | None = None) -> None:
        self._video = Path(video)
        self._open = SubprocessOpen() if open is None else open
        self._notes: list[str] = []

    @property
    def notes(self) -> tuple[str, ...]:
        """Where a pass failed and where it restarted, one line per failure."""
        return tuple(self._notes)

    def _attempt(self, start_ms: int, expected: set[int], last: int) -> Iterator[Frame]:
        """One ffmpeg pass from `start_ms`, raising `FrameError` when it fails."""
        process = self._open(pass_argv(self._video, start_ms=start_ms))
        stamps: queue.Queue[float | None] = queue.Queue()
        errors: list[str] = []
        stderr_reader = threading.Thread(
            target=_drain_stderr,
            args=(process.stderr, stamps, errors),
            name="subsmith-ffmpeg-stderr",
            daemon=True,
        )
        stderr_reader.start()
        complete = False
        try:
            while True:
                parsed = read_ppm(process.stdout)
                if parsed is None:
                    break
                width, height, pixels = parsed
                stamp = stamps.get()
                if stamp is None:
                    raise FrameError("ffmpeg printed no time for a still in its stream")
                time_ms = start_ms + round(stamp * 1000) // 1000 * 1000
                if time_ms > last:
                    complete = True
                    break
                if time_ms not in expected:
                    continue
                yield Frame(time_ms=time_ms, width=width, height=height, pixels=pixels)
                if time_ms == last:
                    complete = True
                    break
            if not complete:
                code = process.wait()
                if code != 0:
                    stderr_reader.join()
                    detail = errors[-1] if errors else ""
                    suffix = f": {detail[:_DETAIL_LIMIT]}" if detail else ""
                    raise FrameError(f"ffmpeg could not read the video (exit {code}){suffix}")
        finally:
            if process.poll() is None:
                # We stopped reading stdout, so ffmpeg may be blocked writing the next
                # still into a full pipe; SIGKILL ends it at once, SIGTERM could wait
                # until the pipe is drained.
                process.kill()
                process.wait()
            process.stdout.close()
            stderr_reader.join()
            process.stderr.close()

    def frames(self, times: Sequence[int]) -> Iterator[Frame]:
        """Yield one still for each sampled second the video has, stamped with its time.

        Each yielded frame carries the whole second it was selected for. A second the
        video does not reach is simply absent from the stream; the caller counts it as a
        hole. A pass that fails is recorded in `notes` with the sample it reached, then
        restarted a few seconds earlier so no sampled second is skipped; stills already
        read are dropped from the overlap. When restarts stop making progress or run out,
        the failure is raised as `FrameError`.
        """
        requested = tuple(times)
        self._notes = []
        if not requested:
            return
        expected = set(requested)
        last = requested[-1]
        emitted_through = -1
        restarts = 0
        start_ms = 0
        failed_at = 0
        last_error: FrameError | None = None
        while True:
            progressed = False
            try:
                for frame in self._attempt(start_ms, expected, last):
                    if frame.time_ms <= emitted_through:
                        continue
                    emitted_through = frame.time_ms
                    progressed = True
                    yield frame
            except FrameError as error:
                failed_at = emitted_through if emitted_through >= 0 else start_ms
                last_error = error
                restart_from = max(0, failed_at - RETRY_BACK_MS)
                if restarts >= MAX_RESTARTS or (restarts >= 1 and not progressed):
                    self._stopped(failed_at, error)
                    raise
                self._notes.append(
                    f"ffmpeg failed at the {failed_at} ms sample ({error}); "
                    f"restarted from {restart_from} ms"
                )
                restarts += 1
                start_ms = restart_from
                continue
            # A retry that ended cleanly without producing a single new still has
            # nothing further to give, so it ends the retries exactly like a retry
            # that failed again: the last failure is named and raised.
            if restarts >= 1 and not progressed and last_error is not None:
                self._stopped(failed_at, last_error)
                raise last_error
            return

    def _stopped(self, point_ms: int, error: FrameError) -> None:
        """Record the final note that restarts ended at `point_ms` because of `error`."""
        self._notes.append(f"ffmpeg failed at the {point_ms} ms sample ({error}); stopped retrying")


__all__ = [
    "CHANNELS",
    "FFMPEG",
    "MAX_RESTARTS",
    "PPM_MAGIC",
    "PPM_MAXVAL",
    "RETRY_BACK_MS",
    "FfmpegFrameSource",
    "FrameError",
    "OpenProcess",
    "ProcessStream",
    "SubprocessOpen",
    "parse_ppm",
    "pass_argv",
    "read_ppm",
]
