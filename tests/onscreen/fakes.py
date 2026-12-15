"""Fakes for on-screen text: a frame source and an OCR engine with no model and no ffmpeg.

`FakeFrameSource` produces a blank frame for any time it is asked for and records the
times it was asked, so a test can assert the sampling rule from the outside. `FakeEngine`
answers from a script keyed by sample time and records every frame it read, so a test can
assert what the stage asked the engine, not only what came back.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

from subsmith.onscreen.frames import FrameError
from subsmith.onscreen.types import Box, Fragment, Frame

FRAME_WIDTH = 16
FRAME_HEIGHT = 8
DEFAULT_BOX = Box(x=120, y=760, width=640, height=90)
DEFAULT_CONFIDENCE = 0.91


def blank_frame(time_ms: int) -> Frame:
    """A frame of one grey colour, so a test never needs a video file or a decoder."""
    pixels = bytes([0x80]) * (FRAME_WIDTH * FRAME_HEIGHT * 3)
    return Frame(time_ms=time_ms, width=FRAME_WIDTH, height=FRAME_HEIGHT, pixels=pixels)


def fragment(
    text: str,
    *,
    confidence: float = DEFAULT_CONFIDENCE,
    box: Box | None = None,
) -> Fragment:
    """One fragment as an engine would report it."""
    return Fragment(text=text, confidence=confidence, box=box or DEFAULT_BOX)


class FakeFrameSource:
    """Hands out a blank frame at every requested time, and records the requests.

    `fail_on` names the times no frame can be read at, which is what a picture that ends
    before its container looks like: those samples raise the frame error the real source
    raises, and every other sample still answers.
    """

    def __init__(self, fail_on: Iterable[int] = ()) -> None:
        self.times: list[int] = []
        self.fail_on = frozenset(fail_on)

    def frame_at(self, time_ms: int) -> Frame:
        self.times.append(time_ms)
        if time_ms in self.fail_on:
            raise FrameError(f"ffmpeg decoded no frame at {time_ms} ms")
        return blank_frame(time_ms)


class FakeEngine:
    """Answers from a script keyed by sample time, and records every frame it read."""

    def __init__(
        self,
        script: Mapping[int, Sequence[Fragment]] | None = None,
        *,
        provider: str = "fake",
    ) -> None:
        self.script: dict[int, tuple[Fragment, ...]] = {
            time_ms: tuple(fragments) for time_ms, fragments in (script or {}).items()
        }
        self.provider = provider
        self.frames: list[Frame] = []

    def read(self, frame: Frame) -> tuple[Fragment, ...]:
        self.frames.append(frame)
        return self.script.get(frame.time_ms, ())
