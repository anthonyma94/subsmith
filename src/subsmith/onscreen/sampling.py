"""One frame per second, and the seam a frame comes through.

`sample_times` is the whole sampling rule and it is pure: 1000 ms intervals from zero,
stopping before the duration is reached. `FrameSource` is the seam the real extractor
sits behind, so these tests need no ffmpeg binary and no video file.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Protocol

from subsmith.onscreen.types import FieldError, Frame

SAMPLE_INTERVAL_MS = 1000


def sample_times(duration_ms: int) -> tuple[int, ...]:
    """Sample times for a video of `duration_ms`, one per whole second.

    The times are 0, 1000, 2000 and so on while they stay inside the video: a 4500 ms
    file samples 0 to 4000, a 5000 ms file samples 0 to 4000 as well because 5000 is the
    end and not a frame, and a 1000 ms file samples only 0. A file with no duration
    samples nothing.
    """
    if isinstance(duration_ms, bool) or not isinstance(duration_ms, int):
        raise FieldError(f"duration_ms must be an int, got {type(duration_ms).__name__}")
    if duration_ms < 0:
        raise FieldError(f"duration_ms must not be negative, got {duration_ms}")
    return tuple(range(0, duration_ms, SAMPLE_INTERVAL_MS))


class FrameSource(Protocol):
    """The seam frames come through, in sample order."""

    def frames(self, times: Sequence[int]) -> Iterator[Frame]:
        """Yield one frame per sampled second the picture has, stamped with its time.

        The real source runs one ffmpeg pass and streams the stills it selected; a sample
        the picture has no frame for is simply absent from the stream, and the caller
        counts it as a hole. A source that cannot read the picture at all raises rather
        than returning a frame from another time.
        """
        ...
