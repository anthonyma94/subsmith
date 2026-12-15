"""How a run handles SIGINT: the first asks it to stop, the second stops it at once.

A stage can be a long recognition pass, so the first interrupt only sets a flag. The stage
callback checks it once the running stage returns, so the job directory is left complete
up to that stage instead of half-written inside one. A second interrupt raises where the
process is, so a run never stays trapped behind a stage that refuses to end.
"""

from __future__ import annotations

import signal
from types import FrameType
from typing import Any


class InterruptGuard:
    """One SIGINT requests a stop between stages; a second raises immediately."""

    def __init__(self) -> None:
        self._requested = False
        self._previous: Any = None

    @property
    def requested(self) -> bool:
        return self._requested

    def __enter__(self) -> InterruptGuard:
        self._previous = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, self._handle)
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self._previous is not None:
            signal.signal(signal.SIGINT, self._previous)
            self._previous = None

    def check(self) -> None:
        """Raise KeyboardInterrupt at the next stage boundary after a requested stop."""
        if self._requested:
            raise KeyboardInterrupt

    def _handle(self, signum: int, frame: FrameType | None) -> None:
        if self._requested:
            raise KeyboardInterrupt
        self._requested = True


__all__ = ["InterruptGuard"]
