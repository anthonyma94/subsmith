"""Bounded concurrency for one run: a provider limiter, a work pool and a decode gate.

Every chat request of a run passes the limiter registered for its provider endpoint (the
base URL). The limiter is a small state machine: it starts at five allowed requests in
flight, one more slot is granted after every four consecutive successes up to ten, a 429
halves the allowance (floor one) and a 5xx lowers it by one (floor one). A reduction
restarts the run of successes, so capacity returns one slot at a time.

The work pool runs the independent per-line chains in bounded parallel and returns results
in input order; an exception is raised as the error the serial loop would have hit first.
The decode gate serialises the whisper decodes a run makes beside other work, the per-line
repair and rescue decodes and the output audit's language re-decode, while the repair and
rescue gateway calls overlap.
"""

from __future__ import annotations

import email.utils
import math
import random
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")

# The provider limiter's fixed policy: module constants, not settings.
INITIAL_CONCURRENCY = 5
MAX_CONCURRENCY = 10
RAMP_SUCCESSES = 4
RATE_LIMIT_RETRIES = 3
SERVER_ERROR_RETRIES = 2
BACKOFF_BASE_S = 1.0
BACKOFF_CAP_S = 60.0

# One bounded pool per run carries the independent per-line chains.
POOL_WORKERS = 10


class ProviderLimiter:
    """The adaptive in-flight allowance of one provider endpoint."""

    def __init__(
        self,
        *,
        initial: int = INITIAL_CONCURRENCY,
        maximum: int = MAX_CONCURRENCY,
        ramp: int = RAMP_SUCCESSES,
    ) -> None:
        if initial < 1 or maximum < initial or ramp < 1:
            raise ValueError("provider limiter bounds are inconsistent")
        self._condition = threading.Condition()
        self._allowed = initial
        self._maximum = maximum
        self._ramp = ramp
        self._in_flight = 0
        self._successes = 0

    @property
    def allowed(self) -> int:
        """How many requests may be in flight right now."""
        with self._condition:
            return self._allowed

    @property
    def in_flight(self) -> int:
        """How many requests are in flight right now."""
        with self._condition:
            return self._in_flight

    @property
    def successes(self) -> int:
        """Consecutive successes since the last admission or reduction."""
        with self._condition:
            return self._successes

    @contextmanager
    def slot(self) -> Iterator[None]:
        """Hold one in-flight slot, waiting while the allowance is full."""
        with self._condition:
            while self._in_flight >= self._allowed:
                self._condition.wait()
            self._in_flight += 1
        try:
            yield
        finally:
            with self._condition:
                self._in_flight -= 1
                self._condition.notify_all()

    def success(self) -> None:
        """Record one successful request; add one slot every `ramp` successes."""
        with self._condition:
            self._successes += 1
            if self._successes >= self._ramp and self._allowed < self._maximum:
                self._allowed += 1
                self._successes = 0
            elif self._successes >= self._ramp:
                self._successes = 0
            self._condition.notify_all()

    def rate_limited(self) -> None:
        """A 429 halves the allowance, floor one, and restarts the success run."""
        with self._condition:
            self._allowed = max(1, self._allowed // 2)
            self._successes = 0
            self._condition.notify_all()

    def server_error(self) -> None:
        """A 5xx lowers the allowance by one, floor one, and restarts the success run."""
        with self._condition:
            self._allowed = max(1, self._allowed - 1)
            self._successes = 0
            self._condition.notify_all()


_limiters: dict[str, ProviderLimiter] = {}
_limiters_lock = threading.Lock()


def limiter_for(base_url: str) -> ProviderLimiter:
    """The one limiter of this run for `base_url`; two endpoints never share one."""
    key = base_url.strip()
    with _limiters_lock:
        existing = _limiters.get(key)
        if existing is None:
            existing = ProviderLimiter()
            _limiters[key] = existing
        return existing


def reset_limiters() -> None:
    """Forget every limiter; the registry's state lives for one run."""
    with _limiters_lock:
        _limiters.clear()


def backoff_seconds(attempt: int, *, rng: Callable[[], float] = random.random) -> float:
    """The full-jitter exponential wait before retry number `attempt` (zero based)."""
    ceiling = min(BACKOFF_CAP_S, BACKOFF_BASE_S * (2**attempt))
    return max(0.0, min(1.0, rng())) * ceiling


def retry_after_seconds(value: str | None, *, now: float) -> float | None:
    """The seconds a `Retry-After` header asks for, or None when absent or unreadable.

    Seconds and HTTP-date forms are both accepted; an HTTP-date is measured against the
    caller's wall clock `now`, and a date in the past waits zero seconds.
    """
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    try:
        seconds = float(text)
    except ValueError:
        seconds = math.nan
    else:
        if math.isfinite(seconds):
            return max(0.0, seconds)
        return None
    try:
        parsed = email.utils.parsedate_to_datetime(text)
    except TypeError, ValueError:
        return None
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return max(0.0, parsed.timestamp() - now)


def default_now() -> float:
    """The wall clock used to turn an HTTP-date `Retry-After` into a delay."""
    return time.time()


class DecodeGate:
    """A lock one run holds around the decodes of its shared speech model that overlap other
    work."""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    @contextmanager
    def section(self) -> Iterator[None]:
        """Hold the gate for one model decode."""
        with self._lock:
            yield


@contextmanager
def decode_section(gate: DecodeGate | None) -> Iterator[None]:
    """Hold `gate` when one was supplied; a pure caller without a run needs no lock."""
    if gate is None:
        yield
        return
    with gate.section():
        yield


class WorkPool:
    """One bounded worker pool per run; results always come back in input order."""

    def __init__(self, workers: int = POOL_WORKERS) -> None:
        if workers < 1:
            raise ValueError("a work pool needs at least one worker")
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="subsmith-work")

    def map_ordered(self, items: Sequence[T], work: Callable[[T], R]) -> list[R]:
        """Run `work` on every item in the pool and return results in input order.

        Every submitted future is waited on; when workers failed, the earliest failing
        item in input order raises its own error, which is the error the serial loop over
        the same items would have raised first.
        """
        if not items:
            return []
        futures: list[Future[R]] = [self._executor.submit(work, item) for item in items]
        results: list[R] = []
        first_error: BaseException | None = None
        for future in futures:
            try:
                results.append(future.result())
            except BaseException as error:
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error
        return results

    def close(self) -> None:
        """Wait for the pool's workers and release them."""
        self._executor.shutdown(wait=True)

    def __enter__(self) -> WorkPool:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


__all__ = [
    "BACKOFF_BASE_S",
    "BACKOFF_CAP_S",
    "INITIAL_CONCURRENCY",
    "MAX_CONCURRENCY",
    "POOL_WORKERS",
    "RAMP_SUCCESSES",
    "RATE_LIMIT_RETRIES",
    "SERVER_ERROR_RETRIES",
    "DecodeGate",
    "ProviderLimiter",
    "WorkPool",
    "backoff_seconds",
    "decode_section",
    "default_now",
    "limiter_for",
    "reset_limiters",
    "retry_after_seconds",
]
