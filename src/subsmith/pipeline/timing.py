"""Wall-time counters for one run, enabled by the environment variable SUBSMITH_TIMING=1.

Instrumentation only: when the variable is unset every `timed` block is an empty
context manager and `write` does nothing, so runs and tests are unchanged. With it set,
each named span accumulates wall-clock seconds and `write` puts a `timing.json` in the job
directory (a working file, not a deliverable) with count, total and max seconds per span.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

ENV_VAR = "SUBSMITH_TIMING"
FILENAME = "timing.json"

_spans: dict[str, list[float]] = {}


def enabled() -> bool:
    """Whether timing is switched on for this process."""
    return os.environ.get(ENV_VAR, "").strip().lower() not in ("", "0", "false", "no")


@contextmanager
def timed(name: str) -> Iterator[None]:
    """Accumulate the wall time of this block under `name` when timing is enabled."""
    if not enabled():
        yield
        return
    started = time.perf_counter()
    try:
        yield
    finally:
        _spans.setdefault(name, []).append(time.perf_counter() - started)


def reset() -> None:
    """Forget every collected span."""
    _spans.clear()


def report() -> dict[str, dict[str, float | int]]:
    """The collected spans: count, total seconds and the longest single call."""
    return {
        name: {
            "calls": len(values),
            "total_s": round(sum(values), 3),
            "max_s": round(max(values), 3),
        }
        for name, values in sorted(_spans.items())
    }


def write(job_dir: Path) -> Path | None:
    """Write `timing.json` in `job_dir` when timing is enabled; None otherwise."""
    if not enabled():
        return None
    path = Path(job_dir) / FILENAME
    path.write_text(json.dumps(report(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


__all__ = ["ENV_VAR", "FILENAME", "enabled", "report", "reset", "timed", "write"]
