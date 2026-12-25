"""Step progress for a run: current step, percent, elapsed and a per-step ETA.

The model walks a plan of steps: the fixed head (probe, extract, transcribe 1/2, glossary,
transcribe 2/2, onscreen) and translate, fit and write once per target. Each progress
source reports in its own units (transcription milliseconds against the media duration,
onscreen frames against the sample count, translation chunks against the planned count,
model download bytes against the file's size); the model turns them into a fraction of the
current step and an ETA from that step's own measured rate. There is no global ETA: a step
shows `estimating` until a progress sample exists, and a step with no measured source
(probe, extract, fit, write, or the single-call glossary step) is indeterminate and shows
elapsed only.

A terminal gets one line rewritten in place with `\\r`. Piped stdout and `--json` get a
line only when a step finishes or on a throttle, never `\\r`; `--json` events carry stage,
step, total, fraction and eta_ms on stdout while the human lines move to stderr.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TextIO

from subsmith.cli import log

HEAD_STAGES: tuple[str, ...] = (
    "probe",
    "extract",
    "transcribe 1/2",
    "glossary",
    "transcribe 2/2",
    "onscreen",
)

TRANSCRIBE_PASSES: dict[int, str] = {1: "transcribe 1/2", 2: "transcribe 2/2"}

# Terminal rewrites are throttled enough to stay readable; piped lines are sparser because
# each one is a durable line a log reader sees.
TERMINAL_INTERVAL_S = 0.2
PIPED_INTERVAL_S = 2.0
TICK_INTERVAL_S = 0.2

_MS = 1000
_PHASE_EPSILON = 1e-6


@dataclass(frozen=True, slots=True)
class Step:
    """One step of the plan: its stage label and, for the tail, the target tag."""

    stage: str
    target: str = ""

    @property
    def label(self) -> str:
        return f"{self.stage} {self.target}" if self.target else self.stage


@dataclass(frozen=True, slots=True)
class Snapshot:
    """What the view knows about the current step at one instant."""

    step: int
    total: int
    stage: str
    target: str
    fraction: float | None
    eta_ms: int | None
    elapsed_ms: int
    done: bool = False

    @property
    def label(self) -> str:
        return f"{self.stage} {self.target}" if self.target else self.stage


def build_plan(
    targets: Sequence[tuple[str, bool]],
    *,
    onscreen: bool,
) -> tuple[Step, ...]:
    """The steps one job runs: the fixed head, then translate, fit and write per target.

    `targets` pairs each target tag with whether it translates; a same-language target
    skips translation, so its tail is fit and write and the plan does not promise a
    translate step it will never run. `onscreen` is false when the stage is absent rather
    than built and skipped.
    """
    steps = [Step(stage) for stage in HEAD_STAGES if stage != "onscreen"]
    if onscreen:
        steps.insert(len(steps), Step("onscreen"))
    for tag, translates in targets:
        if translates:
            steps.append(Step("translate", tag))
        steps.append(Step("fit", tag))
        steps.append(Step("write", tag))
    return tuple(steps)


def format_duration(ms: int) -> str:
    """A duration in integer seconds: `0s`, `42s`, `1m05s`."""
    seconds = max(0, round(ms / _MS))
    if seconds < 60:
        return f"{seconds}s"
    minutes, remainder = divmod(seconds, 60)
    return f"{minutes}m{remainder:02d}s"


def format_fraction(snapshot: Snapshot) -> str:
    """The percent token for a snapshot: `45%`, or `estimating` when nothing was measured."""
    if snapshot.done:
        return "100%"
    if snapshot.fraction is None:
        return "estimating"
    percent = max(0, min(100, round(snapshot.fraction * 100)))
    return f"{percent}%"


def render_line(snapshot: Snapshot) -> str:
    """The one human line for a snapshot, in the `subsmith-cli: <stage>: ...` shape."""
    head = f"subsmith-cli: {snapshot.label}: {snapshot.step}/{snapshot.total}"
    elapsed = format_duration(snapshot.elapsed_ms)
    if snapshot.done:
        return f"{head} 100% {elapsed}"
    if snapshot.fraction is None:
        return f"{head} estimating {elapsed}"
    percent = format_fraction(snapshot)
    if snapshot.eta_ms is None:
        return f"{head} {percent} estimating {elapsed}"
    return f"{head} {percent} eta {format_duration(snapshot.eta_ms)}"


def event_payload(snapshot: Snapshot) -> dict[str, Any]:
    """The `--json` object for a snapshot: stage, step, total, fraction and eta_ms."""
    fraction = None if snapshot.fraction is None else round(snapshot.fraction, 4)
    payload: dict[str, Any] = {
        "event": "stage",
        "stage": snapshot.stage,
        "status": "ok" if snapshot.done else "running",
        "step": snapshot.step,
        "total": snapshot.total,
        "fraction": fraction,
        "eta_ms": snapshot.eta_ms,
        "elapsed_ms": snapshot.elapsed_ms,
    }
    if snapshot.target:
        payload["target"] = snapshot.target
    return payload


class Progress:
    """The step state machine: which step is current, its fraction and its ETA."""

    def __init__(self, plan: Sequence[Step], *, clock: Callable[[], float] = time.monotonic):
        if not plan:
            raise ValueError("a progress plan needs at least one step")
        self._plan = tuple(plan)
        self._clock = clock
        self._lock = threading.RLock()
        self._index = 0
        self._completed: set[int] = set()
        self._step_started = clock()
        self._phase_started = self._step_started
        self._phase_fraction = 0.0
        self._fraction: float | None = None
        self._eta_ms: int | None = None

    @property
    def total(self) -> int:
        return len(self._plan)

    @property
    def plan(self) -> tuple[Step, ...]:
        return self._plan

    @property
    def current(self) -> Step | None:
        with self._lock:
            return self._plan[self._index] if self._index < len(self._plan) else None

    def _find(self, stage: str) -> int | None:
        for index in range(self._index, len(self._plan)):
            if index in self._completed:
                continue
            if self._plan[index].stage == stage:
                return index
        return None

    def _move_to(self, index: int, now: float) -> None:
        if index != self._index:
            # A stage reported ahead of the current step means the steps between were
            # skipped; keep the timer running rather than claiming they took no time.
            self._index = index
            self._phase_started = now
            self._phase_fraction = 0.0
            self._fraction = None
            self._eta_ms = None

    def _snapshot(self, *, done: bool, now: float, stage: str, target: str) -> Snapshot:
        if done:
            fraction: float | None = 1.0
            eta_ms: int | None = 0
        else:
            fraction = self._fraction
            eta_ms = self._eta_ms
        elapsed_ms = max(0, round((now - self._step_started) * _MS))
        return Snapshot(
            step=self._index + 1,
            total=len(self._plan),
            stage=stage,
            target=target,
            fraction=fraction,
            eta_ms=eta_ms,
            elapsed_ms=elapsed_ms,
            done=done,
        )

    def update(self, stage: str, current: int, total: int) -> Snapshot | None:
        """Record progress inside `stage` and return the new snapshot.

        `total` at or below zero means the source could not say how large the step is, so
        the step stays indeterminate. A fraction that drops is a new phase of the same
        step (a model download finishing and recognition beginning); the ETA restarts from
        that phase's measured rate instead of carrying the old one.
        """
        with self._lock:
            index = self._find(stage)
            if index is None:
                return None
            now = self._clock()
            self._move_to(index, now)
            fraction = None
            if total > 0:
                fraction = max(0.0, min(1.0, current / total))
            if fraction is not None:
                previous = self._fraction
                if previous is not None and fraction + _PHASE_EPSILON < previous:
                    self._phase_started = now
                    self._phase_fraction = fraction
                self._fraction = fraction
                if fraction >= 1.0:
                    self._eta_ms = 0
                elif fraction <= self._phase_fraction or now <= self._phase_started:
                    self._eta_ms = None
                else:
                    elapsed = now - self._phase_started
                    gained = fraction - self._phase_fraction
                    rate = gained / elapsed
                    self._eta_ms = (
                        max(0, round((1.0 - fraction) / rate * _MS)) if rate > 0 else None
                    )
            step = self._plan[index]
            return self._snapshot(done=False, now=now, stage=step.stage, target=step.target)

    def advance(self, stage: str) -> Snapshot | None:
        """Mark the next pending `stage` complete and return its final snapshot.

        Reported stages arrive in plan order, so a stage that is not the current step means
        the steps between were skipped (a resumed job directory reports only `write`); those
        steps are dropped silently instead of inventing lines for work this run did not do.
        """
        with self._lock:
            index = self._find(stage)
            if index is None:
                return None
            now = self._clock()
            self._move_to(index, now)
            step = self._plan[index]
            snapshot = self._snapshot(done=True, now=now, stage=step.stage, target=step.target)
            self._completed.add(index)
            self._index = index + 1
            if self._index < len(self._plan):
                self._step_started = now
                self._phase_started = now
                self._phase_fraction = 0.0
                self._fraction = None
                self._eta_ms = None
            return snapshot

    def snapshot(self) -> Snapshot | None:
        """The current step without changing state, for a ticker refreshing elapsed time."""
        with self._lock:
            if self._index >= len(self._plan):
                return None
            now = self._clock()
            step = self._plan[self._index]
            return self._snapshot(done=False, now=now, stage=step.stage, target=step.target)


class ProgressView:
    """Write a `Progress` to a human stream and, under `--json`, an event stream."""

    def __init__(
        self,
        progress: Progress,
        *,
        human_stream: TextIO,
        json_emit: Callable[[dict[str, Any]], None] | None = None,
        terminal: bool = False,
        enabled: bool = True,
        verbose: bool = False,
        clock: Callable[[], float] = time.monotonic,
        terminal_interval_s: float = TERMINAL_INTERVAL_S,
        piped_interval_s: float = PIPED_INTERVAL_S,
        tick_interval_s: float = TICK_INTERVAL_S,
        ticker: bool = True,
    ) -> None:
        self._progress = progress
        self._human = human_stream
        self._json_emit = json_emit
        self._terminal = terminal
        self._enabled = enabled
        self._verbose = verbose
        self._clock = clock
        self._terminal_interval_s = terminal_interval_s
        self._piped_interval_s = piped_interval_s
        self._tick_interval_s = tick_interval_s
        self._use_ticker = ticker
        self._lock = threading.Lock()
        self._last_emit_at = clock()
        self._line_length = 0
        self._open_line = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Show the first step on a terminal and start the refresh ticker."""
        if not self._enabled:
            return
        if self._terminal:
            snapshot = self._progress.snapshot()
            if snapshot is not None:
                self._write_terminal(render_line(snapshot), done=False)
        if self._use_ticker and self._thread is None:
            self._thread = threading.Thread(
                target=self._tick, name="subsmith-progress", daemon=True
            )
            self._thread.start()

    def close(self) -> None:
        """Stop the ticker and finish a half-written terminal line."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        with self._lock:
            if self._open_line:
                self._human.write("\n")
                self._human.flush()
                self._open_line = False
                self._line_length = 0

    def _tick(self) -> None:
        while not self._stop.wait(self._tick_interval_s):
            snapshot = self._progress.snapshot()
            if snapshot is not None:
                self._emit_running(snapshot)

    def advance(self, stage: str) -> Snapshot | None:
        """Emit the finished line for `stage`; a finished step is never throttled.

        The verbose per-step timing is written after the finished line, which always ends
        with a newline, so the debug text never lands on the open terminal progress line.
        """
        snapshot = self._progress.advance(stage)
        if snapshot is None:
            return None
        self._emit(snapshot, force=True)
        if self._verbose and self._enabled:
            log.debug(
                f"step {snapshot.step}/{snapshot.total} {snapshot.label}:"
                f" {snapshot.elapsed_ms / _MS:.2f}s"
            )
        return snapshot

    def update(self, stage: str, current: int, total: int) -> Snapshot | None:
        """Record progress and emit a line when the throttle allows one."""
        snapshot = self._progress.update(stage, current, total)
        if snapshot is not None:
            self._emit_running(snapshot)
        return snapshot

    def _emit_running(self, snapshot: Snapshot) -> None:
        self._emit(snapshot, force=False)

    def _emit(self, snapshot: Snapshot, *, force: bool) -> None:
        if not self._enabled:
            return
        now = self._clock()
        with self._lock:
            if not force:
                interval = self._terminal_interval_s if self._terminal else self._piped_interval_s
                if now - self._last_emit_at < interval:
                    return
            self._last_emit_at = now
            line = render_line(snapshot)
            if self._terminal:
                self._write_terminal(line, done=snapshot.done)
            else:
                print(line, file=self._human, flush=True)
            if self._json_emit is not None:
                self._json_emit(event_payload(snapshot))

    def _write_terminal(self, line: str, *, done: bool) -> None:
        padding = " " * max(0, self._line_length - len(line))
        if done:
            self._human.write(f"\r{line}{padding}\n")
            self._line_length = 0
            self._open_line = False
        else:
            self._human.write(f"\r{line}{padding}")
            self._line_length = len(line)
            self._open_line = True
        self._human.flush()


def json_printer(stream: TextIO | None = None) -> Callable[[dict[str, Any]], None]:
    """A JSON-lines emitter for stdout, the default event stream."""
    target = sys.stdout if stream is None else stream

    def emit(payload: dict[str, Any]) -> None:
        print(json.dumps(payload, ensure_ascii=False), file=target, flush=True)

    return emit


__all__ = [
    "HEAD_STAGES",
    "PIPED_INTERVAL_S",
    "TERMINAL_INTERVAL_S",
    "TRANSCRIBE_PASSES",
    "Progress",
    "ProgressView",
    "Snapshot",
    "Step",
    "build_plan",
    "event_payload",
    "format_duration",
    "format_fraction",
    "json_printer",
    "render_line",
]
