"""Step progress for a run: captions, phases, percent, elapsed and a per-phase ETA.

Every step is one `StepSpec`: its machine id, the plain 3 to 5 word caption the human
line shows, the phases it reports (a phase id, its label and the unit its samples are in)
and, for the two recognition steps, the pass index. The plan, the renderer, the mapping
from pipeline stage reports to steps and the JSON events all read those definitions, so
there is no second table of stage names or pass labels.

Each progress source reports in its own units (model download bytes against the combined
size of the whisper files, recognition milliseconds against the media duration, on-screen
frames against the sample count, translation chunks against the planned count). A phase
shows `estimating` until two samples spanning at least one second exist; once they do, its
ETA is the remaining fraction divided by the rate observed over its most recent samples
(the last 20 seconds, or all of them when fewer exist), and a fresh phase starts over at
`estimating`. A named phase change resets the line to the new phase label at `estimating`,
and the displayed percent never falls inside a phase. There is no global ETA: a step with
no measured source (probe, extract, the single-call glossary step, fit, write) shows
elapsed only.

A terminal gets one line rewritten in place with `\\r`. Piped stdout and `--json` get a
line only when a step or phase changes, when a step finishes, or on a throttle, never
`\\r`; `--json` events carry stage, stage_id, pass, caption, phase, step, total, fraction,
eta_ms and elapsed_ms on stdout while the human lines move to stderr.

Before step 1 the `Prelude` writes one line for the startup work (`checking the device`
and `loading on-screen models`); it is not a counted step.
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
from subsmith.pipeline.protocols import (
    PHASE_DOWNLOADING,
    PHASE_LOADING,
    PHASE_RECOGNIZING,
)

# The units a phase's samples can be measured in; a phase with no measurable source has
# unit None and shows elapsed only.
PROGRESS_UNITS: tuple[str, ...] = ("bytes", "duration_ms", "frames", "chunks")

# Terminal rewrites are throttled enough to stay readable; piped lines are sparser because
# each one is a durable line a log reader sees.
TERMINAL_INTERVAL_S = 0.2
PIPED_INTERVAL_S = 2.0
TICK_INTERVAL_S = 0.2

# A phase's ETA reads the rate observed over this many most recent seconds.
ETA_WINDOW_S = 20.0

# Two samples closer together than this say nothing about a rate: the first decode can
# report two segments a few milliseconds apart, and dividing by that gap claims an ETA of
# zero at 16 percent. The ETA stays `estimating` until the samples span this long.
MIN_ETA_SPAN_S = 1.0

# The one line shown before step 1, and the phases it names.
PRELUDE_CAPTION = "preparing the run"
PRELUDE_DEVICE = "checking the device"
PRELUDE_ONSCREEN = "loading on-screen models"

_MS = 1000


@dataclass(frozen=True, slots=True)
class PhaseSpec:
    """One named phase inside a step: its machine id, its human label and its unit."""

    id: str
    label: str
    unit: str | None


@dataclass(frozen=True, slots=True)
class StepSpec:
    """One step of the plan: its machine id, caption, phases and recognition pass."""

    id: str
    caption: str
    phases: tuple[PhaseSpec, ...] = ()
    pass_index: int | None = None

    def phase(self, phase_id: str) -> PhaseSpec | None:
        """The defined phase with this id, or None when the spec does not name it."""
        for definition in self.phases:
            if definition.id == phase_id:
                return definition
        return None


TRANSCRIBE_PHASES: tuple[PhaseSpec, ...] = (
    PhaseSpec(PHASE_DOWNLOADING, "downloading model", "bytes"),
    PhaseSpec(PHASE_LOADING, "loading model", None),
    PhaseSpec(PHASE_RECOGNIZING, "recognizing", "duration_ms"),
)

PROBE = StepSpec("probe", "checking video streams")
EXTRACT = StepSpec("extract", "extracting the audio")
TRANSCRIBE_PASS_ONE = StepSpec("transcribe", "transcribing the speech", TRANSCRIBE_PHASES, 1)
GLOSSARY = StepSpec("glossary", "picking key terms")
TRANSCRIBE_PASS_TWO = StepSpec("transcribe", "rechecking with key terms", TRANSCRIBE_PHASES, 2)
ONSCREEN = StepSpec("onscreen", "reading on-screen text")
TRANSLATE = StepSpec("translate", "translating the subtitles")
FIT = StepSpec("fit", "fitting subtitle timing")
WRITE = StepSpec("write", "writing subtitle files")

STEP_SPECS: tuple[StepSpec, ...] = (
    PROBE,
    EXTRACT,
    TRANSCRIBE_PASS_ONE,
    GLOSSARY,
    TRANSCRIBE_PASS_TWO,
    ONSCREEN,
    TRANSLATE,
    FIT,
    WRITE,
)


def spec_for(stage: str, pass_index: int | None = None) -> StepSpec | None:
    """The defined step for a pipeline stage report, or None when no spec claims it.

    A stage reported twice (the two recognition passes) needs its pass index; a stage with
    one definition answers with or without one.
    """
    candidates = [spec for spec in STEP_SPECS if spec.id == stage]
    if len(candidates) == 1 and candidates[0].pass_index is None:
        return candidates[0]
    wanted = None if pass_index in (0, None) else pass_index
    for spec in candidates:
        if spec.pass_index == wanted:
            return spec
    return None


def stage_key(spec: StepSpec) -> str:
    """The stage key JSON events carried before captions, derived from the definition.

    A pass step is named with its pass against the number of defined passes
    (`transcribe 1/2`); every other step is its machine id.
    """
    if spec.pass_index is None:
        return spec.id
    passes = [other for other in STEP_SPECS if other.id == spec.id and other.pass_index is not None]
    return f"{spec.id} {spec.pass_index}/{len(passes)}"


@dataclass(frozen=True, slots=True)
class Step:
    """One step of the plan: its definition and, for the tail, the target tag."""

    spec: StepSpec
    target: str = ""

    @property
    def caption(self) -> str:
        return self.spec.caption

    @property
    def label(self) -> str:
        """The legacy stage label, with the target tag when there is one."""
        stem = stage_key(self.spec)
        return f"{stem} {self.target}" if self.target else stem


@dataclass(frozen=True, slots=True)
class Snapshot:
    """What the view knows about the current step at one instant."""

    step: int
    total: int
    spec: StepSpec
    target: str = ""
    phase: PhaseSpec | None = None
    fraction: float | None = None
    eta_ms: int | None = None
    elapsed_ms: int = 0
    done: bool = False

    @property
    def caption(self) -> str:
        return self.spec.caption

    @property
    def stage_id(self) -> str:
        return self.spec.id

    @property
    def pass_index(self) -> int | None:
        return self.spec.pass_index

    @property
    def stage(self) -> str:
        """The legacy stage key the JSON event has always carried."""
        return stage_key(self.spec)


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
    steps = [
        Step(PROBE),
        Step(EXTRACT),
        Step(TRANSCRIBE_PASS_ONE),
        Step(GLOSSARY),
        Step(TRANSCRIBE_PASS_TWO),
    ]
    if onscreen:
        steps.append(Step(ONSCREEN))
    for tag, translates in targets:
        if translates:
            steps.append(Step(TRANSLATE, tag))
        steps.append(Step(FIT, tag))
        steps.append(Step(WRITE, tag))
    return tuple(steps)


def format_duration(ms: int) -> str:
    """A duration in integer seconds: `0s`, `42s`, `1m05s`, `1h02m05s`."""
    seconds = max(0, round(ms / _MS))
    if seconds < 60:
        return f"{seconds}s"
    minutes, remainder = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m{remainder:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m{remainder:02d}s"


def format_fraction(snapshot: Snapshot) -> str:
    """The percent token for a snapshot: `45%`, or `estimating` when nothing was measured."""
    if snapshot.done:
        return "100%"
    if snapshot.fraction is None:
        return "estimating"
    percent = max(0, min(100, round(snapshot.fraction * 100)))
    return f"{percent}%"


def _progress_tokens(snapshot: Snapshot) -> str:
    """The percent, ETA and elapsed tokens after the caption and optional phase label."""
    if snapshot.fraction is None:
        return f"estimating {format_duration(snapshot.elapsed_ms)}"
    percent = format_fraction(snapshot)
    if snapshot.eta_ms is None:
        return f"{percent} estimating {format_duration(snapshot.elapsed_ms)}"
    return f"{percent} eta {format_duration(snapshot.eta_ms)}"


def render_line(snapshot: Snapshot) -> str:
    """The one human line for a snapshot: `subsmith-cli: <step>/<total> <caption>: ...`."""
    head = f"subsmith-cli: {snapshot.step}/{snapshot.total} {snapshot.caption}:"
    if snapshot.done:
        return f"{head} 100% {format_duration(snapshot.elapsed_ms)}"
    tokens = _progress_tokens(snapshot)
    if snapshot.phase is not None:
        return f"{head} {snapshot.phase.label} {tokens}"
    return f"{head} {tokens}"


def event_payload(snapshot: Snapshot) -> dict[str, Any]:
    """The `--json` object for a snapshot: the step, its caption and phase, and progress."""
    fraction = None if snapshot.fraction is None else round(snapshot.fraction, 4)
    payload: dict[str, Any] = {
        "event": "stage",
        "stage": snapshot.stage,
        "stage_id": snapshot.stage_id,
        "pass": snapshot.pass_index,
        "caption": snapshot.caption,
        "phase": None if snapshot.phase is None else snapshot.phase.label,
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


class _Rate:
    """Monotonic fraction and ETA from the most recent samples of one phase.

    The ETA is the remaining fraction over the rate measured between the oldest sample in
    the last 20 seconds and the newest. It stays None, which the line renders as
    `estimating`, until two samples span at least a second: closer samples say nothing
    about a rate. The fraction never falls inside one phase, and a phase that reaches 1.0
    reports an ETA of 0.
    """

    def __init__(self) -> None:
        self.samples: list[tuple[float, float]] = []
        self.fraction: float | None = None
        self.eta_ms: int | None = None

    def reset(self) -> None:
        self.samples = []
        self.fraction = None
        self.eta_ms = None

    def observe(self, now: float, current: int, total: int) -> None:
        if total <= 0:
            return
        value = max(0.0, min(1.0, current / total))
        if self.fraction is not None and value < self.fraction:
            value = self.fraction
        self.fraction = value
        self.samples.append((now, value))
        horizon = now - ETA_WINDOW_S
        self.samples = [sample for sample in self.samples if sample[0] >= horizon]
        if value >= 1.0:
            self.eta_ms = 0
            return
        if len(self.samples) < 2:
            self.eta_ms = None
            return
        start_time, start_fraction = self.samples[0]
        end_time, end_fraction = self.samples[-1]
        elapsed = end_time - start_time
        gained = end_fraction - start_fraction
        if elapsed < MIN_ETA_SPAN_S or gained <= 0:
            self.eta_ms = None
            return
        rate = gained / elapsed
        self.eta_ms = max(0, round((1.0 - value) / rate * _MS))


class Progress:
    """The step state machine: which step and phase are current, fraction and ETA.

    Each step keeps its own start time, phase and sample rate, so the on-screen read and
    translation can report beside each other: translation's fraction and elapsed run from
    its own start even while the on-screen step is still open. The current step is the
    earliest pending one; a later step may finish first without ending the step still
    running beside it.
    """

    def __init__(self, plan: Sequence[Step], *, clock: Callable[[], float] = time.monotonic):
        if not plan:
            raise ValueError("a progress plan needs at least one step")
        self._plan = tuple(plan)
        self._clock = clock
        self._lock = threading.RLock()
        self._index = 0
        self._completed: set[int] = set()
        self._sampled: set[int] = set()
        self._started: dict[int, float] = {0: clock()}
        self._phases: dict[int, PhaseSpec] = {}
        self._rates: dict[int, _Rate] = {}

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

    def _find(self, stage: str, pass_index: int | None = None) -> int | None:
        wanted = None if pass_index in (0, None) else pass_index
        for index in range(self._index, len(self._plan)):
            if index in self._completed:
                continue
            spec = self._plan[index].spec
            if spec.id != stage:
                continue
            if wanted is not None and spec.pass_index != wanted:
                continue
            return index
        return None

    def _move_leader(self, now: float) -> None:
        """Point at the earliest pending step; its clock starts now unless it already ran."""
        while self._index < len(self._plan) and self._index in self._completed:
            self._index += 1
        if self._index < len(self._plan):
            self._started.setdefault(self._index, now)

    def _snapshot(self, *, done: bool, now: float, index: int) -> Snapshot:
        step = self._plan[index]
        started = self._started.get(index)
        elapsed_ms = 0 if started is None else max(0, round((now - started) * _MS))
        if done:
            return Snapshot(
                step=index + 1,
                total=len(self._plan),
                spec=step.spec,
                target=step.target,
                fraction=1.0,
                eta_ms=0,
                elapsed_ms=elapsed_ms,
                done=True,
            )
        rate = self._rates.get(index)
        return Snapshot(
            step=index + 1,
            total=len(self._plan),
            spec=step.spec,
            target=step.target,
            phase=self._phases.get(index),
            fraction=None if rate is None else rate.fraction,
            eta_ms=None if rate is None else rate.eta_ms,
            elapsed_ms=elapsed_ms,
        )

    def update(
        self,
        stage: str,
        current: int,
        total: int,
        *,
        pass_index: int | None = None,
        phase: str | None = None,
    ) -> Snapshot | None:
        """Record a sample in `stage` (and in its named `phase`) and return the snapshot.

        A sample from a step that is not the current one is kept in that step's own phase
        and rate, so an overlapped stage (translation beside the on-screen read) builds its
        fraction and ETA while the plan still shows the earlier step. `phase` names the
        phase this sample belongs to; a different phase id starts that phase from
        `estimating` with no carried fraction or ETA, and a phase with no measurable unit
        stays indeterminate. `total` at or below zero means the source could not say how
        large the step or phase is, so it stays indeterminate. A fraction below the previous
        one inside one phase is clamped, never shown falling.
        """
        with self._lock:
            index = self._find(stage, pass_index)
            if index is None:
                return None
            spec = self._plan[index].spec
            now = self._clock()
            self._started.setdefault(index, now)
            self._sampled.add(index)
            if spec.phases:
                if phase is not None:
                    resolved = spec.phase(phase)
                    if resolved is None:
                        return None
                    known = self._phases.get(index)
                    if known is None or known.id != resolved.id:
                        self._phases[index] = resolved
                        self._rates.pop(index, None)
                elif index not in self._phases:
                    return None
            sample_phase = self._phases.get(index)
            rate = self._rates.setdefault(index, _Rate())
            if sample_phase is not None and sample_phase.unit is None:
                rate.fraction = None
                rate.eta_ms = None
            else:
                rate.observe(now, current, total)
            return self._snapshot(done=False, now=now, index=self._index)

    def advance(self, stage: str) -> Snapshot | None:
        """Mark the next pending step of `stage` complete and return its final snapshot.

        A stage that arrives ahead of the current step completes its own step. A pending
        step it passes that never received a sample was skipped (a resumed job directory
        reports only `write`) and is dropped silently; one that did receive a sample is
        still running beside it (the on-screen read beside translation) and stays current.
        The two recognition passes share one stage id and complete in pass order.
        """
        with self._lock:
            index = self._find(stage)
            if index is None:
                return None
            now = self._clock()
            if index > self._index:
                for skipped in range(self._index, index):
                    if skipped not in self._completed and skipped not in self._sampled:
                        self._completed.add(skipped)
            self._started.setdefault(index, now)
            snapshot = self._snapshot(done=True, now=now, index=index)
            self._completed.add(index)
            if self._index in self._completed:
                self._move_leader(now)
            return snapshot

    def snapshot(self) -> Snapshot | None:
        """The current step without changing state, for a ticker refreshing elapsed time."""
        with self._lock:
            if self._index >= len(self._plan):
                return None
            now = self._clock()
            return self._snapshot(done=False, now=now, index=self._index)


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
        self._lock = threading.RLock()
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
            self._end_open_line()

    def _end_open_line(self) -> None:
        """End a half-written terminal line; the caller holds the lock."""
        if self._open_line:
            self._human.write("\n")
            self._human.flush()
            self._open_line = False
            self._line_length = 0

    def notice(self, line: str) -> None:
        """Print one human line below the live progress line, never onto it.

        The notice ends the open terminal line, prints on its own line and leaves the
        ticker running, so the next sample redraws the step below the notice. Both writes
        happen under the view's lock so a tick cannot reopen the line in between.
        """
        with self._lock:
            self._end_open_line()
            print(line, file=self._human, flush=True)

    def refresh(self) -> None:
        """Emit the throttled running line for the current step, as the ticker does."""
        snapshot = self._progress.snapshot()
        if snapshot is not None:
            self._emit_running(snapshot)

    def _tick(self) -> None:
        while not self._stop.wait(self._tick_interval_s):
            self.refresh()

    def advance(self, stage: str) -> Snapshot | None:
        """Emit the finished line for `stage`; a finished step is never throttled.

        The verbose per-step timing is written after the finished line, which always ends
        with a newline, so the debug text never lands on the open terminal progress line.
        """
        with self._lock:
            snapshot = self._progress.advance(stage)
            if snapshot is None:
                return None
            self._emit(snapshot, force=True)
            if self._verbose and self._enabled:
                log.debug(
                    f"step {snapshot.step}/{snapshot.total} {snapshot.caption}:"
                    f" {snapshot.elapsed_ms / _MS:.2f}s"
                )
            return snapshot

    def update(
        self,
        stage: str,
        current: int,
        total: int,
        *,
        pass_index: int | None = None,
        phase: str | None = None,
    ) -> Snapshot | None:
        """Record a sample and emit a line when the throttle allows one.

        A phase change is not throttled: the new phase label with `estimating` is written
        at once, so a finished phase never sits on screen at 100% while the next one runs.
        The whole update holds the view's lock so concurrent progress sources (the
        on-screen read and translation) emit whole lines one at a time.
        """
        with self._lock:
            before = self._progress.snapshot()
            snapshot = self._progress.update(
                stage, current, total, pass_index=pass_index, phase=phase
            )
            if snapshot is not None:
                self._emit(snapshot, force=_identity_changed(before, snapshot))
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


def _identity(before: Snapshot | None) -> tuple[int, str, int | None, str | None]:
    """The step and phase a snapshot is on, for telling a change from a throttle."""
    if before is None:
        return (0, "", None, None)
    return (
        before.step,
        before.stage_id,
        before.pass_index,
        None if before.phase is None else before.phase.id,
    )


def _identity_changed(before: Snapshot | None, after: Snapshot) -> bool:
    """Whether the step or its named phase changed, which is never throttled."""
    return _identity(before) != _identity(after)


@dataclass(frozen=True, slots=True)
class PreludeState:
    """What the prelude line knows at one instant."""

    phase: str
    detail: str = ""
    fraction: float | None = None
    eta_ms: int | None = None
    elapsed_ms: int = 0


def render_prelude_line(state: PreludeState) -> str:
    """The one `subsmith-cli: preparing the run: <phase>` line."""
    head = f"subsmith-cli: {PRELUDE_CAPTION}: {state.phase}"
    if state.fraction is None:
        return f"{head} {format_duration(state.elapsed_ms)}"
    percent = f"{max(0, min(100, round(state.fraction * 100)))}%"
    detail = f" {state.detail}" if state.detail else ""
    if state.eta_ms is None:
        return f"{head}:{detail} {percent} estimating {format_duration(state.elapsed_ms)}"
    return f"{head}:{detail} {percent} eta {format_duration(state.eta_ms)}"


class Prelude:
    """The line shown before step 1, covering device setup and on-screen model loading.

    The line is not a counted step: it names its current phase (`checking the device`,
    `loading on-screen models`), shows a CUDA wheel download's percent and ETA against the
    wheel's own bytes, and is closed before the first step line is drawn. A caller printing
    its own line to the same stream while the line is open (the on-screen model notices)
    calls `end_line` first, so that line starts fresh instead of landing on the prelude's
    rewritten line. A terminal updates one line in place; a pipe gets a line per phase
    change and throttled download lines. A quiet run shows nothing.
    """

    def __init__(
        self,
        *,
        human_stream: TextIO,
        terminal: bool = False,
        enabled: bool = True,
        clock: Callable[[], float] = time.monotonic,
        terminal_interval_s: float = TERMINAL_INTERVAL_S,
        piped_interval_s: float = PIPED_INTERVAL_S,
        tick_interval_s: float = TICK_INTERVAL_S,
        ticker: bool = True,
    ) -> None:
        self._human = human_stream
        self._terminal = terminal
        self._enabled = enabled
        self._clock = clock
        self._terminal_interval_s = terminal_interval_s
        self._piped_interval_s = piped_interval_s
        self._tick_interval_s = tick_interval_s
        self._use_ticker = ticker
        self._lock = threading.Lock()
        self._phase = ""
        self._detail = ""
        self._rate = _Rate()
        self._started = clock()
        self._last_emit_at = self._started
        self._line_length = 0
        self._open_line = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _state(self, now: float) -> PreludeState:
        return PreludeState(
            phase=self._phase,
            detail=self._detail,
            fraction=self._rate.fraction,
            eta_ms=self._rate.eta_ms,
            elapsed_ms=max(0, round((now - self._started) * _MS)),
        )

    def start(self, phase: str) -> None:
        """Begin the line at `phase`: written at once, before the startup work runs."""
        self._phase = phase
        self._started = self._clock()
        self._emit(force=True)
        if self._use_ticker and self._thread is None and self._enabled:
            self._thread = threading.Thread(target=self._tick, name="subsmith-prelude", daemon=True)
            self._thread.start()

    def phase(self, label: str) -> None:
        """Move the prelude line to a new startup phase."""
        if label == self._phase:
            return
        self._phase = label
        self._detail = ""
        self._rate.reset()
        self._emit(force=True)

    def download(self, name: str, done: int, total: int) -> None:
        """Record bytes of one downloaded artifact against its size.

        The first sample of a new artifact is written at once, so a piped log names the
        wheel it started on; later samples follow the pipe throttle. The on-screen models
        resolve once routing has detected the language, after the line is closed, so a
        sample arriving after close is ignored instead of reopening the startup line.
        """
        if not self._enabled or self._stop.is_set():
            return
        with self._lock:
            now = self._clock()
            changed = name != self._detail
            if changed:
                self._detail = name
                self._rate.reset()
            self._rate.observe(now, done, total)
        self._emit(force=changed)

    def end_line(self) -> None:
        """End the open terminal line before anything else writes to the same stream.

        A caller printing its own line (the on-screen model notices) calls this first: the
        ticker stops and a half-written terminal line gets its newline, so the notice starts
        on a fresh line instead of landing on the rewritten prelude line. A pipe never has
        an open line, and calling this again, or `close` afterwards, is a no-op.
        """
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

    def close(self) -> None:
        """Stop the ticker and finish a half-written terminal line."""
        self.end_line()

    def refresh(self) -> None:
        """Emit the throttled startup line, as the ticker does."""
        self._emit(force=False)

    def _tick(self) -> None:
        while not self._stop.wait(self._tick_interval_s):
            self.refresh()

    def _emit(self, *, force: bool) -> None:
        if not self._enabled or not self._phase:
            return
        now = self._clock()
        with self._lock:
            if not force:
                interval = self._terminal_interval_s if self._terminal else self._piped_interval_s
                if now - self._last_emit_at < interval:
                    return
            self._last_emit_at = now
            line = render_prelude_line(self._state(now))
            if self._terminal:
                padding = " " * max(0, self._line_length - len(line))
                self._human.write(f"\r{line}{padding}")
                self._line_length = len(line)
                self._open_line = True
            else:
                print(line, file=self._human, flush=True)
            self._human.flush()


def json_printer(stream: TextIO | None = None) -> Callable[[dict[str, Any]], None]:
    """A JSON-lines emitter for stdout, the default event stream."""
    target = sys.stdout if stream is None else stream

    def emit(payload: dict[str, Any]) -> None:
        print(json.dumps(payload, ensure_ascii=False), file=target, flush=True)

    return emit


__all__ = [
    "ETA_WINDOW_S",
    "EXTRACT",
    "FIT",
    "GLOSSARY",
    "ONSCREEN",
    "PIPED_INTERVAL_S",
    "PRELUDE_CAPTION",
    "PRELUDE_DEVICE",
    "PRELUDE_ONSCREEN",
    "PROBE",
    "PROGRESS_UNITS",
    "STEP_SPECS",
    "TERMINAL_INTERVAL_S",
    "TRANSCRIBE_PASS_ONE",
    "TRANSCRIBE_PASS_TWO",
    "TRANSCRIBE_PHASES",
    "TRANSLATE",
    "WRITE",
    "PhaseSpec",
    "Prelude",
    "PreludeState",
    "Progress",
    "ProgressView",
    "Snapshot",
    "Step",
    "StepSpec",
    "build_plan",
    "event_payload",
    "format_duration",
    "format_fraction",
    "json_printer",
    "render_line",
    "render_prelude_line",
    "spec_for",
    "stage_key",
]
