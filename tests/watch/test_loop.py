"""The watch loop: observer plus reconcile, settle, serial jobs, state and locks.

The loop is driven with an injected clock, observer, prober and child launcher, so every
assertion runs with no ffmpeg, no model and no media file. Each test names the behaviour
it protects: the events mode, the settle window, mtime order, failure classes, the state
file, target filtering, stopping on SIGTERM and the per-root lock.
"""

from __future__ import annotations

import errno
import importlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import tomllib
import types
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from subsmith.languages.profile import (
    Codes,
    LanguageProfile,
    OnscreenOcr,
    PromptRules,
)
from subsmith.languages.profiles import REGISTRY
from subsmith.languages.profiles._defaults import CUE_DEFAULTS
from subsmith.languages.script import LATIN
from subsmith.languages.tags import Tag
from subsmith.onscreen.types import Box, Fragment, Frame
from subsmith.paths import AppPaths, app_paths
from subsmith.pipeline.types import JobConfig, Probe
from subsmith.settings import DEFAULT_SETTINGS, Settings, load_settings
from subsmith.watch import state as watch_state
from subsmith.watch.burned import BurnedInVerdict
from subsmith.watch.loop import (
    WINDOWS_CREATE_NEW_PROCESS_GROUP,
    ChildOutcome,
    ChildProcess,
    FileEvent,
    SubprocessChild,
    SubprocessJobLauncher,
    WatchLoop,
    child_argv,
    classify_exit,
    default_observer_factory,
    filesystem_of,
)

KO = REGISTRY.profile("ko")
EN = REGISTRY.profile("en")

SETTINGS = """\
[translate]
base_url = "https://example.test/v1"
model = "test-model"
api_key = "sk-test"

[transcribe]
model = "tiny"
device = "cpu"

[output]
format = "both"
name = "plex"
location = "same_dir"
target_languages = ["en"]

[paths]
job_root = {job_root}

[onscreen]
engine = "off"

[watch]
include = [{include}]
exclude = {exclude}
events = "{events}"
reconcile_interval_s = {interval}
settle_s = {settle_s}
max_attempts = {max_attempts}
"""


def target_profile(tag: str) -> LanguageProfile:
    """A second runnable target profile, since the shipped build pairs Korean with English."""
    return LanguageProfile(
        tag=Tag(tag),
        name=tag.upper(),
        prompt=PromptRules(target_rules="Write the line plainly."),
        cue=CUE_DEFAULTS,
        codes=Codes(),
        script=LATIN,
        attribution=None,
        onscreen=OnscreenOcr(recognisers=()),
    )


def write_home(
    tmp_path: Path,
    *,
    include: Path,
    events: str = "scan",
    interval: int = 900,
    settle_s: int = 0,
    max_attempts: int = 3,
    exclude: Sequence[str] | None = None,
) -> tuple[AppPaths, Settings]:
    home = tmp_path / "home"
    excludes = ("**/.*", "**/*.sample*", "**/Subs/**") if exclude is None else tuple(exclude)
    text = SETTINGS.format(
        job_root=json.dumps(str(tmp_path / "jobs")),
        include=json.dumps(str(include)),
        exclude=json.dumps(list(excludes)),
        events=events,
        interval=interval,
        settle_s=settle_s,
        max_attempts=max_attempts,
    )
    path = home / "config" / "settings.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    paths = app_paths(home=home)
    settings = load_settings(paths.settings)
    return paths, settings


def write_video(path: Path, content: bytes = b"video", *, mtime_ns: int | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    if mtime_ns is not None:
        os.utime(path, ns=(mtime_ns, mtime_ns))
    return path


class FakeClock:
    """A monotonic clock whose wait advances time by the timeout."""

    def __init__(self, start: float = 0.0) -> None:
        self.value = start

    def now(self) -> float:
        return self.value

    def wait(self, timeout_s: float) -> None:
        self.value += timeout_s


class FakeObserver:
    """An event source that records polls and optionally advances the shared clock."""

    def __init__(self, clock: FakeClock, events: Sequence[FileEvent] = ()) -> None:
        self.clock = clock
        self.events = list(events)
        self.polls: list[float] = []
        self.closed = False

    def poll(self, timeout_s: float) -> list[FileEvent]:
        self.polls.append(timeout_s)
        self.clock.value += timeout_s
        delivered, self.events = self.events, []
        return delivered

    def close(self) -> None:
        self.closed = True


class RepeatingObserver:
    """An event source that delivers the same events on every poll."""

    def __init__(self, clock: FakeClock, events: Sequence[FileEvent]) -> None:
        self.clock = clock
        self.events = list(events)
        self.polls = 0
        self.closed = False

    def poll(self, timeout_s: float) -> list[FileEvent]:
        self.polls += 1
        self.clock.value += timeout_s
        return list(self.events)

    def close(self) -> None:
        self.closed = True


class RewritingObserver(FakeObserver):
    """Delivers one event after rewriting a file to a new length with its mtime kept."""

    def __init__(self, clock: FakeClock, path: Path, content: bytes) -> None:
        super().__init__(clock, [FileEvent(path, "modified")])
        self._path = path
        self._content = content
        self._rewritten = False

    def poll(self, timeout_s: float) -> list[FileEvent]:
        events = super().poll(timeout_s)
        if events and not self._rewritten:
            self._rewritten = True
            before = self._path.stat()
            write_video(self._path, self._content)
            os.utime(self._path, ns=(before.st_atime_ns, before.st_mtime_ns))
            after = self._path.stat()
            assert after.st_size != before.st_size
            assert after.st_mtime_ns == before.st_mtime_ns
        return events


class TickObserver:
    """An event source that advances the shared clock one second per poll."""

    def __init__(self, clock: FakeClock, events: Sequence[FileEvent]) -> None:
        self.clock = clock
        self.events = list(events)
        self.polls = 0
        self.closed = False

    def poll(self, timeout_s: float) -> list[FileEvent]:
        del timeout_s
        self.polls += 1
        self.clock.value += 1.0
        return list(self.events)

    def close(self) -> None:
        self.closed = True


class GrowingClock(FakeClock):
    """A clock whose wait appends a byte to a file, as a copy in progress would."""

    def __init__(self, path: Path, *, growths: int) -> None:
        super().__init__()
        self._path = path
        self._growths = growths

    def wait(self, timeout_s: float) -> None:
        super().wait(timeout_s)
        if self._growths > 0:
            self._growths -= 1
            self._path.write_bytes(self._path.read_bytes() + b"x")


class RecordingChild:
    def __init__(self, launcher: RecordingLauncher, code: int) -> None:
        self.launcher = launcher
        self.code = code
        self.finished = False
        self.terminated = False
        self.killed = False

    def wait(self, timeout_s: float) -> int | None:
        del timeout_s
        if self.finished:
            return self.code
        self.finished = True
        self.launcher.active -= 1
        return self.code

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True


class RecordingLauncher:
    """A child launcher returning configured exit codes and recording every call."""

    def __init__(self, codes: Sequence[int] | None = None) -> None:
        self.argvs: list[list[str]] = []
        self.timeouts: list[float] = []
        self.codes = list(codes or [0])
        self.active = 0
        self.max_active = 0
        self.children: list[RecordingChild] = []

    def spawn(self, argv: Sequence[str], *, timeout_s: float) -> ChildProcess:
        self.argvs.append(list(argv))
        self.timeouts.append(timeout_s)
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        code = self.codes.pop(0) if self.codes else 0
        child = RecordingChild(self, code)
        self.children.append(child)
        return child


def no_probe(_video: Path) -> Probe:
    return Probe(container="matroska", duration_ms=120_000, streams=())


def no_burned_in(video: Path, probe: Probe | None, target: LanguageProfile) -> BurnedInVerdict:
    """A burned-in check that finds no captions, so loop tests stay off OCR and models."""
    del probe
    return BurnedInVerdict(video=video, target=target, verdict="burned_in", skip=False)


def build_loop(
    paths: AppPaths,
    settings: Settings,
    include: Path,
    *,
    targets: Sequence[LanguageProfile] = (EN,),
    launcher: RecordingLauncher | None = None,
    observer_factory: Callable[[Sequence[Path]], Any] | None = None,
    prober: Callable[[Path], Probe | None] | None = None,
    burned_in: Callable[[Path, Probe | None, LanguageProfile], BurnedInVerdict] | None = None,
    clock: FakeClock | None = None,
    retry_backoff_s: float = 0.0,
    warnings: list[str] | None = None,
    emits: list[str] | None = None,
    include_patterns: Sequence[str] | None = None,
) -> WatchLoop:
    return WatchLoop(
        settings=settings,
        include=list(include_patterns) if include_patterns is not None else [str(include)],
        paths=paths,
        source=KO,
        targets=list(targets),
        launcher=launcher or RecordingLauncher(),
        prober=prober or no_probe,
        observer_factory=observer_factory,
        burned_in=burned_in or no_burned_in,
        clock=clock or FakeClock(),
        retry_backoff_s=retry_backoff_s,
        stop_grace_s=0.01,
        warn=warnings.append if warnings is not None else None,
        emit=emits.append if emits is not None else None,
    )


def write_shipped_home(
    tmp_path: Path,
    *,
    include: Path,
    interval: int | None = None,
    events: str | None = None,
) -> tuple[AppPaths, Settings]:
    """A home whose settings are the shipped defaults, with only the job root and include set."""
    home = tmp_path / "home"
    text = DEFAULT_SETTINGS.replace(
        'job_root = "~/subsmith"', f"job_root = {json.dumps(str(tmp_path / 'jobs'))}"
    ).replace("include = []", f"include = [{json.dumps(str(include))}]")
    if interval is not None:
        text = text.replace("reconcile_interval_s = 900", f"reconcile_interval_s = {interval}")
    if events is not None:
        text = text.replace('events = "auto"', f'events = "{events}"')
    path = home / "config" / "settings.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    paths = app_paths(home=home)
    return paths, load_settings(paths.settings)


def child_environment() -> dict[str, str]:
    """The environment a spawned child needs to import this worktree's `subsmith`."""
    import subsmith as loaded

    source_root = str(Path(loaded.__file__).resolve().parents[1])
    environment = dict(os.environ)
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = f"{source_root}{os.pathsep}{existing}" if existing else source_root
    return environment


def state_for(
    paths: AppPaths, root: Path, targets: Sequence[LanguageProfile] = (EN,)
) -> watch_state.RootState:
    path = watch_state.state_path(paths.state / "watch", root)
    return watch_state.load_state(
        path,
        root=root,
        fingerprint=watch_state.fingerprint(load_settings(paths.settings), KO, targets),
    )


def run_loop(loop: WatchLoop, *, iterations: int = 8) -> int:
    return loop.run(max_iterations=iterations)


# --- events mode: auto runs the observer and reconciles; scan runs no observer -----------


def test_auto_mode_starts_the_observer_and_reconciles_at_the_interval(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    paths, settings = write_home(tmp_path, include=root, events="auto", interval=10)
    clock = FakeClock()
    observer = FakeObserver(clock)
    created: list[tuple[Path, ...]] = []

    def factory(roots: Sequence[Path]) -> FakeObserver:
        created.append(tuple(roots))
        return observer

    loop = build_loop(paths, settings, root, observer_factory=factory, clock=clock)

    code = loop.run(max_iterations=2)

    assert code == 0
    assert created == [(root.resolve(),)]
    assert observer.polls
    assert observer.closed
    assert loop.reconcile_count >= 2


def test_scan_mode_runs_no_observer_and_reconciles_only(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    paths, settings = write_home(tmp_path, include=root, events="scan", interval=10)
    clock = FakeClock()
    created: list[tuple[Path, ...]] = []

    def factory(roots: Sequence[Path]) -> FakeObserver:
        created.append(tuple(roots))
        return FakeObserver(clock)

    loop = build_loop(paths, settings, root, observer_factory=factory, clock=clock)

    code = loop.run(max_iterations=2)

    assert code == 0
    assert created == []
    assert loop.reconcile_count >= 2


def test_auto_mode_reconciles_at_the_interval_and_events_do_not_drive_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    paths, settings = write_home(tmp_path, include=root, events="auto", interval=10)
    clock = FakeClock()
    observer = TickObserver(clock, [FileEvent(root / "missing.mkv", "modified")])
    loop = build_loop(paths, settings, root, observer_factory=lambda roots: observer, clock=clock)
    reconciles: list[float] = []
    original = loop.reconcile

    def recording(now: float) -> None:
        reconciles.append(now)
        original(now)

    monkeypatch.setattr(loop, "reconcile", recording)

    code = loop.run(max_iterations=25)

    assert code == 0
    # Events arrive every second, yet a reconcile happens only at 0, 10 and 20.
    assert reconciles == [0.0, 10.0, 20.0]
    assert loop.reconcile_count == 3
    assert observer.polls > 0
    assert observer.closed


def test_scan_mode_runs_no_observer_and_reconciles_at_the_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    paths, settings = write_home(tmp_path, include=root, events="scan", interval=10)
    clock = FakeClock()
    created: list[tuple[Path, ...]] = []

    def factory(roots: Sequence[Path]) -> FakeObserver:
        created.append(tuple(roots))
        return FakeObserver(clock)

    loop = build_loop(paths, settings, root, observer_factory=factory, clock=clock)
    reconciles: list[float] = []
    original = loop.reconcile

    def recording(now: float) -> None:
        reconciles.append(now)
        original(now)

    monkeypatch.setattr(loop, "reconcile", recording)

    code = loop.run(max_iterations=3)

    assert code == 0
    assert created == []
    assert reconciles == [0.0, 10.0, 20.0]


# --- settle with no further events and an unchanged size and mtime ------------------------


def test_a_file_is_queued_only_after_the_settle_window_and_an_unchanged_stat(
    tmp_path: Path,
) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    video = write_video(root / "show.mkv", b"one")
    paths, settings = write_home(tmp_path, include=root, settle_s=5)
    launcher = RecordingLauncher([0])
    loop = build_loop(paths, settings, root, launcher=launcher)

    loop.note_event(video, 100.0)
    assert loop.collect_ready(104.9) == []

    # A further event restarts the quiet window.
    loop.note_event(video, 105.5)
    assert loop.collect_ready(110.4) == []

    # A size-only change inside the window restarts it as well, so a growing file is
    # never opened even when its mtime is left untouched.
    before = video.stat()
    write_video(video, b"one two")
    os.utime(video, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = video.stat()
    assert after.st_size != before.st_size
    assert after.st_mtime_ns == before.st_mtime_ns
    assert loop.collect_ready(120.0) == []
    assert loop.collect_ready(124.9) == []

    ready = loop.collect_ready(125.0)
    assert [entry.path for entry in ready] == [video]
    assert launcher.argvs == []


def test_an_mtime_only_change_inside_the_settle_window_restarts_it(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    video = write_video(root / "show.mkv", b"frame")
    paths, settings = write_home(tmp_path, include=root, settle_s=5)
    loop = build_loop(paths, settings, root)

    loop.note_event(video, 100.0)
    assert loop.collect_ready(104.9) == []

    before = video.stat()
    os.utime(video, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
    assert video.stat().st_size == before.st_size
    assert loop.collect_ready(105.0) == []
    assert loop.collect_ready(109.9) == []

    ready = loop.collect_ready(110.0)
    assert [entry.path for entry in ready] == [video]


def test_a_size_only_change_between_reconciles_restarts_the_settle_window(
    tmp_path: Path,
) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    video = write_video(root / "show.mkv", b"part")
    paths, settings = write_home(tmp_path, include=root, settle_s=5)
    launcher = RecordingLauncher([0])
    loop = build_loop(paths, settings, root, launcher=launcher)

    assert run_loop(loop, iterations=1) == 0

    before = video.stat()
    write_video(video, b"part and more")
    os.utime(video, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = video.stat()
    assert after.st_size != before.st_size
    assert after.st_mtime_ns == before.st_mtime_ns

    loop.reconcile(2.0)
    assert loop.collect_ready(6.9) == []

    ready = loop.collect_ready(7.0)
    assert [entry.path for entry in ready] == [video]
    assert launcher.argvs == []


def test_a_file_still_growing_is_never_opened(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    video = write_video(root / "show.mkv", b"part")
    paths, settings = write_home(tmp_path, include=root, settle_s=5)
    launcher = RecordingLauncher([0])
    clock = GrowingClock(video, growths=20)
    loop = build_loop(paths, settings, root, launcher=launcher, clock=clock)

    code = loop.run(max_iterations=6)

    assert code == 0
    assert launcher.argvs == []
    assert state_for(paths, root.resolve()).files == {}


# --- serial queue ordered by mtime ascending, each job a child in its own group -----------


def test_the_queue_runs_serially_in_mtime_order(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    oldest = write_video(root / "z-old.mkv", b"a", mtime_ns=1_000_000_000)
    middle = write_video(root / "m.mkv", b"b", mtime_ns=2_000_000_000)
    newest = write_video(root / "a-new.mkv", b"c", mtime_ns=3_000_000_000)
    paths, settings = write_home(tmp_path, include=root)
    launcher = RecordingLauncher([0, 0, 0])
    loop = build_loop(paths, settings, root, launcher=launcher)

    code = run_loop(loop, iterations=10)

    assert code == 0
    assert launcher.max_active == 1
    assert len(launcher.argvs) == 3
    order = [
        Path(
            json.loads(Path(argv[argv.index("--job") + 1]).read_text(encoding="utf-8"))[
                "input_path"
            ]
        )
        for argv in launcher.argvs
    ]
    assert order == [oldest, middle, newest]


def test_each_job_runs_as_a_child_in_its_own_process_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded: dict[str, Any] = {}

    def fake_popen(argv: Sequence[str], **kwargs: Any) -> Any:
        recorded["argv"] = list(argv)
        recorded["kwargs"] = kwargs
        return object()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    launcher = SubprocessJobLauncher()
    job = tmp_path / "job.json"

    launcher.spawn(child_argv(job, ["en"]), timeout_s=10.0)

    if os.name == "nt":
        assert recorded["kwargs"]["creationflags"] == WINDOWS_CREATE_NEW_PROCESS_GROUP
        assert "start_new_session" not in recorded["kwargs"]
    else:
        assert recorded["kwargs"]["start_new_session"] is True
    assert recorded["argv"][-4:] == ["--job", str(job), "--target", "en"]
    assert child_argv(job, ["en", "de"])[-4:] == ["--target", "en", "--target", "de"]


# --- transient retries, permanent waits for size or mtime change -------------------------


def test_a_transient_failure_retries_up_to_max_attempts_and_records(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    video = write_video(root / "show.mkv")
    paths, settings = write_home(tmp_path, include=root, max_attempts=2)
    launcher = RecordingLauncher([70, 70, 70])
    loop = build_loop(paths, settings, root, launcher=launcher)

    code = run_loop(loop, iterations=8)

    assert code == 0
    state = state_for(paths, root.resolve())
    record = state.files["show.mkv"]
    assert len(launcher.argvs) == 2
    assert record.attempts == 2
    assert record.verdict == "failed"
    assert "transient" in record.reason
    assert video.exists()


def test_a_transient_failure_that_recovers_is_done_on_the_retry(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    write_video(root / "show.mkv")
    paths, settings = write_home(tmp_path, include=root, max_attempts=3)
    launcher = RecordingLauncher([70, 0])
    loop = build_loop(paths, settings, root, launcher=launcher)

    code = run_loop(loop, iterations=8)

    assert code == 0
    assert len(launcher.argvs) == 2
    record = state_for(paths, root.resolve()).files["show.mkv"]
    assert record.verdict == "done"
    assert record.attempts == 2


def test_a_permanent_failure_is_not_retried_until_the_file_changes(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    video = write_video(root / "show.mkv", b"bad")
    paths, settings = write_home(tmp_path, include=root, max_attempts=5)
    launcher = RecordingLauncher([1, 1])
    loop = build_loop(paths, settings, root, launcher=launcher)

    code = run_loop(loop, iterations=8)

    assert code == 0
    assert len(launcher.argvs) == 1
    record = state_for(paths, root.resolve()).files["show.mkv"]
    assert record.verdict == "failed"
    assert record.attempts == 1
    assert "permanent" in record.reason

    # Same size and mtime: a fresh run leaves it alone.
    second = build_loop(paths, settings, root, launcher=launcher)
    run_loop(second, iterations=6)
    assert len(launcher.argvs) == 1

    # A size-only change re-opens it.
    before = video.stat()
    write_video(video, b"bad but longer")
    os.utime(video, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = video.stat()
    assert after.st_size != before.st_size
    assert after.st_mtime_ns == before.st_mtime_ns
    third = build_loop(paths, settings, root, launcher=launcher)
    run_loop(third, iterations=6)
    assert len(launcher.argvs) == 2


def test_a_permanent_failure_reopens_on_an_mtime_only_change(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    video = write_video(root / "show.mkv", b"bad", mtime_ns=1_000_000_000)
    paths, settings = write_home(tmp_path, include=root, max_attempts=5)
    launcher = RecordingLauncher([1, 1])
    loop = build_loop(paths, settings, root, launcher=launcher)

    code = run_loop(loop, iterations=8)

    assert code == 0
    assert len(launcher.argvs) == 1

    # Same size and mtime: a fresh run leaves it alone.
    second = build_loop(paths, settings, root, launcher=launcher)
    run_loop(second, iterations=6)
    assert len(launcher.argvs) == 1

    # Only mtime changes, with the size identical: that still re-opens it.
    before = video.stat()
    os.utime(video, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
    assert video.stat().st_size == before.st_size
    third = build_loop(paths, settings, root, launcher=launcher)
    run_loop(third, iterations=6)

    assert len(launcher.argvs) == 2
    record = state_for(paths, root.resolve()).files["show.mkv"]
    assert record.verdict == "failed"
    assert record.attempts == 1


def test_a_transient_failure_at_max_attempts_records_and_waits_for_a_stat_change(
    tmp_path: Path,
) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    video = write_video(root / "show.mkv", b"data")
    paths, settings = write_home(tmp_path, include=root, max_attempts=2)
    launcher = RecordingLauncher([70, 70, 70, 70])
    loop = build_loop(paths, settings, root, launcher=launcher)

    code = run_loop(loop, iterations=8)

    assert code == 0
    assert len(launcher.argvs) == 2
    record = state_for(paths, root.resolve()).files["show.mkv"]
    assert record.verdict == "failed"
    assert record.attempts == 2
    assert "transient" in record.reason

    # An unchanged stat stays failed and is not retried again.
    second = build_loop(paths, settings, root, launcher=launcher)
    run_loop(second, iterations=6)
    assert len(launcher.argvs) == 2

    # An mtime-only change re-opens it and starts the attempts over.
    before = video.stat()
    os.utime(video, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
    assert video.stat().st_size == before.st_size
    third = build_loop(paths, settings, root, launcher=launcher)
    run_loop(third, iterations=2)

    assert len(launcher.argvs) == 4
    record = state_for(paths, root.resolve()).files["show.mkv"]
    assert record.verdict == "failed"
    assert record.attempts == 2


def test_an_event_for_an_unchanged_failed_file_does_not_reopen_it(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    video = write_video(root / "show.mkv", b"bad")
    paths, settings = write_home(tmp_path, include=root, events="auto", interval=60, settle_s=0)
    launcher = RecordingLauncher([1, 1, 1, 1])
    clock = FakeClock()
    observer = RepeatingObserver(clock, [FileEvent(video, "opened")])
    loop = build_loop(
        paths,
        settings,
        root,
        launcher=launcher,
        observer_factory=lambda roots: observer,
        clock=clock,
    )

    code = run_loop(loop, iterations=2)

    assert code == 0
    assert len(launcher.argvs) == 1
    record = state_for(paths, root.resolve()).files["show.mkv"]
    assert record.verdict == "failed"
    assert record.attempts == 1

    # A size-only change still reopens through the same event path, even before the next
    # reconcile has looked at the file.
    rewriting = RewritingObserver(clock, video, b"bad and longer")
    second = build_loop(
        paths,
        settings,
        root,
        launcher=launcher,
        observer_factory=lambda roots: rewriting,
        clock=clock,
    )
    code = run_loop(second, iterations=2)
    assert code == 0
    assert len(launcher.argvs) == 2


def test_an_event_for_an_unchanged_terminal_transient_failure_keeps_its_attempts(
    tmp_path: Path,
) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    video = write_video(root / "show.mkv", b"data")
    paths, settings = write_home(tmp_path, include=root, events="auto", interval=1, settle_s=0)
    paths_resolved = root.resolve()
    stat = video.stat()
    state_path = watch_state.state_path(paths.state / "watch", paths_resolved)
    watch_state.save_state(
        state_path,
        watch_state.RootState(
            root=paths_resolved,
            fingerprint=watch_state.fingerprint(settings, KO, [EN]),
            last_reconcile=datetime.now(UTC).isoformat(),
            files={
                "show.mkv": watch_state.FileRecord(
                    verdict="failed",
                    reason="transient: child exited 70",
                    attempts=3,
                    timestamp=datetime.now(UTC).isoformat(),
                    size=stat.st_size,
                    mtime_ns=stat.st_mtime_ns,
                    job_dir=str(tmp_path / "jobs" / ("c" * 32)),
                )
            },
        ),
    )
    launcher = RecordingLauncher([70, 70, 70])
    clock = FakeClock()
    observer = RepeatingObserver(clock, [FileEvent(video, "closed_no_write")])
    loop = build_loop(
        paths,
        settings,
        root,
        launcher=launcher,
        observer_factory=lambda roots: observer,
        clock=clock,
    )

    code = run_loop(loop, iterations=12)

    assert code == 0
    assert launcher.argvs == []
    record = state_for(paths, paths_resolved).files["show.mkv"]
    assert record.verdict == "failed"
    assert record.attempts == 3


# --- a started record left by a killed run is retried on the next start ------------------


def test_a_started_record_left_by_a_killed_run_is_retried_on_the_next_start(
    tmp_path: Path,
) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    video = write_video(root / "show.mkv", b"data")
    paths, settings = write_home(tmp_path, include=root, max_attempts=4)
    stat = video.stat()
    root_resolved = root.resolve()
    state_path = watch_state.state_path(paths.state / "watch", root_resolved)
    future = Path(paths.jobs / ("a" * 32))
    saved = watch_state.RootState(
        root=root_resolved,
        fingerprint=watch_state.fingerprint(settings, KO, [EN]),
        last_reconcile=datetime.now(UTC).isoformat(),
        files={
            "show.mkv": watch_state.FileRecord(
                verdict="started",
                reason="en",
                attempts=1,
                timestamp=datetime.now(UTC).isoformat(),
                size=stat.st_size,
                mtime_ns=stat.st_mtime_ns,
                job_dir=str(future),
            )
        },
    )
    watch_state.save_state(state_path, saved)
    launcher = RecordingLauncher([0])
    loop = build_loop(paths, settings, root, launcher=launcher)

    code = run_loop(loop, iterations=8)

    assert code == 0
    assert len(launcher.argvs) == 1
    record = state_for(paths, root_resolved).files["show.mkv"]
    assert record.verdict == "done"
    assert record.attempts == 2
    assert record.job_dir == str(future)
    assert (future / "job.json").is_file()


def test_recovering_a_started_record_at_the_attempt_limit_emits_a_failed_line(
    tmp_path: Path,
) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    video = write_video(root / "show.mkv", b"data")
    paths, settings = write_home(tmp_path, include=root, max_attempts=3)
    root_resolved = root.resolve()
    stat = video.stat()
    state_path = watch_state.state_path(paths.state / "watch", root_resolved)
    watch_state.save_state(
        state_path,
        watch_state.RootState(
            root=root_resolved,
            fingerprint=watch_state.fingerprint(settings, KO, [EN]),
            last_reconcile=datetime.now(UTC).isoformat(),
            files={
                "show.mkv": watch_state.FileRecord(
                    verdict="started",
                    reason="en",
                    attempts=3,
                    timestamp=datetime.now(UTC).isoformat(),
                    size=stat.st_size,
                    mtime_ns=stat.st_mtime_ns,
                    job_dir=str(paths.jobs / ("b" * 32)),
                )
            },
        ),
    )
    launcher = RecordingLauncher([0])
    emits: list[str] = []
    loop = build_loop(paths, settings, root, launcher=launcher, emits=emits)

    code = run_loop(loop, iterations=6)

    assert code == 0
    assert launcher.argvs == []
    assert (
        f"failed {root_resolved / 'show.mkv'} previous run was killed after the maximum attempts"
        in emits
    )
    record = state_for(paths, root_resolved).files["show.mkv"]
    assert record.verdict == "failed"
    assert record.attempts == 3


# --- three consecutive failures of the same class stop the loop with exit 4 -------------


@pytest.mark.parametrize(
    ("failure_class", "exit_code", "max_attempts"),
    [
        pytest.param("permanent", 1, 10, id="permanent"),
        pytest.param("transient", 70, 1, id="transient"),
    ],
)
def test_three_consecutive_failures_of_the_same_class_stop_the_loop_with_exit_four(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    failure_class: str,
    exit_code: int,
    max_attempts: int,
) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    for index, name in enumerate(["a.mkv", "b.mkv", "c.mkv"], start=1):
        write_video(root / name, b"data", mtime_ns=index * 1_000_000_000)
    paths, settings = write_home(tmp_path, include=root, max_attempts=max_attempts)
    launcher = RecordingLauncher([exit_code] * 4)
    loop = build_loop(paths, settings, root, launcher=launcher)

    code = run_loop(loop, iterations=12)

    captured = capsys.readouterr()
    assert code == 4
    assert len(launcher.argvs) == 3
    assert f"three consecutive {failure_class} failures" in captured.err
    # The failure that stopped the loop is recorded, not left in flight.
    records = state_for(paths, root.resolve()).files
    assert len(records) == 3
    assert all(record.verdict == "failed" for record in records.values())
    assert all(record.attempts == 1 for record in records.values())


def test_a_different_failure_class_resets_the_consecutive_count(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    for index, name in enumerate(["a.mkv", "b.mkv", "c.mkv", "d.mkv", "e.mkv"], start=1):
        write_video(root / name, b"data", mtime_ns=index * 1_000_000_000)
    paths, settings = write_home(tmp_path, include=root, max_attempts=1)
    # permanent, transient, permanent, permanent, permanent: the first three mix
    # classes and must not stop the loop; the last three are the same class and do.
    launcher = RecordingLauncher([1, 70, 1, 1, 1])
    loop = build_loop(paths, settings, root, launcher=launcher)

    code = run_loop(loop, iterations=14)

    captured = capsys.readouterr()
    assert code == 4
    assert len(launcher.argvs) == 5
    assert "permanent" in captured.err
    assert "three consecutive" in captured.err
    records = state_for(paths, root.resolve()).files
    assert len(records) == 5
    assert all(record.verdict == "failed" for record in records.values())


def test_retries_of_one_file_do_not_preempt_the_shipped_max_attempts(
    tmp_path: Path,
) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    write_video(root / "show.mkv")
    paths, settings = write_shipped_home(tmp_path, include=root, interval=10, events="scan")
    launcher = RecordingLauncher([70, 70, 70, 70])
    loop = build_loop(paths, settings, root, launcher=launcher)

    code = run_loop(loop, iterations=12)

    assert code == 0
    assert len(launcher.argvs) == 3
    record = state_for(paths, root.resolve()).files["show.mkv"]
    assert record.verdict == "failed"
    assert record.attempts == 3
    assert "transient" in record.reason


def test_a_success_between_failures_resets_the_consecutive_count(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    for index, name in enumerate(["a.mkv", "b.mkv", "c.mkv", "d.mkv", "e.mkv"], start=1):
        write_video(root / name, name.encode(), mtime_ns=index * 1_000_000_000)
    paths, settings = write_home(tmp_path, include=root, max_attempts=1)
    launcher = RecordingLauncher([70, 70, 0, 70, 70])
    loop = build_loop(paths, settings, root, launcher=launcher)

    code = run_loop(loop, iterations=12)

    assert code == 0
    assert len(launcher.argvs) == 5


# --- state survives a restart, is rebuilt when corrupt, reopens on fingerprint ----------


def test_a_state_file_survives_a_restart_and_a_corrupt_one_is_rebuilt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    video = write_video(root / "show.mkv")
    (root / "show.en.srt").write_text("1\n", encoding="utf-8")
    paths, settings = write_home(tmp_path, include=root)
    launcher = RecordingLauncher([0])
    loop = build_loop(paths, settings, root, launcher=launcher)
    run_loop(loop, iterations=6)
    assert launcher.argvs == []
    record = state_for(paths, root.resolve()).files["show.mkv"]
    assert record.verdict == "skip"

    # A restart keeps the skipped entry and does no work.
    second = build_loop(paths, settings, root, launcher=launcher)
    run_loop(second, iterations=6)
    assert launcher.argvs == []
    assert state_for(paths, root.resolve()).files == {"show.mkv": record}

    # A corrupt state file is discarded with one warning and rebuilt.
    state_file = watch_state.state_path(paths.state / "watch", root.resolve())
    state_file.write_text("{not json", encoding="utf-8")
    warnings: list[str] = []
    third = build_loop(paths, settings, root, launcher=launcher, warnings=warnings)
    run_loop(third, iterations=6)
    assert len(warnings) == 1
    assert str(state_file) in warnings[0]
    assert state_for(paths, root.resolve()).files["show.mkv"].verdict == "skip"
    assert video.exists()


def test_a_fingerprint_change_reopens_skipped_entries(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    write_video(root / "show.mkv")
    (root / "show.en.srt").write_text("1\n", encoding="utf-8")
    paths, settings = write_home(tmp_path, include=root)
    launcher = RecordingLauncher([0, 0])
    first = build_loop(paths, settings, root, launcher=launcher)
    run_loop(first, iterations=6)
    assert launcher.argvs == []
    assert state_for(paths, root.resolve()).files["show.mkv"].verdict == "skip"

    german = target_profile("de")
    second = build_loop(paths, settings, root, targets=[EN, german], launcher=launcher)
    code = run_loop(second, iterations=8)

    assert code == 0
    assert len(launcher.argvs) == 1
    assert "--target" in launcher.argvs[0]
    assert "de" in launcher.argvs[0]
    assert "en" not in launcher.argvs[0]
    assert state_for(paths, root.resolve(), [EN, german]).files["show.mkv"].verdict == "done"


# --- three targets with one sidecar generate exactly the other two ----------------------


def test_a_video_with_three_targets_and_one_sidecar_generates_exactly_the_other_two(
    tmp_path: Path,
) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    write_video(root / "show.mkv")
    (root / "show.en.srt").write_text("1\n", encoding="utf-8")
    german = target_profile("de")
    french = target_profile("fr")
    paths, settings = write_home(tmp_path, include=root)
    launcher = RecordingLauncher([0])
    loop = build_loop(paths, settings, root, targets=[EN, german, french], launcher=launcher)

    code = run_loop(loop, iterations=8)

    assert code == 0
    assert len(launcher.argvs) == 1
    argv = launcher.argvs[0]
    targets = [argv[index + 1] for index, item in enumerate(argv) if item == "--target"]
    assert targets == ["de", "fr"]
    job_path = Path(argv[argv.index("--job") + 1])
    job = json.loads(job_path.read_text(encoding="utf-8"))
    assert job["target_lang"] == "de"
    assert (
        state_for(paths, root.resolve(), [EN, german, french]).files["show.mkv"].verdict == "done"
    )


# --- SIGTERM stops the loop, kills the child, leaves the job directory resumable ----------


class SignalChild:
    """A child whose first wait delivers SIGTERM to the loop and then refuses to die."""

    def __init__(self) -> None:
        self.terminated = False
        self.killed = False
        self._waits = 0

    def wait(self, timeout_s: float) -> int | None:
        del timeout_s
        self._waits += 1
        if self._waits == 1:
            os.kill(os.getpid(), signal.SIGTERM)
        return None

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True


class SignalLauncher:
    def __init__(self) -> None:
        self.argvs: list[list[str]] = []
        self.child = SignalChild()

    def spawn(self, argv: Sequence[str], *, timeout_s: float) -> ChildProcess:
        del timeout_s
        self.argvs.append(list(argv))
        return self.child


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal delivery")
def test_sigterm_stops_the_loop_kills_the_child_and_leaves_the_job_resumable(
    tmp_path: Path,
) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    write_video(root / "show.mkv")
    paths, settings = write_home(tmp_path, include=root)
    launcher = SignalLauncher()
    previous = signal.getsignal(signal.SIGTERM)
    loop = WatchLoop(
        settings=settings,
        include=[str(root)],
        paths=paths,
        source=KO,
        targets=[EN],
        launcher=launcher,
        prober=no_probe,
        burned_in=no_burned_in,
        clock=FakeClock(),
        stop_grace_s=0.01,
    )

    code = loop.run(max_iterations=4)

    assert code == 0
    assert len(launcher.argvs) == 1
    assert launcher.child.terminated
    assert launcher.child.killed
    assert signal.getsignal(signal.SIGTERM) == previous
    record = state_for(paths, root.resolve()).files["show.mkv"]
    assert record.verdict in {"queued", "started"}
    assert record.job_dir is not None
    job_dir = Path(record.job_dir)
    assert (job_dir / "job.json").is_file()


# --- a second watcher on the same root refuses, naming root and lock file ---------------


def test_a_second_watcher_on_the_same_root_refuses_naming_the_root_and_lock(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    paths, settings = write_home(tmp_path, include=root)
    state_dir = paths.state / "watch"
    lock_path = watch_state.lock_path(state_dir, root.resolve())
    first = watch_state.WatchLock(state_dir, root.resolve())
    first.acquire()
    try:
        loop = build_loop(paths, settings, root)
        code = loop.run(max_iterations=2)
    finally:
        first.release()

    captured = capsys.readouterr()
    assert code == 4
    assert str(root.resolve()) in captured.err
    assert str(lock_path) in captured.err


# --- the default burned-in checker: missing OCR models and the real wiring -----------


def test_the_default_burned_in_checker_maps_missing_ocr_models_to_exit_four(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A missing target OCR model stops watch with exit 4 and the install command.

    The loop builds its own burned-in checker here, so the target's OCR engine is looked
    up in the home's empty models directory and the model error has to surface as one
    stderr line with exit 4 rather than escape as a traceback.
    """
    root = tmp_path / "tv"
    root.mkdir()
    write_video(root / "show.mkv")
    paths, settings = write_home(tmp_path, include=root)
    launcher = RecordingLauncher()
    loop = WatchLoop(
        settings=settings,
        include=[str(root)],
        paths=paths,
        source=KO,
        targets=[EN],
        launcher=launcher,
        prober=no_probe,
        clock=FakeClock(),
        stop_grace_s=0.01,
        warn=lambda message: None,
        emit=lambda line: None,
    )

    code = loop.run(max_iterations=8)

    captured = capsys.readouterr()
    assert code == 4
    assert launcher.argvs == []
    assert "Traceback" not in captured.err
    assert str(paths.models) in captured.err
    assert "subsmith-cli models install --lang en" in captured.err


def test_the_default_burned_in_checker_builds_the_target_ocr_and_skips_on_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without an injected checker the loop builds the real one and applies its skip.

    Only the OCR engine factory and the frame source are swapped: the real checker, its
    target lookup (no download allowed) and its coverage verdict are what run.
    """
    root = tmp_path / "tv"
    root.mkdir()
    write_video(root / "show.mkv")
    paths, settings = write_home(tmp_path, include=root)
    engines: list[tuple[str, Path | None, bool]] = []

    class FakeFrames:
        def __init__(self, video: Path) -> None:
            del video

        def frame_at(self, time_ms: int) -> Frame:
            return Frame(time_ms=time_ms, width=4, height=4, pixels=bytes(4 * 4 * 3))

    class FakeEngine:
        provider = "fake"

        def read(self, frame: Frame) -> tuple[Fragment, ...]:
            del frame
            box = Box(x=0, y=0, width=1, height=1)
            return (Fragment(text="Hello", confidence=0.9, box=box),)

    class FakeOcr:
        @staticmethod
        def for_language(
            language: str, *, directory: Path | None = None, allow_download: bool = True
        ) -> FakeEngine:
            engines.append((language, directory, allow_download))
            return FakeEngine()

    loop_module = importlib.import_module("subsmith.watch.loop")
    monkeypatch.setattr(loop_module, "FfmpegFrameSource", FakeFrames)
    monkeypatch.setattr(loop_module, "OnnxOcrEngine", FakeOcr)
    launcher = RecordingLauncher()
    emits: list[str] = []
    loop = WatchLoop(
        settings=settings,
        include=[str(root)],
        paths=paths,
        source=KO,
        targets=[EN],
        launcher=launcher,
        prober=no_probe,
        clock=FakeClock(),
        stop_grace_s=0.01,
        warn=lambda message: None,
        emit=emits.append,
    )

    code = loop.run(max_iterations=8)

    assert code == 0
    assert engines == [("en", paths.models, False)]
    assert launcher.argvs == []
    skips = [line for line in emits if line.startswith("skip ")]
    assert len(skips) == 1
    assert "burned_in coverage=1.00" in skips[0]


# --- the real child command: runnable entry point, parent home, real observer defaults ----


def test_the_child_command_is_runnable_and_reads_the_parent_home(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    paths = app_paths(home=home)
    job_path = tmp_path / "job.json"
    job_path.write_text("{}", encoding="utf-8")

    argv = child_argv(job_path, ["en"], home=paths.home)

    assert argv[:5] == [sys.executable, "-m", "subsmith.cli", "--home", str(home)]
    completed = subprocess.run(
        argv, capture_output=True, text=True, env=child_environment(), timeout=60
    )
    assert completed.returncode == 2
    assert str(paths.settings) in completed.stderr
    assert "No module named" not in completed.stderr


def test_the_spawned_child_inherits_the_parent_home_before_the_verb(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    write_video(root / "show.mkv")
    paths, settings = write_home(tmp_path, include=root)
    launcher = RecordingLauncher([0])
    loop = build_loop(paths, settings, root, launcher=launcher)

    run_loop(loop, iterations=6)

    argv = launcher.argvs[0]
    assert paths.home is not None
    assert argv.index("--home") < argv.index("run")
    assert argv[argv.index("--home") + 1] == str(paths.home)


def test_the_real_child_reaches_ingest_and_refuses_a_bogus_video(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    video = write_video(root / "show.mkv", b"not a video")
    paths, _ = write_home(tmp_path, include=root)
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    job_path = job_dir / "job.json"
    job = JobConfig(
        input_path=video,
        job_dir=job_dir,
        source_lang="ko",
        target_lang="en",
        model="tiny",
        device="cpu",
    )
    job_path.write_text(json.dumps(job.to_dict()), encoding="utf-8")

    completed = subprocess.run(
        child_argv(job_path, ["en"], home=paths.home),
        capture_output=True,
        text=True,
        env=child_environment(),
        timeout=120,
    )

    assert completed.returncode == 1
    assert "subsmith-cli:" in completed.stderr
    assert "No module named" not in completed.stderr
    assert not (job_dir / "segments.json").exists()


def test_the_declared_dependencies_include_the_observer_auto_mode_imports() -> None:
    root = Path(__file__).resolve().parents[2]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    names = {
        str(dependency).replace(">=", " ").replace("==", " ").replace("<", " ").split()[0].lower()
        for dependency in project["project"]["dependencies"]
    }
    assert "watchdog" in names


def test_default_auto_mode_starts_a_real_observer_with_shipped_settings(
    tmp_path: Path,
) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    paths, settings = write_shipped_home(tmp_path, include=root, interval=10)
    assert settings.watch.events == "auto"
    loop = WatchLoop(
        settings=settings,
        include=[str(root)],
        paths=paths,
        source=KO,
        targets=[EN],
        prober=no_probe,
        burned_in=no_burned_in,
        stop_grace_s=0.01,
        warn=lambda message: None,
        emit=lambda line: None,
    )

    code = loop.run(max_iterations=1)

    assert code == 0
    assert loop.reconcile_count == 1


def test_an_observer_event_under_a_symlinked_include_root_queues_the_file(
    tmp_path: Path,
) -> None:
    real = tmp_path / "mnt" / "tv"
    real.mkdir(parents=True)
    link = tmp_path / "media-tv"
    link.symlink_to(real, target_is_directory=True)
    paths, settings = write_home(tmp_path, include=link, events="auto", interval=900, settle_s=0)
    clock = FakeClock()

    class CreatingObserver:
        def __init__(self) -> None:
            self.delivered = False

        def poll(self, timeout_s: float) -> list[FileEvent]:
            clock.value += timeout_s
            if self.delivered:
                return []
            self.delivered = True
            video = real / "new.mkv"
            video.write_bytes(b"data")
            return [FileEvent(video, "created")]

        def close(self) -> None:
            pass

    launcher = RecordingLauncher([0])
    loop = build_loop(
        paths,
        settings,
        link,
        launcher=launcher,
        observer_factory=lambda roots: CreatingObserver(),
        clock=clock,
    )

    code = run_loop(loop, iterations=2)

    assert code == 0
    assert loop.reconcile_count == 1
    assert len(launcher.argvs) == 1


def test_an_absolute_exclude_through_a_symlinked_include_root_is_pruned(tmp_path: Path) -> None:
    real = tmp_path / "mnt" / "tv"
    write_video(real / "show.mkv")
    write_video(real / "Subs" / "keep.mkv")
    link = tmp_path / "media-tv"
    link.symlink_to(real, target_is_directory=True)
    paths, settings = write_home(
        tmp_path,
        include=link,
        exclude=("**/.*", "**/*.sample*", f"{link}/Subs/**"),
    )
    emits: list[str] = []
    launcher = RecordingLauncher([0])
    loop = build_loop(paths, settings, link, launcher=launcher, emits=emits)

    code = run_loop(loop, iterations=6)

    assert code == 0
    pruned = [line for line in emits if line.startswith("prune ")]
    assert {Path(line.split(" ", 1)[1]).resolve() for line in pruned} == {(real / "Subs").resolve()}
    queued = [line for line in emits if line.startswith("queue ")]
    assert len(queued) == 1
    assert str(real / "show.mkv") in queued[0]
    assert len(launcher.argvs) == 1


def test_an_observer_event_in_an_absolute_excluded_subtree_is_ignored(tmp_path: Path) -> None:
    real = tmp_path / "mnt" / "tv"
    write_video(real / "Subs" / "keep.mkv")
    link = tmp_path / "media-tv"
    link.symlink_to(real, target_is_directory=True)
    paths, settings = write_home(
        tmp_path,
        include=link,
        events="auto",
        interval=900,
        settle_s=0,
        exclude=("**/.*", "**/*.sample*", f"{link}/Subs/**"),
    )
    clock = FakeClock()
    observer = FakeObserver(clock, [FileEvent(real / "Subs" / "keep.mkv", "created")])
    launcher = RecordingLauncher([0])
    loop = build_loop(
        paths,
        settings,
        link,
        launcher=launcher,
        observer_factory=lambda roots: observer,
        clock=clock,
    )

    code = run_loop(loop, iterations=2)

    assert code == 0
    assert launcher.argvs == []


# --- an event during retry backoff does not create a second job --------------------------


def test_an_event_during_retry_backoff_does_not_queue_a_second_job(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    video = write_video(root / "show.mkv")
    paths, settings = write_home(tmp_path, include=root, events="auto", interval=1)
    clock = FakeClock()
    observer = FakeObserver(clock, [FileEvent(video, "modified")])
    launcher = RecordingLauncher([70, 70, 70, 70])
    loop = build_loop(
        paths,
        settings,
        root,
        launcher=launcher,
        observer_factory=lambda roots: observer,
        clock=clock,
        retry_backoff_s=1.0,
    )

    code = loop.run(max_iterations=12)

    assert code == 0
    assert len(launcher.argvs) == 3
    job_paths = {argv[argv.index("--job") + 1] for argv in launcher.argvs}
    assert len(job_paths) == 1
    record = state_for(paths, root.resolve()).files["show.mkv"]
    assert record.verdict == "failed"
    assert record.attempts == 3


# --- idle SIGTERM in auto mode is observed inside the observer wait ----------------------


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal delivery")
def test_sigterm_while_idle_in_auto_mode_stops_promptly(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    paths, settings = write_home(tmp_path, include=root, events="auto", interval=900)
    closed: list[bool] = []

    class SlowObserver:
        def poll(self, timeout_s: float) -> list[FileEvent]:
            time.sleep(timeout_s)
            return []

        def close(self) -> None:
            closed.append(True)

    loop = WatchLoop(
        settings=settings,
        include=[str(root)],
        paths=paths,
        source=KO,
        targets=[EN],
        prober=no_probe,
        burned_in=no_burned_in,
        observer_factory=lambda roots: SlowObserver(),
        stop_grace_s=0.01,
        warn=lambda message: None,
        emit=lambda line: None,
    )

    def sender() -> None:
        time.sleep(0.15)
        os.kill(os.getpid(), signal.SIGTERM)

    thread = threading.Thread(target=sender, daemon=True)
    thread.start()
    started = time.monotonic()
    code = loop.run(max_iterations=2)
    elapsed = time.monotonic() - started
    thread.join(timeout=1.0)

    assert code == 0
    assert elapsed < 1.0
    assert closed == [True]


# --- observer depth, inotify downgrade, mount table, start/prune/near-miss lines ---------


def install_fake_watchdog(
    monkeypatch: pytest.MonkeyPatch, make_observer: Callable[[], Any]
) -> None:
    events: Any = types.ModuleType("watchdog.events")

    class FileSystemEventHandler:
        def on_any_event(self, event: Any) -> None:
            pass

    observers: Any = types.ModuleType("watchdog.observers")
    watchdog: Any = types.ModuleType("watchdog")
    events.FileSystemEventHandler = FileSystemEventHandler
    observers.Observer = make_observer
    watchdog.events = events
    watchdog.observers = observers
    for name, module in (
        ("watchdog", watchdog),
        ("watchdog.events", events),
        ("watchdog.observers", observers),
    ):
        monkeypatch.setitem(sys.modules, name, module)


def test_include_depth_decides_whether_the_observer_watches_recursively(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "tv"
    (root / "nested").mkdir(parents=True)
    paths, settings = write_home(tmp_path, include=root, events="auto", interval=10)
    scheduled: list[tuple[str, bool]] = []

    class RecordingObserver:
        def schedule(self, handler: object, path: str, recursive: bool = False) -> None:
            del handler
            scheduled.append((path, recursive))

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def join(self, timeout: float | None = None) -> None:
            del timeout

    install_fake_watchdog(monkeypatch, RecordingObserver)
    for pattern, expected in (
        ([str(root)], False),
        ([f"{root}/**/*.mkv"], True),
        ([f"{root}/*/*.mkv"], True),
    ):
        scheduled.clear()
        loop = build_loop(paths, settings, root, include_patterns=pattern)
        loop.run(max_iterations=1)
        assert scheduled == [(str(root.resolve()), expected)]


def test_a_watch_the_kernel_refuses_degrades_to_scan_and_warns_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    warnings: list[str] = []

    class RefusingObserver:
        def schedule(self, handler: object, path: str, recursive: bool = False) -> None:
            del handler, path, recursive
            raise OSError(errno.ENOSPC, "inotify watch limit reached")

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def join(self, timeout: float | None = None) -> None:
            del timeout

    install_fake_watchdog(monkeypatch, RefusingObserver)

    result = default_observer_factory([root], recursive_roots={root: False}, warn=warnings.append)

    assert result is None
    assert len(warnings) == 1
    assert str(root) in warnings[0]
    assert "fs.inotify.max_user_watches" in warnings[0]


def test_one_refused_root_leaves_the_other_watch_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refused = tmp_path / "refused"
    watched = tmp_path / "watched"
    refused.mkdir()
    watched.mkdir()
    scheduled: list[tuple[str, bool]] = []
    started: list[bool] = []
    warnings: list[str] = []

    class MixedObserver:
        def schedule(self, handler: object, path: str, recursive: bool = False) -> None:
            del handler
            if path == str(refused):
                raise OSError(errno.ENOSPC, "inotify watch limit reached")
            scheduled.append((path, recursive))

        def start(self) -> None:
            started.append(True)

        def stop(self) -> None:
            pass

        def join(self, timeout: float | None = None) -> None:
            del timeout

    install_fake_watchdog(monkeypatch, MixedObserver)

    result = default_observer_factory(
        [refused, watched],
        recursive_roots={refused: True, watched: False},
        warn=warnings.append,
    )

    assert result is not None
    assert scheduled == [(str(watched), False)]
    assert started == [True]
    assert len(warnings) == 1
    assert "fs.inotify.max_user_watches" in warnings[0]


def test_a_refused_start_leaves_the_other_root_watched_and_warns_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refused = tmp_path / "refused"
    watched = tmp_path / "watched"
    refused.mkdir()
    watched.mkdir()
    started: list[tuple[str, ...]] = []
    warnings: list[str] = []

    class StartRefusingObserver:
        def __init__(self) -> None:
            self.paths: list[str] = []

        def schedule(self, handler: object, path: str, recursive: bool = False) -> None:
            del handler, recursive
            self.paths.append(path)

        def start(self) -> None:
            if str(refused) in self.paths:
                raise OSError(errno.ENOSPC, "inotify watch limit reached")
            started.append(tuple(self.paths))

        def stop(self) -> None:
            pass

        def join(self, timeout: float | None = None) -> None:
            del timeout

    install_fake_watchdog(monkeypatch, StartRefusingObserver)

    result = default_observer_factory(
        [refused, watched],
        recursive_roots={refused: True, watched: False},
        warn=warnings.append,
    )

    assert result is not None
    assert started == [(str(watched),)]
    assert len(warnings) == 1
    assert str(refused) in warnings[0]
    assert "fs.inotify.max_user_watches" in warnings[0]


def test_auto_mode_falls_back_to_the_reconciling_scan_when_no_watch_can_be_added(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    paths, settings = write_home(tmp_path, include=root, events="auto", interval=10)
    warnings: list[str] = []

    class RefusingObserver:
        def schedule(self, handler: object, path: str, recursive: bool = False) -> None:
            del handler, path, recursive
            raise OSError(errno.EMFILE, "inotify watch limit reached")

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

        def join(self, timeout: float | None = None) -> None:
            del timeout

    install_fake_watchdog(monkeypatch, RefusingObserver)
    loop = build_loop(paths, settings, root, warnings=warnings)

    code = loop.run(max_iterations=2)

    assert code == 0
    assert loop.reconcile_count >= 2
    assert len(warnings) == 1
    assert "fs.inotify.max_user_watches" in warnings[0]


@pytest.mark.skipif(os.name == "nt", reason="POSIX mountinfo")
def test_filesystem_of_reads_the_longest_matching_mount() -> None:
    table = (
        "31 1 8:2 / / rw,relatime - ext4 /dev/sda2 rw\n"
        "40 31 0:42 / /media/tv rw - nfs4 server:/export rw\n"
        "41 31 0:43 / /media/tv\\040archive rw - cifs //server/share rw\n"
    )

    assert filesystem_of(Path("/media/tv/show.mkv"), table=table) == "nfs4"
    assert filesystem_of(Path("/media/tv archive/show.mkv"), table=table) == "cifs"
    assert filesystem_of(Path("/srv/show.mkv"), table=table) == "ext4"


def test_the_start_line_names_the_root_and_its_filesystem(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    paths, settings = write_home(tmp_path, include=root)
    emits: list[str] = []
    loop = build_loop(paths, settings, root, emits=emits)

    code = loop.run(max_iterations=1)

    assert code == 0
    assert f"start {root.resolve()} {filesystem_of(root)}" in emits


def test_an_excluded_directory_is_logged_as_a_prune(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    write_video(root / "show.mkv")
    write_video(root / "Subs" / "extra.mkv")
    paths, settings = write_home(tmp_path, include=root)
    emits: list[str] = []
    loop = build_loop(paths, settings, root, emits=emits)

    code = run_loop(loop, iterations=4)

    assert code == 0
    pruned = [line for line in emits if line.startswith("prune ")]
    assert pruned
    assert {Path(line.split(" ", 1)[1]).resolve() for line in pruned} == {(root / "Subs").resolve()}


def test_a_near_miss_is_logged_with_its_raw_value_and_target(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    video = write_video(root / "show.mkv")
    (root / "show.pt.srt").write_text("1\n", encoding="utf-8")
    paths, settings = write_home(tmp_path, include=root)
    regional = target_profile("pt-br")
    emits: list[str] = []
    launcher = RecordingLauncher([0])
    loop = build_loop(paths, settings, root, targets=[regional], launcher=launcher, emits=emits)

    code = run_loop(loop, iterations=6)

    assert code == 0
    near = [line for line in emits if line.startswith("near-miss ")]
    assert len(near) == 1
    assert str(video) in near[0]
    assert "pt-br" in near[0]
    assert 'name="pt"' in near[0]


# --- an unwritable state or job directory is fatal with one line --------------------------


def test_an_unwritable_state_directory_exits_four_with_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    paths, settings = write_home(tmp_path, include=root)
    paths.state.write_text("not a directory", encoding="utf-8")
    loop = build_loop(paths, settings, root)

    code = loop.run(max_iterations=2)

    captured = capsys.readouterr()
    assert code == 4
    assert "Traceback" not in captured.err
    assert str(paths.state) in captured.err
    assert len(captured.err.strip().splitlines()) == 1


def test_an_unwritable_job_directory_exits_four_with_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    write_video(root / "show.mkv")
    paths, settings = write_home(tmp_path, include=root)
    blocked = tmp_path / "jobs"
    blocked.write_text("not a directory", encoding="utf-8")
    loop = build_loop(paths, settings, root)

    code = loop.run(max_iterations=4)

    captured = capsys.readouterr()
    assert code == 4
    assert "Traceback" not in captured.err
    assert str(blocked) in captured.err
    assert len(captured.err.strip().splitlines()) == 1


# --- Windows process-group launch and stop ------------------------------------------------


def test_windows_launch_uses_a_new_process_group(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: dict[str, Any] = {}

    def fake_popen(argv: Sequence[str], **kwargs: Any) -> Any:
        recorded["argv"] = list(argv)
        recorded["kwargs"] = kwargs
        return object()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    launcher = SubprocessJobLauncher(windows=True)

    launcher.spawn(["subsmith-cli", "run"], timeout_s=5.0)

    assert recorded["kwargs"] == {"creationflags": WINDOWS_CREATE_NEW_PROCESS_GROUP}
    assert "start_new_session" not in recorded["kwargs"]


def test_windows_terminate_sends_a_console_break_and_falls_back_to_terminate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeProcess:
        pid = 4321

        def __init__(self) -> None:
            self.terminated = False

        def terminate(self) -> None:
            self.terminated = True

        def kill(self) -> None:
            pass

        def wait(self, timeout_s: float | None = None) -> int:
            del timeout_s
            return 0

    signals: list[tuple[int, int]] = []

    def fake_kill(pid: int, signum: int) -> None:
        signals.append((pid, signum))

    monkeypatch.setattr(os, "kill", fake_kill)
    process = FakeProcess()
    child = SubprocessChild(process, windows=True)

    child.terminate()
    assert signals == [(4321, 1)]
    assert not process.terminated

    def refusing_kill(pid: int, signum: int) -> None:
        del pid, signum
        raise OSError(errno.ESRCH, "no such process")

    monkeypatch.setattr(os, "kill", refusing_kill)
    child.terminate()
    assert process.terminated


def test_windows_kill_asks_taskkill_to_take_the_process_tree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeProcess:
        pid = 4321

        def __init__(self) -> None:
            self.killed = False

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            self.killed = True

        def wait(self, timeout_s: float | None = None) -> int:
            del timeout_s
            return 0

    calls: list[list[str]] = []

    def fake_run(argv: Sequence[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        del kwargs
        calls.append(list(argv))
        return subprocess.CompletedProcess(list(argv), 0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    process = FakeProcess()
    child = SubprocessChild(process, windows=True)

    child.kill()

    assert calls == [["taskkill", "/PID", "4321", "/T", "/F"]]
    assert not process.killed


# --- watch.job_timeout_s: zero derives, positive fixes the timeout ------------------------


def long_probe(_video: Path) -> Probe:
    return Probe(container="matroska", duration_ms=600_000, streams=())


def short_probe(_video: Path) -> Probe:
    return Probe(container="matroska", duration_ms=60_000, streams=())


def test_watch_job_timeout_s_accepts_zero_and_a_fixed_value(tmp_path: Path) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    paths, settings = write_home(tmp_path, include=root)
    assert settings.watch.job_timeout_s == 0

    text = paths.settings.read_text(encoding="utf-8")
    paths.settings.write_text(
        text.replace("max_attempts = 3", "max_attempts = 3\njob_timeout_s = 3600"),
        encoding="utf-8",
    )

    assert load_settings(paths.settings).watch.job_timeout_s == 3600


def test_the_job_timeout_is_derived_from_duration_or_fixed_by_setting(tmp_path: Path) -> None:
    root_one = tmp_path / "one" / "tv"
    root_one.mkdir(parents=True)
    write_video(root_one / "show.mkv")
    paths_one, settings_one = write_home(tmp_path / "one", include=root_one)
    launcher_one = RecordingLauncher([0])
    loop_one = build_loop(
        paths_one, settings_one, root_one, launcher=launcher_one, prober=long_probe
    )
    run_loop(loop_one, iterations=6)
    assert launcher_one.timeouts == [3600.0]

    root_two = tmp_path / "two" / "tv"
    root_two.mkdir(parents=True)
    write_video(root_two / "show.mkv")
    paths_two, settings_two = write_home(tmp_path / "two", include=root_two)
    launcher_two = RecordingLauncher([0])
    loop_two = build_loop(
        paths_two, settings_two, root_two, launcher=launcher_two, prober=short_probe
    )
    run_loop(loop_two, iterations=6)
    assert launcher_two.timeouts == [900.0]

    root_three = tmp_path / "three" / "tv"
    root_three.mkdir(parents=True)
    write_video(root_three / "show.mkv")
    paths_three, _ = write_home(tmp_path / "three", include=root_three)
    text = paths_three.settings.read_text(encoding="utf-8")
    paths_three.settings.write_text(
        text.replace("max_attempts = 3", "max_attempts = 3\njob_timeout_s = 120"),
        encoding="utf-8",
    )
    settings_three = load_settings(paths_three.settings)
    launcher_three = RecordingLauncher([0])
    loop_three = build_loop(
        paths_three,
        settings_three,
        root_three,
        launcher=launcher_three,
        prober=long_probe,
    )
    run_loop(loop_three, iterations=6)
    assert launcher_three.timeouts == [120.0]


# --- failure classification -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "timed_out", "expected"),
    [
        (0, False, None),
        (1, False, "permanent"),
        (2, False, "fatal"),
        (4, False, "fatal"),
        (70, False, "transient"),
        (0, True, "transient"),
    ],
)
def test_exit_codes_map_to_a_failure_class(
    code: int, timed_out: bool, expected: str | None
) -> None:
    result = classify_exit(ChildOutcome(returncode=code, timed_out=timed_out))
    assert (None if result is None else str(result)) == expected
