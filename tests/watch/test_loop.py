"""The watch loop: observer plus reconcile, settle, serial jobs, state and locks.

The loop is driven with an injected clock, observer, prober and child launcher, so every
assertion runs with no ffmpeg, no model and no media file. Each test names the behaviour
it protects: the events mode, the settle window, mtime order, failure classes, the state
file, target filtering, stopping on SIGTERM and the per-root lock.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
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
from subsmith.languages.tags import Tag
from subsmith.paths import AppPaths, app_paths
from subsmith.pipeline.types import Probe
from subsmith.settings import Settings, load_settings
from subsmith.watch import state as watch_state
from subsmith.watch.loop import (
    ChildOutcome,
    ChildProcess,
    FileEvent,
    SubprocessJobLauncher,
    WatchLoop,
    child_argv,
    classify_exit,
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
job_root = "{job_root}"

[onscreen]
engine = "off"

[watch]
include = [{include}]
exclude = ["**/.*", "**/*.sample*", "**/Subs/**"]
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
) -> tuple[AppPaths, Settings]:
    home = tmp_path / "home"
    text = SETTINGS.format(
        job_root=tmp_path / "jobs",
        include=json.dumps(str(include)),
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
        self.codes = list(codes or [0])
        self.active = 0
        self.max_active = 0
        self.children: list[RecordingChild] = []

    def spawn(self, argv: Sequence[str], *, timeout_s: float) -> ChildProcess:
        del timeout_s
        self.argvs.append(list(argv))
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        code = self.codes.pop(0) if self.codes else 0
        child = RecordingChild(self, code)
        self.children.append(child)
        return child


def no_probe(_video: Path) -> Probe:
    return Probe(container="matroska", duration_ms=120_000, streams=())


def build_loop(
    paths: AppPaths,
    settings: Settings,
    include: Path,
    *,
    targets: Sequence[LanguageProfile] = (EN,),
    launcher: RecordingLauncher | None = None,
    observer_factory: Callable[[Sequence[Path]], FakeObserver] | None = None,
    clock: FakeClock | None = None,
    retry_backoff_s: float = 0.0,
    warnings: list[str] | None = None,
) -> WatchLoop:
    return WatchLoop(
        settings=settings,
        include=[str(include)],
        paths=paths,
        source=KO,
        targets=list(targets),
        launcher=launcher or RecordingLauncher(),
        prober=no_probe,
        observer_factory=observer_factory,
        clock=clock or FakeClock(),
        retry_backoff_s=retry_backoff_s,
        stop_grace_s=0.01,
        warn=warnings.append if warnings is not None else None,
    )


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

    # A size change inside the window restarts it as well, so a growing file is never opened.
    write_video(video, b"one two")
    assert loop.collect_ready(120.0) == []
    assert loop.collect_ready(124.9) == []

    ready = loop.collect_ready(125.0)
    assert [entry.path for entry in ready] == [video]
    assert launcher.argvs == []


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

    # A size change re-opens it.
    write_video(video, b"bad but longer")
    third = build_loop(paths, settings, root, launcher=launcher)
    run_loop(third, iterations=6)
    assert len(launcher.argvs) == 2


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


# --- three consecutive failures of the same class stop the loop with exit 4 -------------


def test_three_consecutive_failures_of_the_same_class_stop_the_loop_with_exit_four(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "tv"
    root.mkdir()
    write_video(root / "show.mkv")
    paths, settings = write_home(tmp_path, include=root, max_attempts=10)
    launcher = RecordingLauncher([70, 70, 70, 70])
    loop = build_loop(paths, settings, root, launcher=launcher)

    code = run_loop(loop, iterations=12)

    captured = capsys.readouterr()
    assert code == 4
    assert len(launcher.argvs) == 3
    assert "transient" in captured.err
    assert "three consecutive" in captured.err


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
