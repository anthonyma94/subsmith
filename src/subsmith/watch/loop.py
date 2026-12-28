"""The watch loop: observe, reconcile, settle, queue serially, and remember state.

Events are a latency optimisation; the scan is the correctness guarantee. In `auto` mode a
filesystem observer is polled between a reconciling scan every `reconcile_interval_s`; in
`scan` mode no observer is started and only the scan runs. A discovered file enters the
pending map and is queued only after `settle_s` with no further event and an unchanged size
and mtime, so a copy in progress is never opened.

The queue is serial and ordered by mtime ascending; every job runs as a child process in its
own process group, so a hung recognizer is killable and its memory returns at exit. Failures
are permanent, transient or fatal, and three consecutive failures of the same class stop
the loop with exit 4. A `started` record written before the child spawns survives a killed
parent, so the next start counts that attempt and retries the file.
"""

from __future__ import annotations

import contextlib
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Protocol

from subsmith.languages.profile import LanguageProfile
from subsmith.models import ModelError
from subsmith.onscreen.device import OcrDeviceError, ocr_fallback_warning, plan_ocr_device
from subsmith.onscreen.frames import FfmpegFrameSource
from subsmith.onscreen.onnx_engine import DEFAULT_LOGGER_SEVERITY, OnnxOcrEngine
from subsmith.paths import AppPaths, new_job_id
from subsmith.pipeline.ingest import IngestError
from subsmith.pipeline.output import write_json
from subsmith.pipeline.types import JobConfig, Probe
from subsmith.settings import Settings
from subsmith.watch.burned import BurnedInChecker, BurnedInVerdict
from subsmith.watch.glob import Glob, compile_exclude, compile_pattern, select
from subsmith.watch.skip import decide
from subsmith.watch.state import (
    WATCH_STATE_DIR,
    FileRecord,
    RootState,
    WatchLock,
    WatchLockedError,
    fingerprint,
    load_state,
    save_state,
    state_path,
)

VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".avi",
        ".flv",
        ".m2ts",
        ".m4v",
        ".mkv",
        ".mov",
        ".mp4",
        ".mpeg",
        ".mpg",
        ".mts",
        ".ogv",
        ".ts",
        ".webm",
        ".wmv",
    }
)

CONSECUTIVE_FAILURE_LIMIT = 3
DEFAULT_JOB_TIMEOUT_S = 900.0
JOB_TIMEOUT_FACTOR = 6.0
DEFAULT_RETRY_BACKOFF_S = 5.0
CHILD_WAIT_SLICE_S = 0.05
# The observer is waited on in slices this short so a stop signal is seen before the next
# reconcile interval, which can be fifteen minutes.
OBSERVER_WAIT_SLICE_S = 0.1
# Windows defines these in subprocess/signal only on Windows; the values are the API's.
WINDOWS_CREATE_NEW_PROCESS_GROUP = 0x00000200
WINDOWS_CTRL_BREAK_EVENT = 1
_EXIT_LABEL = {2: "configuration error", 4: "provider refusal"}
_MOUNTINFO = "/proc/self/mountinfo"
_MOUNT_ESCAPE = re.compile(r"\\([0-7]{3})")


class WatchFatal(Exception):
    """A condition that must stop the loop with exit 4 and one line naming the cause."""


BurnedInCheck = Callable[[Path, Probe | None, LanguageProfile], BurnedInVerdict]


class FailureClass(StrEnum):
    """What a failed job means for the file and for the loop."""

    TRANSIENT = "transient"
    PERMANENT = "permanent"
    FATAL = "fatal"


@dataclass(frozen=True, slots=True)
class ChildOutcome:
    """One child job's exit, and whether the parent had to time it out."""

    returncode: int
    timed_out: bool = False


def classify_exit(outcome: ChildOutcome) -> FailureClass | None:
    """Map a child's exit code to its failure class; None means it succeeded.

    Exit 1 is the pipeline refusing this input (unsupported codec, no audio, unreadable),
    so it is permanent for the file. Exit 2 and 4 are settings or provider refusals and are
    fatal for the process; everything else, including a timeout, is transient.
    """
    if outcome.timed_out:
        return FailureClass.TRANSIENT
    if outcome.returncode == 0:
        return None
    if outcome.returncode == 1:
        return FailureClass.PERMANENT
    if outcome.returncode in (2, 4):
        return FailureClass.FATAL
    return FailureClass.TRANSIENT


class ChildProcess(Protocol):
    """One spawned job child, killable by process group."""

    def wait(self, timeout_s: float) -> int | None:
        """Wait up to the timeout; return the exit code, or None while still running."""
        ...

    def terminate(self) -> None:
        """Ask the child's process group to stop."""
        ...

    def kill(self) -> None:
        """Force the child's process group to stop."""
        ...


class JobLauncher(Protocol):
    """How the loop starts one job child."""

    def spawn(self, argv: Sequence[str], *, timeout_s: float) -> ChildProcess:
        """Start one child and return the handle the loop waits on."""
        ...


class FileEvents(Protocol):
    """A filesystem event source: poll for events, then close on shutdown."""

    def poll(self, timeout_s: float) -> list[FileEvent]:
        """Block up to the timeout and return the events that arrived."""
        ...

    def close(self) -> None:
        """Stop the observer and release its resources."""
        ...


class Clock(Protocol):
    """Monotonic time and the wait between loop passes."""

    def now(self) -> float:
        """The current monotonic time in seconds."""
        ...

    def wait(self, timeout_s: float) -> None:
        """Wait up to the timeout."""
        ...


@dataclass(frozen=True, slots=True)
class FileEvent:
    """One create, move or close-write notification for a path."""

    path: Path
    kind: str


class SubprocessChild:
    """A Popen child with its own process group, stopped the way its platform allows.

    POSIX children run in a new session so `killpg` reaches the whole job; Windows has no
    `killpg` and no `SIGKILL`, so a child there is stopped with a console break (or
    `terminate`) and killed with `taskkill /T /F`, which takes its process tree with it.
    """

    def __init__(self, process: Any, *, windows: bool | None = None) -> None:
        self._process = process
        self._windows = (os.name == "nt") if windows is None else windows

    def wait(self, timeout_s: float) -> int | None:
        try:
            return int(self._process.wait(timeout=timeout_s))
        except subprocess.TimeoutExpired:
            return None

    def terminate(self) -> None:
        if self._windows:
            self._stop_windows(graceful=True)
        else:
            self._signal_group(signal.SIGTERM)

    def kill(self) -> None:
        if self._windows:
            self._stop_windows(graceful=False)
        else:
            kill_signal: int = getattr(signal, "SIGKILL", int(signal.SIGTERM))
            self._signal_group(kill_signal)

    def _signal_group(self, signum: int) -> None:
        pid = int(self._process.pid)
        os_module: Any = os
        try:
            os_module.killpg(os_module.getpgid(pid), signum)
        except ProcessLookupError, PermissionError:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                self._process.send_signal(signum)

    def _stop_windows(self, *, graceful: bool) -> None:
        pid = int(self._process.pid)
        if graceful:
            # CTRL_BREAK reaches every process in the new group; fall back to terminating
            # the direct child when it has no console to receive the event.
            try:
                os.kill(pid, WINDOWS_CTRL_BREAK_EVENT)
            except OSError:
                with contextlib.suppress(OSError):
                    self._process.terminate()
            return
        try:
            completed = subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            completed = None
        if completed is None or completed.returncode != 0:
            with contextlib.suppress(OSError):
                self._process.kill()


class SubprocessJobLauncher:
    """The real launcher: a child in its own process group on POSIX and on Windows."""

    def __init__(self, *, windows: bool | None = None) -> None:
        self._windows = (os.name == "nt") if windows is None else windows

    def spawn(self, argv: Sequence[str], *, timeout_s: float) -> ChildProcess:
        del timeout_s
        if self._windows:
            process = subprocess.Popen(list(argv), creationflags=WINDOWS_CREATE_NEW_PROCESS_GROUP)
        else:
            process = subprocess.Popen(list(argv), start_new_session=True)
        return SubprocessChild(process, windows=self._windows)


def _warn_to_stderr(message: str) -> None:
    prefix = "" if message.startswith("subsmith-cli: ") else "subsmith-cli: "
    print(f"{prefix}{message}", file=sys.stderr)


def _silent(message: str) -> None:
    """Drop one status or warning line under `--quiet`."""
    del message


class _WatchdogAdapter:
    """One event queue fed by the per-root watchdog observers."""

    def __init__(
        self,
        *,
        observers: Sequence[Any] = (),
        observer: Any | None = None,
        queue: Any,
    ) -> None:
        if observer is not None:
            observers = (*observers, observer)
        self._observers = tuple(observers)
        self._queue = queue

    def poll(self, timeout_s: float) -> list[FileEvent]:
        events: list[FileEvent] = []
        try:
            events.append(self._queue.get(timeout=timeout_s))
        except Exception:
            return events
        while True:
            try:
                events.append(self._queue.get_nowait())
            except Exception:
                break
        return events

    def close(self) -> None:
        for observer in self._observers:
            observer.stop()
        for observer in self._observers:
            observer.join(timeout=5)


def default_observer_factory(
    roots: Sequence[Path],
    *,
    recursive_roots: Mapping[Path, bool] | None = None,
    warn: Callable[[str], None] | None = None,
) -> FileEvents | None:
    """The real filesystem observer over watchdog, imported only when `auto` runs.

    Each root is watched recursively only when an include under it reaches below one level
    (`recursive_roots`), because a one-level include watched recursively registers an
    inotify watch on every nested directory. A watch the kernel refuses (ENOSPC, EMFILE)
    leaves that subtree to the reconciling scan and warns once naming
    `fs.inotify.max_user_watches`; with no watchable root the result is None and the loop
    runs the scan alone.
    """
    try:
        import watchdog.events as events_module
        import watchdog.observers as observers_module
    except ImportError as error:
        raise WatchFatal(
            'watch.events = "auto" needs the watchdog package; install it or set'
            ' watch.events = "scan"'
        ) from error
    import queue

    files: Any = queue.Queue()
    handler_class: Any = events_module.FileSystemEventHandler

    def on_any_event(event: Any) -> None:
        if bool(getattr(event, "is_directory", False)):
            return
        path = getattr(event, "src_path", None)
        if path is not None:
            files.put(FileEvent(Path(str(path)), str(getattr(event, "event_type", "changed"))))

    handler: Any = handler_class()
    handler.on_any_event = on_any_event
    notify = _warn_to_stderr if warn is None else warn
    observers: list[Any] = []
    warned = False
    for root in roots:
        if not root.exists():
            continue
        recursive = True if recursive_roots is None else recursive_roots.get(root, True)
        observer: Any = observers_module.Observer()
        try:
            observer.schedule(handler, str(root), recursive=recursive)
            observer.start()
        except OSError as error:
            with contextlib.suppress(Exception):
                observer.stop()
            if not warned:
                warned = True
                notify(
                    f"cannot watch {root}: {error}; that subtree falls back to the reconciling"
                    ' scan; raise fs.inotify.max_user_watches or set watch.events = "scan"'
                )
            continue
        observers.append(observer)
    if not observers:
        return None
    return _WatchdogAdapter(observers=tuple(observers), queue=files)


def filesystem_of(path: Path, *, table: str | None = None) -> str:
    """The filesystem type `path` lives on, read from the mount table when there is one.

    The watch start line names it so a network share that never delivers events is visible
    rather than inferred. Linux exposes the table at `/proc/self/mountinfo`; elsewhere the
    answer is `unknown`, never a guess.
    """
    if table is None:
        try:
            table = Path(_MOUNTINFO).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return "unknown"
    target = path.resolve()
    best_mount = ""
    best_type = "unknown"
    for line in table.splitlines():
        left, separator, right = line.partition(" - ")
        if not separator:
            continue
        fields = left.split()
        right_fields = right.split()
        if len(fields) < 5 or not right_fields:
            continue
        mount = Path(_MOUNT_ESCAPE.sub(lambda match: chr(int(match.group(1), 8)), fields[4]))
        if (target == mount or mount in target.parents) and len(str(mount)) >= len(best_mount):
            best_mount = str(mount)
            best_type = right_fields[0]
    return best_type


@dataclass(slots=True)
class PendingFile:
    """One file waiting out its settle window."""

    path: Path
    root: Path
    relative: str
    since: float
    size: int
    mtime_ns: int
    attempts: int = 0
    job_dir: Path | None = None


@dataclass(slots=True)
class QueueItem:
    """One settled video waiting to run, with only the targets still missing."""

    path: Path
    root: Path
    relative: str
    targets: tuple[LanguageProfile, ...]
    job_dir: Path
    attempts: int
    mtime_ns: int
    timeout_s: float = DEFAULT_JOB_TIMEOUT_S
    not_before: float = 0.0


Prober = Callable[[Path], Probe | None]
ObserverFactory = Callable[[Sequence[Path]], FileEvents | None]


def _default_probe(video: Path) -> Probe | None:
    from subsmith.pipeline.ingest import probe_media

    return probe_media(video)


ChildVerbosity = Literal["info", "verbose", "quiet"]
_VERBOSITY_FLAGS: dict[str, str] = {"verbose": "--verbose", "quiet": "--quiet"}


def child_argv(
    job_path: Path,
    targets: Sequence[str],
    *,
    home: Path | None = None,
    verbosity: ChildVerbosity = "info",
    frozen: bool | None = None,
) -> list[str]:
    """The command one job child runs: `run --job <job.json> --target <tag>...`.

    `--home` comes before the verb because the child is another process and must read the
    same settings file as the parent; `--verbose` or `--quiet` is inserted the same way so
    a watched job logs at the level the watch command was given. An installed build runs
    the verb through `subsmith.cli.__main__` with `-m subsmith.cli`; a frozen build is its
    own executable and takes the verb directly, because `-m` would reach `main()` as an
    unknown verb. `frozen` defaults to `sys.frozen` (set by PyInstaller) and is injectable
    for tests, so both modes are decided here and cannot drift.
    """
    if frozen is None:
        frozen = bool(getattr(sys, "frozen", False))
    argv = [sys.executable]
    if not frozen:
        argv.extend(["-m", "subsmith.cli"])
    if home is not None:
        argv.extend(["--home", str(home)])
    flag = _VERBOSITY_FLAGS.get(verbosity)
    if flag is not None:
        argv.append(flag)
    argv.extend(["run", "--job", str(job_path)])
    for tag in targets:
        argv.extend(["--target", tag])
    return argv


def _iso_now() -> str:
    return datetime.now(UTC).isoformat()


def _watch_roots(globs: Sequence[Glob]) -> tuple[Path, ...]:
    roots = sorted({glob.root.resolve() for glob in globs})
    return tuple(
        root
        for root in roots
        if not any(other != root and other in root.parents for other in roots)
    )


def _canonical_include(pattern: str) -> Glob:
    """Compile an include with its static root resolved, matching observer paths."""
    glob = compile_pattern(pattern)
    return replace(glob, root=glob.root.resolve())


class WatchLoop:
    """One watcher over the include/exclude patterns of a settings file."""

    def __init__(
        self,
        *,
        settings: Settings,
        include: Sequence[str],
        paths: AppPaths,
        targets: Sequence[LanguageProfile],
        source: LanguageProfile | None = None,
        launcher: JobLauncher | None = None,
        prober: Prober | None = None,
        observer_factory: ObserverFactory | None = None,
        burned_in: BurnedInCheck | None = None,
        clock: Clock | None = None,
        force: bool = False,
        retry_backoff_s: float = DEFAULT_RETRY_BACKOFF_S,
        stop_grace_s: float = 2.0,
        warn: Callable[[str], None] | None = None,
        emit: Callable[[str], None] | None = None,
        logger_severity: int = DEFAULT_LOGGER_SEVERITY,
        verbosity: ChildVerbosity = "info",
    ) -> None:
        self._settings = settings
        self._include = tuple(include)
        self._paths = paths
        self._logger_severity = logger_severity
        self._source = source
        self._targets = tuple(targets)
        self._launcher: JobLauncher = launcher or SubprocessJobLauncher()
        self._prober: Prober = prober or _default_probe
        self._observer_factory = observer_factory
        self._ocr_engines: dict[str, OnnxOcrEngine] = {}
        self._ocr_fallback_warned = False
        self._burned_in: BurnedInCheck = (
            burned_in
            if burned_in is not None
            else BurnedInChecker(
                source=source,
                settings=settings.watch.burned_in,
                frames_for=FfmpegFrameSource,
                ocr_for=self._ocr_for,
            ).check
        )
        self._clock = clock
        self._force = force
        self._retry_backoff_s = retry_backoff_s
        self._stop_grace_s = stop_grace_s
        self._verbosity = verbosity
        quiet = verbosity == "quiet"
        # `--quiet` leaves errors and the recorded verdicts only: the loop's own status
        # lines and warnings are info level and the children inherit the same flag.
        self._warn = _silent if quiet else (warn or _warn_to_stderr)
        self._emit = _silent if quiet else (emit or print)
        self._globs = tuple(_canonical_include(pattern) for pattern in include)
        self._roots = _watch_roots(self._globs)
        self._state_dir = paths.state / WATCH_STATE_DIR
        self._excludes: dict[Path, tuple[Glob, ...]] = {
            root: tuple(compile_exclude(pattern, root=root) for pattern in settings.watch.exclude)
            for root in self._roots
        }
        self._states: dict[Path, RootState] = {}
        self._pending: dict[Path, PendingFile] = {}
        self._queue: list[QueueItem] = []
        self._stop_event = threading.Event()
        self._stop_signal: int | None = None
        self._child: ChildProcess | None = None
        self._failure_class: FailureClass | None = None
        self._failure_count = 0
        self._reconcile_count = 0

    def _ocr_for(self, target: LanguageProfile) -> OnnxOcrEngine:
        """The local OCR engine for one target, built once and kept for the loop's life.

        Burned-in captions are read with the target's recogniser, so an English target uses
        the English model, and a second file with the same target reuses the loaded session.
        The engine follows the same `[onscreen] device` rule as a job run: the device and
        recogniser build are resolved before any frame is read, `auto` provisions the GPU
        path and falls back to the CPU with one warned cause, and an explicit `cuda` that
        cannot be served stops the loop instead of reading on the CPU.
        """
        key = str(target.tag)
        engine = self._ocr_engines.get(key)
        if engine is None:
            engine = self._build_ocr(key)
            self._ocr_engines[key] = engine
        return engine

    def _build_ocr(self, key: str) -> OnnxOcrEngine:
        try:
            plan = plan_ocr_device(self._settings.onscreen.device, self._paths)
        except OcrDeviceError as error:
            raise WatchFatal(str(error)) from error
        if plan.fallback_reason is not None and not self._ocr_fallback_warned:
            self._ocr_fallback_warned = True
            self._warn(ocr_fallback_warning(plan.fallback_reason))
        server = plan.resolved == "cuda"
        device = "auto" if plan.requested == "auto" and server else plan.resolved
        cause: str | None = None
        try:
            engine = OnnxOcrEngine.for_language(
                key,
                directory=self._paths.models,
                allow_download=False,
                server=server,
                device=device,
                logger_severity=self._logger_severity,
            )
            if device == "auto" and engine.provider == "cpu":
                # An `auto` run whose CUDA session raised or registered no CUDA falls
                # back on the CPU, and a CPU run resolves the mobile build: rebuild on
                # the mobile recogniser so a fallback never keeps the server model or
                # its wider crop cap.
                cause = getattr(engine, "fallback_reason", None)
                engine = OnnxOcrEngine.for_language(
                    key,
                    directory=self._paths.models,
                    allow_download=False,
                    server=False,
                    device="cpu",
                    logger_severity=self._logger_severity,
                )
        except OcrDeviceError as error:
            raise WatchFatal(str(error)) from error
        if device == "auto" and engine.provider == "cpu" and not self._ocr_fallback_warned:
            self._ocr_fallback_warned = True
            self._warn(ocr_fallback_warning(cause or "the CUDA session fell back to the CPU"))
        return engine

    @property
    def reconcile_count(self) -> int:
        """How many reconciling scans this loop has run."""
        return self._reconcile_count

    @property
    def roots(self) -> tuple[Path, ...]:
        return self._roots

    def note_event(self, path: Path, now: float) -> None:
        """Record one filesystem event and restart that path's settle window."""
        candidate = Path(path)
        if not self._watched(candidate):
            return
        try:
            stat = candidate.stat()
        except OSError:
            self._pending.pop(candidate, None)
            return
        entry = self._pending.get(candidate)
        self._pending[candidate] = PendingFile(
            path=candidate,
            root=self._root_of(candidate),
            relative=self._relative(candidate),
            since=now,
            size=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            attempts=entry.attempts if entry is not None else 0,
            job_dir=entry.job_dir if entry is not None else None,
        )

    def collect_ready(self, now: float) -> list[PendingFile]:
        """Every pending file quiet for `settle_s` with an unchanged size and mtime."""
        ready: list[PendingFile] = []
        settle_s = self._settings.watch.settle_s
        for path, entry in list(self._pending.items()):
            try:
                stat = path.stat()
            except OSError:
                self._pending.pop(path, None)
                continue
            if stat.st_size != entry.size or stat.st_mtime_ns != entry.mtime_ns:
                entry.size = stat.st_size
                entry.mtime_ns = stat.st_mtime_ns
                entry.since = now
                continue
            if now - entry.since >= settle_s:
                self._pending.pop(path, None)
                ready.append(entry)
        return ready

    def reconcile(self, now: float) -> None:
        """One reconciling scan: list every watched directory and update pending work."""
        self._reconcile_count += 1
        for root in self._roots:
            state = self._states[root]
            globs = [glob for glob in self._globs if self._under(glob.root, root)]
            selection = select(globs, self._settings.watch.exclude, on_prune=self._emit_prune)
            for path in selection.paths:
                if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
                    continue
                try:
                    stat = path.stat()
                except OSError:
                    continue
                relative = self._relative(path)
                record = state.files.get(relative)
                if (
                    record is not None
                    and record.verdict in {"done", "skip", "failed"}
                    and record.size == stat.st_size
                    and record.mtime_ns == stat.st_mtime_ns
                ):
                    continue
                if record is not None and record.verdict == "started":
                    if self._already_queued(path):
                        continue
                    if record.attempts >= self._settings.watch.max_attempts:
                        reason = "previous run was killed after the maximum attempts"
                        state.files[relative] = replace(
                            record,
                            verdict="failed",
                            reason=reason,
                            timestamp=_iso_now(),
                        )
                        self._emit(f"failed {path} {reason}")
                        continue
                    state.files[relative] = replace(
                        record,
                        verdict="queued",
                        timestamp=_iso_now(),
                    )
                    self._restore_pending(path, root, relative, record, stat, now)
                    continue
                if record is not None and record.verdict == "queued":
                    if self._already_queued(path):
                        continue
                    self._restore_pending(path, root, relative, record, stat, now)
                    continue
                if record is not None:
                    state.files.pop(relative, None)
                existing = self._pending.get(path)
                if existing is None:
                    self._pending[path] = PendingFile(
                        path=path,
                        root=root,
                        relative=relative,
                        since=now,
                        size=stat.st_size,
                        mtime_ns=stat.st_mtime_ns,
                    )
                elif existing.size != stat.st_size or existing.mtime_ns != stat.st_mtime_ns:
                    existing.size = stat.st_size
                    existing.mtime_ns = stat.st_mtime_ns
                    existing.since = now
            state.last_reconcile = _iso_now()
            self._save_state(root, state)

    def _restore_pending(
        self,
        path: Path,
        root: Path,
        relative: str,
        record: FileRecord,
        stat: os.stat_result,
        now: float,
    ) -> None:
        settle_s = self._settings.watch.settle_s
        self._pending[path] = PendingFile(
            path=path,
            root=root,
            relative=relative,
            since=now - settle_s,
            size=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            attempts=record.attempts,
            job_dir=Path(record.job_dir) if record.job_dir else None,
        )

    def run(self, *, max_iterations: int | None = None) -> int:
        """Run until stopped or until `max_iterations` passes (0 stop, 4 fatal, 130 SIGINT)."""
        locks: list[WatchLock] = []
        previous = self._install_signals()
        observer: FileEvents | None = None
        try:
            for root in self._roots:
                lock = WatchLock(self._state_dir, root)
                lock.acquire()
                locks.append(lock)
            self._load_states()
            for root in self._roots:
                self._emit(f"start {root} {filesystem_of(root)}")
            if self._settings.watch.events == "auto":
                observer = self._start_observer()
            return self._loop(max_iterations=max_iterations, observer=observer)
        except (WatchLockedError, WatchFatal, OSError) as error:
            print(f"subsmith-cli: {error}", file=sys.stderr)
            return 4
        finally:
            if observer is not None:
                observer.close()
            self._restore_signals(previous)
            for lock in reversed(locks):
                lock.release()

    def _start_observer(self) -> FileEvents | None:
        """The observer for `auto` mode, or None when the kernel refused every watch."""
        if self._observer_factory is not None:
            return self._observer_factory(self._roots)
        return default_observer_factory(
            self._roots, recursive_roots=self._recursive_roots(), warn=self._warn
        )

    def _recursive_roots(self) -> dict[Path, bool]:
        """Per watched root, whether any include under it reaches below one level."""
        result: dict[Path, bool] = {}
        for root in self._roots:
            result[root] = any(
                self._under(glob.root, root)
                and (glob.recursive or (glob.max_depth is not None and glob.max_depth > 1))
                for glob in self._globs
            )
        return result

    def _emit_prune(self, path: Path) -> None:
        self._emit(f"prune {path}")

    def _save_state(self, root: Path, state: RootState) -> None:
        """Write one root's state file; an unwritable directory is fatal with its path named."""
        path = state_path(self._state_dir, root)
        try:
            save_state(path, state)
        except OSError as error:
            raise WatchFatal(f"cannot write watch state {path}: {error}") from error

    def _load_states(self) -> None:
        try:
            self._state_dir.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise WatchFatal(
                f"cannot create watch state directory {self._state_dir}: {error}"
            ) from error
        for root in self._roots:
            path = state_path(self._state_dir, root)
            self._states[root] = load_state(
                path,
                root=root,
                fingerprint=fingerprint(self._settings, self._source, self._targets),
                on_warning=self._warn,
            )

    def _loop(self, *, max_iterations: int | None, observer: FileEvents | None) -> int:
        interval = self._settings.watch.reconcile_interval_s
        next_reconcile = self._now()
        iterations = 0
        while not self._stop_event.is_set():
            current = self._now()
            if current >= next_reconcile:
                self.reconcile(current)
                next_reconcile = current + interval
            ready = sorted(self.collect_ready(current), key=lambda entry: str(entry.path))
            for entry in ready:
                self._queue_ready(entry, current)
            if self._stop_event.is_set():
                break
            if self._queue:
                self._process_next(current)
            if self._stop_event.is_set():
                break
            iterations += 1
            if max_iterations is not None and iterations >= max_iterations:
                break
            delay = self._delay(next_reconcile)
            if observer is not None:
                self._collect_events(observer, delay)
            else:
                self._wait(delay)
        if self._stop_signal == signal.SIGINT:
            return 130
        return 0

    def _collect_events(self, observer: FileEvents, delay: float) -> None:
        """Wait up to `delay` for observer events, in short slices so a stop is seen promptly.

        `queue.get(timeout=...)` resumes its timed wait through a signal handler (PEP 475),
        so one call covering a fifteen minute reconcile interval would ignore SIGTERM until
        it expired. Each slice is at most `OBSERVER_WAIT_SLICE_S` and the stop event is
        checked between them; an event ends the wait early.
        """
        deadline = self._now() + delay
        wall_deadline = time.monotonic() + delay
        while not self._stop_event.is_set():
            remaining = min(deadline - self._now(), wall_deadline - time.monotonic())
            slice_s = max(0.0, min(remaining, OBSERVER_WAIT_SLICE_S))
            events = observer.poll(slice_s)
            event_time = self._now()
            for event in events:
                self.note_event(event.path, event_time)
            if events or delay <= 0 or remaining <= 0:
                return

    def _delay(self, next_reconcile: float) -> float:
        current = self._now()
        if self._has_ready_queue(current):
            return 0.0
        delay = max(0.0, next_reconcile - current)
        settle_s = self._settings.watch.settle_s
        for entry in self._pending.values():
            due = entry.since + settle_s - current
            delay = min(delay, max(0.0, due))
        if self._queue:
            earliest = min(item.not_before for item in self._queue)
            delay = min(delay, max(0.0, earliest - current))
        return delay

    def _has_ready_queue(self, now: float) -> bool:
        return any(item.not_before <= now for item in self._queue)

    def _queue_ready(self, entry: PendingFile, now: float) -> None:
        if self._already_queued(entry.path):
            return
        state = self._states[entry.root]
        record = state.files.get(entry.relative)
        if (
            record is not None
            and record.verdict in {"done", "skip", "failed"}
            and record.size == entry.size
            and record.mtime_ns == entry.mtime_ns
        ):
            return
        probe: Probe | None
        try:
            probe = self._prober(entry.path)
        except (IngestError, OSError) as error:
            self._record_failure(
                entry, f"permanent: {error}", FailureClass.PERMANENT, now, attempt=False
            )
            return
        decision = decide(entry.path, self._targets, probe=probe, force=self._force)
        for line in decision.lines():
            self._emit(line)
        for near in decision.near_misses:
            self._emit(
                f"near-miss {entry.path} {near.target.tag}: {near.evidence.describe(near.target)}"
            )
        missing = decision.missing
        burned_reasons: list[str] = []
        if missing and not self._force:
            remaining: list[LanguageProfile] = []
            for target in missing:
                try:
                    verdict = self._burned_in(entry.path, probe, target)
                except ModelError as error:
                    raise WatchFatal(str(error)) from error
                for line in verdict.lines():
                    self._emit(line)
                if verdict.skip:
                    burned_reasons.append(f"{verdict.verdict} {verdict.evidence}")
                else:
                    remaining.append(target)
            missing = tuple(remaining)
        if not missing:
            reasons = [
                match.evidence.describe(match.target) for match in decision.existing
            ] + burned_reasons
            reason = "; ".join(reasons)
            state.files[entry.relative] = FileRecord(
                verdict="skip",
                reason=reason,
                attempts=entry.attempts,
                timestamp=_iso_now(),
                size=entry.size,
                mtime_ns=entry.mtime_ns,
                job_dir=str(entry.job_dir) if entry.job_dir is not None else None,
            )
            self._save_state(entry.root, state)
            return
        job_dir = entry.job_dir
        if job_dir is None and record is not None and record.job_dir:
            job_dir = Path(record.job_dir)
        if job_dir is None:
            job_dir = self._job_root() / new_job_id()
        tags = " ".join(str(target.tag) for target in missing)
        job = JobConfig(
            input_path=entry.path,
            job_dir=job_dir,
            target_lang=str(missing[0].tag),
            model=self._settings.transcribe.model,
            device=self._settings.transcribe.device,
            onscreen_device=self._settings.onscreen.device,
        )
        try:
            job_dir.mkdir(parents=True, exist_ok=True)
            write_json(job_dir / "job.json", job.to_dict())
        except OSError as error:
            raise WatchFatal(f"cannot write job directory {job_dir}: {error}") from error
        state.files[entry.relative] = FileRecord(
            verdict="queued",
            reason=tags,
            attempts=entry.attempts,
            timestamp=_iso_now(),
            size=entry.size,
            mtime_ns=entry.mtime_ns,
            job_dir=str(job_dir),
        )
        self._save_state(entry.root, state)
        self._emit(f"queue {entry.path} {tags}")
        timeout_s = self._job_timeout_s(probe)
        self._queue.append(
            QueueItem(
                path=entry.path,
                root=entry.root,
                relative=entry.relative,
                targets=tuple(missing),
                job_dir=job_dir,
                attempts=entry.attempts,
                mtime_ns=entry.mtime_ns,
                timeout_s=timeout_s,
                not_before=now,
            )
        )

    def _job_timeout_s(self, probe: Probe | None) -> float:
        """`watch.job_timeout_s`, or the derived six-times-duration with a 900 s floor."""
        fixed = self._settings.watch.job_timeout_s
        if fixed > 0:
            return float(fixed)
        if probe is None:
            return DEFAULT_JOB_TIMEOUT_S
        return max(DEFAULT_JOB_TIMEOUT_S, probe.duration_ms / 1000.0 * JOB_TIMEOUT_FACTOR)

    def _process_next(self, now: float) -> None:
        ready = [item for item in self._queue if item.not_before <= now]
        if not ready:
            return
        item = min(ready, key=lambda candidate: (candidate.mtime_ns, str(candidate.path)))
        self._queue.remove(item)
        state = self._states[item.root]
        record = state.files[item.relative]
        tags = " ".join(str(target.tag) for target in item.targets)
        started = replace(
            record,
            verdict="started",
            attempts=item.attempts + 1,
            timestamp=_iso_now(),
            size=self._stat_size(item.path),
            mtime_ns=self._stat_mtime(item.path),
        )
        state.files[item.relative] = started
        self._save_state(item.root, state)
        argv = child_argv(
            item.job_dir / "job.json",
            [str(target.tag) for target in item.targets],
            home=self._paths.home,
            verbosity=self._verbosity,
        )
        child = self._launcher.spawn(argv, timeout_s=item.timeout_s)
        self._child = child
        try:
            outcome, stopped = self._await_child(child, item, state, started)
        finally:
            self._child = None
        if stopped:
            state.files[item.relative] = replace(started, verdict="queued", timestamp=_iso_now())
            self._save_state(item.root, state)
            return
        failure = classify_exit(outcome)
        if failure is None:
            state.files[item.relative] = replace(
                started,
                verdict="done",
                reason=tags,
                timestamp=_iso_now(),
            )
            self._save_state(item.root, state)
            self._failure_class = None
            self._failure_count = 0
            self._emit(f"done {item.path} {tags}")
            return
        detail = self._failure_detail(failure, outcome)
        if (
            failure is FailureClass.TRANSIENT
            and started.attempts < self._settings.watch.max_attempts
        ):
            # A retry that is still owed is not a terminal failure: the file is queued
            # again, and only when its attempts are spent does it count toward the
            # three-consecutive-failure stop.
            state.files[item.relative] = replace(
                started,
                verdict="queued",
                reason=detail,
                timestamp=_iso_now(),
            )
            self._save_state(item.root, state)
            self._emit(f"failed {item.path} {detail}")
            retry = replace(
                item,
                attempts=started.attempts,
                not_before=now + self._retry_backoff_s * (2 ** max(started.attempts - 1, 0)),
            )
            self._queue.append(retry)
            return
        # The terminal verdict is written before the loop-stop check, so a failure that
        # stops the loop is still recorded as failed for this file.
        state.files[item.relative] = replace(
            started, verdict="failed", reason=detail, timestamp=_iso_now()
        )
        self._save_state(item.root, state)
        self._emit(f"failed {item.path} {detail}")
        if failure is FailureClass.FATAL:
            raise WatchFatal(f"fatal: {detail}")
        self._note_consecutive(failure, detail)

    def _await_child(
        self,
        child: ChildProcess,
        item: QueueItem,
        state: RootState,
        started: FileRecord,
    ) -> tuple[ChildOutcome, bool]:
        del state, started
        deadline = time.monotonic() + item.timeout_s
        timed_out = False
        code: int | None = None
        while True:
            if self._stop_event.is_set():
                self._stop_child(child)
                return ChildOutcome(returncode=-int(signal.SIGTERM)), True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                self._stop_child(child)
                code = child.wait(CHILD_WAIT_SLICE_S)
                break
            result = child.wait(min(CHILD_WAIT_SLICE_S, remaining))
            if result is not None:
                code = result
                break
        return ChildOutcome(returncode=code if code is not None else -1, timed_out=timed_out), False

    def _stop_child(self, child: ChildProcess) -> None:
        child.terminate()
        deadline = time.monotonic() + self._stop_grace_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if child.wait(min(CHILD_WAIT_SLICE_S, remaining)) is not None:
                return
        child.kill()
        child.wait(self._stop_grace_s)

    def _failure_detail(self, failure: FailureClass, outcome: ChildOutcome) -> str:
        if outcome.timed_out:
            return f"{failure}: job timed out"
        suffix = _EXIT_LABEL.get(outcome.returncode, "")
        named = f" ({suffix})" if suffix else ""
        return f"{failure}: child exited {outcome.returncode}{named}"

    def _note_consecutive(self, failure: FailureClass, detail: str) -> None:
        if self._failure_class is failure:
            self._failure_count += 1
        else:
            self._failure_class = failure
            self._failure_count = 1
        if self._failure_count >= CONSECUTIVE_FAILURE_LIMIT:
            raise WatchFatal(f"three consecutive {failure} failures; stopping the loop: {detail}")

    def _record_failure(
        self,
        entry: PendingFile,
        detail: str,
        failure: FailureClass,
        now: float,
        *,
        attempt: bool,
    ) -> None:
        del now, attempt
        state = self._states[entry.root]
        attempts = entry.attempts + 1
        state.files[entry.relative] = FileRecord(
            verdict="failed",
            reason=detail,
            attempts=attempts,
            timestamp=_iso_now(),
            size=entry.size,
            mtime_ns=entry.mtime_ns,
            job_dir=str(entry.job_dir) if entry.job_dir is not None else None,
        )
        self._save_state(entry.root, state)
        self._emit(f"failed {entry.path} {detail}")
        self._note_consecutive(failure, detail)

    def _job_root(self) -> Path:
        return self._paths.jobs

    def _watched(self, path: Path) -> bool:
        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            return False
        if not any(glob.matches(path) for glob in self._globs):
            return False
        root = self._root_of(path)
        return not any(exclude.matches(path) for exclude in self._excludes[root])

    def _root_of(self, path: Path) -> Path:
        resolved = path.resolve()
        for root in self._roots:
            if resolved == root or root in resolved.parents:
                return root
        return self._roots[0]

    def _relative(self, path: Path) -> str:
        root = self._root_of(path)
        try:
            return path.relative_to(root).as_posix()
        except ValueError:
            return path.resolve().relative_to(root).as_posix()

    def _under(self, candidate: Path, root: Path) -> bool:
        resolved = candidate.resolve()
        return resolved == root or root in resolved.parents

    def _already_queued(self, path: Path) -> bool:
        return any(item.path == path for item in self._queue)

    def _now(self) -> float:
        return self._clock.now() if self._clock is not None else time.monotonic()

    def _wait(self, delay: float) -> None:
        if self._clock is not None:
            self._clock.wait(delay)
        else:
            self._stop_event.wait(delay)

    def _stat_size(self, path: Path) -> int:
        try:
            return path.stat().st_size
        except OSError:
            return 0

    def _stat_mtime(self, path: Path) -> int:
        try:
            return path.stat().st_mtime_ns
        except OSError:
            return 0

    def _install_signals(self) -> dict[int, Any]:
        if threading.current_thread() is not threading.main_thread():
            return {}
        previous: dict[int, Any] = {}
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.getsignal(signum)
            signal.signal(signum, self._handle_signal)
        return previous

    def _restore_signals(self, previous: Mapping[int, Any]) -> None:
        for signum, handler in previous.items():
            signal.signal(signum, handler)

    def _handle_signal(self, signum: int, frame: object) -> None:
        del frame
        self._stop_signal = signum
        self._stop_event.set()


__all__ = [
    "CONSECUTIVE_FAILURE_LIMIT",
    "DEFAULT_JOB_TIMEOUT_S",
    "OBSERVER_WAIT_SLICE_S",
    "VIDEO_EXTENSIONS",
    "WINDOWS_CREATE_NEW_PROCESS_GROUP",
    "WINDOWS_CTRL_BREAK_EVENT",
    "ChildOutcome",
    "ChildProcess",
    "ChildVerbosity",
    "Clock",
    "FailureClass",
    "FileEvent",
    "FileEvents",
    "JobLauncher",
    "PendingFile",
    "QueueItem",
    "SubprocessChild",
    "SubprocessJobLauncher",
    "WatchFatal",
    "WatchLoop",
    "child_argv",
    "classify_exit",
    "default_observer_factory",
    "filesystem_of",
]
