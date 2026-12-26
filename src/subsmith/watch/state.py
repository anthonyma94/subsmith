"""The watch state file and the per-root lock that guards it.

One JSON file per watched root lives under `<state>/watch`, named by a hash of the resolved
root. It carries a format version, the settings fingerprint and one record per video: the
relative path, size, mtime, last verdict, reason, attempt count and timestamp. A file whose
size or mtime changed, or any file after a fingerprint change, is re-checked; a state file
that does not parse is discarded with one warning and rebuilt.

Writes are atomic through a temporary file and a rename. A lock file beside the state file
is held for the lifetime of one watcher, so a second watcher on the same root refuses
instead of interleaving state and jobs.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from subsmith.languages.profile import LanguageProfile
from subsmith.settings import Settings

WATCH_STATE_DIR = "watch"
STATE_VERSION = 1


class StateError(Exception):
    """A watch state record that cannot be read as the shape the loop writes."""


class WatchLockedError(Exception):
    """Another watcher already holds the lock on this root's state file."""


@dataclass(frozen=True, slots=True)
class FileRecord:
    """One video's last known verdict and the values that decide whether it is re-checked."""

    verdict: str
    reason: str = ""
    attempts: int = 0
    timestamp: str = ""
    size: int = 0
    mtime_ns: int = 0
    job_dir: str | None = None

    def to_dict(self) -> dict[str, Any]:
        document: dict[str, Any] = {
            "verdict": self.verdict,
            "reason": self.reason,
            "attempts": self.attempts,
            "timestamp": self.timestamp,
            "size": self.size,
            "mtime_ns": self.mtime_ns,
        }
        if self.job_dir is not None:
            document["job_dir"] = self.job_dir
        return document

    @classmethod
    def from_dict(cls, data: object, where: str) -> FileRecord:
        if not isinstance(data, Mapping):
            raise StateError(f"{where} must be an object")
        verdict = data.get("verdict")
        if not isinstance(verdict, str) or not verdict:
            raise StateError(f"{where} has no verdict")
        reason = _text(data.get("reason", ""), f"{where}.reason")
        attempts = _integer(data.get("attempts", 0), f"{where}.attempts")
        timestamp = _text(data.get("timestamp", ""), f"{where}.timestamp")
        size = _integer(data.get("size", 0), f"{where}.size")
        mtime_ns = _integer(data.get("mtime_ns", 0), f"{where}.mtime_ns")
        job_dir = data.get("job_dir")
        if job_dir is not None and not isinstance(job_dir, str):
            raise StateError(f"{where}.job_dir must be a string")
        return cls(
            verdict=verdict,
            reason=reason,
            attempts=attempts,
            timestamp=timestamp,
            size=size,
            mtime_ns=mtime_ns,
            job_dir=job_dir,
        )


@dataclass(slots=True)
class RootState:
    """The persisted state of one watched root."""

    root: Path
    fingerprint: str
    last_reconcile: str = ""
    files: dict[str, FileRecord] = field(default_factory=dict)

    def document(self) -> dict[str, Any]:
        return {
            "version": STATE_VERSION,
            "root": str(self.root),
            "fingerprint": self.fingerprint,
            "last_reconcile": self.last_reconcile,
            "files": {
                relative: record.to_dict() for relative, record in sorted(self.files.items())
            },
        }


def state_key(root: Path) -> str:
    """The short hash naming one root's state, lock and job-scoped files."""
    return hashlib.sha256(str(root).encode(encoding="utf-8")).hexdigest()[:16]


def state_path(state_dir: Path, root: Path) -> Path:
    return Path(state_dir) / f"{state_key(root)}.json"


def lock_path(state_dir: Path, root: Path) -> Path:
    return Path(state_dir) / f"{state_key(root)}.lock"


def fingerprint(
    settings: Settings, source: LanguageProfile | None, targets: Sequence[LanguageProfile]
) -> str:
    """The settings fingerprint: a change re-opens every skipped entry of a root."""
    payload = {
        "targets": [str(target.tag) for target in targets],
        "name": settings.output.name,
        "location": settings.output.location,
        "source": "" if source is None else str(source.tag),
        "burned_in": settings.watch.burned_in.model_dump(mode="json"),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode(encoding="utf-8")
    return hashlib.sha256(encoded).hexdigest()


def load_state(
    path: Path,
    *,
    root: Path,
    fingerprint: str,
    on_warning: Callable[[str], None] | None = None,
) -> RootState:
    """Read one root's state, rebuilding it empty when it is missing or unreadable.

    A corrupt file is discarded with one warning rather than trusted: a rescan costs time
    and a wrong verdict costs a subtitle that was never generated.
    """
    if not path.is_file():
        return RootState(root=root, fingerprint=fingerprint)
    try:
        payload: Any = json.loads(path.read_text(encoding="utf-8"))
        state = _parse(payload, root=root)
    except (OSError, ValueError, StateError) as error:
        if on_warning is not None:
            on_warning(f"discarding corrupt watch state {path}: {error}")
        return RootState(root=root, fingerprint=fingerprint)
    if state.fingerprint != fingerprint:
        return RootState(root=root, fingerprint=fingerprint, last_reconcile=state.last_reconcile)
    return state


def _parse(payload: object, *, root: Path) -> RootState:
    if not isinstance(payload, Mapping):
        raise StateError("watch state must be a JSON object")
    version = payload.get("version")
    if version != STATE_VERSION:
        raise StateError(f"unsupported watch state version {version!r}")
    saved_root = payload.get("root")
    if not isinstance(saved_root, str) or not saved_root:
        raise StateError("watch state has no root")
    fingerprint_value = payload.get("fingerprint")
    if not isinstance(fingerprint_value, str):
        raise StateError("watch state has no fingerprint")
    last_reconcile = _text(payload.get("last_reconcile", ""), "last_reconcile")
    raw_files = payload.get("files", {})
    if not isinstance(raw_files, Mapping):
        raise StateError('"files" must be an object')
    files: dict[str, FileRecord] = {}
    for relative, record in raw_files.items():
        if not isinstance(relative, str):
            raise StateError("file keys must be strings")
        files[relative] = FileRecord.from_dict(record, f"files[{relative!r}]")
    return RootState(
        root=root,
        fingerprint=fingerprint_value,
        last_reconcile=last_reconcile,
        files=files,
    )


def save_state(path: Path, state: RootState) -> None:
    """Write a state file atomically: temporary file in the same directory, then rename."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(state.document(), ensure_ascii=False, sort_keys=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)
        raise


def _text(value: object, where: str) -> str:
    if not isinstance(value, str):
        raise StateError(f"{where} must be a string")
    return value


def _integer(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise StateError(f"{where} must be an integer")
    return value


class WatchLock:
    """An exclusive, non-blocking lock on one watched root, released on exit or release."""

    def __init__(self, state_dir: Path, root: Path) -> None:
        self._state_dir = Path(state_dir)
        self._root = root
        self._handle: int | None = None

    @property
    def path(self) -> Path:
        return lock_path(self._state_dir, self._root)

    def acquire(self) -> None:
        try:
            self._state_dir.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise OSError(
                f"cannot create watch state directory {self._state_dir}: {error}"
            ) from error
        handle = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            if os.name == "nt":
                import msvcrt as msvcrt_module

                msvcrt: Any = msvcrt_module
                if os.fstat(handle).st_size == 0:
                    os.write(handle, b"\0")
                os.lseek(handle, 0, os.SEEK_SET)
                msvcrt.locking(handle, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl as fcntl_module

                fcntl: Any = fcntl_module
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            os.close(handle)
            raise WatchLockedError(
                f"watch root {self._root} is already watched; lock {self.path} is held"
            ) from error
        self._handle = handle

    def release(self) -> None:
        if self._handle is None:
            return
        handle = self._handle
        self._handle = None
        try:
            if os.name == "nt":
                import msvcrt as msvcrt_module

                msvcrt: Any = msvcrt_module
                os.lseek(handle, 0, os.SEEK_SET)
                msvcrt.locking(handle, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl as fcntl_module

                fcntl: Any = fcntl_module
                fcntl.flock(handle, fcntl.LOCK_UN)
        finally:
            os.close(handle)

    def __enter__(self) -> WatchLock:
        self.acquire()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.release()


__all__ = [
    "STATE_VERSION",
    "WATCH_STATE_DIR",
    "FileRecord",
    "RootState",
    "StateError",
    "WatchLock",
    "WatchLockedError",
    "fingerprint",
    "load_state",
    "lock_path",
    "save_state",
    "state_key",
    "state_path",
]
