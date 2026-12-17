"""Where subsmith keeps its files, and how a job path becomes an absolute one.

One `subsmith` directory under each platform parent, never a vendor level:
`appauthor=False` because platformdirs otherwise repeats the app name on Windows
(`%LOCALAPPDATA%\\subsmith\\subsmith`). Data, config and state collapse to one folder on
Windows and stay in separate XDG roots on Linux; the leaves are fixed here so no two of
them can differ only in case or collide with a reserved Windows device name.

A job directory is a generated 32 character hex id, never a user string, and it carries a
lock file held for the duration of the run, so a second worker refuses instead of
interleaving writes.
"""

from __future__ import annotations

import os
import re
import unicodedata
import uuid
from collections.abc import MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from platformdirs import PlatformDirs

APP_NAME = "subsmith"
LOCK_FILENAME = ".lock"
JOB_ID = re.compile(r"^[0-9a-f]{32}$")
RESERVED_NAMES: frozenset[str] = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{number}" for number in range(1, 10)}
    | {f"lpt{number}" for number in range(1, 10)}
)
WINDOWS_ILLEGAL = frozenset('<>:"/\\|?*')


class PathError(ValueError):
    """A job id, output stem or app path cannot be used as written."""


class JobLockedError(Exception):
    """Another process holds the job directory."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        super().__init__(f"another run holds the job directory {self.directory}")


@dataclass(frozen=True, slots=True)
class AppPaths:
    """The three roots the app writes under, and the leaves inside them."""

    data: Path
    config: Path
    state: Path
    home: Path | None = None
    """The `--home` root the layout came from, when one named it.

    A watch job child is another process and reads the same settings file, so it needs the
    same layout passed back; the platform layout carries None and the child resolves the
    platform directories itself.
    """

    @property
    def settings(self) -> Path:
        return self.config / "settings.toml"

    @property
    def jobs(self) -> Path:
        return self.data / "jobs"

    @property
    def models(self) -> Path:
        return self.data / "models"

    @property
    def model_cache(self) -> Path:
        """Where Hugging Face keeps downloaded weights; under models, not a cache root."""
        return self.models / "hf"

    @property
    def logs(self) -> Path:
        return self.state / "logs"


def app_paths(
    dirs: PlatformDirs | None = None,
    home: str | os.PathLike[str] | None = None,
) -> AppPaths:
    """Resolve the app roots: `<home>/{config,data,state}` or the platform directories.

    A home replaces the platform layout without appending the application name, which is
    the container layout. It must be absolute, because a service has no working directory
    to resolve a relative one against. Without it the platform directories carry the
    application segment and no vendor level.
    """
    if home is not None:
        candidate = Path(home)
        if not candidate.is_absolute():
            raise PathError(f"home must be an absolute path, got {str(home)!r}")
        root = candidate.resolve()
        return AppPaths(
            data=root / "data",
            config=root / "config",
            state=root / "state",
            home=root,
        )
    resolved = dirs if dirs is not None else PlatformDirs(appname=APP_NAME, appauthor=False)
    return AppPaths(
        data=Path(resolved.user_data_dir),
        config=Path(resolved.user_config_dir),
        state=Path(resolved.user_state_dir),
    )


def ensure_layout(paths: AppPaths) -> AppPaths:
    """Create every directory the app owns. Never deletes anything."""
    for directory in (paths.config, paths.jobs, paths.models, paths.model_cache, paths.logs):
        directory.mkdir(parents=True, exist_ok=True)
    return paths


def new_job_id() -> str:
    """A job directory name that cannot collide with a user string."""
    return uuid.uuid4().hex


def job_dir(paths: AppPaths, job_id: str) -> Path:
    """The directory for one job id, refusing anything that is not one."""
    if not JOB_ID.fullmatch(job_id):
        raise PathError(f"job id must be 32 lowercase hex characters, got {job_id!r}")
    return paths.jobs / job_id


def safe_stem(stem: str) -> str:
    """A file-name stem Windows accepts, so an output name never fails there."""
    text = unicodedata.normalize("NFC", str(stem))
    cleaned = "".join(
        "_" if character in WINDOWS_ILLEGAL or ord(character) < 32 else character
        for character in text
    )
    cleaned = cleaned.rstrip(" .")
    if not cleaned:
        return "video"
    if cleaned.split(".", 1)[0].casefold() in RESERVED_NAMES:
        cleaned = f"_{cleaned}"
    return cleaned


def resolve_user_path(value: str | os.PathLike[str], base_dir: Path | None = None) -> Path:
    """Expand `~` and the platform's variables, then resolve against `base_dir`.

    `expandvars` understands `%VAR%` only on Windows and `$VAR` only on POSIX, which is
    the correct per-platform behaviour. A relative path in a job description is resolved
    against the directory holding `job.json`, never the process working directory.
    """
    text = os.path.expandvars(os.path.expanduser(str(value)))
    path = Path(text)
    if not path.is_absolute() and base_dir is not None:
        path = Path(base_dir) / path
    return path.resolve()


def configure_model_cache(paths: AppPaths, environ: MutableMapping[str, str] | None = None) -> Path:
    """Point Hugging Face at `models/hf`, once, without overriding an explicit value."""
    target = paths.model_cache
    target.mkdir(parents=True, exist_ok=True)
    (os.environ if environ is None else environ).setdefault("HF_HOME", str(target))
    return target


class JobLock:
    """An exclusive, non-blocking lock on one job directory, released on process exit."""

    def __init__(self, directory: Path) -> None:
        self._directory = Path(directory)
        self._handle: int | None = None

    @property
    def path(self) -> Path:
        return self._directory / LOCK_FILENAME

    def acquire(self) -> None:
        self._directory.mkdir(parents=True, exist_ok=True)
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
            raise JobLockedError(self._directory) from error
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

    def __enter__(self) -> JobLock:
        self.acquire()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.release()


__all__ = [
    "APP_NAME",
    "JOB_ID",
    "LOCK_FILENAME",
    "AppPaths",
    "JobLock",
    "JobLockedError",
    "PathError",
    "app_paths",
    "configure_model_cache",
    "ensure_layout",
    "job_dir",
    "new_job_id",
    "resolve_user_path",
    "safe_stem",
]
