"""Atomic text writes, shared by the subtitle writers.

Both writers promise the same thing: a crash leaves either the old file or the new one,
never half of each. This module is that promise in one place, so the SRT and the ASS
cannot drift apart on the backup rule (OUT6.3).
"""

from __future__ import annotations

import contextlib
import os
import tempfile
from collections.abc import Callable
from pathlib import Path


def write_text_atomic(
    destination: Path,
    text: str,
    *,
    overwrite: bool,
    on_exists: Callable[[Path], Exception],
) -> Path:
    """Write `text` to `destination` atomically, refusing to clobber unless allowed.

    `on_exists` builds the error raised when the file is already there and `overwrite`
    is false, so each writer keeps its own error type and message. With `overwrite=True`
    the previous file is renamed to `<name>.bak` before the new one is moved into place,
    and restored if the move fails.
    """
    path = Path(destination)
    if path.exists() and not overwrite:
        raise on_exists(path)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    backup: Path | None = None
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            backup = path.with_name(path.name + ".bak")
            os.replace(path, backup)
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)
        if backup is not None and not path.exists():
            with contextlib.suppress(FileNotFoundError):
                os.replace(backup, path)
        raise
    return path
