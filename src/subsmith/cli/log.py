"""Log levels for the command line: default info, `--verbose` debug, `--quiet` errors only.

Two things live here. The first is our own verbosity, set once from the global flags before a
verb runs: progress and our own warnings are info, per-step timings and third-party detail
are debug, and `--quiet` leaves errors and final paths only. The second is third-party noise:
onnxruntime prints initializer warnings at import-of-model time, and the Hugging Face hub
logs warnings and draws its own progress bars. Both are silenced at the default level and
restored under `--verbose`, so a normal run's output is ours alone.
"""

from __future__ import annotations

import os
import sys
from enum import Enum

# onnxruntime's logger levels: 0 verbose, 1 info, 2 warning, 3 error, 4 fatal.
ONNX_WARNING = 2
ONNX_ERROR = 3


class Verbosity(Enum):
    """How much a command prints: errors only, the normal view, or debug detail."""

    QUIET = "quiet"
    INFO = "info"
    VERBOSE = "verbose"


_current = Verbosity.INFO


def set_verbosity(verbosity: Verbosity) -> None:
    """Set the process verbosity from the global flags."""
    global _current
    _current = verbosity


def verbosity() -> Verbosity:
    """The process verbosity, for a caller that needs to branch on it."""
    return _current


def is_quiet() -> bool:
    """Whether only errors and final paths should be printed."""
    return _current is Verbosity.QUIET


def is_verbose() -> bool:
    """Whether debug detail (per-step timings, third-party logs) is on."""
    return _current is Verbosity.VERBOSE


def onnx_severity() -> int:
    """The onnxruntime logger severity the current verbosity wants before sessions open."""
    return ONNX_WARNING if is_verbose() else ONNX_ERROR


def warning(message: str) -> None:
    """Print one warning line to stderr unless quiet; warnings are default info."""
    if is_quiet():
        return
    print(f"subsmith-cli: warning: {message}", file=sys.stderr)


def debug(message: str) -> None:
    """Print one debug line to stderr only under `--verbose`."""
    if not is_verbose():
        return
    print(f"subsmith-cli: {message}", file=sys.stderr)


def configure_third_party(level: Verbosity | None = None) -> None:
    """Set Hugging Face logging and progress bars for this run's verbosity.

    The Hugging Face environment switches have to be in place before the hub is imported
    for its progress-bar toggle to take effect, so this runs at verb dispatch, before a
    verb loads a model. The dispatcher points `HF_HOME` at the app's model cache just
    before calling this, because the hub also reads that variable at import.
    onnxruntime is not imported here: importing it writes a telemetry cache
    under the home directory, which a verb that never opens a session must not do. Its
    logger severity is applied by the OCR engine immediately before sessions open, using
    `onnx_severity()`.
    """
    chosen = _current if level is None else level
    verbose = chosen is Verbosity.VERBOSE
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "0" if verbose else "1"
    try:
        from huggingface_hub.utils import logging as hub_logging
    except ImportError:  # pragma: no cover - a dependency of the packaged builds
        return
    if verbose:
        hub_logging.set_verbosity_warning()
    else:
        hub_logging.set_verbosity_error()


__all__ = [
    "ONNX_ERROR",
    "ONNX_WARNING",
    "Verbosity",
    "configure_third_party",
    "debug",
    "is_quiet",
    "is_verbose",
    "onnx_severity",
    "set_verbosity",
    "verbosity",
    "warning",
]
