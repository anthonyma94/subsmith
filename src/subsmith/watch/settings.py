"""What one watch run watches: `watch.include` plus the paths given on the command line.

The settings file is read once. A path passed to the command is appended as typed and is
never written back, so a one-off run against another directory leaves the file alone.
An empty include with no argument, an include pattern that is not absolute, and an exclude
that cannot be compiled are all configuration errors: they exit 2 naming `watch.include`,
the pattern or `watch.exclude`. Exclude patterns may be relative (the shipped defaults
are), so only include patterns are required to be absolute.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from subsmith.paths import AppPaths
from subsmith.settings import Settings, SettingsError, WatchSettings, load_settings
from subsmith.watch.glob import GlobError, compile_pattern

INCLUDE_KEY = "watch.include"
EXCLUDE_KEY = "watch.exclude"


class WatchConfigError(Exception):
    """The watch command cannot use its settings or its arguments."""


@dataclass(frozen=True, slots=True)
class WatchRun:
    """The settings a run loaded and the include patterns it will walk."""

    settings: Settings
    include: tuple[str, ...]


def resolve(watch: WatchSettings, arguments: Sequence[str]) -> tuple[str, ...]:
    """`watch.include` followed by the command-line paths, validated, as typed."""
    patterns = (*watch.include, *arguments)
    if not patterns:
        raise WatchConfigError(
            f"{INCLUDE_KEY} is empty and no path was given; "
            f"set {INCLUDE_KEY} in settings.toml or pass a path"
        )
    for pattern in patterns:
        try:
            compile_pattern(pattern)
        except GlobError as error:
            raise WatchConfigError(str(error)) from error
    for exclude in watch.exclude:
        try:
            compile_pattern(exclude, root=Path("/"))
        except GlobError as error:
            raise WatchConfigError(f"{EXCLUDE_KEY}: {error}") from error
    return patterns


def load_run(
    arguments: Sequence[str],
    *,
    paths: AppPaths,
    environ: Mapping[str, str] | None = None,
    read_text: Callable[[Path], str] | None = None,
) -> WatchRun:
    """Read `settings.toml` and resolve the run's include patterns."""
    settings = load_settings(paths.settings, environ=environ, read_text=read_text)
    return WatchRun(settings=settings, include=resolve(settings.watch, arguments))


def main(
    argv: Sequence[str] | None = None,
    *,
    paths: AppPaths,
    environ: Mapping[str, str] | None = None,
    read_text: Callable[[Path], str] | None = None,
    loop: Callable[[WatchRun], int] | None = None,
) -> int:
    """Resolve one watch run; exit 2 names whichever setting or pattern is unusable.

    The loop attaches through ``loop`` (the watch-loop card); without it this is the
    configuration stage alone, with no verb in the command line pointing here yet.
    """
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        run = load_run(arguments, paths=paths, environ=environ, read_text=read_text)
    except (SettingsError, WatchConfigError) as error:
        print(f"subsmith-cli: {error}", file=sys.stderr)
        return 2
    if loop is None:
        return 0
    return loop(run)
