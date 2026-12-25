"""`subsmith-cli watch`: run the directory watcher loop over the configured includes.

`watch.include` holds absolute globs; each path given on the command line is appended for
this run and never written back. The source language is `watch.source_lang` and the
targets are `output.target_languages`; `--source` overrides the source for this run,
`--force` processes a file the skip rule would skip, and `--once` reconciles one pass and
exits. The loop owns SIGINT and SIGTERM itself, so as PID 1 it exits 0 after the running
child ends.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence

from subsmith.cli import log
from subsmith.languages import LanguagePair, LanguageRegistry, ProfileError
from subsmith.languages.profile import require_role_fragments
from subsmith.languages.profiles import REGISTRY
from subsmith.paths import AppPaths
from subsmith.watch.loop import ChildVerbosity, WatchLoop
from subsmith.watch.settings import WatchRun
from subsmith.watch.settings import main as watch_settings_main


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="subsmith-cli watch",
        description="Watch the configured globs and subtitle new videos as targets are missing.",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help="absolute globs appended to watch.include for this run",
    )
    parser.add_argument("--source", help="source language tag (defaults to watch.source_lang)")
    parser.add_argument(
        "--force",
        action="store_true",
        help="process a file the skip rule would skip",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="reconcile one pass and exit",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    paths: AppPaths,
    environ: Mapping[str, str] | None = None,
    registry: LanguageRegistry = REGISTRY,
) -> int:
    """Run the watch loop; exit 2 names an unusable setting, pattern or language."""
    try:
        options = _parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    except SystemExit as exit_request:  # argparse already printed the usage problem
        return int(exit_request.code or 0)

    def run_loop(run: WatchRun) -> int:
        source = registry.profile(options.source or str(run.settings.watch.source_lang))
        targets = [registry.profile(str(tag)) for tag in run.settings.output.target_languages]
        for target in targets:
            require_role_fragments(LanguagePair(source=source, target=target))
        verbosity: ChildVerbosity = (
            "verbose" if log.is_verbose() else "quiet" if log.is_quiet() else "info"
        )
        loop = WatchLoop(
            settings=run.settings,
            include=run.include,
            paths=paths,
            source=source,
            targets=targets,
            force=options.force,
            logger_severity=log.onnx_severity(),
            verbosity=verbosity,
        )
        return loop.run(max_iterations=1 if options.once else None)

    try:
        return watch_settings_main(
            options.paths,
            paths=paths,
            environ=environ,
            loop=run_loop,
        )
    except ProfileError as error:
        print(f"subsmith-cli: {error}", file=sys.stderr)
        return 2


__all__ = ["main"]
