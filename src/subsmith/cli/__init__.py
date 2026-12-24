"""The `subsmith-cli` entry point: two global flags, then one verb.

`run` turns a video or a job description into deliverables, `watch` keeps a directory
tree subtitled in the background, `settings` writes, validates and prints the settings
file, and `models` installs the weights a run needs. `languages` lists
the source-target pairs this build can run, `probe` reads a video's streams and skip verdict
without a job, `inspect` reports a job directory's artifacts and QA fields, and `status`
answers whether the watch loop is fresh. `--home <dir>` moves config, data and state under
one directory, which is the container layout, and `--verbose` widens the log; both come
before the verb. `--version` prints the package version and exits 0 without importing a
verb's modules, which is what a packaged build or a container image is checked with.

The verbs are imported inside `main` so that the settings and model commands do not load the
pipeline's heavy modules: a machine is provisioned and a file validated without importing a
recogniser.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping, Sequence

from subsmith import __version__
from subsmith.languages.profile import LanguageProfile
from subsmith.languages.profiles import REGISTRY, LanguageRegistry
from subsmith.model_lock import Fetcher
from subsmith.onscreen.run import OnscreenStage
from subsmith.paths import AppPaths, PathError, app_paths
from subsmith.pipeline.ingest import Runner
from subsmith.pipeline.protocols import LanguageDetector, TermNominator, Transcriber, Translator

TranslatorFactory = Callable[[LanguageProfile], Translator]


def _use_thread_write_lock() -> None:
    """Keep tqdm's write lock inside this process instead of a multiprocessing lock.

    tqdm's default write lock lazily creates a multiprocessing RLock, which starts a
    resource tracker by re-execing `sys.executable` with `-c`. A frozen build's
    `sys.executable` is the CLI binary, so `-c` reaches it as a verb and the archive prints
    `name a verb` mid-run. A thread lock draws the bars in-process; the tqdm import stays
    local so verbs that never show a bar do not load it.
    """
    import threading

    import tqdm

    tqdm.tqdm.set_lock(threading.RLock())


def _strip_global_flags(arguments: Sequence[str]) -> tuple[list[str], str | None]:
    """Take `--home` and `--verbose` before the verb, as the command line specifies."""
    remaining = list(arguments)
    home: str | None = None
    index = 0
    while index < len(remaining):
        argument = remaining[index]
        if argument == "--home":
            if index + 1 >= len(remaining):
                raise ValueError("--home requires a directory")
            home = remaining[index + 1]
            index += 2
            continue
        if argument.startswith("--home="):
            home = argument.split("=", 1)[1]
            index += 1
            continue
        if argument == "--verbose":
            index += 1
            continue
        break
    return remaining[index:], home


def main(
    argv: Sequence[str] | None = None,
    *,
    transcriber: Transcriber | None = None,
    translator_for: TranslatorFactory | None = None,
    nominator: TermNominator | None = None,
    runner: Runner | None = None,
    onscreen: OnscreenStage | None = None,
    environ: Mapping[str, str] | None = None,
    fetcher: Fetcher | None = None,
    registry: LanguageRegistry = REGISTRY,
    detector: LanguageDetector | None = None,
) -> int:
    """Run one verb. The seams exist so each verb's wiring is testable without its world."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        arguments, home = _strip_global_flags(arguments)
    except ValueError as error:
        print(f"subsmith-cli: {error}", file=sys.stderr)
        return 2
    if arguments[:1] == ["--version"]:
        print(f"subsmith-cli {__version__}")
        return 0
    paths: AppPaths | None = None
    if home is not None:
        try:
            paths = app_paths(home=home)
        except PathError as error:
            print(f"subsmith-cli: --home: {error}", file=sys.stderr)
            return 2
    layout = paths if paths is not None else app_paths()
    verb = arguments[:1]
    if verb == ["settings"]:
        from subsmith.cli.settings import main as settings_main

        return settings_main(arguments[1:], paths=layout, environ=environ)
    if verb == ["models"]:
        from subsmith.models_cli import main as models_main

        return models_main(arguments[1:], fetcher=fetcher, paths=paths)
    if verb == ["languages"]:
        from subsmith.cli.languages import main as languages_main

        return languages_main(arguments[1:], registry=registry)
    if verb == ["inspect"]:
        from subsmith.cli.inspect import main as inspect_main

        return inspect_main(arguments[1:])
    if verb == ["probe"]:
        from subsmith.cli.probe import main as probe_main

        return probe_main(
            arguments[1:],
            paths=layout,
            environ=environ,
            runner=runner,
            registry=registry,
        )
    if verb == ["status"]:
        from subsmith.cli.status import main as status_main

        return status_main(arguments[1:], paths=layout, environ=environ)
    if verb == ["run"]:
        _use_thread_write_lock()
        from subsmith.cli.run import main as run_main

        return run_main(
            arguments[1:],
            paths=layout,
            environ=environ,
            transcriber=transcriber,
            translator_for=translator_for,
            nominator=nominator,
            runner=runner,
            onscreen=onscreen,
            registry=registry,
            detector=detector,
        )
    if verb == ["watch"]:
        _use_thread_write_lock()
        from subsmith.cli.watch import main as watch_main

        return watch_main(
            arguments[1:],
            paths=layout,
            environ=environ,
            registry=registry,
        )
    print(
        "subsmith-cli: name a verb: run, watch, settings, models, languages, probe, inspect"
        " or status",
        file=sys.stderr,
    )
    return 2


__all__ = ["main"]


if __name__ == "__main__":  # pragma: no cover - the console script is the entry point
    raise SystemExit(main())
