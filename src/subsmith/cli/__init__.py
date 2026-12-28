"""The `subsmith-cli` entry point: global flags, then one verb or the help page.

`run` turns a video or a job description into deliverables, `watch` keeps a directory
tree subtitled in the background, `settings` writes, validates and prints the settings
file, and `models` installs the weights a run needs. `languages` lists
the shipped languages this build can run, `probe` reads a video's streams and skip verdict
without a job, `inspect` reports a job directory's artifacts and QA fields, and `status`
answers whether the watch loop is fresh. `--home <dir>` moves config, data and state under
one directory, which is the container layout. `--verbose` widens the log to debug detail
(third-party logs and per-step timings) and `--quiet` leaves errors and final paths only;
all three come before the verb. `--version` prints the package version and exits 0 without
importing a verb's modules, which is what a packaged build or a container image is checked
with. `--help`, `-h` and the `help` verb print the top-level page, and `help <verb>` hands
off to that verb's own parser.

The verbs are imported inside the dispatch so that the settings and model commands do not
load the pipeline's heavy modules: a machine is provisioned and a file validated without
importing a recogniser. For `run`, `watch` and `models` the layout is resolved and the
Hugging Face cache (`HF_HOME`, `<data>/models/hf`) is set before third-party logging is
configured, because the hub reads that variable once when it is first imported.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from subsmith import __version__
from subsmith.cli import log
from subsmith.cli.help import VERBS, help_text, unknown_verb_message
from subsmith.cli.log import Verbosity
from subsmith.languages.profile import LanguageProfile
from subsmith.languages.profiles import REGISTRY, LanguageRegistry
from subsmith.model_lock import Fetcher
from subsmith.onscreen.run import OnscreenStage
from subsmith.paths import AppPaths, PathError, app_paths, configure_model_cache
from subsmith.pipeline.ingest import Runner
from subsmith.pipeline.protocols import (
    LanguageDetector,
    LanguageLabeller,
    LineLocalizer,
    TermNominator,
    Transcriber,
    Translator,
)

TranslatorFactory = Callable[[LanguageProfile], Translator]

# The verbs that may import onnxruntime or the Hugging Face hub, so third-party logging is
# configured for them at dispatch and stays untouched for the fast status verbs.
THIRD_PARTY_VERBS: frozenset[str] = frozenset({"run", "watch", "models"})

# A verb invocation asking for its own help loads no model and writes nothing.
HELP_FLAGS: frozenset[str] = frozenset({"--help", "-h"})


def _is_help_request(arguments: Sequence[str]) -> bool:
    """Whether the verb invocation asks for help while argparse is still reading options.

    argparse resolves any prefix of `--help` (`--h`, `--he`, `--hel`) to the help flag, and
    reads a single-dash token as concatenated short options, so `-help`, `-hx` and `-hh` all
    resolve to the `-h` help action as well; `-h=1` and `-h-` are argparse errors rather than
    help, so the two characters that start them do not count. No long option on a model-using
    verb other than `--help` starts with `--h`, so each prefix is unambiguous. argparse stops
    reading options at the first `--`, so a later help flag is an operand (a media file with
    that name), not a help request.
    """
    for argument in arguments:
        if argument == "--":
            return False
        if argument in HELP_FLAGS or (len(argument) > 2 and "--help".startswith(argument)):
            return True
        if len(argument) > 2 and argument.startswith("-h") and argument[2] not in "-=":
            return True
    return False


def _prepare_verb(
    verb: str,
    arguments: Sequence[str],
    paths: AppPaths | None,
    verbosity: Verbosity,
) -> AppPaths | None:
    """Resolve the layout, point the hub cache at `<data>/models/hf`, then configure logging.

    `huggingface_hub` reads `HF_HOME` into its `constants` when the package is first
    imported and ignores later changes, so for a verb that can load a model the cache has
    to be set before `configure_third_party` imports the hub, and the same order runs for
    `run`, `watch` and `models`. The resolved layout is handed to the verb, which is also
    the `--home` layout a watch child passes on. A help request loads nothing and leaves
    the data directory alone; a help flag after a `--` separator is an operand and still
    configures the cache and logging.
    """
    if verb not in THIRD_PARTY_VERBS or _is_help_request(arguments):
        return paths
    layout = paths if paths is not None else app_paths()
    configure_model_cache(layout)
    log.configure_third_party(verbosity)
    return layout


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


def _strip_global_flags(arguments: Sequence[str]) -> tuple[list[str], str | None, Verbosity]:
    """Take `--home`, `--verbose` and `--quiet` before the verb, as the command line specifies."""
    remaining = list(arguments)
    home: str | None = None
    verbose = False
    quiet = False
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
            verbose = True
            index += 1
            continue
        if argument == "--quiet":
            quiet = True
            index += 1
            continue
        break
    if verbose and quiet:
        raise ValueError("--verbose and --quiet cannot both be set")
    level = Verbosity.VERBOSE if verbose else Verbosity.QUIET if quiet else Verbosity.INFO
    return remaining[index:], home, level


def _dispatch(
    verb: str,
    arguments: Sequence[str],
    *,
    paths: AppPaths | None,
    environ: Mapping[str, str] | None,
    transcriber: Transcriber | None,
    translator_for: TranslatorFactory | None,
    nominator: TermNominator | None,
    runner: Runner | None,
    onscreen: OnscreenStage | None,
    fetcher: Fetcher | None,
    registry: LanguageRegistry,
    labeller: LanguageLabeller | None,
    detector: LanguageDetector | None,
    localizer: LineLocalizer | None = None,
    picker: Any = None,
    reviewer: Any = None,
    rescue_model: Any = None,
) -> int:
    """Route one verb to its module. The caller has already checked the verb name."""
    layout = paths if paths is not None else app_paths()
    if verb == "settings":
        from subsmith.cli.settings import main as settings_main

        return settings_main(arguments, paths=layout, environ=environ)
    if verb == "models":
        from subsmith.models_cli import main as models_main

        return models_main(arguments, fetcher=fetcher, paths=paths)
    if verb == "languages":
        from subsmith.cli.languages import main as languages_main

        return languages_main(arguments, registry=registry)
    if verb == "inspect":
        from subsmith.cli.inspect import main as inspect_main

        return inspect_main(arguments)
    if verb == "probe":
        from subsmith.cli.probe import main as probe_main

        return probe_main(
            arguments,
            paths=layout,
            environ=environ,
            runner=runner,
            registry=registry,
        )
    if verb == "status":
        from subsmith.cli.status import main as status_main

        return status_main(arguments, paths=layout, environ=environ)
    if verb == "run":
        _use_thread_write_lock()
        from subsmith.cli.run import main as run_main

        return run_main(
            arguments,
            paths=layout,
            environ=environ,
            transcriber=transcriber,
            translator_for=translator_for,
            nominator=nominator,
            runner=runner,
            onscreen=onscreen,
            registry=registry,
            labeller=labeller,
            detector=detector,
            localizer=localizer,
            picker=picker,
            reviewer=reviewer,
            rescue_model=rescue_model,
        )
    if verb == "watch":
        _use_thread_write_lock()
        from subsmith.cli.watch import main as watch_main

        return watch_main(
            arguments,
            paths=layout,
            environ=environ,
            registry=registry,
        )
    raise AssertionError(f"unrouted verb: {verb}")


def _help(
    arguments: Sequence[str],
    *,
    home: str | None,
    environ: Mapping[str, str] | None,
    transcriber: Transcriber | None,
    translator_for: TranslatorFactory | None,
    nominator: TermNominator | None,
    runner: Runner | None,
    onscreen: OnscreenStage | None,
    fetcher: Fetcher | None,
    registry: LanguageRegistry,
    labeller: LanguageLabeller | None,
    detector: LanguageDetector | None,
    localizer: LineLocalizer | None = None,
    picker: Any = None,
    reviewer: Any = None,
    rescue_model: Any = None,
) -> int:
    """Print the top-level page, or hand `help <verb> [subverb]` to that verb's parser."""
    if not arguments:
        print(help_text(), end="")
        return 0
    verb = arguments[0]
    rest = list(arguments[1:])
    if verb == "help":
        if rest:
            print(unknown_verb_message(rest[0]), file=sys.stderr)
            return 2
        print(help_text(), end="")
        return 0
    if verb not in VERBS:
        print(unknown_verb_message(verb), file=sys.stderr)
        return 2
    try:
        paths: AppPaths | None = app_paths(home=home) if home is not None else None
    except PathError as error:
        print(f"subsmith-cli: --home: {error}", file=sys.stderr)
        return 2
    try:
        return _dispatch(
            verb,
            [*rest, "--help"],
            paths=paths,
            environ=environ,
            transcriber=transcriber,
            translator_for=translator_for,
            nominator=nominator,
            runner=runner,
            onscreen=onscreen,
            fetcher=fetcher,
            registry=registry,
            labeller=labeller,
            detector=detector,
            localizer=localizer,
            picker=picker,
            reviewer=reviewer,
            rescue_model=rescue_model,
        )
    except SystemExit as exit_request:
        # `settings` and `models` let argparse's `--help` exit 0; every verb's help is
        # still a successful help request.
        return int(exit_request.code or 0)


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
    labeller: LanguageLabeller | None = None,
    detector: LanguageDetector | None = None,
    localizer: LineLocalizer | None = None,
    picker: Any = None,
    reviewer: Any = None,
    rescue_model: Any = None,
) -> int:
    """Run one verb. The seams exist so each verb's wiring is testable without its world."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        arguments, home, verbosity = _strip_global_flags(arguments)
    except ValueError as error:
        print(f"subsmith-cli: {error}", file=sys.stderr)
        return 2
    log.set_verbosity(verbosity)
    if arguments[:1] in (["--help"], ["-h"]):
        print(help_text(), end="")
        return 0
    if arguments[:1] == ["--version"]:
        print(f"subsmith-cli {__version__}")
        return 0
    if arguments[:1] == ["help"]:
        return _help(
            arguments[1:],
            home=home,
            environ=environ,
            transcriber=transcriber,
            translator_for=translator_for,
            nominator=nominator,
            runner=runner,
            onscreen=onscreen,
            fetcher=fetcher,
            registry=registry,
            labeller=labeller,
            detector=detector,
            localizer=localizer,
            picker=picker,
            reviewer=reviewer,
            rescue_model=rescue_model,
        )
    verb = arguments[0] if arguments else None
    if verb is None or verb not in VERBS:
        print(unknown_verb_message(verb), file=sys.stderr)
        return 2
    paths: AppPaths | None = None
    if home is not None:
        try:
            paths = app_paths(home=home)
        except PathError as error:
            print(f"subsmith-cli: --home: {error}", file=sys.stderr)
            return 2
    paths = _prepare_verb(verb, arguments[1:], paths, verbosity)
    return _dispatch(
        verb,
        arguments[1:],
        paths=paths,
        environ=environ,
        transcriber=transcriber,
        translator_for=translator_for,
        nominator=nominator,
        runner=runner,
        onscreen=onscreen,
        fetcher=fetcher,
        registry=registry,
        labeller=labeller,
        detector=detector,
        localizer=localizer,
        picker=picker,
        reviewer=reviewer,
        rescue_model=rescue_model,
    )


__all__ = ["main"]


if __name__ == "__main__":  # pragma: no cover - the console script is the entry point
    raise SystemExit(main())
