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
from subsmith.cli.commands import COMMANDS, GLOBAL_OPTIONS, missing_verb_message
from subsmith.languages.profile import LanguageProfile
from subsmith.languages.profiles import REGISTRY, LanguageRegistry
from subsmith.model_lock import Fetcher
from subsmith.onscreen.run import OnscreenStage
from subsmith.paths import AppPaths, PathError, app_paths
from subsmith.pipeline.ingest import Runner
from subsmith.pipeline.protocols import LanguageDetector, TermNominator, Transcriber, Translator

TranslatorFactory = Callable[[LanguageProfile], Translator]


def _strip_global_flags(arguments: Sequence[str]) -> tuple[list[str], str | None]:
    """Take the global flags before the verb, as the option table specifies."""
    remaining = list(arguments)
    home: str | None = None
    by_flag = {option.flag: option for option in GLOBAL_OPTIONS}
    index = 0
    while index < len(remaining):
        argument = remaining[index]
        option = by_flag.get(argument)
        if option is not None:
            if option.terminal:
                break
            if option.takes_value:
                if index + 1 >= len(remaining):
                    raise ValueError(f"{option.flag} requires a directory")
                if option.flag == "--home":
                    home = remaining[index + 1]
                index += 2
                continue
            index += 1
            continue
        inline = next(
            (
                item
                for item in GLOBAL_OPTIONS
                if item.takes_value and argument.startswith(item.flag + "=")
            ),
            None,
        )
        if inline is not None:
            if inline.flag == "--home":
                home = argument.split("=", 1)[1]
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
    command = next((item for item in COMMANDS if verb == [item.name]), None)
    if command is None:
        print(missing_verb_message(), file=sys.stderr)
        return 2
    module = command.loader()
    seams: dict[str, object] = {
        "paths": layout,
        "environ": environ,
        "transcriber": transcriber,
        "translator_for": translator_for,
        "nominator": nominator,
        "runner": runner,
        "onscreen": onscreen,
        "fetcher": fetcher,
        "registry": registry,
        "detector": detector,
    }
    handler: Callable[..., int] = module.main
    return handler(arguments[1:], **{name: seams[name] for name in command.seams})


__all__ = ["main"]


if __name__ == "__main__":  # pragma: no cover - the console script is the entry point
    raise SystemExit(main())
