"""The CLI's verb table and its global options.

The dispatcher and the shell completion both read this one list, so a verb or a flag
cannot exist in one and be missing from the other. Each verb's own flags come from the
same argparse parser the verb parses its command line with. The loaders keep each verb's
imports inside a function so a settings or models command does not load the pipeline's
heavy modules, while keeping each `import` statement statically visible to a frozen build.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType


@dataclass(frozen=True, slots=True)
class GlobalOption:
    """A flag accepted before the verb."""

    flag: str
    summary: str
    takes_value: bool = False
    takes_path: bool = False
    terminal: bool = False


@dataclass(frozen=True, slots=True)
class Command:
    """One CLI verb: its name, one-line summary, module loader, and the seams it accepts."""

    name: str
    summary: str
    loader: Callable[[], ModuleType]
    seams: tuple[str, ...] = ()
    parser: str = "_parser"


def _load_run() -> ModuleType:
    import subsmith.cli.run as module

    return module


def _load_watch() -> ModuleType:
    import subsmith.cli.watch as module

    return module


def _load_settings() -> ModuleType:
    import subsmith.cli.settings as module

    return module


def _load_models() -> ModuleType:
    import subsmith.models_cli as module

    return module


def _load_languages() -> ModuleType:
    import subsmith.cli.languages as module

    return module


def _load_probe() -> ModuleType:
    import subsmith.cli.probe as module

    return module


def _load_inspect() -> ModuleType:
    import subsmith.cli.inspect as module

    return module


def _load_status() -> ModuleType:
    import subsmith.cli.status as module

    return module


def _load_completion() -> ModuleType:
    import subsmith.cli.completion as module

    return module


GLOBAL_OPTIONS: tuple[GlobalOption, ...] = (
    GlobalOption(
        "--home",
        "move config, data and state under one directory",
        takes_value=True,
        takes_path=True,
    ),
    GlobalOption("--verbose", "widen the log"),
    GlobalOption("--version", "print the version and exit", terminal=True),
)

COMMANDS: tuple[Command, ...] = (
    Command(
        "run",
        "turn one or more videos or a job file into deliverables",
        _load_run,
        seams=(
            "paths",
            "environ",
            "transcriber",
            "translator_for",
            "nominator",
            "runner",
            "onscreen",
            "registry",
            "detector",
        ),
    ),
    Command(
        "watch",
        "watch the configured globs and subtitle new videos",
        _load_watch,
        seams=("paths", "environ", "registry"),
    ),
    Command(
        "settings",
        "write, validate and print the settings file",
        _load_settings,
        seams=("paths", "environ"),
    ),
    Command(
        "models",
        "install the model weights and show what is installed",
        _load_models,
        seams=("fetcher", "paths"),
    ),
    Command(
        "languages",
        "list the source-target pairs this build can run",
        _load_languages,
        seams=("registry",),
    ),
    Command(
        "probe",
        "print a video's streams and skip verdict without a job",
        _load_probe,
        seams=("paths", "environ", "runner", "registry"),
    ),
    Command(
        "inspect",
        "report a job directory's artifacts and QA fields",
        _load_inspect,
    ),
    Command(
        "status",
        "report whether every watch root reconciled recently enough",
        _load_status,
        seams=("paths", "environ"),
    ),
    Command(
        "completion",
        "print a completion script for bash, zsh or fish",
        _load_completion,
    ),
)


def command_parser(command: Command) -> argparse.ArgumentParser:
    """The verb's own argparse parser, the single definition of its flags and subcommands."""
    builder = getattr(command.loader(), command.parser)
    parser: argparse.ArgumentParser = builder()
    return parser


def verb_names() -> list[str]:
    """The verb names in table order, for the missing-verb message and the completion."""
    return [command.name for command in COMMANDS]


def missing_verb_message() -> str:
    """The stderr line when the command line names no verb."""
    names = verb_names()
    return "subsmith-cli: name a verb: " + ", ".join(names[:-1]) + " or " + names[-1]


__all__ = [
    "COMMANDS",
    "GLOBAL_OPTIONS",
    "Command",
    "GlobalOption",
    "command_parser",
    "missing_verb_message",
    "verb_names",
]
