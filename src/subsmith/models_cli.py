"""`subsmith-cli models`: what is downloaded on this machine, and downloading the rest.

The app calls the same functions when a user chooses an engine that needs model weights, so
a user never fetches anything by hand. This command exists for a headless run, for CI, and
for the `scripts/fetch_models.sh` wrapper in a checkout; all three go through one
implementation of the manifest, the checksums and the platform path (OS10.7).

`dir` prints the directory a fetch would install into, which is `AppPaths.models`, the same
expression the app reads from.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from subsmith.models import (
    ModelError,
    fetch_whisper,
    install,
    ocr_files,
    ocr_languages,
    ocr_status,
    prefer_server,
    whisper_status,
)
from subsmith.paths import app_paths, configure_model_cache


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="subsmith-cli models",
        description="Show and fetch the model weights the app runs on.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    directory = commands.add_parser("dir", help="print the directory a fetch installs into")
    directory.add_argument("--models-dir", type=Path, default=None)

    status = commands.add_parser("status", help="what is installed, without downloading")
    status.add_argument("--lang", default=None, help="one source language tag (ko, en)")
    status.add_argument("--whisper", default=None, help="a whisper model name, e.g. small")
    status.add_argument("--models-dir", type=Path, default=None)
    status.add_argument("--manifest", type=Path, default=None, help=argparse.SUPPRESS)
    status.add_argument("--verify", action="store_true", help="hash every installed file")
    _server_choice(status)

    fetch = commands.add_parser("fetch", help="download and verify what is missing")
    fetch.add_argument("--lang", default=None, help="one source language tag (ko, en)")
    fetch.add_argument("--whisper", default=None, help="a whisper model name, e.g. small")
    fetch.add_argument("--models-dir", type=Path, default=None)
    fetch.add_argument("--manifest", type=Path, default=None, help=argparse.SUPPRESS)
    fetch.add_argument("--force", action="store_true", help="replace a file that does not match")
    _server_choice(fetch)
    return parser


def _server_choice(parser: argparse.ArgumentParser) -> None:
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument(
        "--server",
        dest="server",
        action="store_true",
        default=None,
        help="take the larger detection model even without an accelerator",
    )
    variants.add_argument(
        "--mobile",
        dest="server",
        action="store_false",
        help="take the smaller detection model",
    )


def _directory(argument: Path | None) -> Path:
    return argument if argument is not None else app_paths().models


def _print_progress(filename: str, done: int, total: int) -> None:
    print(f"downloading {filename}: {done}/{total} bytes", file=sys.stderr)


def _fetch(arguments: argparse.Namespace) -> int:
    directory = _directory(arguments.models_dir)
    server = prefer_server() if arguments.server is None else arguments.server
    languages = (arguments.lang,) if arguments.lang else ocr_languages()
    for language in languages:
        print(f"{language}: {directory}")
        files = ocr_files(language, directory, server=server, manifest=arguments.manifest)
        pending = [spec for spec in files.specs if not spec.matches(directory / spec.filename)]
        if pending:
            install(
                pending,
                directory,
                progress=_print_progress,
                force=arguments.force,
            )
        for spec in files.specs:
            state = "installed" if spec in pending else "cached"
            print(f"{state} {spec.filename}")
    if arguments.whisper:
        location = fetch_whisper(arguments.whisper)
        print(f"whisper {arguments.whisper}: {location}")
    print(f"models are verified in {directory}")
    return 0


def _status(arguments: argparse.Namespace) -> int:
    directory = _directory(arguments.models_dir)
    languages = (arguments.lang,) if arguments.lang else ocr_languages()
    for language in languages:
        print(f"{language}: {directory}")
        for status in ocr_status(
            language,
            directory=directory,
            server=arguments.server,
            manifest=arguments.manifest,
            verify=arguments.verify,
        ):
            if not status.present:
                state = "missing"
            elif arguments.verify:
                state = "verified" if status.verified else "corrupt"
            else:
                state = "installed"
            print(f"  {state:9} {status.filename} ({status.size} bytes)")
    if arguments.whisper:
        location = whisper_status(arguments.whisper)
        state = f"installed at {location}" if location is not None else "missing"
        print(f"whisper {arguments.whisper}: {state}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run one models subcommand; a refusal is exit 1, a bad invocation exit 2."""
    arguments = _parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    configure_model_cache(app_paths())
    if arguments.command == "dir":
        print(_directory(arguments.models_dir))
        return 0
    try:
        if arguments.command == "status":
            return _status(arguments)
        return _fetch(arguments)
    except ModelError as error:
        print(f"models: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
