"""`subsmith-cli models`: install the weights this machine needs, and report what is there.

`install` is the one command a person runs. In a checkout it resolves `models.toml` into
`models.lock` first, so the pins and the bytes a run reads come from the same resolution; in
an installed app there is no source, so it installs from the lock the wheel carries. A user
never fetches by hand: the app calls the same code when it needs a model.

Which recognisers a language may use is the language profile's statement, so `--lang` reads
the profile rather than a list here. `dir` prints the directory an install would write to,
which is `AppPaths.models`, the same expression the app reads from.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from subsmith.cuda_runtime import install_cuda_runtime, nvidia_card_present
from subsmith.languages import REGISTRY, LanguageProfile, ProfileError
from subsmith.model_lock import (
    Fetcher,
    build_lock,
    detector_ids,
    load_source,
    referenced_models,
    write_lock,
)
from subsmith.models import (
    LOCK_FILENAME,
    ModelError,
    fetch_whisper,
    install,
    lock_path,
    ocr_files,
    ocr_status,
    prefer_server,
    source_path,
    whisper_status,
)
from subsmith.paths import AppPaths, app_paths, configure_model_cache


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="subsmith-cli models",
        description="Install the model weights the app runs on, and show what is installed.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    directory = commands.add_parser("dir", help="print the directory an install writes to")
    directory.add_argument("--models-dir", type=Path, default=None)

    status = commands.add_parser("status", help="what is installed, without downloading")
    status.add_argument("--lang", default=None, help="one source language tag")
    status.add_argument("--whisper", default=None, help="a whisper model name, e.g. small")
    status.add_argument("--models-dir", type=Path, default=None)
    status.add_argument("--lock", type=Path, default=None, help=argparse.SUPPRESS)
    status.add_argument("--verify", action="store_true", help="hash every installed file")
    _server_choice(status)

    installed = commands.add_parser(
        "install", help="generate the lock and download what is missing"
    )
    installed.add_argument("--lang", default=None, help="one source language tag")
    installed.add_argument("--whisper", default=None, help="a whisper model name, e.g. small")
    installed.add_argument("--models-dir", type=Path, default=None)
    installed.add_argument("--source", type=Path, default=None, help=argparse.SUPPRESS)
    installed.add_argument("--lock", type=Path, default=None, help=argparse.SUPPRESS)
    installed.add_argument(
        "--force", action="store_true", help="replace a file that does not match"
    )
    installed.add_argument(
        "--cuda",
        action="store_true",
        help="provision the pinned CUDA 12 runtime (cuBLAS and cuDNN 9) for this platform",
    )
    _server_choice(installed)
    return parser


def _server_choice(parser: argparse.ArgumentParser) -> None:
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument(
        "--server",
        dest="server",
        action="store_true",
        default=None,
        help="take the server sized models even without an accelerator",
    )
    variants.add_argument(
        "--mobile",
        dest="server",
        action="store_false",
        help="take the mobile sized models",
    )


def _directory(argument: Path | None, paths: AppPaths) -> Path:
    return argument if argument is not None else paths.models


def _profiles(language: str | None) -> tuple[LanguageProfile, ...]:
    """The profiles a command covers: one tag, or every shipped language with a recogniser."""
    if language is not None:
        try:
            return (REGISTRY.profile(language),)
        except ProfileError as error:
            raise ModelError(str(error)) from error
    return tuple(profile for profile in REGISTRY.profiles.values() if profile.onscreen.recognisers)


def _server_choice_for_machine(choice: bool | None) -> bool:
    """The recogniser variant for an install or status when no `--server/--mobile` was given.

    A machine with an NVIDIA card takes the server build even when the default CPU
    onnxruntime package is still installed and lists no accelerator; otherwise an
    accelerator provider is enough. The explicit flags always win.
    """
    if choice is not None:
        return choice
    return prefer_server() or nvidia_card_present()


def _print_progress(filename: str, done: int, total: int) -> None:
    print(f"downloading {filename}: {done}/{total} bytes", file=sys.stderr)


def _check_references(source: Path, models: Sequence[str], detectors: Sequence[str]) -> None:
    """Refuse a source and a profile set that disagree, before the lock is written."""
    profiles = {
        str(profile.tag): profile.onscreen.recognisers
        for profile in REGISTRY.profiles.values()
        if profile.onscreen.recognisers
    }
    named = referenced_models(profiles, detectors)
    pinned = set(models)
    missing = sorted(named - pinned)
    unused = sorted(pinned - named)
    if missing:
        raise ModelError(f"{source} does not pin {', '.join(missing)}, named by a profile")
    if unused:
        raise ModelError(f"{source} pins {', '.join(unused)}, which nothing uses")


def _install_cuda(paths: AppPaths, *, force: bool) -> None:
    """Provision this platform's pinned CUDA runtime and report the verified files."""
    reported: dict[str, int] = {}

    def progress(filename: str, done: int, total: int) -> None:
        decile = min(10, done * 10 // max(total, 1))
        if reported.get(filename) == decile:
            return
        reported[filename] = decile
        print(f"downloading {filename}: {min(done, total)}/{total} bytes", file=sys.stderr)

    installation = install_cuda_runtime(paths.data, progress=progress, force=force)
    print(f"cuda12: {installation.directory} ({installation.platform})")
    for line in installation.lines():
        print(line)


def _install(arguments: argparse.Namespace, fetcher: Fetcher | None, paths: AppPaths) -> int:
    directory = _directory(arguments.models_dir, paths)
    explicit = Path(arguments.lock) if arguments.lock else None
    cuda_only = arguments.cuda and arguments.lang is None and not arguments.whisper
    # Regeneration is signalled by a source being present, not by a flag being absent, so
    # the same command works in an installed app where no `models.toml` ships. An explicit
    # --lock installs from that file and skips regeneration, which is what a test does.
    if not cuda_only:
        if arguments.source:
            source: Path | None = Path(arguments.source)
        elif explicit is not None:
            source = None
        else:
            source = source_path()

        lock = explicit
        if source is not None:
            authored = load_source(source)
            _check_references(source, [model.model for model in authored], detector_ids(source))
            try:
                rows = build_lock(authored, fetcher=fetcher)
            except OSError as exc:
                raise ModelError(f"cannot resolve the pins in {source}: {exc}") from exc
            target = explicit or source.with_name(LOCK_FILENAME)
            try:
                write_lock(target, rows)
            except OSError as exc:
                raise ModelError(f"cannot write {target}: {exc}") from exc
            lock = target
            print(f"lock {target}: {len(rows)} files")
        elif lock is None:
            lock = lock_path()
            print(f"lock {lock}")

        server = _server_choice_for_machine(arguments.server)
        variant = "server" if server else "mobile"
        for profile in _profiles(arguments.lang):
            if not profile.onscreen.recognisers:
                print(f"{profile.tag}: no local recogniser")
                continue
            print(f"{profile.tag}: {directory} ({variant})")
            files = ocr_files(
                profile.onscreen.recognisers,
                directory,
                server=server,
                lock=lock,
            )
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
    if arguments.cuda:
        _install_cuda(paths, force=arguments.force)
    if not cuda_only:
        print(f"models are verified in {directory}")
    return 0


def _status(arguments: argparse.Namespace, paths: AppPaths) -> int:
    directory = _directory(arguments.models_dir, paths)
    explicit_lock = Path(arguments.lock) if arguments.lock else None
    server = _server_choice_for_machine(arguments.server)
    for profile in _profiles(arguments.lang):
        if not profile.onscreen.recognisers:
            print(f"{profile.tag}: no local recogniser")
            continue
        print(f"{profile.tag}: {directory}")
        for status in ocr_status(
            profile.onscreen.recognisers,
            directory=directory,
            server=server,
            lock=explicit_lock,
            verify=arguments.verify,
        ):
            if not status.present:
                state = "missing"
            elif not status.size_matches:
                state = "wrong size"
            elif arguments.verify:
                state = "verified" if status.verified else "corrupt"
            else:
                state = "installed"
            print(f"  {state:10} {status.filename} ({status.size} bytes)")
    if arguments.whisper:
        location = whisper_status(arguments.whisper)
        state = f"installed at {location}" if location is not None else "missing"
        print(f"whisper {arguments.whisper}: {state}")
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    fetcher: Fetcher | None = None,
    paths: AppPaths | None = None,
) -> int:
    """Run one models subcommand; a refusal is exit 1, a bad invocation exit 2."""
    # argparse's `--help` exits 0 through SystemExit, which existing callers rely on.
    arguments = _parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    resolved = paths if paths is not None else app_paths()
    configure_model_cache(resolved)
    if arguments.command == "dir":
        print(_directory(arguments.models_dir, resolved))
        return 0
    try:
        if arguments.command == "status":
            return _status(arguments, resolved)
        return _install(arguments, fetcher, resolved)
    except ModelError as error:
        print(f"models: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
