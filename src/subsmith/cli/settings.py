"""`subsmith-cli settings`: write the default file, validate it, and show what loads.

`show` masks every secret by `SecretStr` and prints a TOML rendering of the resolved
values; `--reveal` asks for the value. `check` and `show` both go through one loader, so a
refusal names the key and the line the same way for either.
"""

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from subsmith.cli import log
from subsmith.paths import AppPaths
from subsmith.settings import (
    BARE_KEY,
    MASK,
    Settings,
    SettingsError,
    load_settings,
    settings_warnings,
    write_default,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="subsmith-cli settings",
        description="Write, validate and print subsmith's settings file.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="write a commented default settings.toml")
    commands.add_parser("check", help="validate settings.toml and name a bad key")
    show = commands.add_parser("show", help="print the resolved values with secrets masked")
    show.add_argument(
        "--reveal",
        action="store_true",
        help="print secret values instead of masking them",
    )
    return parser


def render(settings: Settings, *, reveal: bool) -> str:
    """A TOML rendering of the resolved values, secrets masked unless revealed."""
    dumped: dict[str, Any] = settings.model_dump()
    return "\n".join(_render_table((), dumped, reveal))


def _render_table(prefix: tuple[str, ...], data: dict[str, Any], reveal: bool) -> list[str]:
    if not data:
        return []
    scalars: list[tuple[str, Any]] = []
    tables: list[tuple[str, dict[str, Any]]] = []
    for key, value in data.items():
        if isinstance(value, dict):
            tables.append((key, value))
        elif value is not None:
            scalars.append((key, value))
    lines: list[str] = []
    if prefix:
        lines.append(f"[{'.'.join(_quote_key(part) for part in prefix)}]")
    for key, value in scalars:
        lines.append(f"{_quote_key(key)} = {_toml_value(value, reveal)}")
    for key, child in tables:
        rendered = _render_table((*prefix, key), child, reveal)
        if not rendered:
            continue
        if lines:
            lines.append("")
        lines.extend(rendered)
    return lines


def _quote_key(key: str) -> str:
    return key if BARE_KEY.match(key) else json.dumps(key)


def _toml_value(value: Any, reveal: bool) -> str:
    if isinstance(value, SecretStr):
        return _toml_value(value.get_secret_value() if reveal else MASK, reveal)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item, reveal) for item in value) + "]"
    return json.dumps(str(value), ensure_ascii=False)


def main(
    argv: Sequence[str] | None = None,
    *,
    paths: AppPaths,
    environ: Mapping[str, str] | None = None,
    read_text: Callable[[Path], str] | None = None,
) -> int:
    """Run one settings subcommand; a file or value the loader refuses is exit 2."""
    try:
        arguments = _parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    except SystemExit as exit_request:  # argparse already printed the help or usage problem
        return int(exit_request.code or 0)
    try:
        if arguments.command == "init":
            target = write_default(paths)
            print(f"wrote {target}")
            return 0
        settings = load_settings(paths.settings, environ=environ, read_text=read_text)
        if arguments.command == "show":
            print(render(settings, reveal=bool(arguments.reveal)))
        else:
            if not log.is_quiet():
                for warning in settings_warnings(settings):
                    print(f"subsmith-cli: warning: {warning}", file=sys.stderr)
            print(f"{paths.settings}: ok")
        return 0
    except SettingsError as error:
        print(f"subsmith-cli: {error}", file=sys.stderr)
        return 2


__all__ = ["main", "render"]

if __name__ == "__main__":  # pragma: no cover - the console script is the entry point
    from subsmith.paths import app_paths

    raise SystemExit(main(paths=app_paths()))
