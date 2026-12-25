"""`subsmith-cli languages`: the languages this build can subtitle into and from.

Every shipped profile carries both prompt fragments and can be a source or a target, so
the command lists the shipped languages with their tags and names. A tag argument filters
the list to one language, and an unknown tag exits 2 with the tag in the message.
"""

import argparse
import json
import sys
from collections.abc import Sequence

from subsmith.languages import ProfileError
from subsmith.languages.profile import LanguageProfile
from subsmith.languages.profiles import REGISTRY, LanguageRegistry


class LanguagesError(Exception):
    """The language named on the command line is not shipped."""


def shipped_languages(registry: LanguageRegistry, tag: str | None = None) -> list[LanguageProfile]:
    """The shipped profiles, optionally filtered to the one tag."""
    if tag is None:
        return list(registry.profiles.values())
    try:
        return [registry.profile(tag)]
    except ProfileError as error:
        raise LanguagesError(str(error)) from error


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="subsmith-cli languages",
        description="List the shipped subtitle languages.",
    )
    parser.add_argument("tag", nargs="?", help="only this shipped language tag")
    parser.add_argument("--json", action="store_true", help="print one JSON object per language")
    return parser


def main(argv: Sequence[str] | None = None, *, registry: LanguageRegistry = REGISTRY) -> int:
    """List shipped languages, or refuse an unusable tag with exit 2."""
    try:
        options = _parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    except SystemExit as exit_request:  # argparse already printed the usage problem
        return int(exit_request.code or 0)
    try:
        languages = shipped_languages(registry, options.tag)
    except LanguagesError as error:
        print(f"subsmith-cli: {error}", file=sys.stderr)
        return 2
    for language in languages:
        if options.json:
            print(json.dumps({"tag": str(language.tag), "name": language.name}))
        else:
            print(f"{language.tag}  {language.name}")
    return 0


__all__ = ["LanguagesError", "main", "shipped_languages"]
