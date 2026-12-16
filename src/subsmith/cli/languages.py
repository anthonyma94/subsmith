"""`subsmith-cli languages`: the source-target pairs this build can run.

A pair is runnable when the source profile supplies `prompt.source_rules` and the target
supplies `prompt.target_rules`, which is the same pair check a run performs before it
starts. Naming a target filters the list to pairs into that target; a tag with no shipped
profile, or a profile that cannot be a target, exits 2 with the tag in the message.
"""

import argparse
import json
import sys
from collections.abc import Sequence

from subsmith.languages import LanguagePair, ProfileError, require_role_fragments
from subsmith.languages.profile import LanguageProfile
from subsmith.languages.profiles import REGISTRY, LanguageRegistry


class LanguagesError(Exception):
    """The target named on the command line cannot be used as a target."""


def runnable_pairs(
    registry: LanguageRegistry, target_tag: str | None = None
) -> list[tuple[LanguageProfile, LanguageProfile]]:
    """Every source-target pair the registry can run, optionally filtered by target."""
    profiles = list(registry.profiles.values())
    target: LanguageProfile | None = None
    if target_tag is not None:
        try:
            target = registry.profile(target_tag)
        except ProfileError as error:
            raise LanguagesError(str(error)) from error
        if not target.prompt.target_rules.strip():
            raise LanguagesError(
                f"{target.tag} has no prompt.target_rules, so it cannot be the target"
            )
    pairs: list[tuple[LanguageProfile, LanguageProfile]] = []
    for source in profiles:
        candidates = [target] if target is not None else profiles
        for candidate in candidates:
            try:
                require_role_fragments(LanguagePair(source=source, target=candidate))
            except ProfileError:
                continue
            pairs.append((source, candidate))
    return pairs


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="subsmith-cli languages",
        description="List the source-target language pairs this build can run.",
    )
    parser.add_argument("target", nargs="?", help="only pairs into this target language tag")
    parser.add_argument("--json", action="store_true", help="print one JSON object per pair")
    return parser


def main(argv: Sequence[str] | None = None, *, registry: LanguageRegistry = REGISTRY) -> int:
    """List runnable pairs, or refuse an unusable target with exit 2."""
    try:
        options = _parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    except SystemExit as exit_request:  # argparse already printed the usage problem
        return int(exit_request.code or 0)
    try:
        pairs = runnable_pairs(registry, options.target)
    except LanguagesError as error:
        print(f"subsmith-cli: {error}", file=sys.stderr)
        return 2
    for source, target in pairs:
        if options.json:
            print(json.dumps({"source": str(source.tag), "target": str(target.tag)}))
        else:
            print(f"{source.tag} -> {target.tag}")
    return 0


__all__ = ["LanguagesError", "main", "runnable_pairs"]
