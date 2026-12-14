"""The translation prompt, composed in one place and in one order.

The order is base rules, source fragment, target fragment, context, glossary, previous
lines. The base rules are language-independent; every language rule comes from the
profiles, including English's no-em-dash rule, which lives in `profiles/en.py`.

An empty optional section is omitted rather than rendered as a blank heading, so a run
with no context does not spend prompt space on "Scene context: (none)".
"""

from __future__ import annotations

from collections.abc import Sequence

from subsmith.languages.profile import LanguageProfile

# The rolling context the translation prompt carries: the previous three finished lines.
# Three is the window that keeps a continuing exchange's pronouns and names coherent
# without spending prompt space on dialogue the target line has already moved past.
PREVIOUS_LINE_LIMIT = 3

BASE_RULES = """\
You translate subtitle lines. Answer with one JSON object and nothing else.
Keys are the ids of the source lines exactly as given. Do not renumber them, do not add
or drop an id, and do not merge or split lines.
Values are the translated text only: no timestamps, no speaker labels, no commentary.
Translate what is said. Do not summarise, explain or add anything that is not in the source.
"""


class PromptError(ValueError):
    """The profiles or the optional blocks cannot produce a usable prompt."""


def _glossary_lines(glossary: Sequence[tuple[str, str]]) -> list[str]:
    lines: list[str] = []
    for entry in glossary:
        if not isinstance(entry, tuple | list) or len(entry) != 2:
            raise PromptError("glossary entries must be (term, rendering) pairs")
        term, rendering = entry
        if not isinstance(term, str) or not isinstance(rendering, str):
            raise PromptError("glossary entries must be (str, str) pairs")
        term = term.strip()
        if not term:
            raise PromptError("a glossary entry has no source term")
        rendering = rendering.strip()
        if not rendering:
            # A candidate with no agreed rendering is context only (glossary), so it is
            # not a hard instruction to the model.
            continue
        lines.append(f"- {term} = {rendering}")
    return lines


def _previous_lines(lines: Sequence[str]) -> list[str]:
    if len(lines) > PREVIOUS_LINE_LIMIT:
        raise PromptError(f"previous_lines carries {len(lines)} lines; at most three are allowed")
    rendered: list[str] = []
    for line in lines:
        if not isinstance(line, str) or not line.strip():
            raise PromptError("previous lines must be non-blank strings")
        rendered.append(f"- {line.strip()}")
    return rendered


def compose_prompt(
    source: LanguageProfile,
    target: LanguageProfile,
    *,
    context: str = "",
    glossary: Sequence[tuple[str, str]] = (),
    previous_lines: Sequence[str] = (),
) -> str:
    """Compose the translation prompt for one request.

    Order is fixed: base rules, source fragment, target fragment, scene context,
    glossary, previous lines. A profile that lacks the fragment its role needs is
    refused here as well as in `load_pair`, so a hand-built profile cannot drop a rule.
    """
    if not source.prompt.source_rules.strip():
        raise PromptError(f"{source.tag} has no prompt.source_rules for a source profile")
    if not target.prompt.target_rules.strip():
        raise PromptError(f"{target.tag} has no prompt.target_rules for a target profile")

    source_heading = f"## Source language: {source.name} [{source.display}]"
    target_heading = f"## Target language: {target.name} [{target.display}]"
    blocks = [
        "## Base rules\n"
        f"You are translating subtitles from {source.name} [{source.display}] into"
        f" {target.name} [{target.display}].\n"
        f"{BASE_RULES.strip()}",
        f"{source_heading}\n{source.prompt.source_rules.strip()}",
        f"{target_heading}\n{target.prompt.target_rules.strip()}",
    ]

    if context.strip():
        blocks.append(f"## Scene context\n{context.strip()}")

    glossary_lines = _glossary_lines(glossary)
    if glossary_lines:
        blocks.append(
            "## Glossary\n"
            "Each entry is a stem. The source and target language rules above decide how "
            "it appears in a line, including inflection, address forms and particles.\n"
            + "\n".join(glossary_lines)
        )

    previous = _previous_lines(previous_lines)
    if previous:
        blocks.append(
            "## Previous lines\n"
            "These are already translated. Match their tone and do not translate them again.\n"
            + "\n".join(previous)
        )

    return "\n\n".join(blocks) + "\n"


__all__ = ["BASE_RULES", "PREVIOUS_LINE_LIMIT", "PromptError", "compose_prompt"]
