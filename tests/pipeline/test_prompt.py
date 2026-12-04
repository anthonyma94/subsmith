"""The translation prompt is composed in one place, in one fixed order.

The profiles here are built inline with marker text, so these tests check composition,
not the wording of a shipped language file. A profile may be rewritten without touching
this file; a change to the order, the optional sections or the refusal rules still fails.
"""

from __future__ import annotations

import pytest

from subsmith.languages.profile import Codes, CueSettings, LanguageProfile, PromptRules, load_pair
from subsmith.languages.tags import Tag
from subsmith.pipeline.prompt import BASE_RULES, PromptError, compose_prompt

CUE = CueSettings(
    max_chars_per_line=40,
    max_cps=20.0,
    min_duration_ms=900,
    max_duration_ms=8000,
)

SOURCE_MARK = "SOURCE_MARK"
TARGET_MARK = "TARGET_MARK"


def profile(
    tag: str, name: str, *, source_rules: str = "", target_rules: str = ""
) -> LanguageProfile:
    return LanguageProfile(
        tag=Tag(tag),
        name=name,
        prompt=PromptRules(source_rules=source_rules, target_rules=target_rules),
        cue=CUE,
        codes=Codes(),
    )


def source(source_rules: str = SOURCE_MARK) -> LanguageProfile:
    return profile("aa", "Source", source_rules=source_rules)


def target(target_rules: str = TARGET_MARK) -> LanguageProfile:
    return profile("bb", "Target", target_rules=target_rules)


def test_sections_appear_in_the_design_order() -> None:
    prompt = compose_prompt(
        source(),
        target(),
        context="SCENE",
        glossary=(("term", "rendering"),),
        previous_lines=("PREVIOUS",),
    )

    headings = [
        "## Base rules",
        "## Source language",
        "## Target language",
        "## Scene context",
        "## Glossary",
        "## Previous lines",
    ]
    positions = [prompt.index(heading) for heading in headings]

    assert positions == sorted(positions)


def test_each_profile_fragment_appears_under_its_language() -> None:
    prompt = compose_prompt(source(), target())

    assert SOURCE_MARK in prompt
    assert TARGET_MARK in prompt
    assert "Source [aa]" in prompt
    assert "Target [bb]" in prompt


def test_optional_sections_are_omitted_when_empty() -> None:
    prompt = compose_prompt(source(), target())

    assert "## Scene context" not in prompt
    assert "## Glossary" not in prompt
    assert "## Previous lines" not in prompt
    assert prompt == compose_prompt(source(), target())
    assert prompt.endswith("\n")


def test_a_glossary_row_without_a_rendering_is_context_only() -> None:
    prompt = compose_prompt(source(), target(), glossary=(("term", "rendering"), ("other", "")))

    assert "term = rendering" in prompt
    assert "other" not in prompt


def test_the_prompt_states_the_json_contract() -> None:
    lowered = compose_prompt(source(), target()).lower()

    assert "json" in lowered
    assert "id" in lowered


@pytest.mark.parametrize(
    ("previous_lines", "match"),
    [
        (("one", "two", "three", "four"), "three"),
        (("one", "  "), "previous"),
    ],
)
def test_invalid_previous_lines_are_refused(previous_lines: tuple[str, ...], match: str) -> None:
    with pytest.raises(PromptError, match=match):
        compose_prompt(source(), target(), previous_lines=previous_lines)


@pytest.mark.parametrize("role", ["source", "target"])
def test_a_profile_without_the_fragment_for_its_role_is_refused(role: str) -> None:
    with pytest.raises(PromptError, match=f"{role}_rules"):
        if role == "source":
            compose_prompt(source(source_rules=""), target())
        else:
            compose_prompt(source(), target(target_rules=""))


def test_the_shipped_pair_composes_a_complete_prompt() -> None:
    pair = load_pair("ko", "en")

    prompt = compose_prompt(pair.source, pair.target)

    assert "## Base rules" in prompt
    assert "## Source language" in prompt
    assert "## Target language" in prompt
    assert BASE_RULES in prompt
