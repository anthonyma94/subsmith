"""The translation prompt is composed in one place, in one fixed order.

Design, "Languages as data": base rules, source fragment, target fragment, context,
glossary, previous lines. The English no-em-dash rule lives in `en.toml`, so it must
appear through the target fragment and nowhere in the base rules.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from subsmith.languages.profile import CueSettings, LanguageProfile, load_pair
from subsmith.pipeline.prompt import BASE_RULES, PromptError, compose_prompt

CONTEXT = "A 2024 Korean variety show. The cast are long-time friends."
GLOSSARY = (("김치", "kimchi"), ("선배", "sunbae"))
PREVIOUS = ("You came early today.", "What is going on?")


def ko() -> LanguageProfile:
    return load_pair("ko", "en").source


def en() -> LanguageProfile:
    return load_pair("ko", "en").target


def test_sections_appear_in_the_design_order() -> None:
    prompt = compose_prompt(ko(), en(), context=CONTEXT, glossary=GLOSSARY, previous_lines=PREVIOUS)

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
    assert prompt.index("romanized") < prompt.index(CONTEXT)
    assert prompt.index(CONTEXT) < prompt.index("kimchi")
    assert prompt.index("kimchi") < prompt.index(PREVIOUS[0])


def test_context_and_glossary_are_visible_in_the_composed_prompt() -> None:
    prompt = compose_prompt(ko(), en(), context=CONTEXT, glossary=GLOSSARY, previous_lines=PREVIOUS)

    assert CONTEXT in prompt
    assert "- 김치 = kimchi" in prompt
    assert "- 선배 = sunbae" in prompt
    assert "You came early today." in prompt
    assert "What is going on?" in prompt


def test_base_rules_carry_the_ids_and_no_summary_contract() -> None:
    lowered = BASE_RULES.lower()

    assert "json" in lowered
    assert "id" in lowered
    assert "renumber" in lowered
    assert "timestamp" in lowered
    assert "summar" in lowered


def test_the_no_em_dash_rule_comes_from_the_english_file() -> None:
    prompt = compose_prompt(ko(), en(), context=CONTEXT)

    assert "em-dash" in prompt
    assert "em-dash" not in BASE_RULES.lower()
    assert "em-dash" not in ko().prompt.source_rules.lower()


def test_a_non_english_target_does_not_gain_the_english_rule(tmp_path: Path) -> None:
    pair = load_pair("ko", "en")
    other_target = pair.target.model_copy(
        update={
            "tag": "fr",
            "name": "French",
            "prompt": pair.target.prompt.model_copy(
                update={"target_rules": "Write natural spoken French."}
            ),
        }
    )

    prompt = compose_prompt(pair.source, other_target)

    assert "em-dash" not in prompt.lower()
    assert "natural spoken French." in prompt


def test_empty_context_glossary_and_previous_lines_add_no_empty_sections() -> None:
    prompt = compose_prompt(ko(), en())

    assert "## Scene context" not in prompt
    assert "## Glossary" not in prompt
    assert "## Previous lines" not in prompt
    assert prompt == compose_prompt(ko(), en())
    assert prompt.endswith("\n")


def test_a_glossary_row_without_a_rendering_is_context_only() -> None:
    prompt = compose_prompt(ko(), en(), glossary=(("김치", "kimchi"), ("한강", "")))

    assert "- 김치 = kimchi" in prompt
    assert "한강" not in prompt


def test_more_than_three_previous_lines_is_refused() -> None:
    with pytest.raises(PromptError, match="three"):
        compose_prompt(ko(), en(), previous_lines=("one", "two", "three", "four"))


def test_a_blank_previous_line_is_refused() -> None:
    with pytest.raises(PromptError, match="previous"):
        compose_prompt(ko(), en(), previous_lines=("one", "  "))


def test_a_source_profile_without_source_rules_is_refused() -> None:
    profile = ko().model_copy(
        update={"prompt": ko().prompt.model_copy(update={"source_rules": ""})}
    )

    with pytest.raises(PromptError, match="source_rules"):
        compose_prompt(profile, en())


def test_a_target_profile_without_target_rules_is_refused() -> None:
    profile = en().model_copy(
        update={"prompt": en().prompt.model_copy(update={"target_rules": ""})}
    )

    with pytest.raises(PromptError, match="target_rules"):
        compose_prompt(ko(), profile)


def test_the_composed_prompt_names_the_pair_and_keeps_data_order() -> None:
    prompt = compose_prompt(ko(), en())

    assert "Korean [ko]" in prompt
    assert "English [en]" in prompt
    assert prompt.count("## Base rules") == 1


def test_cue_settings_are_part_of_the_profile() -> None:
    profile = ko()

    assert isinstance(profile.cue, CueSettings)
    assert profile.cue.max_chars_per_line == 42
