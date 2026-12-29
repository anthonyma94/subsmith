"""The translation prompt is composed in one place, in one fixed order.

The profiles here are built inline with marker text, so these tests check composition,
not the wording of a shipped language file. A profile may be rewritten without touching
this file; a change to the order, the optional sections or the refusal rules still fails.
"""

from pathlib import Path

import pytest

from subsmith.languages.profile import Codes, CueSettings, LanguageProfile, OnscreenOcr, PromptRules
from subsmith.languages.script import LATIN
from subsmith.languages.tags import Tag
from subsmith.pipeline.context import compose_scene_context
from subsmith.pipeline.prompt import PromptError, compose_prompt

CUE = CueSettings(
    max_chars_per_line=40,
    max_cps=20.0,
    min_duration_ms=900,
    max_duration_ms=8000,
)

SOURCE_MARK = "SOURCE_MARK"
TARGET_MARK = "TARGET_MARK"
SCENE_MARK = "SCENE_MARK"
TERM_MARK = "TERM_MARK"
RENDER_MARK = "RENDER_MARK"
DROPPED_TERM = "DROPPED_TERM"
PREVIOUS_MARK = "PREVIOUS_MARK"


def profile(
    tag: str, name: str, *, source_rules: str = "", target_rules: str = ""
) -> LanguageProfile:
    return LanguageProfile(
        tag=Tag(tag),
        name=name,
        prompt=PromptRules(source_rules=source_rules, target_rules=target_rules),
        cue=CUE,
        codes=Codes(),
        script=LATIN,
        attribution=None,
        onscreen=OnscreenOcr(recognisers=()),
    )


def source(source_rules: str = SOURCE_MARK) -> LanguageProfile:
    return profile("aa", "Source", source_rules=source_rules)


def target(target_rules: str = TARGET_MARK) -> LanguageProfile:
    return profile("bb", "Target", target_rules=target_rules)


def test_fragments_and_optional_sections_compose_in_order() -> None:
    prompt = compose_prompt(
        source(),
        target(),
        context=SCENE_MARK,
        glossary=((TERM_MARK, RENDER_MARK),),
        previous_lines=(PREVIOUS_MARK,),
    )

    positions = [
        prompt.index(mark)
        for mark in (SOURCE_MARK, TARGET_MARK, SCENE_MARK, RENDER_MARK, PREVIOUS_MARK)
    ]

    assert positions == sorted(positions)


def test_a_glossary_row_without_a_rendering_is_context_only() -> None:
    prompt = compose_prompt(
        source(), target(), glossary=((TERM_MARK, RENDER_MARK), (DROPPED_TERM, ""))
    )

    assert RENDER_MARK in prompt
    assert DROPPED_TERM not in prompt


def test_the_glossary_block_defers_to_the_language_rules_above() -> None:
    prompt = compose_prompt(source(), target(), glossary=((TERM_MARK, RENDER_MARK),))

    assert "Each entry is a stem." in prompt
    assert "source and target language rules above" in prompt
    assert prompt.index(SOURCE_MARK) < prompt.index("Each entry is a stem.")
    assert prompt.index(TARGET_MARK) < prompt.index("Each entry is a stem.")


def test_the_prompt_asks_for_one_json_object_keyed_by_the_segment_ids() -> None:
    # Translation base rules: the answer is keyed by cue id, and the prompt says so.
    prompt = compose_prompt(source(), target()).lower()

    assert "json" in prompt
    assert "id" in prompt


def test_invalid_previous_lines_are_refused() -> None:
    for previous_lines in [("one", "two", "three", "four"), ("one", "  ")]:
        with pytest.raises(PromptError):
            compose_prompt(source(), target(), previous_lines=previous_lines)


def test_a_profile_without_the_fragment_for_its_role_is_refused() -> None:
    for role, section_source, section_target in [
        ("source", source(source_rules=""), target()),
        ("target", source(), target(target_rules="")),
    ]:
        with pytest.raises(PromptError, match=f"{role}_rules"):
            compose_prompt(section_source, section_target)


def test_a_mixed_source_chunk_names_every_language_and_tags_each_line() -> None:
    from subsmith.pipeline.prompt import TAGGED_RULE

    other = profile("cc", "Other", source_rules="OTHER_MARK")
    prompt = compose_prompt([source(), other], target())

    assert "from Source [aa] and Other [cc] into Target [bb]" in prompt
    assert "## Source languages" in prompt
    assert "### Source [aa]" in prompt and SOURCE_MARK in prompt
    assert "### Other [cc]" in prompt and "OTHER_MARK" in prompt
    assert TAGGED_RULE in prompt
    assert "## Source language:" not in prompt


def test_a_single_source_profile_still_composes_the_one_language_prompt() -> None:
    prompt = compose_prompt([source()], target())
    assert "## Source language: Source [aa]" in prompt
    assert "## Source languages" not in prompt


def test_an_empty_source_list_is_refused() -> None:
    with pytest.raises(PromptError, match="at least one source profile"):
        compose_prompt([], target())


def test_the_context_block_says_user_context_outranks_file_metadata() -> None:
    """The scene-context block labels the two names as hints, not facts, beside the context."""
    context = compose_scene_context(
        Path("/videos/Interview.mkv"),
        video_title="TWICE MISAMO Interview",
        user_context="the user's own note",
    )

    prompt = compose_prompt(source(), target(), context=context)

    assert "## Scene context" in prompt
    assert "Video file name: Interview" in prompt
    assert "Stored video title: TWICE MISAMO Interview" in prompt
    assert "User scene context: the user's own note" in prompt
    assert "metadata hints" in prompt
    assert "generic or uninformative" in prompt
    assert "ignore it when it says nothing" in prompt
    assert "outranks" in prompt
