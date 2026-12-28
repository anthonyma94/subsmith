"""The rescue tool: the bounded orchestrator loop over flagged and unfixed lines."""

from __future__ import annotations

from typing import Any

import pytest

from subsmith.pipeline.audit import AuditFlag
from subsmith.pipeline.rescue import (
    ACTION_ACCEPT,
    ACTION_GIVE_UP,
    ACTION_LISTEN,
    ACTION_TRANSLATE,
    FIX_RESCUED,
    RESCUE_MAX_STEPS,
    RescueAction,
    RescueError,
    RescueRequest,
    rescuable,
    rescue_lines,
)
from tests.fakes import GOLDEN_SEGMENTS, FakeRescueModel, FakeRescueTools

LINE = GOLDEN_SEGMENTS[1]
TEXTS = {1: "You really came early today.", 2: "Is something going on?", 3: "I could not sleep."}


class ScriptedModel:
    """A model that answers one action per call from a per-call script and records asks."""

    def __init__(self, actions: list[Any]) -> None:
        self.actions = actions
        self.requests: list[RescueRequest] = []

    def act(self, request: RescueRequest) -> RescueAction:
        self.requests.append(request)
        if not self.actions:
            return RescueAction(kind=ACTION_GIVE_UP)
        action = self.actions.pop(0)
        if isinstance(action, Exception):
            raise action
        return action


def test_only_unfixed_meaning_and_uncovered_flags_are_rescuable() -> None:
    flags = (
        AuditFlag(2, "meaning", "wrong name"),
        AuditFlag(3, "uncovered", "no text"),
        AuditFlag(1, "language", "label wrong", FIX_RESCUED),
        AuditFlag(1, "meaning", "already fixed", "translated"),
        AuditFlag(9, "invented", "cue over nothing"),
    )

    assert [flag.line_id for flag in rescuable(flags)] == [2, 3]


def test_a_listen_then_translate_then_accept_replaces_the_line() -> None:
    model = ScriptedModel(
        [
            RescueAction(kind=ACTION_LISTEN, language="ja"),
            RescueAction(kind=ACTION_TRANSLATE, text="今日来てくださって"),
            RescueAction(kind=ACTION_ACCEPT, text="Thank you for coming today."),
        ]
    )
    tools = FakeRescueTools(
        heard={"ja": "今日来てくださって"},
        translated={"今日来てくださって": "Thank you for coming today."},
    )

    accepted, outcomes = rescue_lines(
        GOLDEN_SEGMENTS, TEXTS, (AuditFlag(LINE.id, "meaning", "wrong"),), tools=tools, model=model
    )

    assert accepted == {LINE.id: "Thank you for coming today."}
    outcome = outcomes[0]
    assert (outcome.line_id, outcome.steps, outcome.accepted) == (LINE.id, 3, True)
    assert outcome.text == "Thank you for coming today."
    assert outcome.observations == (
        ("listen", "今日来てくださって"),
        ("translate", "Thank you for coming today."),
    )
    assert tools.listened == [(LINE.id, "ja")]
    assert tools.translated_calls == [(LINE.id, "今日来てくださって")]
    # The model saw the reason, the source, the subtitle and then each observation.
    assert model.requests[0].reason == "wrong"
    assert model.requests[0].source == LINE.text
    assert model.requests[0].subtitle == TEXTS[LINE.id]
    assert model.requests[0].steps_left == RESCUE_MAX_STEPS
    assert model.requests[2].observations == outcome.observations
    assert model.requests[2].steps_left == RESCUE_MAX_STEPS - 2


def test_give_up_keeps_the_current_text_and_the_loop_stops_at_the_cap() -> None:
    accepted, outcomes = rescue_lines(
        GOLDEN_SEGMENTS,
        TEXTS,
        (AuditFlag(LINE.id, "meaning", "wrong"),),
        tools=FakeRescueTools(),
        model=ScriptedModel([]),
    )
    assert accepted == {}
    assert outcomes[0].accepted is False
    assert outcomes[0].text == TEXTS[LINE.id]
    assert outcomes[0].steps == 1

    endless = ScriptedModel([RescueAction(kind=ACTION_LISTEN, language="ko") for _ in range(9)])
    accepted, outcomes = rescue_lines(
        GOLDEN_SEGMENTS,
        TEXTS,
        (AuditFlag(LINE.id, "meaning", "wrong"),),
        tools=FakeRescueTools(),
        model=endless,
    )
    assert accepted == {}
    assert outcomes[0].steps == RESCUE_MAX_STEPS
    assert len(endless.requests) == RESCUE_MAX_STEPS


def test_an_accept_of_the_same_text_or_a_blank_text_fixes_nothing() -> None:
    for text in ("", "   ", TEXTS[LINE.id]):
        accepted, outcomes = rescue_lines(
            GOLDEN_SEGMENTS,
            TEXTS,
            (AuditFlag(LINE.id, "meaning", "wrong"),),
            tools=FakeRescueTools(),
            model=ScriptedModel([RescueAction(kind=ACTION_ACCEPT, text=text)]),
        )
        assert accepted == {}
        assert outcomes[0].accepted is False


def test_a_failing_model_failing_tools_or_an_empty_listen_keep_the_line() -> None:
    # The model raises on its first call.
    accepted, outcomes = rescue_lines(
        GOLDEN_SEGMENTS,
        TEXTS,
        (AuditFlag(LINE.id, "meaning", "wrong"),),
        tools=FakeRescueTools(),
        model=ScriptedModel([RuntimeError("gateway down")]),
    )
    assert accepted == {}
    assert outcomes[0].accepted is False

    # listen raises: the observation says no speech, the loop goes on to accept.
    tools = FakeRescueTools(fail_listen=True)
    accepted, outcomes = rescue_lines(
        GOLDEN_SEGMENTS,
        TEXTS,
        (AuditFlag(LINE.id, "meaning", "wrong"),),
        tools=tools,
        model=ScriptedModel(
            [
                RescueAction(kind=ACTION_LISTEN, language="ja"),
                RescueAction(kind=ACTION_ACCEPT, text="Something else."),
            ]
        ),
    )
    assert accepted == {LINE.id: "Something else."}
    assert outcomes[0].observations == (("listen", "no speech"),)

    # translate raises: the observation says no translation; the model gives up.
    tools = FakeRescueTools(fail_translate=True)
    accepted, outcomes = rescue_lines(
        GOLDEN_SEGMENTS,
        TEXTS,
        (AuditFlag(LINE.id, "meaning", "wrong"),),
        tools=tools,
        model=ScriptedModel(
            [
                RescueAction(kind=ACTION_TRANSLATE, text="source"),
                RescueAction(kind=ACTION_GIVE_UP),
            ]
        ),
    )
    assert accepted == {}
    assert outcomes[0].observations == (("translate", "no translation"),)


def test_two_flags_for_one_line_take_one_loop_and_an_unknown_id_is_skipped() -> None:
    model = ScriptedModel(
        [
            RescueAction(kind=ACTION_ACCEPT, text="Fixed."),
            RescueAction(kind=ACTION_ACCEPT, text="Never used."),
        ]
    )
    tools = FakeRescueTools()
    flags = (
        AuditFlag(LINE.id, "meaning", "wrong"),
        AuditFlag(LINE.id, "uncovered", "blank"),
        AuditFlag(404, "meaning", "no such line"),
    )

    accepted, outcomes = rescue_lines(GOLDEN_SEGMENTS, TEXTS, flags, tools=tools, model=model)

    assert accepted == {LINE.id: "Fixed."}
    assert [outcome.line_id for outcome in outcomes] == [LINE.id]
    assert len(model.requests) == 1


def test_the_line_label_and_current_text_follow_the_texts_map() -> None:
    model = ScriptedModel([RescueAction(kind=ACTION_GIVE_UP)])
    rescue_lines(
        GOLDEN_SEGMENTS,
        {LINE.id: "  trimmed  "},
        (AuditFlag(LINE.id, "meaning", "wrong"),),
        tools=FakeRescueTools(),
        model=model,
    )

    request = model.requests[0]
    assert request.language == "ko"
    assert request.subtitle == "trimmed"


def test_an_action_outside_the_closed_set_is_refused_at_construction() -> None:
    with pytest.raises(RescueError, match="action must be one of"):
        RescueAction(kind="invent_line")

    # A FakeRescueModel that runs dry gives up.
    model = FakeRescueModel()
    accepted, _outcomes = rescue_lines(
        GOLDEN_SEGMENTS,
        TEXTS,
        (AuditFlag(LINE.id, "meaning", "wrong"),),
        tools=FakeRescueTools(),
        model=model,
    )
    assert accepted == {}
    assert len(model.requests) == 1
