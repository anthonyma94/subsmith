"""The localization check: pure validator and the gateway adapter over the chat seam.

Finding 03's layer 2: one call per job after translation flags lines that are clearly
wrong against the scene context. The check flags only; a bad reply is retried once with
the complaint, an unavailable endpoint raises so the run records no flags.
"""

import json
from typing import Any

import pytest

from subsmith.pipeline.localization import (
    LocalizationRejected,
    LocalizationUnavailable,
    validate_flags,
)
from subsmith.pipeline.openai_client import OpenAILineLocalizer
from tests.fakes import GOLDEN_SEGMENTS


class ScriptedClient:
    """A `ChatClient` that answers from a script and records each call."""

    def __init__(self, replies: list[Any]) -> None:
        self.replies = list(replies)
        self.system_prompts: list[str] = []
        self.user_payloads: list[str] = []
        self.calls = 0

    def complete(
        self,
        messages: Any,
        *,
        response_format: Any = None,
        temperature: float = 0.0,
    ) -> str:
        self.calls += 1
        self.system_prompts.append(messages[0]["content"])
        self.user_payloads.append(messages[1]["content"])
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def test_a_valid_reply_flags_only_asked_ids_with_reasons() -> None:
    flags = validate_flags({"flagged": [{"id": 2, "reason": "mis-heard name"}]}, (1, 2, 3))
    assert [(flag.line_id, flag.reason) for flag in flags] == [(2, "mis-heard name")]
    assert validate_flags({"flagged": []}, (1, 2)) == ()
    term_flag = validate_flags(
        {"flagged": [{"id": 2, "reason": "x", "term": "ジヒョ", "rendering": "Jihyo"}]}, (1, 2)
    )
    assert term_flag[0].term == "ジヒョ" and term_flag[0].rendering == "Jihyo"


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ({"flagged": [{"id": 9, "reason": "x"}]}, "was not asked about"),
        ({"flagged": [{"id": 1}]}, "needs an id and a reason"),
        ({"flagged": [{"id": 1, "reason": " "}]}, "has no reason"),
        ({"flagged": "no"}, "must be a list"),
        ({"flagged": [], "extra": 1}, "unknown key"),
        ({"flagged": [{"id": 1, "reason": "x"}, {"id": 1, "reason": "y"}]}, "flagged twice"),
    ],
)
def test_a_malformed_reply_is_rejected_by_name(payload: Any, match: str) -> None:
    with pytest.raises(LocalizationRejected, match=match):
        validate_flags(payload, (1, 2, 3))


def test_the_check_sends_text_language_and_translation_and_parses_flags() -> None:
    client = ScriptedClient(
        [json.dumps({"flagged": [{"id": 2, "reason": "Ochiyo is not a member"}]})]
    )
    checker = OpenAILineLocalizer(client=client)
    translations = {1: "You really came early today.", 2: "Is something going on?"}

    flags = checker.check(
        GOLDEN_SEGMENTS, context="a Korean variety show", translations=translations
    )

    assert [(flag.line_id, flag.reason) for flag in flags] == [(2, "Ochiyo is not a member")]
    assert "a Korean variety show" in client.system_prompts[0]
    sent = json.loads(client.user_payloads[0])
    assert sent[1] == {
        "id": 2,
        "language": "ko",
        "text": GOLDEN_SEGMENTS[1].text,
        "translation": translations[2],
    }


def test_a_rejected_reply_is_retried_once_with_the_complaint() -> None:
    client = ScriptedClient(
        [
            json.dumps({"flagged": [{"id": 99, "reason": "x"}]}),
            json.dumps({"flagged": []}),
        ]
    )
    checker = OpenAILineLocalizer(client=client)

    assert checker.check(GOLDEN_SEGMENTS) == ()
    assert client.calls == 2
    assert "Correction" in client.system_prompts[1]
    assert "was not asked about" in client.system_prompts[1]


def test_an_unavailable_endpoint_raises_unavailable_for_the_caller_to_skip() -> None:
    from subsmith.pipeline.translate import RequestFailed

    checker = OpenAILineLocalizer(client=ScriptedClient([RequestFailed("gateway down")]))
    with pytest.raises(LocalizationUnavailable, match="gateway down"):
        checker.check(GOLDEN_SEGMENTS)


def test_an_empty_transcript_makes_no_call() -> None:
    client = ScriptedClient([])
    checker = OpenAILineLocalizer(client=client)
    assert checker.check(()) == ()
    assert client.calls == 0
