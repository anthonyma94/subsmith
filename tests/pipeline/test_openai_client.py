"""openai_client: the wire format, JSON parsing and the SDK boundary, no network.

The translator and the chat client are the only network edge in the pipeline, and this
file is the only place that knows the wire format. Everything here drives a scripted
`ChatClient` or a stub SDK factory, so no test opens a socket (XL4.7).

Prompt composition has its own file, `test_prompt.py`. This file asserts only what the
translator adds: which ids it asks for, which correction it appends, and how it reads the
answer. Orchestration (chunks, retries, per-id fallback) lives in `test_translate.py`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from subsmith.languages.profile import LanguageProfile, load_pair
from subsmith.pipeline.openai_client import JSON_OBJECT, OpenAIChatClient, OpenAITranslator
from subsmith.pipeline.protocols import TranslationRequest, TranslationUnit
from subsmith.pipeline.translate import RequestFailed, ResponseRejected
from tests.fakes import GOLDEN_SEGMENTS, GOLDEN_TRANSLATIONS


def ko() -> LanguageProfile:
    return load_pair("ko", "en").source


def en() -> LanguageProfile:
    return load_pair("ko", "en").target


def json_reply(pairs: Mapping[int, str]) -> str:
    return json.dumps({str(key): value for key, value in pairs.items()}, ensure_ascii=False)


def request(*, context: str = "", feedback: str = "") -> TranslationRequest:
    return TranslationRequest(
        units=tuple(
            TranslationUnit(id=segment.id, text=segment.text) for segment in GOLDEN_SEGMENTS
        ),
        source_lang="ko",
        target_lang="en",
        context=context,
        feedback=feedback,
    )


class ScriptedChatClient:
    """A `ChatClient` that answers from a script and records every call."""

    def __init__(self, replies: Sequence[str | Exception]) -> None:
        assert replies, "a scripted client needs at least one reply"
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        response_format: Mapping[str, str] | None = None,
        temperature: float = 0.0,
    ) -> str:
        self.calls.append(
            {
                "messages": [dict(message) for message in messages],
                "response_format": response_format,
                "temperature": temperature,
            }
        )
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply

    @property
    def system_prompts(self) -> list[str]:
        return [call["messages"][0]["content"] for call in self.calls]

    @property
    def user_payloads(self) -> list[str]:
        return [call["messages"][-1]["content"] for call in self.calls]


class StubSDK:
    """The shape of `openai.OpenAI` this lane uses, recording every create call."""

    def __init__(self, content: str) -> None:
        self.content = content
        self.requests: list[dict[str, Any]] = []
        self.chat = self
        self.completions = self

    def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        message = type("Message", (), {"content": self.content})()
        choice = type("Choice", (), {"message": message})()
        return type("Response", (), {"choices": [choice]})()


def failing_factory(**kwargs: Any) -> Any:
    raise RuntimeError("no route to host")


# --- the translator: what it asks for and how it reads the answer ----------------------


def test_the_answer_is_parsed_into_an_id_keyed_map() -> None:
    client = ScriptedChatClient([json_reply(GOLDEN_TRANSLATIONS)])
    translator = OpenAITranslator(client, ko(), en())

    answer = translator.translate(request())

    assert answer == {str(key): value for key, value in GOLDEN_TRANSLATIONS.items()}


def test_the_translator_asks_for_a_json_object() -> None:
    client = ScriptedChatClient([json_reply(GOLDEN_TRANSLATIONS)])
    translator = OpenAITranslator(client, ko(), en())

    translator.translate(request())

    assert client.calls[0]["response_format"] == JSON_OBJECT


def test_the_user_message_is_exactly_id_to_text() -> None:
    client = ScriptedChatClient([json_reply(GOLDEN_TRANSLATIONS)])
    translator = OpenAITranslator(client, ko(), en())

    translator.translate(request())

    payload = json.loads(client.user_payloads[0])
    assert payload == {str(segment.id): segment.text for segment in GOLDEN_SEGMENTS}
    assert all(isinstance(value, str) for value in payload.values())


def test_the_job_context_reaches_the_system_message() -> None:
    client = ScriptedChatClient([json_reply(GOLDEN_TRANSLATIONS)])
    translator = OpenAITranslator(client, ko(), en())

    translator.translate(request(context="A variety show."))

    assert "A variety show." in client.system_prompts[0]


def test_validation_feedback_is_rendered_into_the_system_message() -> None:
    client = ScriptedChatClient([json_reply(GOLDEN_TRANSLATIONS)])
    translator = OpenAITranslator(client, ko(), en())

    translator.translate(request(feedback="missing ids: 3"))

    assert "Correction" in client.system_prompts[0]
    assert "missing ids: 3" in client.system_prompts[0]


@pytest.mark.parametrize("answer", ["this is not json", '["one", "two", "three"]'])
def test_an_answer_that_is_not_a_json_object_is_rejected(answer: str) -> None:
    client = ScriptedChatClient([answer])
    translator = OpenAITranslator(client, ko(), en())

    with pytest.raises(ResponseRejected, match="did not return a JSON object"):
        translator.translate(request())


# --- the chat client: the SDK boundary ------------------------------------------------


def test_the_base_url_reaches_the_sdk_unchanged_including_a_path_prefix() -> None:
    sdk = StubSDK('{"1": "one"}')
    captured: dict[str, Any] = {}

    def factory(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return sdk

    client = OpenAIChatClient(
        base_url="http://127.0.0.1:8080/v1",
        api_key="test-key",
        model="test-model",
        client_factory=factory,
    )

    content = client.complete(({"role": "user", "content": "{}"},), response_format=JSON_OBJECT)

    assert content == '{"1": "one"}'
    assert captured["base_url"] == "http://127.0.0.1:8080/v1"
    assert captured["api_key"] == "test-key"
    assert sdk.requests[0]["model"] == "test-model"
    assert sdk.requests[0]["response_format"] == {"type": "json_object"}
    assert sdk.requests[0]["messages"] == [{"role": "user", "content": "{}"}]


@pytest.mark.parametrize(
    ("factory", "reason"),
    [(failing_factory, "no route to host"), (lambda **kwargs: StubSDK(""), "empty")],
)
def test_an_sdk_failure_becomes_a_request_failure(factory: Any, reason: str) -> None:
    client = OpenAIChatClient(
        base_url="http://127.0.0.1:8080/v1",
        api_key="test-key",
        model="test-model",
        client_factory=factory,
    )

    with pytest.raises(RequestFailed, match=reason):
        client.complete(({"role": "user", "content": "{}"},), response_format=JSON_OBJECT)
