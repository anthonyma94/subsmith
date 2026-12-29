"""openai_client: the wire format, JSON parsing and the SDK boundary.

The translator and the chat client are the only network edge in the pipeline, and this
file is the only place that knows the wire format. Translator tests drive a scripted
`ChatClient` (our own seam). The three client tests at the bottom run the real
`openai.OpenAI` with its HTTP transport stubbed by `httpx2.MockTransport`, so the URL
joining, body serialisation and error mapping are the SDK's own code and no socket opens.

Prompt composition has its own file, `test_prompt.py`. This file asserts only what the
translator adds: which ids it asks for, which correction it appends, and how it reads the
answer. Orchestration (chunks, retries, per-id fallback) lives in `test_translate.py`.
"""

import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2
import openai
import pytest

from subsmith.languages import load_pair
from subsmith.languages.profile import LanguageProfile
from subsmith.pipeline.audit import OutputLine
from subsmith.pipeline.context import compose_scene_context
from subsmith.pipeline.glossary import NominatedTerm, NominatorError
from subsmith.pipeline.labelling import LabellerUnavailable, LabelRejected
from subsmith.pipeline.openai_client import (
    JSON_OBJECT,
    OpenAIChatClient,
    OpenAILanguageLabeller,
    OpenAILineLocalizer,
    OpenAIMeaningPicker,
    OpenAIOutputReviewer,
    OpenAITermNominator,
    OpenAITranslator,
    chat_client_from_settings,
)
from subsmith.pipeline.protocols import TranslationRequest, TranslationUnit
from subsmith.pipeline.translate import ProviderRefusal, RequestFailed, ResponseRejected
from subsmith.pipeline.types import FieldError
from subsmith.settings import load_settings
from tests.fakes import GOLDEN_SEGMENTS, GOLDEN_TRANSLATIONS


def ko() -> LanguageProfile:
    return load_pair("ko", "en").source


def en() -> LanguageProfile:
    return load_pair("ko", "en").target


def ja() -> LanguageProfile:
    return load_pair("ja", "en").source


def json_reply(pairs: Mapping[int, str]) -> str:
    return json.dumps({str(key): value for key, value in pairs.items()}, ensure_ascii=False)


def request(
    *,
    context: str = "",
    feedback: str = "",
    glossary: Sequence[tuple[str, str]] = (),
) -> TranslationRequest:
    return TranslationRequest(
        units=tuple(
            TranslationUnit(id=segment.id, text=segment.text) for segment in GOLDEN_SEGMENTS
        ),
        source_lang="ko",
        target_lang="en",
        context=context,
        glossary=tuple(glossary),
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


# --- the translator: what it asks for and how it reads the answer ----------------------


def test_the_answer_is_parsed_into_an_id_keyed_map() -> None:
    client = ScriptedChatClient([json_reply(GOLDEN_TRANSLATIONS)])
    translator = OpenAITranslator(client, en(), {"ko": ko()})

    answer = translator.translate(request())

    assert answer == {str(key): value for key, value in GOLDEN_TRANSLATIONS.items()}


def test_each_request_composes_from_its_own_source_profile() -> None:
    japanese = load_pair("ja", "en").source
    client = ScriptedChatClient([json_reply(GOLDEN_TRANSLATIONS)])
    translator = OpenAITranslator(client, en(), {"ko": ko(), "ja": japanese})
    request_from_japanese = TranslationRequest(
        units=tuple(
            TranslationUnit(id=segment.id, text=segment.text) for segment in GOLDEN_SEGMENTS
        ),
        source_lang="ja",
        target_lang="en",
    )

    translator.translate(request_from_japanese)

    assert "## Source language: Japanese [ja]" in client.system_prompts[0]
    assert "## Target language: English [en]" in client.system_prompts[0]


def test_the_translator_asks_for_a_json_object_with_an_id_to_text_user_message() -> None:
    client = ScriptedChatClient([json_reply(GOLDEN_TRANSLATIONS)])
    translator = OpenAITranslator(client, en(), {"ko": ko()})

    translator.translate(request())

    assert client.calls[0]["response_format"] == JSON_OBJECT
    payload = json.loads(client.user_payloads[0])
    assert payload == {str(segment.id): segment.text for segment in GOLDEN_SEGMENTS}
    assert all(isinstance(value, str) for value in payload.values())


def test_the_job_context_reaches_the_system_message() -> None:
    client = ScriptedChatClient([json_reply(GOLDEN_TRANSLATIONS)])
    translator = OpenAITranslator(client, en(), {"ko": ko()})

    translator.translate(request(context="A variety show."))

    assert "A variety show." in client.system_prompts[0]


def test_validation_feedback_is_rendered_into_the_system_message() -> None:
    client = ScriptedChatClient([json_reply(GOLDEN_TRANSLATIONS)])
    translator = OpenAITranslator(client, en(), {"ko": ko()})

    translator.translate(request(feedback="missing ids: 3"))

    assert "Correction" in client.system_prompts[0]
    assert "missing ids: 3" in client.system_prompts[0]


def test_every_glossary_row_with_a_rendering_reaches_the_system_message() -> None:
    client = ScriptedChatClient([json_reply(GOLDEN_TRANSLATIONS)])
    translator = OpenAITranslator(client, en(), {"ko": ko()})
    glossary = (("Minjun", "민준"), ("Seoul", "서울"), ("Gimpo", ""))

    translator.translate(request(glossary=glossary))

    system = client.system_prompts[0]
    assert "- Minjun = 민준" in system
    assert "- Seoul = 서울" in system
    assert "Gimpo" not in system


def test_an_answer_that_is_not_a_json_object_is_rejected() -> None:
    for reply in ("this is not json", '["one", "two", "three"]'):
        client = ScriptedChatClient([reply])
        translator = OpenAITranslator(client, en(), {"ko": ko()})

        with pytest.raises(ResponseRejected, match="did not return a JSON object"):
            translator.translate(request())


# --- the nominator: terms and renderings ----------------------------------------------


def test_the_nominator_reads_a_terms_object() -> None:
    client = ScriptedChatClient(
        [
            json.dumps(
                {"terms": [{"term": "지효", "rendering": "Jihyo", "kind": "person"}]},
                ensure_ascii=False,
            )
        ]
    )
    nominator = OpenAITermNominator(client=client)
    terms = nominator.nominate(GOLDEN_SEGMENTS, context="a show interview")

    assert terms == (NominatedTerm("지효", "Jihyo", "person"),)
    system = client.calls[0]["messages"][0]["content"]
    user = client.calls[0]["messages"][1]["content"]
    assert "dictionary form" in system
    assert "a show interview" in user
    assert "[1]" in user


def test_the_nominator_retries_once_on_a_bad_answer() -> None:
    client = ScriptedChatClient(["not json", json.dumps({"terms": []})])
    nominator = OpenAITermNominator(client=client)

    assert nominator.nominate(GOLDEN_SEGMENTS) == ()
    assert len(client.calls) == 2
    assert "Correction" in client.calls[1]["messages"][0]["content"]


def test_the_nominator_raises_after_two_bad_answers() -> None:
    client = ScriptedChatClient(["not json", "still not json"])
    nominator = OpenAITermNominator(client=client)

    with pytest.raises(NominatorError, match="not JSON"):
        nominator.nominate(GOLDEN_SEGMENTS)


def test_a_transport_failure_is_a_nominator_error() -> None:
    client = ScriptedChatClient([RequestFailed("endpoint down")])
    nominator = OpenAITermNominator(client=client)

    with pytest.raises(NominatorError, match="endpoint down"):
        nominator.nominate(GOLDEN_SEGMENTS)


def test_an_empty_transcript_makes_no_call() -> None:
    client = ScriptedChatClient([json.dumps({"terms": []})])
    nominator = OpenAITermNominator(client=client)

    assert nominator.nominate(()) == ()
    assert client.calls == []


# --- the chat client: the real SDK, with its HTTP transport stubbed -------------------


def sdk_factory(handler: Callable[[Any], Any]) -> Callable[..., Any]:
    """A factory for the real `openai.OpenAI`, with only its transport stubbed."""

    def factory(**kwargs: Any) -> Any:
        return openai.OpenAI(
            max_retries=0,
            http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
            **kwargs,
        )

    return factory


def answer(content: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


def test_the_sdk_posts_to_the_base_url_with_its_path_prefix() -> None:
    seen: dict[str, Any] = {}

    def handler(request: Any) -> Any:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx2.Response(200, json=answer('{"1": "one"}'))

    client = OpenAIChatClient(
        base_url="http://127.0.0.1:8080/v1",
        api_key="test-key",
        model="test-model",
        client_factory=sdk_factory(handler),
    )

    content = client.complete(({"role": "user", "content": "{}"},), response_format=JSON_OBJECT)

    assert content == '{"1": "one"}'
    assert seen["url"] == "http://127.0.0.1:8080/v1/chat/completions"
    assert seen["body"]["model"] == "test-model"
    assert seen["body"]["messages"] == [{"role": "user", "content": "{}"}]
    assert seen["body"]["response_format"] == {"type": "json_object"}


def recording_handler(seen: dict[str, Any]) -> Callable[[Any], Any]:
    def handler(request: Any) -> Any:
        seen["url"] = str(request.url)
        seen["authorization"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx2.Response(200, json=answer('{"1": "one"}'))

    return handler


def timeout_recording_factory(sdk: Callable[..., Any], seen: dict[str, Any]) -> Callable[..., Any]:
    def factory(**kwargs: Any) -> Any:
        seen["timeout"] = kwargs.get("timeout")
        return sdk(**kwargs)

    return factory


def test_the_first_request_carries_the_translate_table_resolved_from_a_reference(
    tmp_path: Path,
) -> None:
    """Every connection string of `[translate]` arrives at the first call already resolved.

    Both reference spellings are exercised over the same three values, so the base URL with
    its `/v1` prefix, the model and the key are each proven from the settings file rather
    than from a process variable or a literal.
    """
    for kind in ("env", "file"):
        values = {
            "base_url": "https://gateway.test/v1",
            "model": "gateway-model",
            "api_key": "***",
        }
        environ: dict[str, str] = {}
        lines: list[str] = []
        for name, value in values.items():
            if kind == "env":
                variable = f"SUBSMITH_TEST_{name.upper()}"
                environ[variable] = value
                lines.append(f'{name} = "{{env:{variable}}}"')
            else:
                source = tmp_path / name
                source.write_text(f"{value}\n", encoding="utf-8")
                lines.append(f'{name} = "{{file:{source.as_posix()}}}"')
        lines.append("timeout_s = 30")
        settings_file = tmp_path / "settings.toml"
        settings_file.write_text("[translate]\n" + "\n".join(lines) + "\n", encoding="utf-8")
        settings = load_settings(settings_file, environ=environ)
        seen: dict[str, Any] = {}
        handler = recording_handler(seen)
        sdk = sdk_factory(handler)
        client = chat_client_from_settings(
            settings.translate, client_factory=timeout_recording_factory(sdk, seen)
        )

        content = client.complete(({"role": "user", "content": "{}"},), response_format=JSON_OBJECT)

        assert content == '{"1": "one"}'
        assert seen["url"] == "https://gateway.test/v1/chat/completions"
        assert seen["authorization"] == "Bearer ***"
        assert seen["body"]["model"] == "gateway-model"
        # The seam copies timeout_s like the other connection strings; dropping it would
        # silently fall back to the client's own default, so the value is asserted too.
        assert seen["timeout"] == 30.0


def test_a_table_without_a_timeout_sends_the_settings_default_to_the_sdk(tmp_path: Path) -> None:
    settings_file = tmp_path / "settings.toml"
    settings_file.write_text(
        "[translate]\n"
        'base_url = "https://gateway.test/v1"\n'
        'model = "gateway-model"\n'
        'api_key = "***"\n',
        encoding="utf-8",
    )
    settings = load_settings(settings_file, environ={})
    seen: dict[str, Any] = {}

    def handler(request: Any) -> Any:
        return httpx2.Response(200, json=answer('{"1": "one"}'))

    sdk = sdk_factory(handler)

    def factory(**kwargs: Any) -> Any:
        seen["timeout"] = kwargs.get("timeout")
        return sdk(**kwargs)

    client = chat_client_from_settings(settings.translate, client_factory=factory)

    client.complete(({"role": "user", "content": "{}"},), response_format=JSON_OBJECT)

    assert settings.translate.timeout_s == 120.0
    assert seen["timeout"] == 120.0


def test_a_rejected_key_is_a_request_failure() -> None:
    def handler(request: Any) -> Any:
        return httpx2.Response(401, json={"error": {"message": "invalid key"}})

    client = OpenAIChatClient(
        base_url="http://127.0.0.1:8080/v1",
        api_key="wrong",
        model="test-model",
        client_factory=sdk_factory(handler),
    )

    with pytest.raises(RequestFailed, match="401"):
        client.complete(({"role": "user", "content": "{}"},), response_format=JSON_OBJECT)


def test_an_empty_answer_is_a_request_failure() -> None:
    def handler(request: Any) -> Any:
        return httpx2.Response(200, json=answer(""))

    client = OpenAIChatClient(
        base_url="http://127.0.0.1:8080/v1",
        api_key="test-key",
        model="test-model",
        client_factory=sdk_factory(handler),
    )

    with pytest.raises(RequestFailed, match="empty"):
        client.complete(({"role": "user", "content": "{}"},), response_format=JSON_OBJECT)


def test_the_production_sdk_client_is_built_without_its_own_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR-002: the gateway retry is the only retry layer, so the SDK must not retry itself."""
    recorded: dict[str, Any] = {}

    class StubSDK:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **_request: Any) -> Any:
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"1": "one"}'))]
            )

    sdk = StubSDK()

    def build(**kwargs: Any) -> Any:
        recorded.update(kwargs)
        return sdk

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=build))
    client = OpenAIChatClient(
        base_url="http://127.0.0.1:8080/v1",
        api_key="test-key",
        model="test-model",
        timeout_s=30.0,
    )

    content = client.complete(({"role": "user", "content": "{}"},), response_format=JSON_OBJECT)

    assert content == '{"1": "one"}'
    assert recorded["max_retries"] == 0
    assert recorded["base_url"] == "http://127.0.0.1:8080/v1"
    assert recorded["api_key"] == "test-key"
    assert recorded["timeout"] == 30.0


# --- a provider refusal on content policy stops the run -------------------------------


def test_only_a_content_policy_answer_is_a_refusal() -> None:
    cases: list[tuple[int, dict[str, Any], bool]] = [
        (400, {"error": {"code": "content_policy_violation", "message": "refused"}}, True),
        (403, {"error": {"message": "This request violates our content policy."}}, True),
        (400, {"error": {"code": "invalid_request_error", "message": "bad json"}}, False),
        (429, {"error": {"message": "rate limit reached"}}, False),
        (500, {"error": {"message": "upstream error"}}, False),
    ]
    for status, body, refused in cases:

        def handler(request: Any, status: int = status, body: dict[str, Any] = body) -> Any:
            return httpx2.Response(status, json=body)

        client = OpenAIChatClient(
            base_url="http://127.0.0.1:8080/v1",
            api_key="test-key",
            model="test-model",
            client_factory=sdk_factory(handler),
            sleep=lambda _delay: None,
            now=lambda: 0.0,
            jitter=lambda: 0.0,
        )

        with pytest.raises(ProviderRefusal if refused else RequestFailed):
            client.complete(({"role": "user", "content": "{}"},), response_format=JSON_OBJECT)


def test_a_mixed_request_names_both_sources_and_tags_each_line_with_its_language() -> None:
    from subsmith.pipeline.protocols import TranslationUnit

    client = ScriptedChatClient([json.dumps({"1": "hi", "2": "hello"}, ensure_ascii=False)])
    translator = OpenAITranslator(client=client, target=en(), sources={"ko": ko(), "ja": ja()})
    request = TranslationRequest(
        units=(
            TranslationUnit(1, "안녕", language="ko"),
            TranslationUnit(2, "やあ", language="ja"),
        ),
        source_lang="ja+ko",
        target_lang="en",
    )

    translator.translate(request)

    system = client.system_prompts[0]
    assert "## Source languages" in system
    assert "from Japanese [ja] and Korean [ko]" in system
    assert "lang" in system
    payload = json.loads(client.user_payloads[0])
    assert payload == {"1": {"lang": "ko", "text": "안녕"}, "2": {"lang": "ja", "text": "やあ"}}


def test_a_single_language_request_sends_plain_text_lines() -> None:
    from subsmith.pipeline.protocols import TranslationUnit

    client = ScriptedChatClient([json.dumps({"1": "hi"}, ensure_ascii=False)])
    translator = OpenAITranslator(client=client, target=en(), sources={"ko": ko()})
    request = TranslationRequest(
        units=(TranslationUnit(1, "안녕", language="ko"),),
        source_lang="ko",
        target_lang="en",
    )

    translator.translate(request)

    assert "## Source language:" in client.system_prompts[0]
    assert json.loads(client.user_payloads[0]) == {"1": "안녕"}


def test_a_source_tag_with_no_shipped_profile_is_refused_by_name() -> None:
    from subsmith.pipeline.protocols import TranslationUnit

    client = ScriptedChatClient([json.dumps({"1": "hello"}, ensure_ascii=False)])
    translator = OpenAITranslator(client=client, target=en(), sources={"ko": ko()})
    request = TranslationRequest(
        units=(TranslationUnit(1, "bonjour", language="fr"),),
        source_lang="fr",
        target_lang="en",
    )

    with pytest.raises(FieldError, match="no source profile for 'fr'"):
        translator.translate(request)


def test_the_nominator_reads_heard_spellings_and_line_ids() -> None:
    from subsmith.pipeline.openai_client import OpenAITermNominator

    reply = json.dumps(
        {
            "terms": [
                {
                    "term": "ジヒョ",
                    "heard": "千代",
                    "lines": [12, "12"],
                    "rendering": "Jihyo",
                    "kind": "person",
                }
            ]
        },
        ensure_ascii=False,
    )
    client = ScriptedChatClient([reply])
    terms = OpenAITermNominator(client=client).nominate(GOLDEN_SEGMENTS)

    assert terms[0].term == "ジヒョ"
    assert terms[0].heard == "千代"
    assert terms[0].lines == (12,)


def test_a_refusal_names_the_call_it_came_from() -> None:
    translator = OpenAITranslator(
        client=ScriptedChatClient([ProviderRefusal("content_policy_violation", call="chat")]),
        target=en(),
        sources={"ko": ko()},
    )
    with pytest.raises(ProviderRefusal) as refusal:
        translator.translate(request())
    assert refusal.value.call == "translate"

    nominator = OpenAITermNominator(
        client=ScriptedChatClient([ProviderRefusal("content_policy_violation", call="chat")])
    )
    with pytest.raises(ProviderRefusal) as refusal:
        nominator.nominate(GOLDEN_SEGMENTS)
    assert refusal.value.call == "glossary"

    labeller = OpenAILanguageLabeller(
        client=ScriptedChatClient([ProviderRefusal("content_policy_violation", call="chat")]),
        allowed=("en", "ko"),
    )
    with pytest.raises(ProviderRefusal) as refusal:
        labeller.label(GOLDEN_SEGMENTS)
    assert refusal.value.call == "label"


# --- the meaning picker: one choice among the original and candidates ------------------


def picker_candidates() -> tuple[Any, ...]:
    from subsmith.pipeline.repair import RepairCandidate

    segment = GOLDEN_SEGMENTS[1]
    return (
        RepairCandidate(
            text=segment.text,
            language="ko",
            start_ms=segment.start_ms,
            end_ms=segment.end_ms,
            words=segment.words,
            origin="original",
        ),
        RepairCandidate(
            text="무슨 일이 있어요?",
            language="ko",
            start_ms=segment.start_ms,
            end_ms=segment.end_ms,
            origin="back",
        ),
        RepairCandidate(
            text="무슨 일 있어서 그래요?",
            language="ko",
            start_ms=segment.start_ms,
            end_ms=segment.end_ms,
            origin="forward",
        ),
    )


def test_the_meaning_picker_chooses_by_meaning_among_the_original_and_candidates() -> None:
    from subsmith.pipeline.openai_client import OpenAIMeaningPicker

    client = ScriptedChatClient(['{"choice": "C", "reason": "names the person the context gives"}'])
    picker = OpenAIMeaningPicker(client=client)
    segment = GOLDEN_SEGMENTS[1]

    chosen = picker.pick(
        segment,
        picker_candidates(),
        context="two friends meet at a cafe",
        hotwords=("TWICE", "Jihyo"),
    )

    assert chosen == 2
    assert client.calls[0]["response_format"] == JSON_OBJECT
    assert "BY MEANING" in client.system_prompts[0]
    assert "two friends meet at a cafe" in client.system_prompts[0]
    payload = client.user_payloads[0]
    assert "Hotwords: TWICE, Jihyo" in payload
    assert "Line at 3.4-4.9 s" in payload
    for letter, candidate in zip("ABC", picker_candidates(), strict=True):
        assert f"{letter}: ko ({candidate.origin}): {candidate.text}" in payload


def test_a_meaning_picker_answer_outside_the_candidates_returns_none() -> None:
    from subsmith.pipeline.openai_client import OpenAIMeaningPicker

    segment = GOLDEN_SEGMENTS[1]
    for reply in ('{"choice": "D"}', "not json", '{"choice": 1}', '{"choice": "AB"}'):
        picker = OpenAIMeaningPicker(client=ScriptedChatClient([reply]))
        assert picker.pick(segment, picker_candidates()) is None

    down = OpenAIMeaningPicker(client=ScriptedChatClient([RequestFailed("gateway down")]))
    assert down.pick(segment, picker_candidates()) is None

    single = ScriptedChatClient([json_reply({})])
    assert OpenAIMeaningPicker(client=single).pick(segment, picker_candidates()[:1]) is None
    assert single.calls == []


# --- the language labeller: one validated label per decoded line ---------------------


def test_the_labeller_asks_for_one_label_per_line_with_the_allowed_vocabulary_and_context() -> None:
    client = ScriptedChatClient([json_reply({1: "ko", 2: "en", 3: "ko"})])
    labeller = OpenAILanguageLabeller(client=client, allowed=("en", "ko"))

    labels = labeller.label(GOLDEN_SEGMENTS, context="a bilingual interview")

    assert labels == {1: "ko", 2: "en", 3: "ko"}
    assert client.calls[0]["response_format"] == JSON_OBJECT
    assert "en, ko, other" in client.system_prompts[0]
    assert "a bilingual interview" in client.system_prompts[0]
    payload = json.loads(client.user_payloads[0])
    assert payload == {str(segment.id): segment.text for segment in GOLDEN_SEGMENTS}


def test_the_labeller_retries_once_with_the_validation_error_and_recovers() -> None:
    client = ScriptedChatClient(
        [json_reply({1: "ko", 2: "fr", 3: "ko"}), json_reply({1: "ko", 2: "en", 3: "ko"})]
    )
    labeller = OpenAILanguageLabeller(client=client, allowed=("en", "ko"))

    labels = labeller.label(GOLDEN_SEGMENTS)

    assert labels == {1: "ko", 2: "en", 3: "ko"}
    assert len(client.calls) == 2
    assert "Correction" in client.system_prompts[1]
    assert "not one of the allowed labels" in client.system_prompts[1]


def test_a_labeller_reply_that_stays_invalid_is_rejected() -> None:
    for reply in (json_reply({1: "ko", 2: "en"}), json_reply({1: "ko", 2: "en", 3: "xx"})):
        client = ScriptedChatClient([reply, reply])
        labeller = OpenAILanguageLabeller(client=client, allowed=("en", "ko"))

        with pytest.raises(LabelRejected):
            labeller.label(GOLDEN_SEGMENTS)


def test_a_labeller_transport_failure_is_unavailable_for_the_fallback() -> None:
    client = ScriptedChatClient([RequestFailed("gateway down")])
    labeller = OpenAILanguageLabeller(client=client, allowed=("en", "ko"))

    with pytest.raises(LabellerUnavailable, match="gateway down"):
        labeller.label(GOLDEN_SEGMENTS)


def test_an_empty_labelling_transcript_makes_no_call() -> None:
    client = ScriptedChatClient([json_reply({})])
    labeller = OpenAILanguageLabeller(client=client, allowed=("en", "ko"))

    assert labeller.label(()) == {}
    assert client.calls == []


# --- the final-output reviewer: one call, the source beside the subtitle ----------------


def output_lines() -> tuple[Any, ...]:
    from subsmith.pipeline.audit import OutputLine

    return (
        OutputLine(
            line_id=1, language="ko", source="오늘은 진짜 일찍 왔네요.", text="You came early."
        ),
        OutputLine(
            line_id=2, language="ko", source="무슨 일 있어서 그래요?", text="What happened?"
        ),
    )


def test_the_reviewer_reads_flagged_ids_with_reasons_and_sends_source_beside_subtitle() -> None:
    from subsmith.pipeline.audit import GlossaryRow
    from subsmith.pipeline.openai_client import OpenAIOutputReviewer

    client = ScriptedChatClient([json_reply({})])
    client.replies = [
        json.dumps(
            {
                "flagged": [
                    {
                        "id": 2,
                        "kind": "term",
                        "reason": "it says the wrong thing",
                        "term": "정답",
                        "rendering": "right",
                    }
                ]
            }
        )
    ]
    reviewer = OpenAIOutputReviewer(client=client)

    flags = reviewer.review(
        output_lines(),
        context="a stage",
        target_language="English",
        glossary=(GlossaryRow("무슨", "what", "term"),),
    )

    assert [
        (flag.line_id, flag.reason, flag.kind, flag.term, flag.rendering) for flag in flags
    ] == [(2, "it says the wrong thing", "term", "정답", "right")]
    assert len(client.calls) == 1
    assert "a stage" in client.system_prompts[0]
    assert "final English subtitles" in client.system_prompts[0]
    assert "Earlier review" not in client.system_prompts[0]
    payload = json.loads(client.user_payloads[0])
    assert payload == {
        "glossary": [{"source": "무슨", "target": "what", "note": "term"}],
        "lines": [
            {
                "id": 1,
                "language": "ko",
                "source": "오늘은 진짜 일찍 왔네요.",
                "subtitle": "You came early.",
            },
            {
                "id": 2,
                "language": "ko",
                "source": "무슨 일 있어서 그래요?",
                "subtitle": "What happened?",
            },
        ],
    }


def test_the_reviewer_does_not_hardcode_english_as_the_target_language() -> None:
    from subsmith.pipeline.openai_client import OpenAIOutputReviewer

    client = ScriptedChatClient([json.dumps({"flagged": []})])
    OpenAIOutputReviewer(client=client).review(output_lines(), target_language="Japanese")

    assert "final Japanese subtitles" in client.system_prompts[0]
    assert "English" not in client.system_prompts[0]


def test_a_recheck_carries_the_earlier_flag_in_the_system_prompt() -> None:
    from subsmith.pipeline.audit import EarlierFlag
    from subsmith.pipeline.openai_client import OpenAIOutputReviewer

    client = ScriptedChatClient([json.dumps({"flagged": []})])
    reviewer = OpenAIOutputReviewer(client=client)
    earlier = EarlierFlag(2, "term", "says Juri, should be Tzuyu", term="ツウィ", rendering="Tzuyu")

    reviewer.review(output_lines(), target_language="English", earlier=earlier)

    system = client.system_prompts[0]
    assert "## Earlier review of line 2" in system
    assert "says Juri, should be Tzuyu" in system
    assert "Tzuyu" in system
    assert "resolves that flag" in system


def test_the_reviewer_retries_once_with_the_validation_error_and_recovers() -> None:
    from subsmith.pipeline.openai_client import OpenAIOutputReviewer

    client = ScriptedChatClient(
        [
            json.dumps({"flagged": [{"id": 99, "reason": "never asked"}]}),
            json.dumps({"flagged": [{"id": 2, "reason": "wrong thing"}]}),
        ]
    )
    reviewer = OpenAIOutputReviewer(client=client)

    flags = reviewer.review(output_lines())

    assert [(flag.line_id, flag.reason) for flag in flags] == [(2, "wrong thing")]
    assert len(client.calls) == 2
    assert "Correction" in client.system_prompts[1]


def test_a_reviewer_reply_that_stays_invalid_is_audit_rejected() -> None:
    from subsmith.pipeline.audit import AuditRejected
    from subsmith.pipeline.openai_client import OpenAIOutputReviewer

    bad = json.dumps({"flagged": [{"id": 99, "reason": "never asked"}]})
    reviewer = OpenAIOutputReviewer(client=ScriptedChatClient([bad, bad]))

    with pytest.raises(AuditRejected):
        reviewer.review(output_lines())


def test_a_reviewer_transport_failure_is_audit_unavailable_and_empty_input_makes_no_call() -> None:
    from subsmith.pipeline.audit import AuditUnavailable
    from subsmith.pipeline.openai_client import OpenAIOutputReviewer

    reviewer = OpenAIOutputReviewer(client=ScriptedChatClient([RequestFailed("gateway down")]))
    with pytest.raises(AuditUnavailable, match="gateway down"):
        reviewer.review(output_lines())

    quiet = ScriptedChatClient([json_reply({})])
    assert OpenAIOutputReviewer(client=quiet).review(()) == ()
    assert quiet.calls == []


# --- the rescue orchestrator: one validated action per call -----------------------------


def rescue_request() -> Any:
    from subsmith.pipeline.rescue import RescueRequest

    return RescueRequest(
        line_id=2,
        language="ko",
        source="무슨 일 있어서 그래요?",
        subtitle="What happened?",
        reason="it says the wrong thing",
        steps_left=3,
        observations=(("listen", "무슨 일이 있어요?"),),
    )


def test_the_rescue_model_reads_an_action_and_sends_the_request_state() -> None:
    from subsmith.pipeline.openai_client import OpenAIRescueModel

    client = ScriptedChatClient(['{"action": "listen", "language": "ko"}'])
    model = OpenAIRescueModel(client=client)

    action = model.act(rescue_request())

    assert (action.kind, action.language, action.text) == ("listen", "ko", "")
    payload = json.loads(client.user_payloads[0])
    assert payload["id"] == 2
    assert payload["reason"] == "it says the wrong thing"
    assert payload["subtitle"] == "What happened?"
    assert payload["steps_left"] == 3
    assert payload["observations"] == ["listen: 무슨 일이 있어요?"]


def test_the_rescue_model_retries_once_on_a_bad_action_and_rejects_a_second_bad_one() -> None:
    from subsmith.pipeline.openai_client import OpenAIRescueModel
    from subsmith.pipeline.rescue import RescueRejected

    good = '{"action": "accept", "text": "Is something wrong?"}'
    bad = '{"action": "invent_line"}'
    client = ScriptedChatClient([bad, good])
    action = OpenAIRescueModel(client=client).act(rescue_request())

    assert (action.kind, action.text) == ("accept", "Is something wrong?")
    assert len(client.calls) == 2
    assert "Correction" in client.system_prompts[1]

    with pytest.raises(RescueRejected):
        OpenAIRescueModel(client=ScriptedChatClient([bad, bad])).act(rescue_request())


def test_rescue_actions_with_fields_outside_the_shape_are_rejected() -> None:
    from subsmith.pipeline.openai_client import OpenAIRescueModel
    from subsmith.pipeline.rescue import RescueRejected

    bad_answers = (
        '{"action": "give_up", "language": "ko"}',
        '{"action": "listen", "text": "words"}',
        '{"action": "translate"}',
        '{"action": "accept", "text": "   "}',
        '{"action": "give_up", "note": "extra"}',
        '["give_up"]',
    )
    for answer in bad_answers:
        with pytest.raises(RescueRejected):
            OpenAIRescueModel(client=ScriptedChatClient([answer, answer])).act(rescue_request())


def test_a_rescue_model_transport_failure_is_unavailable() -> None:
    from subsmith.pipeline.openai_client import OpenAIRescueModel
    from subsmith.pipeline.rescue import RescueUnavailable

    model = OpenAIRescueModel(client=ScriptedChatClient([RequestFailed("gateway down")]))
    with pytest.raises(RescueUnavailable, match="gateway down"):
        model.act(rescue_request())


# --- every gateway call kind leaves its own timing span --------------------------------


def test_every_gateway_call_kind_is_timed_and_written_to_timing_json(
    tmp_path: Path, monkeypatch: Any
) -> None:
    from subsmith.pipeline import timing
    from subsmith.pipeline.audit import OutputLine
    from subsmith.pipeline.openai_client import (
        OpenAILineLocalizer,
        OpenAIMeaningPicker,
        OpenAIOutputReviewer,
        OpenAIRescueModel,
    )
    from subsmith.pipeline.types import Segment, Word

    line = Segment(
        id=1,
        start_ms=0,
        end_ms=1_000,
        text="안녕",
        words=(Word(text="안녕", start_ms=0, end_ms=1_000),),
        language="ko",
    )
    monkeypatch.setenv(timing.ENV_VAR, "1")
    timing.reset()
    try:
        OpenAITranslator(
            client=ScriptedChatClient([json_reply(GOLDEN_TRANSLATIONS)]),
            target=en(),
            sources={"ko": ko()},
        ).translate(request())
        OpenAILanguageLabeller(
            client=ScriptedChatClient([json_reply({1: "ko"})]), allowed=("ko",)
        ).label((line,))
        OpenAITermNominator(client=ScriptedChatClient([json.dumps({"terms": []})])).nominate(
            (line,)
        )
        OpenAIMeaningPicker(client=ScriptedChatClient(['{"choice": "A"}'])).pick(
            line,
            picker_candidates()[:2],
        )
        OpenAILineLocalizer(client=ScriptedChatClient([json.dumps({"flagged": []})])).check((line,))
        OpenAIOutputReviewer(client=ScriptedChatClient([json.dumps({"flagged": []})])).review(
            (OutputLine(line_id=1, language="ko", source="안녕", text="Hello"),),
        )
        action = OpenAIRescueModel(client=ScriptedChatClient(['{"action": "give_up"}'])).act(
            rescue_request()
        )
        path = timing.write(tmp_path)
        assert path is not None
        recorded = json.loads(path.read_text(encoding="utf-8"))
    finally:
        timing.reset()

    assert action.kind == "give_up"
    assert set(recorded) == {
        "gateway_glossary",
        "gateway_label",
        "gateway_localize",
        "gateway_pick",
        "gateway_rescue",
        "gateway_review",
        "gateway_translate",
    }
    for entry in recorded.values():
        assert entry["calls"] == 1
        assert 0 <= entry["max_s"] <= entry["total_s"]


# --- the composed scene context in every prompt ---------------------------------------


def test_the_user_context_arrives_verbatim_beside_file_metadata() -> None:
    """The user's own words sit on their own line beside the file name and title."""
    note = "A variety show interview with the group; keep the fan name in capitals."
    context = compose_scene_context(
        Path("/home/someone/Videos/clip.mkv"),
        video_title="TWICE MISAMO Interview",
        user_context=note,
    )
    client = ScriptedChatClient([json_reply(GOLDEN_TRANSLATIONS)])
    translator = OpenAITranslator(client, en(), {"ko": ko()})

    translator.translate(request(context=context))

    system = client.system_prompts[0]
    assert f"User scene context: {note}" in system
    assert system.index("Video file name: clip") < system.index(f"User scene context: {note}")
    assert "Stored video title: TWICE MISAMO Interview" in system
    assert "## Scene context" in system
    assert "metadata hints" in system
    assert "outranks" in system
    assert "/home/someone" not in system


def test_every_prompt_that_renders_scene_context_carries_the_metadata_guard() -> None:
    """Every prompt that renders scene context says the names are hints, ignore a generic
    name, and the user's scene context outranks them where they disagree."""
    context = compose_scene_context(
        Path("/videos/clip.mkv"),
        video_title="TWICE MISAMO Interview",
        user_context="a fan meet",
    )

    def translated() -> str:
        client = ScriptedChatClient([json_reply(GOLDEN_TRANSLATIONS)])
        OpenAITranslator(client, en(), {"ko": ko()}).translate(request(context=context))
        return client.calls[0]["messages"][0]["content"]

    def labelled() -> str:
        client = ScriptedChatClient([json_reply({1: "ko", 2: "ko", 3: "ko"})])
        OpenAILanguageLabeller(client, allowed=("ko", "en")).label(GOLDEN_SEGMENTS, context=context)
        return client.calls[0]["messages"][0]["content"]

    def nominated() -> str:
        client = ScriptedChatClient(['{"terms": []}'])
        OpenAITermNominator(client).nominate(GOLDEN_SEGMENTS, context=context)
        return " ".join(message["content"] for message in client.calls[0]["messages"])

    def picked() -> str:
        client = ScriptedChatClient(['{"choice": "A", "reason": "the original reads right"}'])
        candidates = [
            SimpleNamespace(language="ko", origin="original", text="a"),
            SimpleNamespace(language="ko", origin="back", text="b"),
        ]
        OpenAIMeaningPicker(client).pick(GOLDEN_SEGMENTS[0], candidates, context=context)
        return " ".join(message["content"] for message in client.calls[0]["messages"])

    def localized() -> str:
        client = ScriptedChatClient(['{"flagged": []}'])
        OpenAILineLocalizer(client).check(GOLDEN_SEGMENTS, context=context)
        return client.calls[0]["messages"][0]["content"]

    def reviewed() -> str:
        client = ScriptedChatClient(['{"flagged": []}'])
        line = OutputLine(line_id=1, language="ko", source="source", text="subtitle")
        OpenAIOutputReviewer(client).review([line], context=context)
        return client.calls[0]["messages"][0]["content"]

    for render in (translated, labelled, nominated, picked, localized, reviewed):
        sent = render()
        assert "Video file name: clip" in sent, render.__name__
        assert "Stored video title: TWICE MISAMO Interview" in sent, render.__name__
        assert "User scene context: a fan meet" in sent, render.__name__
        assert "metadata hints" in sent, render.__name__
        assert "generic or uninformative" in sent, render.__name__
        assert "ignore it when it says nothing" in sent, render.__name__
        assert "outranks" in sent, render.__name__
        assert "Scene context: (none)" not in sent, render.__name__
