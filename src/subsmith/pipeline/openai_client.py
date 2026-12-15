"""The network edge of translation: one chat call per chunk, JSON mode only.

Translation asks for provider portability without provider features, so the only thing this
module uses is the OpenAI chat-completions shape against a base URL the caller chooses.
A base URL that already carries a path prefix, such as a LiteLLM proxy at `/v1`, is
passed to the SDK unchanged; the SDK appends `/chat/completions` itself.

Nothing here is imported by the pure pipeline. `openai` is imported on first use, only
when no client factory was injected, so the test suite needs neither the package nor a
socket. `ChatClient` is the seam: `OpenAITranslator` composes the prompt and parses the
answer, a scripted client answers in tests.

An answer that is not a JSON object is a `ResponseRejected`, not a transport failure, so
the retry carries the parser's complaint in the prompt, the same way a rejected id set
does. `RequestFailed` is reserved for an endpoint that could not be reached or returned
nothing.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import import_module
from typing import Any, Protocol

from subsmith.languages.profile import LanguageProfile
from subsmith.pipeline.glossary import MAX_TERMS, GlossaryError, NominatedTerm, NominatorError
from subsmith.pipeline.prompt import compose_prompt
from subsmith.pipeline.protocols import TranslationRequest
from subsmith.pipeline.translate import ProviderRefusal, RequestFailed, ResponseRejected
from subsmith.pipeline.types import FieldError, Segment
from subsmith.settings import TranslateSettings

# The one response format this stage asks for: a JSON object, because the answer arrives
# keyed by cue id.
JSON_OBJECT: Mapping[str, str] = {"type": "json_object"}

DEFAULT_TIMEOUT_S = 120.0
DEFAULT_TEMPERATURE = 0.0

# Appended to the system prompt on the retry only. It names the validator's complaint and
# restates the contract, so the model has both the error and the shape to answer with.
CORRECTION_TEMPLATE = """

## Correction
Your previous answer was rejected: {error}
Answer again with one JSON object whose keys are exactly the requested ids and whose
values are the translated strings. Do not add, drop, merge or renumber a line.
"""

# One call per job. The headword rule is what keeps an honorific or a plural suffix out of
# its own glossary row: it stays in the line, where the translator can attach it.
NOMINATION_TEMPLATE = """\
You build the glossary for one subtitled video.
List the names, places, organisations, works, brands, dishes and recurring terms whose
English rendering has to stay the same for the whole video.
For each, give the headword in the source language, exactly as it appears in the
transcript, and the one English rendering a subtitle translator should use. Give the
dictionary form, not an inflected form.
Do not include common words or sentence fragments, and do not invent a term that is not
in the transcript. At most {limit} terms, most important first.
Answer with one JSON object and nothing else:
{{"terms": [{{"term": "source headword", "rendering": "English",
            "kind": "person|place|org|work|dish|term"}}]}}
"""


class ChatClient(Protocol):
    """One chat completion, returning the message content as the endpoint wrote it."""

    def complete(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        response_format: Mapping[str, str] | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> str:
        """Send the messages and return the raw assistant content (usually JSON text)."""
        ...


# A content-policy refusal is HTTP 400 or 403 whose code or message names the policy. The
# vocabulary is the providers' own: a code, a phrase, or the explicit policy sentence.
REFUSAL_STATUSES: frozenset[int] = frozenset({400, 403})
REFUSAL_MARKERS: tuple[str, ...] = (
    "content_policy_violation",
    "content_policy",
    "content policy",
    "policy violation",
)


def _status_code(error: BaseException) -> int | None:
    """The HTTP status an SDK exception carries, kept off the response object when absent."""
    candidate = getattr(error, "status_code", None)
    if isinstance(candidate, int) and not isinstance(candidate, bool):
        return candidate
    response = getattr(error, "response", None)
    code = getattr(response, "status_code", None)
    if isinstance(code, int) and not isinstance(code, bool):
        return code
    return None


def content_refusal(error: BaseException) -> str | None:
    """The provider's own words when `error` is a content-policy refusal, else None.

    Everything that is not this class keeps the existing transport and validation handling,
    so a rate limit, an upstream error or a malformed request is still retried.
    """
    if _status_code(error) not in REFUSAL_STATUSES:
        return None
    parts = [str(error)]
    for attribute in ("body", "code"):
        value: Any = getattr(error, attribute, None)
        if value is not None:
            parts.append(str(value))
    text = " ".join(parts)
    if any(marker in text.casefold() for marker in REFUSAL_MARKERS):
        return text
    return None


def _complete(
    client: ChatClient,
    messages: Sequence[Mapping[str, str]],
    *,
    call: str,
) -> str:
    """One chat request, naming the kind of call on a refusal the client classified."""
    try:
        return client.complete(messages, response_format=JSON_OBJECT)
    except ProviderRefusal as refusal:
        raise ProviderRefusal(str(refusal), call=call) from refusal


@dataclass(frozen=True, slots=True)
class OpenAIChatClient:
    """An OpenAI-compatible chat client at a caller-chosen base URL.

    `client_factory` exists so a test can stand in for `openai.OpenAI` and inspect the
    arguments the SDK would have received; it is not a configuration surface.
    """

    base_url: str
    api_key: str
    model: str
    timeout_s: float = DEFAULT_TIMEOUT_S
    client_factory: Callable[..., Any] | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        for name in ("base_url", "api_key", "model"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise FieldError(f"{name} must not be blank")
        if (
            isinstance(self.timeout_s, bool)
            or not isinstance(self.timeout_s, int | float)
            or self.timeout_s <= 0
        ):
            raise FieldError(f"timeout_s must be positive, got {self.timeout_s!r}")

    def complete(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        response_format: Mapping[str, str] | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> str:
        """Send one completion request and return the assistant content."""
        request: dict[str, Any] = {
            "model": self.model,
            "messages": [dict(message) for message in messages],
            "temperature": temperature,
        }
        if response_format is not None:
            request["response_format"] = dict(response_format)
        try:
            client = self._client()
            response = client.chat.completions.create(**request)
            content = response.choices[0].message.content
        except RequestFailed:
            raise
        except Exception as error:  # the SDK boundary: nothing under it is ours to trust
            refusal = content_refusal(error)
            if refusal is not None:
                raise ProviderRefusal(refusal, call="chat") from error
            raise RequestFailed(f"request to {self.base_url} failed: {error}") from error
        if not isinstance(content, str) or not content.strip():
            raise RequestFailed(f"{self.base_url} returned an empty message")
        return content

    def _client(self) -> Any:
        if self.client_factory is not None:
            return self.client_factory(
                base_url=self.base_url, api_key=self.api_key, timeout=self.timeout_s
            )
        try:
            sdk = import_module("openai")
        except ImportError as error:
            raise RequestFailed("the openai package is not installed") from error
        return sdk.OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout_s)


def chat_client_from_settings(
    translate: TranslateSettings,
    *,
    client_factory: Callable[..., Any] | None = None,
) -> OpenAIChatClient:
    """Build the chat client from the loaded `[translate]` table, references already expanded.

    References are resolved when the settings file is loaded, so the connection the first
    request uses is the object read once at start and never the process environment.
    `client_factory` is the same test seam `OpenAIChatClient` documents, not a setting.
    """
    return OpenAIChatClient(
        base_url=translate.base_url,
        api_key=translate.api_key.get_secret_value(),
        model=translate.model,
        timeout_s=translate.timeout_s,
        client_factory=client_factory,
    )


@dataclass(frozen=True, slots=True)
class OpenAITranslator:
    """`Translator` over an OpenAI-compatible endpoint, composing the prompt itself."""

    client: ChatClient
    source: LanguageProfile
    target: LanguageProfile

    def translate(self, request: TranslationRequest) -> Mapping[str, object]:
        """Compose the request, ask for a JSON object, and return the parsed answer.

        The answer is parsed but not validated here: the id-set check belongs to the
        caller, so a bad answer is retried rather than trusted.
        """
        if request.source_lang != self.source.tag:
            raise FieldError(
                f"this translator carries {self.source.tag!r}, not {request.source_lang!r}"
            )
        if request.target_lang != self.target.tag:
            raise FieldError(
                f"this translator carries {self.target.tag!r}, not {request.target_lang!r}"
            )
        system = compose_prompt(
            self.source,
            self.target,
            context=request.context,
            glossary=request.glossary,
            previous_lines=request.previous_lines,
        )
        feedback = request.feedback.strip()
        if feedback:
            system += CORRECTION_TEMPLATE.format(error=feedback)
        payload = json.dumps(
            {str(unit.id): unit.text for unit in request.units}, ensure_ascii=False
        )
        content = _complete(
            self.client,
            (
                {"role": "system", "content": system},
                {"role": "user", "content": payload},
            ),
            call="translate",
        )
        return _parse(content)


@dataclass(frozen=True, slots=True)
class OpenAITermNominator:
    """`TermNominator` over an OpenAI-compatible endpoint, one call per job."""

    client: ChatClient
    source: LanguageProfile
    limit: int = MAX_TERMS

    def __post_init__(self) -> None:
        if isinstance(self.limit, bool) or not isinstance(self.limit, int) or self.limit <= 0:
            raise FieldError(f"limit must be a positive int, got {self.limit!r}")

    def nominate(
        self, segments: Sequence[Segment], *, context: str = ""
    ) -> Sequence[NominatedTerm]:
        """Ask once for the terms, retrying once only when the answer cannot be parsed."""
        if not segments:
            return ()
        system = NOMINATION_TEMPLATE.format(limit=self.limit)
        transcript = "\n".join(f"[{segment.id}] {segment.text}" for segment in segments)
        user = (
            f"Source language: {self.source.name} [{self.source.display}]\n"
            f"Scene context: {context.strip() or '(none)'}\n\n"
            f"Transcript:\n{transcript}"
        )
        content = self._ask(system, user)
        try:
            return _parse_nominated(content)
        except NominatorError as error:
            correction = (
                f"{system}\n\n## Correction\nYour previous answer was rejected: {error}\n"
                "Answer again with one JSON object in the shape above."
            )
            return _parse_nominated(self._ask(correction, user))

    def _ask(self, system: str, user: str) -> str:
        try:
            return _complete(
                self.client,
                (
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ),
                call="glossary",
            )
        except RequestFailed as error:
            raise NominatorError(str(error)) from error


def _parse_nominated(content: str) -> tuple[NominatedTerm, ...]:
    try:
        answer = json.loads(content)
    except json.JSONDecodeError as error:
        raise NominatorError(f"the nomination was not JSON: {error.msg}") from error
    items = answer.get("terms") if isinstance(answer, dict) else answer
    if not isinstance(items, list):
        raise NominatorError(
            f"the nomination did not carry a terms list, got {type(answer).__name__}"
        )
    terms: list[NominatedTerm] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        term = item.get("term")
        if not isinstance(term, str) or not term.strip():
            continue
        rendering = item.get("rendering", "")
        kind = item.get("kind", "")
        try:
            terms.append(
                NominatedTerm(
                    term=term,
                    rendering=rendering if isinstance(rendering, str) else "",
                    kind=kind if isinstance(kind, str) else "",
                )
            )
        except GlossaryError:
            continue
    return tuple(terms)


def _parse(content: str) -> Mapping[str, object]:
    try:
        answer = json.loads(content)
    except json.JSONDecodeError as error:
        raise ResponseRejected(f"the answer did not return a JSON object: {error.msg}") from error
    if not isinstance(answer, dict):
        raise ResponseRejected(
            f"the answer did not return a JSON object: got {type(answer).__name__}"
        )
    return answer


__all__ = [
    "CORRECTION_TEMPLATE",
    "DEFAULT_TEMPERATURE",
    "DEFAULT_TIMEOUT_S",
    "JSON_OBJECT",
    "NOMINATION_TEMPLATE",
    "REFUSAL_MARKERS",
    "REFUSAL_STATUSES",
    "ChatClient",
    "OpenAIChatClient",
    "OpenAITermNominator",
    "OpenAITranslator",
    "chat_client_from_settings",
    "content_refusal",
]
