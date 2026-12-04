"""The network edge of the translate lane: one chat call per chunk, JSON mode only.

Lane 04 asks for provider portability without provider features, so the only thing this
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
from subsmith.pipeline.prompt import compose_prompt
from subsmith.pipeline.protocols import TranslationRequest
from subsmith.pipeline.translate import RequestFailed, ResponseRejected
from subsmith.pipeline.types import FieldError

# The one response format this lane asks for (XL4.2, design "Translation protocol").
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


@dataclass(frozen=True, slots=True)
class OpenAITranslator:
    """`Translator` over an OpenAI-compatible endpoint, composing the prompt itself."""

    client: ChatClient
    source: LanguageProfile
    target: LanguageProfile

    def translate(self, request: TranslationRequest) -> Mapping[str, object]:
        """Compose the request, ask for a JSON object, and return the parsed answer.

        The answer is parsed but not validated here: the id-set check belongs to the
        caller, so a bad answer is retried rather than trusted (XL4.2, XL4.3).
        """
        if request.source_lang != self.source.code:
            raise FieldError(
                f"this translator carries {self.source.code!r}, not {request.source_lang!r}"
            )
        if request.target_lang != self.target.code:
            raise FieldError(
                f"this translator carries {self.target.code!r}, not {request.target_lang!r}"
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
        content = self.client.complete(
            (
                {"role": "system", "content": system},
                {"role": "user", "content": payload},
            ),
            response_format=JSON_OBJECT,
        )
        return _parse(content)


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
    "ChatClient",
    "OpenAIChatClient",
    "OpenAITranslator",
]
