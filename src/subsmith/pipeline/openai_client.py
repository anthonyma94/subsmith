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
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from subsmith.languages.profile import LanguageProfile
from subsmith.pipeline import timing
from subsmith.pipeline.audit import AuditRejected, AuditUnavailable
from subsmith.pipeline.concurrency import (
    RATE_LIMIT_RETRIES,
    SERVER_ERROR_RETRIES,
    backoff_seconds,
    default_now,
    limiter_for,
    retry_after_seconds,
)
from subsmith.pipeline.context import scene_context_block
from subsmith.pipeline.glossary import MAX_TERMS, GlossaryError, NominatedTerm, NominatorError
from subsmith.pipeline.labelling import (
    OTHER_LANGUAGE,
    LabellerUnavailable,
    LabelRejected,
    validate_labels,
)
from subsmith.pipeline.localization import (
    LocalizationRejected,
    LocalizationUnavailable,
    validate_flags,
)
from subsmith.pipeline.prompt import compose_prompt
from subsmith.pipeline.protocols import TranslationRequest
from subsmith.pipeline.rescue import (
    ACTIONS,
    RescueAction,
    RescueRejected,
    RescueRequest,
    RescueUnavailable,
)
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

# One call per job, over the decoded lines. The vocabulary is the shipped profiles' tags
# plus `other`, supplied by the caller, so this module names no language.
LABELLING_TEMPLATE = """\
You label subtitle lines with the language each one is spoken in.
Answer with one JSON object and nothing else. Keys are the ids of the transcript lines
exactly as given. Values are one language label per line, chosen from: {allowed}.
Use other for any language not in that list.
Do not translate, merge, drop or renumber a line; label every id exactly once.
"""

LABEL_CORRECTION_TEMPLATE = """

## Correction
Your previous answer was rejected: {error}
Answer again with one JSON object whose keys are exactly the requested ids and whose
values are one allowed label per line.
"""

# One call per job. The headword rule is what keeps an honorific or a plural suffix out of
# its own glossary row: it stays in the line, where the translator can attach it.
NOMINATION_TEMPLATE = """\
You build the glossary and the speech-recogniser hotword list for one subtitled video.
You get the scene context and the transcript the first pass produced (line ids and times).
The recogniser mis-hears names: it writes 千代 where the speaker said ジヒョ, or 温州 where
the fandom name is ワンス. Return the terms a second pass should be nudged toward, so those
lines come out right, and the terms the translator should render consistently.
For each term return:
- "term": the correct spelling in the language the term is spoken in (katakana for a
  Japanese line, hangul for Korean, latin as the group writes it), the form the recogniser
  should write;
- "heard": the wrong spelling the transcript shows for it, or "" when the transcript wrote
  it correctly or never wrote it;
- "lines": the transcript line ids where the term is spoken, heard right or wrong;
- "rendering": the target-language (English) rendering a translator should use; it must
  NOT be the spoken-language spelling: ワンス -> ONCE, ジヒョ -> Jihyo, 도쿄 -> Tokyo;
- "kind": person|place|org|work|dish|term.
Include terms the transcript already wrote correctly, terms it mis-heard, and proper nouns
the scene context names even when the transcript never spelled them ("heard": "",
"lines": []). Give the dictionary form, not an inflected form. Do not include common words
or sentence fragments. At most {limit} terms, most important first.
Answer with one JSON object and nothing else:
{{"terms": [{{"term": "correct spoken spelling", "heard": "transcript spelling or ''",
            "lines": [12], "rendering": "target rendering",
            "kind": "person|place|org|work|dish|term"}}]}}
"""


# One call per job, after translation. Flags only: a line the recogniser or the
# translator clearly got wrong against the scene context (a name the context contradicts,
# a mis-hearing, text that is not a sentence in its language). The fixer is the next
# layer; this prompt's job is an honest flag with a short reason.
LOCALIZATION_TEMPLATE = """\
You check recognised subtitle lines for clear errors against the scene context.
For every line you receive its recognised source text, its language, and (when a
translation exists) the translated text in the target language. Flag a line only for a
clear error:
- a name that contradicts the scene context (wrong person, place, group or title);
- a mis-hearing: words that do not make sense in the language or context;
- text that is not a sentence in the language it is labelled as.
Do not flag a line merely because another translation would read better, because the
slang is lost, or because the speech is short. Most lines are correct.
For a name or word that was mis-heard, also give the correction so a second listening can
be hinted toward it:
- "term": the correct spelling in the line's own language, as the speaker's language
  writes it (katakana for a Japanese line: ジヒョ, ワンス);
- "rendering": the target-language (English) word for it (Jihyo, ONCE, Tokyo).
Leave "term" and "rendering" empty when the error is not a mis-heard name or word.
Answer with one JSON object and nothing else:
{{"flagged": [{{"id": 12, "reason": "one short sentence",
              "term": "ジヒョ", "rendering": "Jihyo"}}]}}
Answer {{"flagged": []}} when nothing is clearly wrong.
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


def _retry_after(error: BaseException) -> str | None:
    """The reply's `Retry-After` header value, case-insensitively, or None."""
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        headers = getattr(error, "headers", None)
    if headers is None:
        return None
    try:
        value = headers.get("retry-after")
        if value is not None:
            return str(value)
        for name in ("Retry-After", "RETRY-AFTER"):
            value = headers.get(name)
            if value is not None:
                return str(value)
    except AttributeError:
        return None
    return None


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
        with timing.timed(f"gateway_{call}"):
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
    sleep: Callable[[float], None] = field(default=time.sleep, repr=False, compare=False)
    now: Callable[[], float] = field(default=default_now, repr=False, compare=False)
    jitter: Callable[[], float] = field(default=random.random, repr=False, compare=False)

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
        """Send one completion request and return the assistant content.

        The request holds one slot of this provider endpoint's limiter. A 429 or 5xx
        reply lowers the limiter's allowance and is retried after `Retry-After` when the
        reply carries one, otherwise after a jittered exponential backoff, bounded by the
        retry constants; an exhausted retry raises the `RequestFailed` the caller saw
        before. Any other status is not retried.
        """
        request: dict[str, Any] = {
            "model": self.model,
            "messages": [dict(message) for message in messages],
            "temperature": temperature,
        }
        if response_format is not None:
            request["response_format"] = dict(response_format)
        limiter = limiter_for(self.base_url)
        rate_limited_retries = 0
        server_error_retries = 0
        while True:
            try:
                with limiter.slot():
                    client = self._client()
                    response = client.chat.completions.create(**request)
                    content = response.choices[0].message.content
            except RequestFailed:
                raise
            except Exception as error:  # the SDK boundary: nothing under it is ours to trust
                refusal = content_refusal(error)
                if refusal is not None:
                    raise ProviderRefusal(refusal, call="chat") from error
                status = _status_code(error)
                if status == 429:
                    limiter.rate_limited()
                    if rate_limited_retries < RATE_LIMIT_RETRIES:
                        self._wait(error, attempt=rate_limited_retries)
                        rate_limited_retries += 1
                        continue
                    raise RequestFailed(f"request to {self.base_url} failed: {error}") from error
                if status is not None and 500 <= status <= 599:
                    limiter.server_error()
                    if server_error_retries < SERVER_ERROR_RETRIES:
                        self._wait(error, attempt=server_error_retries)
                        server_error_retries += 1
                        continue
                    raise RequestFailed(f"request to {self.base_url} failed: {error}") from error
                raise RequestFailed(f"request to {self.base_url} failed: {error}") from error
            limiter.success()
            break
        if not isinstance(content, str) or not content.strip():
            raise RequestFailed(f"{self.base_url} returned an empty message")
        return content

    def _wait(self, error: BaseException, *, attempt: int) -> None:
        """Sleep the server's `Retry-After` when present, else the jittered backoff."""
        header = retry_after_seconds(_retry_after(error), now=self.now())
        delay = header if header is not None else backoff_seconds(attempt, rng=self.jitter)
        self.sleep(delay)

    def _client(self) -> Any:
        if self.client_factory is not None:
            return self.client_factory(
                base_url=self.base_url, api_key=self.api_key, timeout=self.timeout_s
            )
        try:
            import openai
        except ImportError as error:
            raise RequestFailed("the openai package is not installed") from error
        return openai.OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=self.timeout_s,
            max_retries=0,
        )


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
    """`Translator` over an OpenAI-compatible endpoint, composing the prompt itself.

    One translator serves one target; `sources` maps every shipped source tag the job can
    translate from to its profile, so each request composes the prompt from its own line's
    source profile and the target profile.
    """

    client: ChatClient
    target: LanguageProfile
    sources: Mapping[str, LanguageProfile]

    def __post_init__(self) -> None:
        sources = dict(self.sources)
        for tag, profile in sources.items():
            if not isinstance(profile, LanguageProfile):
                raise FieldError(
                    f"translator source {tag!r} must be a LanguageProfile, got"
                    f" {type(profile).__name__}"
                )
            if str(profile.tag) != tag:
                raise FieldError(
                    f"translator source key {tag!r} does not match profile tag {profile.tag}"
                )
        object.__setattr__(self, "sources", sources)

    def translate(self, request: TranslationRequest) -> Mapping[str, object]:
        """Compose the request, ask for a JSON object, and return the parsed answer.

        The answer is parsed but not validated here: the id-set check belongs to the
        caller, so a bad answer is retried rather than trusted.
        """
        if request.target_lang != str(self.target.tag):
            raise FieldError(
                f"this translator carries {str(self.target.tag)!r}, not {request.target_lang!r}"
            )
        tags = [tag.strip().lower() for tag in request.source_lang.split("+") if tag.strip()]
        profiles = []
        for tag in tags:
            found = self.sources.get(tag)
            if found is None:
                raise FieldError(f"this translator has no source profile for {tag!r}")
            profiles.append(found)
        if not profiles:
            raise FieldError(f"this translator has no source profile for {request.source_lang!r}")
        labels = {unit.language.strip().lower() for unit in request.units if unit.language}
        system = compose_prompt(
            profiles[0] if len(profiles) == 1 else profiles,
            self.target,
            context=request.context,
            glossary=request.glossary,
            previous_lines=request.previous_lines,
        )
        feedback = request.feedback.strip()
        if feedback:
            system += CORRECTION_TEMPLATE.format(error=feedback)
        if len(labels) > 1:
            payload = json.dumps(
                {
                    str(unit.id): {"lang": unit.language or "other", "text": unit.text}
                    for unit in request.units
                },
                ensure_ascii=False,
            )
        else:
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
class OpenAILanguageLabeller:
    """`LanguageLabeller` over an OpenAI-compatible endpoint, one call per transcript.

    The reply is validated to exactly one label per decoded line, chosen from the allowed
    vocabulary (shipped tags plus `other`); an invalid reply gets one retry carrying the
    validator's complaint, and any failure raises `LabellingError` so the caller can fall
    back to the local speech-run detector without changing which lines it keeps.
    """

    client: ChatClient
    allowed: tuple[str, ...]

    def __post_init__(self) -> None:
        allowed = tuple(label.strip().lower() for label in self.allowed if label.strip())
        if OTHER_LANGUAGE not in allowed:
            allowed = (*allowed, OTHER_LANGUAGE)
        if not allowed:
            raise FieldError("labeller needs at least one allowed label")
        object.__setattr__(self, "allowed", allowed)

    def label(
        self,
        segments: Sequence[Segment],
        *,
        context: str = "",
    ) -> Mapping[int, str]:
        """Ask once for one label per decoded line, with the job's context supplied."""
        if not segments:
            return {}
        system = LABELLING_TEMPLATE.format(allowed=", ".join(self.allowed))
        scene_block = scene_context_block(context)
        if scene_block:
            system = f"{system}\n{scene_block}\n"
        payload = json.dumps(
            {str(segment.id): segment.text for segment in segments}, ensure_ascii=False
        )
        system_with_correction = system
        ids = tuple(segment.id for segment in segments)
        for attempt in (1, 2):
            try:
                content = _complete(
                    self.client,
                    (
                        {"role": "system", "content": system_with_correction},
                        {"role": "user", "content": payload},
                    ),
                    call="label",
                )
            except RequestFailed as error:
                raise LabellerUnavailable(str(error)) from error
            try:
                answer = _parse(content)
                return validate_labels(answer, ids, allowed=self.allowed)
            except (ResponseRejected, LabelRejected) as error:
                if attempt == 2:
                    raise LabelRejected(str(error)) from error
                system_with_correction = system + LABEL_CORRECTION_TEMPLATE.format(error=error)
        raise AssertionError("the retry loop returns or raises")


@dataclass(frozen=True, slots=True)
class OpenAITermNominator:
    """`TermNominator` over an OpenAI-compatible endpoint, one call per job."""

    client: ChatClient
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
        scene_block = scene_context_block(context)
        prefix = f"{scene_block}\n\n" if scene_block else ""
        user = f"{prefix}Transcript:\n{transcript}"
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


MEANING_PICKER_TEMPLATE = """\
You compare candidate transcripts of the same spoken subtitle line, made from two or three
different cuts of the audio by a speech recogniser. The cuts can change which language the
recogniser chose, so candidates may differ in language as well as words.
You get the scene context, a short hotword list, the line's span, and the candidates
labelled A, B, C..., each with the language it was written in and where its audio cut
came from.
Decide which candidate is the most likely transcription of what was actually said, judged
BY MEANING against the scene context and the hotword list, not by which one reads more
cleanly or sounds more natural. For example, if the context says the members introduce
themselves, a candidate naming a member from the context is more likely than one naming a
stranger or a common word, even if the other reads better.
Answer with one JSON object and nothing else:
{"choice": "A", "reason": "one short sentence"}
Use "A" for the original when none of the others is clearly more likely.
"""


@dataclass(frozen=True, slots=True)
class OpenAIMeaningPicker:
    """`MeaningPicker` over an OpenAI-compatible endpoint, one call per flagged line."""

    client: ChatClient

    def pick(
        self,
        segment: Segment,
        candidates: Sequence[Any],
        *,
        context: str = "",
        hotwords: Sequence[str] = (),
    ) -> int | None:
        if len(candidates) < 2:
            return None
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        system = MEANING_PICKER_TEMPLATE
        scene_block = scene_context_block(context)
        if scene_block:
            system = f"{system}\n{scene_block}\n"
        lines = [
            f"{letters[index]}: {candidate.language or '?'} ({candidate.origin}): {candidate.text}"
            for index, candidate in enumerate(candidates)
        ]
        user = (
            f"Hotwords: {', '.join(hotwords) or '(none)'}\n"
            f"Line at {segment.start_ms / 1000:.1f}-{segment.end_ms / 1000:.1f} s:\n"
            + "\n".join(lines)
        )
        try:
            content = _complete(
                self.client,
                (
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ),
                call="pick",
            )
        except RequestFailed:
            return None
        try:
            answer = json.loads(content)
        except json.JSONDecodeError:
            return None
        choice = answer.get("choice") if isinstance(answer, dict) else None
        if not isinstance(choice, str) or len(choice.strip()) != 1:
            return None
        index = letters.find(choice.strip().upper())
        if index < 0 or index >= len(candidates):
            return None
        return index


@dataclass(frozen=True, slots=True)
class OpenAILineLocalizer:
    """`LineLocalizer` over an OpenAI-compatible endpoint, one call per job."""

    client: ChatClient

    def check(
        self,
        segments: Sequence[Segment],
        *,
        context: str = "",
        translations: Mapping[int, str] | None = None,
    ) -> tuple[Any, ...]:
        values = dict(translations or {})
        if not segments:
            return ()
        system = LOCALIZATION_TEMPLATE
        scene_block = scene_context_block(context)
        if scene_block:
            system = f"{system}\n{scene_block}\n"
        lines = [
            {
                "id": segment.id,
                "language": segment.language or "",
                "text": segment.text,
                **({"translation": values[segment.id]} if segment.id in values else {}),
            }
            for segment in segments
        ]
        payload = json.dumps(lines, ensure_ascii=False)
        ids = tuple(segment.id for segment in segments)
        system_with_correction = system
        for attempt in (1, 2):
            try:
                content = _complete(
                    self.client,
                    (
                        {"role": "system", "content": system_with_correction},
                        {"role": "user", "content": payload},
                    ),
                    call="localize",
                )
            except RequestFailed as error:
                raise LocalizationUnavailable(str(error)) from error
            try:
                return validate_flags(_parse(content), ids)
            except (ResponseRejected, LocalizationRejected) as error:
                if attempt == 2:
                    raise LocalizationRejected(str(error)) from error
                system_with_correction = system + LOCALIZATION_CORRECTION_TEMPLATE.format(
                    error=error
                )
        raise AssertionError("the retry loop returns or raises")


LOCALIZATION_CORRECTION_TEMPLATE = """

## Correction
Your previous answer was rejected: {error}
Answer again with one JSON object of the shape above, naming only ids that were given.
"""


# One call per target, after translation, over the whole transcript: the final subtitle
# text beside the source line it came from, the job's glossary rows and the scene
# context. The subtitle alone cannot show a defect upstream of translation; the source
# beside it can. The prompt names the target language from the target profile, so a job
# into any target gets the same template. A recheck carries the earlier flag (`earlier`)
# so it judges whether the candidate resolves that flag, not the line from nothing.
OUTPUT_REVIEW_TEMPLATE = """\
You check the final {target} subtitles of one video. For every line you receive its id,
the language it is spoken in, the recognised source text, and the final subtitle text a
viewer will read. You also receive the video's scene context and a glossary of terms
(source term, the target-language rendering it must take, and a note).

Judge the subtitle text, what the viewer reads. The recognised source line is evidence
of what was said; the glossary and the scene context are evidence of the correct names,
places and terms.

Flag a line only when the final subtitle is wrong in meaning or spelling:
- "term": the subtitle gets a name or word wrong (a person, group, place, work or venue
  that contradicts the glossary or the context); give the correct spelling in the source
  language as "term" and the target-language word as "rendering";
- "glossary": the subtitle renders a glossary term in a way other than the glossary row
  gives; give the row's rendering;
- "meaning": the subtitle says something the speech does not, or renders the source
  wrongly (a wrong word, an untranslated phrase, a sentence collapsed into an unrelated
  word);
- "dropped": the subtitle drops a word or clause the speech carries;
- "blank": the subtitle is empty.

Do not flag a line only because the recognised source line is mis-heard or labelled in
the wrong language when the subtitle itself is right: the viewer reads the subtitle. Do
not flag a line for wording preference alone: flag when a meaning or a spelling is
wrong, not when another phrasing would read more cleanly.
For a wrong name or term give the correction:
- "term": the correct spelling in the source language as that language writes it;
- "rendering": the rendering from the glossary or the context.
Leave "term" and "rendering" empty when the problem is not a name or term.
Answer with one JSON object and nothing else:
{{"flagged": [{{"id": 12, "kind": "term", "reason": "one short sentence",
              "term": "...", "rendering": "..."}}]}}
Answer {{"flagged": []}} when every subtitle reads right.
"""


# What a recheck adds: the flag the candidate answers. The correction in it is taken as
# given unless the glossary, the scene context or another shown line contradicts it.
OUTPUT_RECHECK_TEMPLATE = """
## Earlier review of line {line_id}
{flag}
Judge whether the candidate subtitle for line {line_id} below resolves that flag. The
correction in the earlier flag is given unless it contradicts the glossary, the scene
context, or another line in the transcript. Lines other than line {line_id} are evidence
only: flag only line {line_id}, and answer {{"flagged": []}} when the candidate resolves
the flag.
"""


OUTPUT_REVIEW_CORRECTION_TEMPLATE = """

## Correction
Your previous answer was rejected: {error}
Answer again with one JSON object of the shape above, naming only ids that were given.
"""


@dataclass(frozen=True, slots=True)
class OpenAIOutputReviewer:
    """`OutputReviewer` over an OpenAI-compatible endpoint, one call per target."""

    client: ChatClient

    def review(
        self,
        lines: Sequence[Any],
        *,
        context: str = "",
        target_language: str = "",
        glossary: Sequence[Any] = (),
        earlier: Any = None,
    ) -> tuple[Any, ...]:
        if not lines:
            return ()
        target = target_language.strip() or "target-language"
        system = OUTPUT_REVIEW_TEMPLATE.format(target=target)
        scene_block = scene_context_block(context)
        if scene_block:
            system = f"{system}\n{scene_block}\n"
        if earlier is not None:
            system += OUTPUT_RECHECK_TEMPLATE.format(
                line_id=earlier.line_id,
                flag=json.dumps(earlier.to_dict(), ensure_ascii=False),
            )
        payload = json.dumps(
            {
                "glossary": [row.to_dict() for row in glossary],
                "lines": [
                    {
                        "id": line.line_id,
                        "language": line.language or "",
                        "source": line.source,
                        "subtitle": line.text,
                    }
                    for line in lines
                ],
            },
            ensure_ascii=False,
        )
        ids = tuple(line.line_id for line in lines)
        system_with_correction = system
        for attempt in (1, 2):
            try:
                content = _complete(
                    self.client,
                    (
                        {"role": "system", "content": system_with_correction},
                        {"role": "user", "content": payload},
                    ),
                    call="review",
                )
            except RequestFailed as error:
                raise AuditUnavailable(str(error)) from error
            try:
                return validate_flags(_parse(content), ids)
            except (ResponseRejected, LocalizationRejected) as error:
                if attempt == 2:
                    raise AuditRejected(str(error)) from error
                system_with_correction = system + OUTPUT_REVIEW_CORRECTION_TEMPLATE.format(
                    error=error
                )
        raise AssertionError("the retry loop returns or raises")


# The rescue orchestrator: one action per step for one line the audit flagged and could
# not fix. The closed action set keeps it to the two tools and one way to finish.
RESCUE_TEMPLATE = """\
You are repairing one subtitle line of a video. The automatic checks flagged it as wrong
and their re-translation did not fix it. Each step you choose one action, and the tool's
result comes back as an observation before your next choice.

Actions:
- {"action": "listen", "language": "<language code>"} re-decodes the line's own audio in
  that language and returns the spoken text. Use the line's own language unless the
  transcript looks like it was read in the wrong language.
- {"action": "translate", "text": "<source-language text>"} translates one candidate text
  for this line into the target language and returns the subtitle text.
- {"action": "accept", "text": "<final subtitle text>"} finishes the line: that exact text
  becomes the subtitle. Accept only a text you have seen an observation for, or a direct
  correction of the current subtitle.
- {"action": "give_up"} finishes the line unchanged. Use it when no action can help.

Answer with one JSON object and nothing else, for example:
{"action": "listen", "language": "ja"}
The observations are ordered as they happened; "no speech" means that decode found no
speech in the line's span.
"""


RESCUE_CORRECTION_TEMPLATE = """

## Correction
Your previous answer was rejected: {error}
Answer again with one JSON object of the shape above.
"""


@dataclass(frozen=True, slots=True)
class OpenAIRescueModel:
    """`RescueModel` over an OpenAI-compatible endpoint, one action per call."""

    client: ChatClient

    def act(self, request: RescueRequest) -> RescueAction:
        system = RESCUE_TEMPLATE
        payload = json.dumps(request.to_dict(), ensure_ascii=False)
        system_with_correction = system
        for attempt in (1, 2):
            try:
                content = _complete(
                    self.client,
                    (
                        {"role": "system", "content": system_with_correction},
                        {"role": "user", "content": payload},
                    ),
                    call="rescue",
                )
            except RequestFailed as error:
                raise RescueUnavailable(str(error)) from error
            try:
                return _parse_rescue_action(_parse(content))
            except (ResponseRejected, RescueRejected) as error:
                if attempt == 2:
                    raise RescueRejected(str(error)) from error
                system_with_correction = system + RESCUE_CORRECTION_TEMPLATE.format(error=error)
        raise AssertionError("the retry loop returns or raises")


def _parse_rescue_action(answer: Mapping[str, object]) -> RescueAction:
    """One rescue action from the model's JSON object, refusing anything outside the set."""
    if not isinstance(answer, Mapping):
        raise RescueRejected("the rescue answer is not a JSON object")
    allowed = {"action", "language", "text"}
    unknown = sorted(set(answer) - allowed)
    if unknown:
        raise RescueRejected(f"the rescue answer has unknown field(s): {', '.join(unknown)}")
    kind = answer.get("action")
    if not isinstance(kind, str) or kind not in ACTIONS:
        raise RescueRejected(f"action must be one of {', '.join(ACTIONS)}, got {kind!r}")
    language = answer.get("language", "")
    text = answer.get("text", "")
    if language is None:
        language = ""
    if text is None:
        text = ""
    if not isinstance(language, str) or not isinstance(text, str):
        raise RescueRejected("language and text must be strings")
    if kind != "listen" and language.strip():
        raise RescueRejected("language is only allowed on a listen action")
    if kind in ("translate", "accept") and not text.strip():
        raise RescueRejected(f"a {kind} action needs a non-blank text")
    if kind in ("listen", "give_up") and text.strip():
        raise RescueRejected("text is only allowed on a translate or accept action")
    return RescueAction(kind=kind, language=language.strip().lower(), text=text)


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
        heard = item.get("heard", "")
        raw_lines = item.get("lines", [])
        line_ids: list[int] = []
        if isinstance(raw_lines, list):
            for value in raw_lines:
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    line_ids.append(value)
                elif isinstance(value, str) and value.isdigit():
                    line_ids.append(int(value))
        try:
            terms.append(
                NominatedTerm(
                    term=term,
                    rendering=rendering if isinstance(rendering, str) else "",
                    kind=kind if isinstance(kind, str) else "",
                    heard=heard if isinstance(heard, str) else "",
                    lines=tuple(dict.fromkeys(line_ids)),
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
    "LABELLING_TEMPLATE",
    "LABEL_CORRECTION_TEMPLATE",
    "LOCALIZATION_CORRECTION_TEMPLATE",
    "LOCALIZATION_TEMPLATE",
    "MEANING_PICKER_TEMPLATE",
    "NOMINATION_TEMPLATE",
    "OUTPUT_RECHECK_TEMPLATE",
    "OUTPUT_REVIEW_CORRECTION_TEMPLATE",
    "OUTPUT_REVIEW_TEMPLATE",
    "REFUSAL_MARKERS",
    "REFUSAL_STATUSES",
    "RESCUE_CORRECTION_TEMPLATE",
    "RESCUE_TEMPLATE",
    "ChatClient",
    "OpenAIChatClient",
    "OpenAILanguageLabeller",
    "OpenAILineLocalizer",
    "OpenAIMeaningPicker",
    "OpenAIOutputReviewer",
    "OpenAIRescueModel",
    "OpenAITermNominator",
    "OpenAITranslator",
    "chat_client_from_settings",
    "content_refusal",
]
