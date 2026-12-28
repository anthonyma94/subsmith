"""Translate: chunk by id, ask, validate, retry once, then fall back per id.

A translation answer is keyed by the string form of the segment id, so the only
thing this module trusts about a model is text that arrived under an id it asked for. It
never trusts a whole answer: a payload that misses an id, adds one, renumbers one or
carries a non-string value is rejected wholesale, because a partly believable answer is
how an invented cue reaches an SRT.

The retry is one request with the validator's own words appended. If that fails,
each id in the rejected chunk is asked for alone; an id that still fails keeps
its source text and is flagged for QA, and the job moves on to the fit stage.

`translated.json` is rewritten atomically after every chunk, so a network drop or a kill
never corrupts it. A file from a run that died between chunks does not cover every segment,
so `load_translated` rejects it and the translate stage restarts from the first chunk; a
complete file is reused only when its fingerprint matches the segments, language pair,
context and glossary it was made for. `TranslationUnit` carries an id and text and nothing
else, and neither the request nor the answer carries a time.

The network itself lives next door in `openai_client.py`; this module talks to the
`Translator` protocol only.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from pydantic import ConfigDict, RootModel, ValidationError, ValidationInfo, model_validator

from subsmith.pipeline.protocols import (
    ProgressCallback,
    TranslationRequest,
    TranslationUnit,
    Translator,
)
from subsmith.pipeline.types import FieldError, Segment

# One request per chunk of twenty cues: small enough that a chunk which fails validation
# re-asks only twenty lines, large enough to amortize the cost of the request itself.
CHUNK_SIZE = 20

# One first attempt and one retry. A third chunk-level attempt would be asking the same
# question again; the per-id fallback is the better use of that call.
MAX_ATTEMPTS = 2

# The attempt number recorded for a line that came from the per-id fallback.
FALLBACK_ATTEMPT = MAX_ATTEMPTS + 1

# Translation: the previous three finished lines go into the prompt for cohesion.
PREVIOUS_LINE_LIMIT = 3

TRANSLATED_FILENAME = "translated.json"

# The QA flag a line carries when it stayed in the source language.
UNTRANSLATED = "untranslated"

CHUNK_OK = "ok"
CHUNK_FALLBACK = "fallback"
CHUNK_FAILED = "failed"


class TranslationError(Exception):
    """Translation could not produce trustworthy text, and says why."""


class RequestFailed(TranslationError):
    """The endpoint could not be reached, or answered with nothing usable as text."""


class ResponseRejected(TranslationError):
    """The answer reached us but is not the exact id set with string values."""


class ProviderRefusal(TranslationError):
    """The provider refused a request on content policy.

    Not a transport failure: retrying or rephrasing asks the same question again, so this
    propagates out of the chunk retry and the per-id fallback and stops the run. `call`
    names the kind of request (`translate`, `glossary`, `onscreen`), filled in by the stage
    that made it.
    """

    def __init__(self, message: str, *, call: str = "") -> None:
        super().__init__(message)
        self.call = call


@dataclass(frozen=True, slots=True)
class Chunk:
    """A slice of up to 20 lines in transcript order; its units may mix source languages."""

    index: int
    units: tuple[TranslationUnit, ...]
    language: str = ""

    @property
    def ids(self) -> tuple[int, ...]:
        return tuple(unit.id for unit in self.units)


def source_lang_header(segments: Sequence[Segment]) -> str:
    """The `source_lang` header of `translated.json`: the distinct line labels, sorted.

    A single-language job keeps the one tag; a file whose speech changes language reports
    every source label it was translated from, joined with `+`.
    """
    labels = sorted({(segment.language or "other").strip().lower() for segment in segments})
    return "+".join(labels)


def chunk_segments(segments: Sequence[Segment], *, size: int = CHUNK_SIZE) -> list[Chunk]:
    """Split segments into chunks of at most `size` in transcript order.

    A chunk may hold several source languages: a clip whose speech alternates between
    languages would otherwise send one request per line (48 single-line requests out of 73
    on the 650 s clip). Each unit carries its own language label, and the chunk's
    `language` is its distinct labels sorted and joined with `+`, so the translator can
    name every source language in the prompt and tag each line.

    Refusing is better than repairing here: a repeated id means the transcriber or an
    earlier stage produced a list this stage cannot key an answer against, and a line
    without a language label cannot be composed into a prompt.
    """
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise FieldError(f"chunk size must be a positive int, got {size!r}")
    if isinstance(segments, str | bytes) or not isinstance(segments, Sequence):
        raise FieldError("translation needs a sequence of Segment")
    if not segments:
        raise FieldError("translation has no segments to translate")

    seen: set[int] = set()
    units: list[TranslationUnit] = []
    for segment in segments:
        if not isinstance(segment, Segment):
            raise FieldError(f"translation expects Segment values, got {type(segment).__name__}")
        if segment.id in seen:
            raise FieldError(f"segment ids repeat: {segment.id}")
        seen.add(segment.id)
        if segment.language is None or not segment.language.strip():
            raise FieldError(f"segment {segment.id} has no language label")
        language = segment.language.strip().lower()
        units.append(TranslationUnit(id=segment.id, text=segment.text, language=language))

    chunks: list[Chunk] = []
    for start in range(0, len(units), size):
        group = tuple(units[start : start + size])
        labels = sorted({unit.language for unit in group})
        chunks.append(Chunk(index=len(chunks), units=group, language="+".join(labels)))
    return chunks


def _canonical_id(key: object) -> int | None:
    """The int an answer key stands for, or None when the key is not a plain id."""
    if isinstance(key, bool):
        return None
    if isinstance(key, int):
        return key if key >= 0 else None
    if not isinstance(key, str) or not key.isascii() or not key.isdigit():
        return None
    number = int(key)
    return number if str(number) == key else None


class _Answer(RootModel[dict[int, str]]):
    """The model's answer, checked against the ids the request asked for.

    The expected set arrives through the validation context, so the model is plain data
    and the rule stays with the request that owns it. A key that does not spell its id
    exactly (``"01"``) is a renumbering even though it coerces to the same int.
    """

    model_config = ConfigDict(frozen=True)

    @model_validator(mode="before")
    @classmethod
    def _exact_id_set(cls, data: object, info: ValidationInfo) -> object:
        context = info.context if isinstance(info.context, dict) else {}
        expected = context.get("ids")
        if not isinstance(expected, frozenset):
            raise ValueError("an answer can only be checked against the requested ids")
        if not isinstance(data, Mapping):
            raise ValueError(f"response is not a JSON object, got {type(data).__name__}")

        problems: list[str] = []
        lines: dict[int, str] = {}
        for raw_key, raw_value in data.items():
            key = _canonical_id(raw_key)
            if key is None:
                problems.append(f"key {raw_key!r} is not a canonical id")
                continue
            if key in lines:
                problems.append(f"id {key} appears twice")
                continue
            if isinstance(raw_value, bool) or not isinstance(raw_value, str):
                problems.append(f"id {key} has a non-string value ({type(raw_value).__name__})")
                continue
            text = raw_value.strip()
            if not text:
                problems.append(f"id {key} is blank")
                continue
            lines[key] = text

        missing = sorted(expected - set(lines))
        extra = sorted(set(lines) - expected)
        if missing:
            problems.append(f"missing ids: {', '.join(str(value) for value in missing)}")
        if extra:
            problems.append(f"unexpected ids: {', '.join(str(value) for value in extra)}")
        if problems:
            raise ValueError("; ".join(problems))
        return lines


def _summarise(error: ValidationError) -> str:
    messages: list[str] = []
    for item in error.errors():
        message = str(item.get("msg", "the answer did not validate"))
        if message.startswith("Value error, "):
            message = message[len("Value error, ") :]
        messages.append(message)
    return "; ".join(messages) or "the answer did not validate"


def validate_translation(payload: object, ids: Sequence[int]) -> dict[int, str]:
    """Validate one answer against the exact id set and return id to text.

    Raises `ResponseRejected` with a message a retry can hand back to the model. Nothing
    the endpoint said survives a rejection, which is what keeps an extra or renumbered id
    out of `translated.json`.
    """
    try:
        answer = _Answer.model_validate(payload, context={"ids": frozenset(ids)})
    except ValidationError as error:
        raise ResponseRejected(_summarise(error)) from error
    return dict(answer.root)


@dataclass(frozen=True, slots=True)
class TranslationEntry:
    """One line of `translated.json`: the text and how it was produced."""

    text: str
    chunk: int
    attempt: int
    qa_flags: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    """What happened to one chunk, in the form the QA report reads back."""

    index: int
    ids: tuple[int, ...]
    status: str
    attempts: int
    failed_ids: tuple[int, ...] = ()
    error: str = ""


@dataclass(frozen=True, slots=True)
class TranslationResult:
    """The finished job: text per id, plus the record of which call produced it."""

    source_lang: str
    target_lang: str
    entries: Mapping[int, TranslationEntry]
    chunks: tuple[ChunkRecord, ...]
    calls: int
    fingerprint: str = ""

    @property
    def translations(self) -> dict[int, str]:
        return {key: entry.text for key, entry in self.entries.items()}

    @property
    def failed_ids(self) -> tuple[int, ...]:
        return tuple(key for key, entry in self.entries.items() if entry.qa_flags)

    def document(self) -> dict[str, Any]:
        """The `translated.json` shape: id to text plus chunk and attempt per line."""
        return {
            "fingerprint": self.fingerprint,
            "source_lang": self.source_lang,
            "target_lang": self.target_lang,
            "translations": {
                str(key): {
                    "text": entry.text,
                    "chunk": entry.chunk,
                    "attempt": entry.attempt,
                    "qa_flags": list(entry.qa_flags),
                }
                for key, entry in self.entries.items()
            },
            "chunks": [
                {
                    "index": record.index,
                    "ids": list(record.ids),
                    "status": record.status,
                    "attempts": record.attempts,
                    "failed_ids": list(record.failed_ids),
                    "error": record.error,
                }
                for record in self.chunks
            ],
        }


class _Calls:
    """Counts every request the job makes, including retries and fallbacks."""

    def __init__(self) -> None:
        self.count = 0

    def ask(self, translator: Translator, request: TranslationRequest) -> Mapping[str, object]:
        self.count += 1
        return translator.translate(request)


def _ask_chunk(
    chunk: Chunk,
    request: TranslationRequest,
    translator: Translator,
    calls: _Calls,
) -> tuple[dict[int, str], int, str]:
    """Ask for the whole chunk, at most `MAX_ATTEMPTS` times.

    A validation failure is retried with its own wording appended, because the model can
    often fix a missing or extra id when told which one. A transport failure is
    retried without a correction: nothing was wrong with the prompt.
    """
    texts: dict[int, str] = {}
    reason = ""
    attempt = 0
    while attempt < MAX_ATTEMPTS:
        attempt += 1
        try:
            texts = validate_translation(calls.ask(translator, request), chunk.ids)
        except ResponseRejected as rejected:
            reason = str(rejected)
            request = replace(request, feedback=reason)
            continue
        except RequestFailed as failed:
            reason = str(failed)
            request = replace(request, feedback="")
            continue
        return texts, attempt, ""
    return {}, attempt, reason


def _ask_one(
    unit: TranslationUnit,
    request: TranslationRequest,
    translator: Translator,
    calls: _Calls,
) -> str | None:
    """Ask for one id alone. None means it failed again and keeps its source text."""
    try:
        answer = calls.ask(translator, replace(request, units=(unit,), feedback=""))
        return validate_translation(answer, (unit.id,))[unit.id]
    except RequestFailed, ResponseRejected:
        return None


def translation_fingerprint(
    segments: Sequence[Segment],
    *,
    target_lang: str,
    context: str = "",
    glossary: Sequence[tuple[str, str]] = (),
) -> str:
    """The identity of everything one translate stage reads besides the endpoint."""
    payload = {
        "target_lang": target_lang,
        "context": context,
        "segments": [
            [segment.id, segment.text, (segment.language or "").strip().lower()]
            for segment in segments
        ],
        "glossary": [list(pair) for pair in glossary],
    }
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _chunk_glossary(
    chunk: Chunk, glossary: Sequence[tuple[str, str]]
) -> tuple[tuple[str, str], ...]:
    """Every glossary row with a source term, in every chunk (GL3.3).

    A row whose term does not occur literally in this chunk's lines still applies here: a
    homophone the recogniser spelled differently (ワンス for ONCE, 千代 for Jihyo) is
    exactly the row a chunk needs, so no row is filtered by chunk text.
    """
    return tuple((term, rendering) for term, rendering in glossary if term.strip())


def translate_segments(
    segments: Sequence[Segment],
    translator: Translator,
    *,
    target_lang: str,
    output_path: Path,
    context: str = "",
    glossary: Sequence[tuple[str, str]] = (),
    chunk_size: int = CHUNK_SIZE,
    on_progress: ProgressCallback | None = None,
) -> TranslationResult:
    """Translate every segment and write `translated.json` after each chunk.

    Chunks are in transcript order (up to `chunk_size` lines) and may mix source
    languages; each request names every source language in the chunk and tags each line
    with its own, and the target. A failed chunk is recorded with its ids rather than
    dropped, and every write carries a fingerprint of the inputs so resume can tell
    whether the file still
    applies. `on_progress` is called once per finished chunk with the finished count and
    the planned chunk count, which is the translate stage's progress source.
    """
    chunks = chunk_segments(segments, size=chunk_size)
    path = Path(output_path)
    source_lang = source_lang_header(segments)
    fingerprint = translation_fingerprint(
        segments,
        target_lang=target_lang,
        context=context,
        glossary=glossary,
    )
    entries: dict[int, TranslationEntry] = {}
    records: list[ChunkRecord] = []
    previous: deque[str] = deque(maxlen=PREVIOUS_LINE_LIMIT)
    calls = _Calls()

    for chunk in chunks:
        request = TranslationRequest(
            units=chunk.units,
            source_lang=chunk.language,
            target_lang=target_lang,
            context=context,
            glossary=_chunk_glossary(chunk, glossary),
            previous_lines=tuple(previous),
        )
        texts, attempts, error = _ask_chunk(chunk, request, translator, calls)
        failed: list[int] = []
        fell_back = False

        for unit in chunk.units:
            if unit.id in texts:
                continue
            fell_back = True
            recovered = _ask_one(unit, request, translator, calls)
            if recovered is None:
                failed.append(unit.id)
                entries[unit.id] = TranslationEntry(
                    text=unit.text,
                    chunk=chunk.index,
                    attempt=FALLBACK_ATTEMPT,
                    qa_flags=(UNTRANSLATED,),
                )
                continue
            texts[unit.id] = recovered
            entries[unit.id] = TranslationEntry(
                text=recovered, chunk=chunk.index, attempt=FALLBACK_ATTEMPT
            )

        for unit in chunk.units:
            if unit.id not in entries:
                entries[unit.id] = TranslationEntry(
                    text=texts[unit.id], chunk=chunk.index, attempt=attempts
                )

        if failed:
            status = CHUNK_FAILED
        elif fell_back:
            status = CHUNK_FALLBACK
        else:
            status = CHUNK_OK
        records.append(
            ChunkRecord(
                index=chunk.index,
                ids=chunk.ids,
                status=status,
                attempts=attempts,
                failed_ids=tuple(failed),
                error=error,
            )
        )

        previous.extend(entries[unit.id].text for unit in chunk.units)
        write_translated(
            path,
            TranslationResult(
                source_lang=source_lang,
                target_lang=target_lang,
                entries=dict(entries),
                chunks=tuple(records),
                calls=calls.count,
                fingerprint=fingerprint,
            ),
        )
        if on_progress is not None:
            on_progress(chunk.index + 1, len(chunks))

    return TranslationResult(
        source_lang=source_lang,
        target_lang=target_lang,
        entries=dict(entries),
        chunks=tuple(records),
        calls=calls.count,
        fingerprint=fingerprint,
    )


def _ask_line(
    segment: Segment,
    text: str,
    translator: Translator,
    *,
    target_lang: str,
    feedback: str,
    context: str,
    glossary: Sequence[tuple[str, str]],
    previous_lines: Sequence[str],
) -> str | None:
    """Ask the translator for one line's `text`; the answer, or None when blank or failed."""
    unit = TranslationUnit(
        id=segment.id,
        text=text,
        language=(segment.language or "").strip().lower(),
    )
    request = TranslationRequest(
        units=(unit,),
        source_lang=unit.language or source_lang_header((segment,)),
        target_lang=target_lang,
        context=context,
        glossary=_chunk_glossary(Chunk(index=0, units=(unit,), language=unit.language), glossary),
        previous_lines=tuple(previous_lines),
        feedback=feedback,
    )
    calls = _Calls()
    texts, _attempts, _error = _ask_chunk(
        Chunk(index=0, units=(unit,), language=unit.language), request, translator, calls
    )
    answer = texts.get(segment.id)
    if answer is None or not answer.strip():
        return None
    return answer


def translate_text(
    segment: Segment,
    text: str,
    translator: Translator,
    *,
    target_lang: str,
    context: str = "",
    glossary: Sequence[tuple[str, str]] = (),
    previous_lines: Sequence[str] = (),
) -> str | None:
    """Translate one free-text candidate for `segment` into the target language."""
    return _ask_line(
        segment,
        text,
        translator,
        target_lang=target_lang,
        feedback="",
        context=context,
        glossary=glossary,
        previous_lines=previous_lines,
    )


def retranslate_line(
    segment: Segment,
    translator: Translator,
    *,
    target_lang: str,
    current: str,
    feedback: str,
    context: str = "",
    glossary: Sequence[tuple[str, str]] = (),
    previous_lines: Sequence[str] = (),
) -> str | None:
    """Ask the translator for one line again with a reviewer's reason as feedback.

    Returns the new subtitle text only when the answer is a single non-blank string that
    differs from `current`; a failed call, a rejected answer or the same text again returns
    None, and the caller keeps what it had.
    """
    text = _ask_line(
        segment,
        segment.text,
        translator,
        target_lang=target_lang,
        feedback=feedback,
        context=context,
        glossary=glossary,
        previous_lines=previous_lines,
    )
    if text is None or text.strip() == current.strip():
        return None
    return text


def write_translated(path: Path, result: TranslationResult) -> Path:
    """Write `translated.json` in one replace, so a kill never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result.document(), ensure_ascii=False, indent=2) + "\n"
    handle, temporary = tempfile.mkstemp(prefix=".translated-", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return path


def load_translated(
    path: Path,
    *,
    segments: Sequence[Segment],
    target_lang: str,
    context: str = "",
    glossary: Sequence[tuple[str, str]] = (),
) -> TranslationResult | None:
    """Read `translated.json` back when it matches these inputs and covers every segment.

    A partial file from a run that died between chunks, a file for another language,
    a file made from a different glossary or context, or one whose line shapes do not
    match what this stage writes answers None, and the caller runs the stage again.
    `calls` is not persisted, so a resumed result reports 0.
    """
    source_lang = source_lang_header(segments)
    expected = translation_fingerprint(
        segments,
        target_lang=target_lang,
        context=context,
        glossary=glossary,
    )
    try:
        payload: Any = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError, UnicodeDecodeError, json.JSONDecodeError:
        return None
    if not isinstance(payload, Mapping):
        return None
    if payload.get("fingerprint") != expected:
        return None
    if payload.get("source_lang") != source_lang or payload.get("target_lang") != target_lang:
        return None
    raw = payload.get("translations")
    if not isinstance(raw, Mapping):
        return None
    wanted = [segment.id for segment in segments]
    wanted_set = set(wanted)
    parsed: dict[int, TranslationEntry] = {}
    for key, value in raw.items():
        segment_id = _canonical_id(key)
        if segment_id is None or segment_id not in wanted_set or segment_id in parsed:
            return None
        if not isinstance(value, Mapping):
            return None
        text = value.get("text")
        chunk = value.get("chunk")
        attempt = value.get("attempt")
        qa_flags = value.get("qa_flags", [])
        if not isinstance(text, str) or not text.strip():
            return None
        if isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 0:
            return None
        if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
            return None
        if not isinstance(qa_flags, list) or not all(isinstance(flag, str) for flag in qa_flags):
            return None
        parsed[segment_id] = TranslationEntry(
            text=text, chunk=chunk, attempt=attempt, qa_flags=tuple(qa_flags)
        )
    if set(parsed) != wanted_set:
        return None
    raw_chunks = payload.get("chunks")
    if not isinstance(raw_chunks, list) or not raw_chunks:
        return None
    records: list[ChunkRecord] = []
    for record in raw_chunks:
        if not isinstance(record, Mapping):
            return None
        index = record.get("index")
        ids = record.get("ids")
        status = record.get("status")
        attempts = record.get("attempts")
        failed = record.get("failed_ids", [])
        error = record.get("error", "")
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            return None
        if not isinstance(ids, list) or any(
            isinstance(value, bool) or not isinstance(value, int) for value in ids
        ):
            return None
        if status not in (CHUNK_OK, CHUNK_FALLBACK, CHUNK_FAILED):
            return None
        if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
            return None
        if not isinstance(failed, list) or any(
            isinstance(value, bool) or not isinstance(value, int) for value in failed
        ):
            return None
        if not isinstance(error, str):
            return None
        records.append(
            ChunkRecord(
                index=index,
                ids=tuple(ids),
                status=status,
                attempts=attempts,
                failed_ids=tuple(failed),
                error=error,
            )
        )
    return TranslationResult(
        source_lang=source_lang,
        target_lang=target_lang,
        entries={segment_id: parsed[segment_id] for segment_id in wanted},
        chunks=tuple(records),
        calls=0,
        fingerprint=expected,
    )


__all__ = [
    "CHUNK_FAILED",
    "CHUNK_FALLBACK",
    "CHUNK_OK",
    "CHUNK_SIZE",
    "FALLBACK_ATTEMPT",
    "MAX_ATTEMPTS",
    "PREVIOUS_LINE_LIMIT",
    "TRANSLATED_FILENAME",
    "UNTRANSLATED",
    "Chunk",
    "ChunkRecord",
    "ProviderRefusal",
    "RequestFailed",
    "ResponseRejected",
    "TranslationEntry",
    "TranslationError",
    "TranslationResult",
    "chunk_segments",
    "load_translated",
    "retranslate_line",
    "source_lang_header",
    "translate_segments",
    "translate_text",
    "translation_fingerprint",
    "validate_translation",
    "write_translated",
]
