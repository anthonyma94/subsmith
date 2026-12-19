"""Interpreted audio: keep the declared source language and drop every other span.

One speaker and an interpreter repeating the same words in another language, inside one
file. A subtitle file shows the speaker's words once, so a run keeps the speech runs whose
detected language is the declared source and drops every other span. The comparison is
against the declared source, not the target: an interpreter speaking the target language
is a repeat too and is dropped the same way.

This module holds the rule and its data only. Detecting a run and its language belongs to
the speech adapter behind `LanguageDetector`; refusing a file with no source speech left
is `InterpretationError`, raised before any deliverable is written.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from subsmith.pipeline.types import FieldError

# The reason recorded on every dropped span: the single rule this lane applies.
DROP_REASON = "not the declared source language"
# The language recorded when the detector could not name one at all.
UNKNOWN_LANGUAGE = "unknown"
# One language detection reads at most the first thirty seconds of a speech run, the
# window faster-whisper's language detector scores on its own.
DETECTION_WINDOW_MS = 30_000


def _int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FieldError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _ms(value: object, name: str) -> int:
    ms = _int(value, name)
    if ms < 0:
        raise FieldError(f"{name} must not be negative, got {ms}")
    return ms


@dataclass(frozen=True, slots=True)
class SpeechRun:
    """One stretch of speech the voice-activity detector found, in audio milliseconds."""

    start_ms: int
    end_ms: int

    def __post_init__(self) -> None:
        _ms(self.start_ms, "speech_run.start_ms")
        _ms(self.end_ms, "speech_run.end_ms")
        if self.end_ms <= self.start_ms:
            raise FieldError(
                f"speech_run ends at {self.end_ms}, not after its start {self.start_ms}"
            )

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


@dataclass(frozen=True, slots=True)
class DroppedSpan:
    """A speech span kept out of the subtitle file, as `qa.json` reports it.

    `language` is the shipped profile's tag when the detector's token resolves through the
    registry, the detector's raw token when no profile claims it, and `unknown` when the
    detector could not name a language at all.
    """

    start_ms: int
    end_ms: int
    language: str
    reason: str = DROP_REASON

    def __post_init__(self) -> None:
        _ms(self.start_ms, "dropped.start_ms")
        _ms(self.end_ms, "dropped.end_ms")
        if self.end_ms <= self.start_ms:
            raise FieldError(
                f"dropped span ends at {self.end_ms}, not after its start {self.start_ms}"
            )
        if not isinstance(self.language, str) or not self.language.strip():
            raise FieldError("dropped.language must not be blank")
        if any(character.isspace() for character in self.language.strip()):
            raise FieldError(f"dropped.language must be a single token, got {self.language!r}")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise FieldError("dropped.reason must not be blank")

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "language": self.language,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], where: str = "dropped") -> DroppedSpan:
        expected = ("start_ms", "end_ms", "language", "reason")
        unknown = sorted(set(data) - set(expected))
        if unknown:
            raise FieldError(f"{where} has unknown field(s): {', '.join(unknown)}")
        for key in expected:
            if key not in data:
                raise FieldError(f"{where} is missing required field {key!r}")
        return cls(
            start_ms=data["start_ms"],
            end_ms=data["end_ms"],
            language=data["language"],
            reason=data["reason"],
        )


@dataclass(frozen=True, slots=True)
class Interpretation:
    """Which speech runs to decode, and which spans the rule kept out of the file."""

    kept: tuple[SpeechRun, ...]
    dropped: tuple[DroppedSpan, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "kept", tuple(self.kept))
        object.__setattr__(self, "dropped", tuple(self.dropped))


class InterpretationError(RuntimeError):
    """Every speech run in the audio is in another language, so no file is written."""


def _resolved_language(
    token: str | None,
    tag_for: Callable[[str], str | None] | None,
) -> str:
    """The dropped span's language: shipped tag, else the raw detector token, else unknown."""
    if token is None or not token.strip():
        return UNKNOWN_LANGUAGE
    raw = token.strip().lower()
    resolved = tag_for(raw) if tag_for is not None else None
    if resolved is not None and resolved.strip():
        return resolved.strip()
    return raw


def interpret_runs(
    runs: Sequence[SpeechRun],
    detections: Sequence[str | None],
    *,
    source_language: str,
    tag_for: Callable[[str], str | None] | None = None,
) -> Interpretation:
    """Keep the runs detected as the declared source and drop every other run.

    A detection the detector could not make (`None` or a blank token) is not the source,
    so its run is dropped and reported as `unknown`. `tag_for` resolves a detected token
    to a shipped language tag; without a profile the raw token is reported. A file with no
    speech runs has nothing to classify, and a file whose every run is dropped is refused
    before any cue is written, naming the languages detected.
    """
    if len(runs) != len(detections):
        raise FieldError(
            f"interpretation needs one detection per speech run, got {len(detections)}"
            f" detection(s) for {len(runs)} run(s)"
        )
    source = source_language.strip().lower()
    if not source:
        raise FieldError("interpretation needs the declared source language")
    kept: list[SpeechRun] = []
    dropped: list[DroppedSpan] = []
    for run, token in zip(runs, detections, strict=True):
        if not isinstance(run, SpeechRun):
            raise FieldError(f"speech runs must be SpeechRun values, got {type(run).__name__}")
        if token is not None and not isinstance(token, str):
            raise FieldError(f"a detection must be a str or None, got {type(token).__name__}")
        if token is not None and token.strip().lower() == source:
            kept.append(run)
        else:
            dropped.append(
                DroppedSpan(
                    start_ms=run.start_ms,
                    end_ms=run.end_ms,
                    language=_resolved_language(token, tag_for),
                    reason=DROP_REASON,
                )
            )
    if runs and not kept:
        languages = ", ".join(sorted({span.language for span in dropped}))
        raise InterpretationError(
            f"the only speech detected in the audio is {languages}, not the declared"
            f" source {source_language}, so no subtitle file was written"
        )
    return Interpretation(kept=tuple(kept), dropped=tuple(dropped))


__all__ = [
    "DETECTION_WINDOW_MS",
    "DROP_REASON",
    "UNKNOWN_LANGUAGE",
    "DroppedSpan",
    "Interpretation",
    "InterpretationError",
    "SpeechRun",
    "interpret_runs",
]
