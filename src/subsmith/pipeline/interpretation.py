"""Language routing: which decoded lines are kept and which are dropped.

Every decoded line carries one language label: a shipped profile's tag when the label
resolves through the registry, or a token with no shipped profile (`other` from the
gateway model, or the detector's raw token on the fallback). With target set T and a line
labelled L:

- L in T: dropped, reason `target language`. The caller is one target: a job with several
  targets calls the rule once per target with that target's own tag as T.
- L resolves to a shipped profile: kept and translated.
- L unsupported: dropped, reason `unsupported language`.

Adjacent dropped lines of one language and reason merge into one span, which is what
`qa.json` reports under `dropped` and what the run prints on one line. A file with no kept
line but at least one target-language line runs the same-language path: the target lines
are kept as spoken and translated only into other targets. A file whose speech has no
shipped profile at all is refused naming the languages detected.

This module holds the rule and its data only. Detecting and labelling a line belongs to
the seams that supply `Segment.language`; refusing a file with no shipped speech is
`InterpretationError`, raised before any deliverable is written.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from subsmith.pipeline.types import FieldError, Segment

# The reason recorded on a line whose language is one of the requested targets.
DROP_REASON_TARGET = "target language"
# The reason recorded on a line whose language has no shipped profile.
DROP_REASON_UNSUPPORTED = "unsupported language"
# The language recorded when the detector could not name one at all.
UNKNOWN_LANGUAGE = "unknown"
# The label the gateway model uses for a language with no shipped profile.
OTHER_LANGUAGE = "other"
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
    """A span of decoded lines kept out of the subtitle file, as `qa.json` reports it.

    `language` is the shipped profile's tag when the line's language resolves through the
    registry, or the unsupported token when no profile claims it. Adjacent dropped lines of
    one language and reason are merged into one span.
    """

    start_ms: int
    end_ms: int
    language: str
    reason: str = DROP_REASON_TARGET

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
class Routing:
    """Which decoded lines are kept for translation and which spans were dropped.

    `kept` carries each kept segment with its normalised language label. `same_language`
    is true when no shipped language differed from the targets and the target-language
    lines were kept as spoken instead of dropped.
    """

    kept: tuple[Segment, ...]
    dropped: tuple[DroppedSpan, ...]
    same_language: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "kept", tuple(self.kept))
        object.__setattr__(self, "dropped", tuple(self.dropped))


class InterpretationError(RuntimeError):
    """No spoken line has a shipped language profile, so no file is written."""


def _tokens(values: Sequence[str], name: str) -> frozenset[str]:
    normalized: set[str] = set()
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise FieldError(f"{name} must contain non-blank tags")
        normalized.add(value.strip().lower())
    return frozenset(normalized)


def _merge_dropped(
    lines: Sequence[tuple[int, Segment, str, str]],
) -> tuple[DroppedSpan, ...]:
    """Merge dropped lines that follow one another with the same language and reason.

    `lines` carries each dropped line's position in the decoded list, so two dropped lines
    of one language separated by a kept line stay two spans.
    """
    spans: list[tuple[int, DroppedSpan]] = []
    for index, segment, label, reason in lines:
        if spans:
            last_index, current = spans[-1]
            if last_index == index - 1 and current.language == label and current.reason == reason:
                spans[-1] = (
                    index,
                    DroppedSpan(
                        start_ms=current.start_ms,
                        end_ms=max(current.end_ms, segment.end_ms),
                        language=label,
                        reason=reason,
                    ),
                )
                continue
        spans.append(
            (
                index,
                DroppedSpan(
                    start_ms=segment.start_ms,
                    end_ms=segment.end_ms,
                    language=label,
                    reason=reason,
                ),
            )
        )
    return tuple(span for _index, span in spans)


def route_lines(
    segments: Sequence[Segment],
    *,
    targets: Sequence[str],
    shipped: Sequence[str],
) -> Routing:
    """Decide the kept lines and the merged dropped spans for one target set.

    Every segment must carry a language label. A target-language line is dropped with
    reason `target language`, a shipped non-target line is kept, and a line whose label is
    not a shipped tag is dropped with reason `unsupported language`. When no shipped
    non-target line exists but a target-language line does, the target lines are kept as
    spoken (`same_language`). When nothing has a shipped profile the file is refused
    naming the labels detected.
    """
    segment_list = tuple(segments)
    target_set = _tokens(targets, "targets")
    shipped_set = _tokens(shipped, "shipped")
    entries: list[tuple[int, Segment, str, str | None]] = []
    for index, segment in enumerate(segment_list):
        if not isinstance(segment, Segment):
            raise FieldError(f"routing expects Segment values, got {type(segment).__name__}")
        if segment.language is None or not segment.language.strip():
            raise FieldError(f"segment {segment.id} has no language label")
        label = segment.language.strip().lower()
        normalized = replace(segment, language=label)
        if label in target_set:
            entries.append((index, normalized, label, DROP_REASON_TARGET))
        elif label in shipped_set:
            entries.append((index, normalized, label, None))
        else:
            entries.append((index, normalized, label, DROP_REASON_UNSUPPORTED))

    kept = tuple(segment for _index, segment, _label, reason in entries if reason is None)
    if not kept:
        target_lines = [
            segment for _index, segment, _label, reason in entries if reason == DROP_REASON_TARGET
        ]
        if target_lines:
            unsupported = [
                (index, segment, label, reason)
                for index, segment, label, reason in entries
                if reason is not None and reason == DROP_REASON_UNSUPPORTED
            ]
            return Routing(
                kept=tuple(target_lines),
                dropped=_merge_dropped(unsupported),
                same_language=True,
            )
        if entries:
            languages = ", ".join(sorted({label for _index, _seg, label, _r in entries}))
            raise InterpretationError(
                f"the only speech detected in the audio is {languages}, which has no"
                f" shipped language profile, so no subtitle file was written"
            )
        return Routing(kept=(), dropped=())

    dropped = _merge_dropped(
        [
            (index, segment, label, reason)
            for index, segment, label, reason in entries
            if reason is not None
        ]
    )
    return Routing(kept=kept, dropped=dropped)


__all__ = [
    "DETECTION_WINDOW_MS",
    "DROP_REASON_TARGET",
    "DROP_REASON_UNSUPPORTED",
    "OTHER_LANGUAGE",
    "UNKNOWN_LANGUAGE",
    "DroppedSpan",
    "InterpretationError",
    "Routing",
    "SpeechRun",
    "route_lines",
]
