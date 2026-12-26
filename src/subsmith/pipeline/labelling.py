"""Line labelling: the pure half of the language labeller seam.

The gateway model is asked once for one label per decoded line, chosen from the shipped
tags plus `other`. This module validates that reply against the exact id set and the
allowed vocabulary, and resolves the local speech-run detector's tokens to the same label
shape when the gateway is unavailable. Labels are compared as single tokens; the
transcript's lines, order and text never come from the model.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

from subsmith.pipeline.interpretation import (
    OTHER_LANGUAGE,
    UNKNOWN_LANGUAGE,
    SpeechRun,
)
from subsmith.pipeline.types import FieldError, Segment


class LabellingError(Exception):
    """The labeller could not return one usable label per decoded line."""


class LabelRejected(LabellingError):
    """The reply did not name exactly the requested lines with allowed labels."""


class LabellerUnavailable(LabellingError):
    """The gateway endpoint could not be reached or returned nothing usable."""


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


def label_vocabulary(shipped: Sequence[str]) -> tuple[str, ...]:
    """The labels a gateway reply may use: every shipped tag plus `other`."""
    return (*shipped, OTHER_LANGUAGE)


def validate_labels(
    payload: object,
    ids: Sequence[int],
    *,
    allowed: Sequence[str],
) -> dict[int, str]:
    """Validate one reply against the exact id set and the allowed label vocabulary.

    Raises `LabelRejected` naming what was wrong, so the adapter can retry with the
    complaint or fall back to the detector.
    """
    expected = frozenset(ids)
    vocabulary = {label.strip().lower() for label in allowed} | {OTHER_LANGUAGE}
    if not isinstance(payload, Mapping):
        raise LabelRejected(f"the answer is not a JSON object, got {type(payload).__name__}")
    problems: list[str] = []
    labels: dict[int, str] = {}
    for raw_key, raw_value in payload.items():
        key = _canonical_id(raw_key)
        if key is None:
            problems.append(f"key {raw_key!r} is not a canonical id")
            continue
        if key in labels:
            problems.append(f"id {key} appears twice")
            continue
        if not isinstance(raw_value, str) or not raw_value.strip():
            problems.append(f"id {key} has no label ({type(raw_value).__name__})")
            continue
        label = raw_value.strip().lower()
        if label not in vocabulary:
            problems.append(f"id {key} has label {label!r}, not one of the allowed labels")
            continue
        labels[key] = label
    missing = sorted(expected - set(labels))
    extra = sorted(set(labels) - expected)
    if missing:
        problems.append(f"missing ids: {', '.join(str(value) for value in missing)}")
    if extra:
        problems.append(f"unexpected ids: {', '.join(str(value) for value in extra)}")
    if problems:
        raise LabelRejected("; ".join(problems))
    return labels


def _distance(run: SpeechRun, at_ms: int) -> int:
    """How far `at_ms` sits outside `run`, zero inside it."""
    if at_ms < run.start_ms:
        return run.start_ms - at_ms
    if at_ms >= run.end_ms:
        return at_ms - run.end_ms
    return 0


def detector_labels(
    segments: Sequence[Segment],
    runs: Sequence[SpeechRun],
    tokens: Sequence[str | None],
    *,
    tag_for: Callable[[str], str | None] | None,
    shipped: Sequence[str],
) -> dict[int, str]:
    """The label of every decoded line from the speech-run detector's per-run tokens.

    A line takes the token of the run its midpoint falls in. A token that is a shipped tag
    or resolves through the registry to one keeps that tag; any other token is kept raw as
    an unsupported label, and a run the detector could not name is `unknown`.
    """
    if len(runs) != len(tokens):
        raise FieldError(
            f"labelling needs one detection per speech run, got {len(tokens)} for {len(runs)}"
        )
    shipped_set = {tag.strip().lower() for tag in shipped}
    labels: dict[int, str] = {}
    for segment in segments:
        midpoint = (segment.start_ms + segment.end_ms) // 2
        chosen: str | None = None
        chosen_run: SpeechRun | None = None
        for run, token in zip(runs, tokens, strict=True):
            if run.start_ms <= midpoint < run.end_ms:
                chosen = token
                chosen_run = run
                break
        if chosen_run is None and runs:
            nearest = min(
                range(len(runs)),
                key=lambda index: _distance(runs[index], midpoint),
            )
            chosen = tokens[nearest]
        if chosen is None or not chosen.strip():
            labels[segment.id] = UNKNOWN_LANGUAGE
            continue
        raw = chosen.strip().lower()
        if any(character.isspace() for character in raw):
            labels[segment.id] = UNKNOWN_LANGUAGE
            continue
        if raw in shipped_set:
            labels[segment.id] = raw
            continue
        resolved = tag_for(raw) if tag_for is not None else None
        if resolved is not None and resolved.strip():
            labels[segment.id] = resolved.strip().lower()
        else:
            labels[segment.id] = raw
    return labels


def apply_labels(segments: Sequence[Segment], labels: Mapping[int, str]) -> tuple[Segment, ...]:
    """Every segment with the label for its id attached, in order."""
    missing = [segment.id for segment in segments if segment.id not in labels]
    if missing:
        raise FieldError(f"labelling is missing ids: {', '.join(str(value) for value in missing)}")
    return tuple(
        replace(segment, language=labels[segment.id].strip().lower()) for segment in segments
    )


__all__ = [
    "LabelRejected",
    "LabellerUnavailable",
    "LabellingError",
    "apply_labels",
    "detector_labels",
    "label_vocabulary",
    "validate_labels",
]
