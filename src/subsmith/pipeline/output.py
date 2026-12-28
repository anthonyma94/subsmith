"""QA and the job's JSON artifacts: the numbers that make a run reviewable.

`qa.json` carries every field a reader needs to check a run: the cue count, the covered
duration, the reading speed, the longest line, overlap count, the furthest cue-to-word
delta, the trim and condense counts, the glossary audit, the energy onset against the
first cue, and the device and model that actually ran.

Nothing here trusts a stage's account of itself. Every number is recomputed from the
finished cues and the recognized words, which is the only version a person can check
against the file they are watching. The onset is an energy measurement on the extracted
audio, not a speech detector: it answers "when did sound start", and the gap to the first
cue is the number worth looking at.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import sys
import tempfile
import wave
from array import array
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from subsmith.pipeline.cues import CuePolicy, FitResult
from subsmith.pipeline.interpretation import DroppedSpan
from subsmith.pipeline.types import Adjustment, Cue, FieldError, Segment

QA_FILENAME = "qa.json"
CUES_FILENAME = "cues.json"
SEGMENTS_FILENAME = "segments.json"

# 20 ms is one frame at every rate the pipeline writes, and about one phoneme.
ONSET_WINDOW_MS = 20
# int16 RMS around -40 dBFS: below room tone, above a digital-silence lead-in.
ONSET_RMS_THRESHOLD = 300


class OutputError(ValueError):
    """A QA measurement or artifact write could not be completed."""


def write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    """Write one JSON artifact in a single replace, so a kill never leaves half a file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    handle, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}-", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return destination


def first_speech_onset_ms(
    audio_path: Path,
    *,
    window_ms: int = ONSET_WINDOW_MS,
    threshold: int = ONSET_RMS_THRESHOLD,
) -> int | None:
    """The first window whose RMS reaches `threshold`, in milliseconds, or None."""
    try:
        with wave.open(str(audio_path), "rb") as stream:
            if stream.getsampwidth() != 2:
                raise OutputError(
                    f"{audio_path} is not 16-bit PCM, so its onset cannot be measured"
                )
            rate = stream.getframerate()
            samples = array("h")
            try:
                samples.frombytes(stream.readframes(stream.getnframes()))
            except ValueError as error:
                raise OutputError(
                    f"cannot measure speech onset in {audio_path}: {error}"
                ) from error
    except (wave.Error, OSError) as error:
        raise OutputError(f"cannot measure speech onset in {audio_path}: {error}") from error
    if sys.byteorder == "big":  # pragma: no cover - the pipeline writes little-endian
        samples.byteswap()
    size = max(1, rate * window_ms // 1000)
    for start in range(0, len(samples) - size + 1, size):
        window = samples[start : start + size]
        rms = math.isqrt(sum(sample * sample for sample in window) // size)
        if rms >= threshold:
            return round(start * 1000 / rate)
    return None


def _cue_text(cue: Cue) -> str:
    return cue.text


def _cue_to_word_delta(cue: Cue, segments: Sequence[Segment]) -> int:
    edges = [
        (word.start_ms, word.end_ms)
        for segment in segments
        for word in segment.words
        if word.start_ms < cue.end_ms and word.end_ms > cue.start_ms
    ]
    if not edges:
        return 0
    first_start = min(start for start, _ in edges)
    last_end = max(end for _, end in edges)
    return max(abs(cue.start_ms - first_start), abs(cue.end_ms - last_end))


def glossary_audit(
    cues: Sequence[Cue],
    segments: Sequence[Segment],
    glossary: Sequence[tuple[str, str]],
) -> tuple[str, ...]:
    """Every cue where a source term's agreed rendering is missing."""
    pairs = [(term, target) for term, target in glossary if term.strip() and target.strip()]
    if not pairs:
        return ()
    warnings: list[str] = []
    for cue in cues:
        text = _cue_text(cue).casefold()
        present: dict[str, str] = {}
        for segment in segments:
            if segment.start_ms >= cue.end_ms or segment.end_ms <= cue.start_ms:
                continue
            for term, target in pairs:
                if term.casefold() in segment.text.casefold():
                    present.setdefault(term, target)
        for term, target in present.items():
            if target.casefold() not in text:
                warnings.append(f"cue {cue.id}: {term} should read {target}")
    return tuple(warnings)


def measure_qa(
    cues: Sequence[Cue],
    segments: Sequence[Segment],
    *,
    source_tag: str,
    target_tag: str,
    device: str,
    model: str,
    glossary: Sequence[tuple[str, str]] = (),
    untranslated: Sequence[int] = (),
    disagreements: Sequence[int] = (),
    onset_ms: int | None = None,
    offset_ms: int = 0,
    glossary_warning: str = "",
    dropped: Sequence[DroppedSpan] = (),
    flagged: Sequence[tuple[int, str, str, str, str]] = (),
    audit: Sequence[Any] = (),
) -> dict[str, Any]:
    """Every field of the report, computed from the artifacts they describe."""
    cue_list = tuple(cues)
    segment_list = tuple(segments)
    durations = [cue.duration_ms for cue in cue_list]
    speeds = [
        len(_cue_text(cue)) * 1000.0 / cue.duration_ms for cue in cue_list if cue.duration_ms > 0
    ]
    overlaps = sum(
        1 for previous, cue in itertools.pairwise(cue_list) if cue.start_ms < previous.end_ms
    )
    adjustments = [adjustment for cue in cue_list for adjustment in cue.adjustments]
    return (
        {
            "cue_count": len(cue_list),
            "covered_duration_ms": sum(durations),
            "average_cps": round(sum(speeds) / len(speeds), 3) if speeds else 0.0,
            "longest_line": max((len(line) for cue in cue_list for line in cue.lines), default=0),
            "overlap_count": overlaps,
            "max_cue_to_word_delta_ms": max(
                (_cue_to_word_delta(cue, segment_list) for cue in cue_list), default=0
            ),
            "trims": sum(1 for adjustment in adjustments if adjustment.kind == "trim"),
            "condenses": sum(1 for adjustment in adjustments if adjustment.kind == "condense"),
            "glossary_warnings": list(glossary_audit(cue_list, segment_list, glossary)),
            "glossary_warning": glossary_warning,
            "first_speech_onset_ms": onset_ms,
            "first_cue_start_ms": cue_list[0].start_ms if cue_list else None,
            "untranslated_count": len(untranslated),
            "pass_disagreements": list(disagreements),
            "offset_ms": offset_ms,
            "device": device,
            "model": model,
            "source_tag": source_tag,
            "target_tag": target_tag,
            "dropped": [span.to_dict() for span in dropped],
        }
        | (
            {
                "flagged": [
                    {
                        "id": segment_id,
                        "reason": reason,
                        "term": term,
                        "rendering": rendering,
                        "repair": chosen,
                    }
                    for segment_id, reason, term, rendering, chosen in flagged
                ]
            }
            if flagged
            else {}
        )
        | ({"audit": [flag.to_dict() for flag in audit]} if audit else {})
    )


def load_segments(
    job_dir: str | Path,
) -> tuple[tuple[Segment, ...], tuple[int, ...], str, tuple[DroppedSpan, ...]] | None:
    """Read back `segments.json`, or None when it is missing, corrupt or the wrong shape.

    The values past the segments are the glossary stage's warning and the dropped spans the
    shared head routing recorded. A resumed run routes the stored language labels again for
    each target, so a target's `qa.json` recomputes its own dropped spans rather than
    trusting a single list here.
    """
    path = Path(job_dir) / SEGMENTS_FILENAME
    try:
        payload: Any = json.loads(path.read_text(encoding="utf-8"))
    except OSError, UnicodeDecodeError, json.JSONDecodeError:
        return None
    if not isinstance(payload, Mapping) or set(payload) - {
        "segments",
        "disagreements",
        "glossary_warning",
        "dropped",
    }:
        return None
    raw_segments = payload.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        return None
    raw_disagreements = payload.get("disagreements", [])
    if not isinstance(raw_disagreements, list) or any(
        isinstance(value, bool) or not isinstance(value, int) for value in raw_disagreements
    ):
        return None
    warning = payload.get("glossary_warning", "")
    if not isinstance(warning, str):
        return None
    raw_dropped = payload.get("dropped")
    if not isinstance(raw_dropped, list):
        return None
    try:
        segments = tuple(
            Segment.from_dict(item, f"segments.json[{index}]")
            for index, item in enumerate(raw_segments)
            if isinstance(item, Mapping)
        )
        dropped = tuple(
            DroppedSpan.from_dict(item, f"segments.json.dropped[{index}]")
            for index, item in enumerate(raw_dropped)
            if isinstance(item, Mapping)
        )
    except FieldError:
        return None
    if len(segments) != len(raw_segments) or len(dropped) != len(raw_dropped):
        return None
    # A segments file from before per-line labels cannot route its lines, so it does not
    # resume: the recognition runs again and labels every line.
    if any(segment.language is None for segment in segments):
        return None
    return segments, tuple(raw_disagreements), warning, dropped


def cue_fingerprint(
    segments: Sequence[Segment],
    translations: Mapping[int, str],
    policy: CuePolicy,
    glossary: Sequence[str] = (),
) -> str:
    """The identity of everything the fit stage reads, so resume can tell if it applies."""
    payload = {
        "segments": [segment.to_dict() for segment in segments],
        "translations": [[key, translations[key]] for key in sorted(translations)],
        "policy": {
            "max_chars_per_line": policy.max_chars_per_line,
            "max_cps": float(policy.max_cps),
            "min_duration_ms": policy.min_duration_ms,
            "max_duration_ms": policy.max_duration_ms,
            "split_gap_ms": policy.split_gap_ms,
            "extend_gap_ms": policy.extend_gap_ms,
            "clause_marks": list(policy.clause_marks),
        },
        "glossary": list(glossary),
    }
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def load_cues(work_dir: str | Path, *, fingerprint: str) -> FitResult | None:
    """Read back `cues.json`, or None when it is missing, corrupt or the wrong shape.

    The top-level adjustment log has to repeat what each cue carries, because QA counts
    the trims and condenses from the cue table; a file where the two disagree is treated
    as incomplete and the fit stage runs again. The fingerprint must match the inputs the
    caller is about to fit from, so a changed glossary, translation or cue policy refits.
    """
    path = Path(work_dir) / CUES_FILENAME
    try:
        payload: Any = json.loads(path.read_text(encoding="utf-8"))
    except OSError, UnicodeDecodeError, json.JSONDecodeError:
        return None
    if not isinstance(payload, Mapping) or set(payload) != {
        "cues",
        "adjustments",
        "fingerprint",
    }:
        return None
    if payload.get("fingerprint") != fingerprint:
        return None
    raw_cues = payload.get("cues")
    raw_adjustments = payload.get("adjustments")
    if not isinstance(raw_cues, list) or not raw_cues or not isinstance(raw_adjustments, list):
        return None
    try:
        cues = tuple(
            Cue.from_dict(item, f"cues.json[{index}]")
            for index, item in enumerate(raw_cues)
            if isinstance(item, Mapping)
        )
        adjustments = tuple(
            Adjustment.from_dict(item, f"adjustments[{index}]")
            for index, item in enumerate(raw_adjustments)
            if isinstance(item, Mapping)
        )
    except FieldError:
        return None
    if len(cues) != len(raw_cues) or len(adjustments) != len(raw_adjustments):
        return None
    if tuple(adjustment for cue in cues for adjustment in cue.adjustments) != adjustments:
        return None
    return FitResult(cues=cues, adjustments=adjustments)


def write_artifacts(
    job_dir: Path,
    *,
    segments: Sequence[Segment],
    cues: Sequence[Cue],
    adjustments: Sequence[Adjustment] = (),
) -> tuple[Path, Path]:
    """The retained working files: every segment, then the final cues with their log."""
    segments_path = write_json(
        Path(job_dir) / SEGMENTS_FILENAME,
        {"segments": [segment.to_dict() for segment in segments]},
    )
    cues_path = write_json(
        Path(job_dir) / CUES_FILENAME,
        {
            "cues": [cue.to_dict() for cue in cues],
            "adjustments": [adjustment.to_dict() for adjustment in adjustments],
        },
    )
    return segments_path, cues_path


__all__ = [
    "CUES_FILENAME",
    "ONSET_RMS_THRESHOLD",
    "ONSET_WINDOW_MS",
    "QA_FILENAME",
    "SEGMENTS_FILENAME",
    "OutputError",
    "cue_fingerprint",
    "first_speech_onset_ms",
    "glossary_audit",
    "load_cues",
    "load_segments",
    "measure_qa",
    "write_artifacts",
    "write_json",
]
