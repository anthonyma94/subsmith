"""QA and the job's JSON artifacts: the numbers that make a run reviewable.

`qa.json` carries every field the output contract lists (OUT6.4): the cue count, the
covered duration, the reading speed, the longest line, overlap count, the furthest
cue-to-word delta (null when the cues carry no word times, as on the embedded-track path),
the trim and condense counts, the glossary audit (GL3.4), the energy onset against the
first cue, and the device and model that actually ran (TR2.5).

Nothing here trusts a stage's account of itself. Every number is recomputed from the
finished cues and the recognized words, which is the only version a person can check
against the file they are watching. The onset is an energy measurement on the extracted
audio, not a speech detector: it answers "when did sound start", and the gap to the first
cue is the number worth looking at.
"""

from __future__ import annotations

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

from subsmith.pipeline.types import Adjustment, Cue, Segment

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
            samples.frombytes(stream.readframes(stream.getnframes()))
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


def _cue_to_word_delta(cue: Cue, segments: Sequence[Segment]) -> int | None:
    """The furthest a cue edge sits from its words, or None when no word is inside it."""
    edges = [
        (word.start_ms, word.end_ms)
        for segment in segments
        for word in segment.words
        if word.start_ms < cue.end_ms and word.end_ms > cue.start_ms
    ]
    if not edges:
        return None
    first_start = min(start for start, _ in edges)
    last_end = max(end for _, end in edges)
    return max(abs(cue.start_ms - first_start), abs(cue.end_ms - last_end))


def _max_cue_to_word_delta(cues: Sequence[Cue], segments: Sequence[Segment]) -> int | None:
    """The largest measured delta, or None when the cues carry no word to measure against.

    A track's own cues have no word times by design, so 0 would claim a perfect alignment
    that was never measured; null says the metric does not apply.
    """
    deltas = [delta for cue in cues if (delta := _cue_to_word_delta(cue, segments)) is not None]
    return max(deltas) if deltas else None


def glossary_audit(
    cues: Sequence[Cue],
    segments: Sequence[Segment],
    glossary: Sequence[tuple[str, str]],
) -> tuple[str, ...]:
    """GL3.4: every cue where a source term's agreed rendering is missing."""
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
    device: str,
    model: str,
    glossary: Sequence[tuple[str, str]] = (),
    untranslated: Sequence[int] = (),
    disagreements: Sequence[int] = (),
    onset_ms: int | None = None,
    offset_ms: int = 0,
    glossary_warning: str = "",
) -> dict[str, Any]:
    """OUT6.4: every field of the report, computed from the artifacts they describe."""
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
    return {
        "cue_count": len(cue_list),
        "covered_duration_ms": sum(durations),
        "average_cps": round(sum(speeds) / len(speeds), 3) if speeds else 0.0,
        "longest_line": max((len(line) for cue in cue_list for line in cue.lines), default=0),
        "overlap_count": overlaps,
        "max_cue_to_word_delta_ms": _max_cue_to_word_delta(cue_list, segment_list),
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
    }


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
    "first_speech_onset_ms",
    "glossary_audit",
    "measure_qa",
    "write_artifacts",
    "write_json",
]
