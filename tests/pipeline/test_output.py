"""QA: the numbers that turn "the subtitles look off" into a measurement.

The report is the only place drift is visible after a run, so every field here is
computed from the finished cues and the recognized words, never from a stage's own
claim about what it did. `qa.json` also carries the device and model that ran
and the glossary audit.
"""

from __future__ import annotations

import json
import math
import wave
from array import array
from dataclasses import replace
from pathlib import Path

import pytest

from subsmith.languages.profiles import REGISTRY
from subsmith.pipeline.cues import CuePolicy
from subsmith.pipeline.output import (
    SEGMENTS_FILENAME,
    OutputError,
    cue_fingerprint,
    first_speech_onset_ms,
    glossary_audit,
    measure_qa,
    write_artifacts,
)
from subsmith.pipeline.types import PASS_ONE, PASS_TWO, Adjustment, Cue, Segment, Word


def segment(id: int, text: str, *words: tuple[str, int, int]) -> Segment:
    return Segment(
        id=id,
        start_ms=words[0][1],
        end_ms=words[-1][2],
        text=text,
        words=tuple(Word(text=text, start_ms=start, end_ms=end) for text, start, end in words),
    )


SEGMENTS = (
    segment(1, "hello there", ("hello", 1000, 1500), ("there", 1600, 2000)),
    segment(2, "Minjun left", ("Minjun", 2000, 2500), ("left", 2600, 3000)),
)


def cue(
    id: int, start_ms: int, end_ms: int, *lines: str, adjustments: tuple[Adjustment, ...] = ()
) -> Cue:
    return Cue(id=id, start_ms=start_ms, end_ms=end_ms, lines=lines, adjustments=adjustments)


# --- The measurement ------------------------------------------------------------------


def test_cue_and_duration_counts_come_from_the_cues() -> None:
    qa = measure_qa(
        [cue(1, 1000, 2000, "안녕하세요"), cue(2, 2000, 3000, "거기")],
        SEGMENTS,
        source_tag="ko",
        target_tag="en",
        device="cpu",
        model="tiny",
    )
    assert qa["cue_count"] == 2
    assert qa["covered_duration_ms"] == 2000
    assert qa["first_cue_start_ms"] == 1000
    assert qa["longest_line"] == len("안녕하세요")
    assert qa["device"] == "cpu"
    assert qa["model"] == "tiny"


def test_average_characters_per_second_is_the_mean_over_cues() -> None:
    qa = measure_qa(
        [cue(1, 0, 1000, "abcde"), cue(2, 1000, 2000, "ab")],
        (),
        source_tag="ko",
        target_tag="en",
        device="cpu",
        model="tiny",
    )
    assert qa["average_cps"] == pytest.approx((5.0 + 2.0) / 2)


def test_an_overlapping_pair_is_counted() -> None:
    qa = measure_qa(
        [cue(1, 0, 2000, "a"), cue(2, 1500, 3000, "b")],
        (),
        source_tag="ko",
        target_tag="en",
        device="cpu",
        model="x",
    )
    assert qa["overlap_count"] == 1


def test_a_cue_edge_at_the_previous_end_is_not_an_overlap() -> None:
    qa = measure_qa(
        [cue(1, 0, 2000, "a"), cue(2, 2000, 3000, "b")],
        (),
        source_tag="ko",
        target_tag="en",
        device="cpu",
        model="x",
    )
    assert qa["overlap_count"] == 0


def test_the_cue_to_word_delta_measures_the_furthest_edge() -> None:
    # Cue one starts on its first word and ends 150 ms past its last: an extension.
    qa = measure_qa(
        [cue(1, 1000, 2150, "안녕")],
        SEGMENTS[:1],
        source_tag="ko",
        target_tag="en",
        device="cpu",
        model="tiny",
    )
    assert qa["max_cue_to_word_delta_ms"] == 150


def test_trims_and_condenses_are_counted_from_the_cue_log() -> None:
    trimmed = cue(
        1, 0, 1000, "짧게", adjustments=(Adjustment(kind="trim", cue_id=1, detail="cut"),)
    )
    condensed = cue(2, 1000, 2000, "짧게 더", adjustments=(Adjustment(kind="condense", cue_id=2),))
    qa = measure_qa(
        [trimmed, condensed], (), source_tag="ko", target_tag="en", device="cpu", model="tiny"
    )
    assert (qa["trims"], qa["condenses"]) == (1, 1)


def test_untranslated_lines_and_pass_disagreements_are_reported() -> None:
    qa = measure_qa(
        [cue(1, 0, 1000, "a")],
        (),
        source_tag="ko",
        target_tag="en",
        device="cpu",
        model="tiny",
        untranslated=(4,),
        disagreements=(2,),
    )
    assert qa["untranslated_count"] == 1
    assert qa["pass_disagreements"] == [2]


def test_an_empty_run_reports_zero_rather_than_a_crash() -> None:
    qa = measure_qa([], (), source_tag="ko", target_tag="en", device="cpu", model="tiny")
    assert qa["cue_count"] == 0
    assert qa["average_cps"] == 0.0
    assert qa["max_cue_to_word_delta_ms"] == 0


def test_a_glossary_nomination_warning_is_reported() -> None:
    qa = measure_qa(
        [],
        (),
        source_tag="ko",
        target_tag="en",
        device="cpu",
        model="tiny",
        glossary_warning="the endpoint refused",
    )
    assert qa["glossary_warning"] == "the endpoint refused"


# --- the glossary audit ---------------------------------------------------------------


def test_a_source_term_missing_its_target_is_flagged_by_cue() -> None:
    warnings = glossary_audit(
        [cue(1, 2000, 3000, "그는 떠났다")],
        SEGMENTS,
        (("Minjun", "민준"),),
    )
    assert warnings == ("cue 1: Minjun should read 민준",)


def test_a_source_term_with_its_target_present_is_not_flagged() -> None:
    warnings = glossary_audit(
        [cue(1, 2000, 3000, "민준은 떠났다")], SEGMENTS, (("Minjun", "민준"),)
    )
    assert warnings == ()


def test_a_term_with_no_target_is_context_only_and_never_flagged() -> None:
    warnings = glossary_audit([cue(1, 2000, 3000, "그는 떠났다")], SEGMENTS, (("Minjun", ""),))
    assert warnings == ()


def test_the_glossary_audit_reaches_the_qa_report() -> None:
    qa = measure_qa(
        [cue(1, 2000, 3000, "그는 떠났다")],
        SEGMENTS,
        source_tag="ko",
        target_tag="en",
        device="cpu",
        model="tiny",
        glossary=(("Minjun", "민준"),),
    )
    assert qa["glossary_warnings"] == ["cue 1: Minjun should read 민준"]


# --- Energy onset: a measurement, not speech detection --------------------------------


def write_wav(path: Path, *, lead_ms: int, tone_ms: int = 400, rate: int = 16_000) -> Path:
    """`lead_ms` of silence then a 440 Hz tone, 16 kHz mono s16le."""
    samples = array("h", bytes(2 * (lead_ms * rate // 1000)))
    for index in range(tone_ms * rate // 1000):
        samples.append(int(12_000 * math.sin(2 * math.pi * 440 * index / rate)))
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(samples.tobytes())
    return path


def test_onset_is_the_first_window_above_the_energy_threshold(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "onset.wav", lead_ms=500)
    onset = first_speech_onset_ms(path)
    assert onset is not None
    assert 480 <= onset <= 540


def test_silence_has_no_onset(tmp_path: Path) -> None:
    path = tmp_path / "silence.wav"
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16_000)
        stream.writeframes(bytes(2 * 16_000))
    assert first_speech_onset_ms(path) is None


def test_a_truncated_wav_raises_the_output_error_not_a_bare_value_error(tmp_path: Path) -> None:
    path = write_wav(tmp_path / "truncated.wav", lead_ms=0, tone_ms=40)
    payload = path.read_bytes()
    path.write_bytes(payload[:-1])

    with pytest.raises(OutputError, match="cannot measure speech onset"):
        first_speech_onset_ms(path)


# --- the written segments.json --------------------------------------------------------


def written_records(directory: Path) -> list[dict]:
    payload = json.loads((directory / SEGMENTS_FILENAME).read_text(encoding="utf-8"))
    return payload["segments"]


def test_segments_json_validates_against_the_segment_schema(tmp_path: Path) -> None:
    # The file is the record of what was recognized, so every entry has to satisfy
    # the segment schema: an ordered span, and words inside it. `Segment.from_dict` is the
    # schema; a record it refuses would be one a later stage cannot read back.
    write_artifacts(tmp_path, segments=SEGMENTS, cues=())
    records = written_records(tmp_path)
    assert [record["id"] for record in records] == [1, 2]
    assert [Segment.from_dict(record) for record in records] == list(SEGMENTS)
    for record in records:
        assert record["start_ms"] <= record["end_ms"]
        assert record["words"], "a non-empty segment carries its word times"
        assert all(
            record["start_ms"] <= word["start_ms"] and word["end_ms"] <= record["end_ms"]
            for word in record["words"]
        )


def test_segments_json_keeps_the_pass_that_produced_each_segment(tmp_path: Path) -> None:
    # The recorder field is per segment, so a person reading the file can tell a raw
    # pass-one line from a line the glossary pass rewrote.
    segments = (SEGMENTS[0], replace(SEGMENTS[1], pass_index=PASS_TWO))
    write_artifacts(tmp_path, segments=segments, cues=())
    records = written_records(tmp_path)
    assert [record["pass_index"] for record in records] == [PASS_ONE, PASS_TWO]


# --- the cue fingerprint --------------------------------------------------------------


def test_the_cue_fingerprint_changes_when_only_the_clause_marks_change() -> None:
    """The target policy's marks are fit inputs, so a policy differing only in them
    cannot resume from a cue table another marks set made."""
    japanese = CuePolicy(**REGISTRY.profile("ja").cue.model_dump())
    comma_only = replace(japanese, clause_marks=(",",))
    translations = {segment.id: segment.text for segment in SEGMENTS}

    assert cue_fingerprint(SEGMENTS, translations, japanese) != cue_fingerprint(
        SEGMENTS, translations, comma_only
    )
