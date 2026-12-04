"""Invariants of the pipeline data shapes.

Named after the acceptance assertion each test protects: TR2.1 for segment bounds and
word containment, TR2.3 for the recorder field, FT5.1 for cue duration, FT5.2 for the
adjustment log, FT5.7 for the display offset, IN1.1 and IN1.5 for the probe offsets,
IN1.2 for image subtitle tracks, IN1.7 for a file with no audio, and WK7.7 for the job
description naming a missing field.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from subsmith.pipeline.types import (
    PASS_ONE,
    PASS_TWO,
    Adjustment,
    Cue,
    FieldError,
    JobConfig,
    Probe,
    Segment,
    Stream,
    Word,
)

KOREAN_WORDS = (
    Word(text="안녕", start_ms=1000, end_ms=1400),
    Word(text="하세요", start_ms=1450, end_ms=1900),
)


def make_segment(**overrides: object) -> Segment:
    fields: dict[str, object] = {
        "id": 1,
        "start_ms": 1000,
        "end_ms": 2000,
        "text": "안녕 하세요",
        "words": KOREAN_WORDS,
    }
    fields.update(overrides)
    return Segment(**fields)  # type: ignore[arg-type]


def test_field_error_is_a_value_error() -> None:
    assert issubclass(FieldError, ValueError)


# --- Word ------------------------------------------------------------------------------


def test_word_keeps_ordered_bounds_and_duration() -> None:
    word = Word(text="안녕", start_ms=1000, end_ms=1400)
    assert word.duration_ms == 400


def test_word_rejects_an_end_before_its_start() -> None:
    with pytest.raises(FieldError, match=r"is before word.start_ms"):
        Word(text="안녕", start_ms=1400, end_ms=1000)


def test_word_rejects_blank_text() -> None:
    with pytest.raises(FieldError, match=r"word.text must not be blank"):
        Word(text="   ", start_ms=0, end_ms=100)


def test_word_rejects_a_negative_start() -> None:
    with pytest.raises(FieldError, match=r"word.start_ms must not be negative"):
        Word(text="안녕", start_ms=-1, end_ms=100)


def test_word_round_trips_through_json() -> None:
    word = Word(text="하세요", start_ms=1450, end_ms=1900)
    restored = Word.from_dict(json.loads(json.dumps(word.to_dict())))
    assert restored == word


def test_word_from_dict_names_the_missing_field() -> None:
    with pytest.raises(FieldError, match=r"word is missing required field 'end_ms'"):
        Word.from_dict({"text": "x", "start_ms": 0})


# --- Segment ---------------------------------------------------------------------------


def test_segment_round_trips_through_json() -> None:
    segment = make_segment()
    restored = Segment.from_dict(json.loads(json.dumps(segment.to_dict())))
    assert restored == segment
    assert restored.words == KOREAN_WORDS


def test_segment_defaults_to_pass_one() -> None:
    assert make_segment().pass_index == PASS_ONE


def test_segment_rejects_an_unknown_recorder_pass() -> None:
    with pytest.raises(FieldError, match=r"segment.pass_index"):
        make_segment(pass_index=3)


def test_segment_accepts_a_pass_two_label() -> None:
    assert make_segment(pass_index=PASS_TWO).pass_index == PASS_TWO


def test_segment_rejects_a_word_outside_its_bounds() -> None:
    outside = (Word(text="안녕", start_ms=900, end_ms=1400),)
    with pytest.raises(FieldError, match=r"does not contain"):
        make_segment(words=outside)


def test_segment_rejects_words_out_of_order() -> None:
    shuffled = (KOREAN_WORDS[1], KOREAN_WORDS[0])
    with pytest.raises(FieldError, match=r"out of order"):
        make_segment(words=shuffled)


def test_segment_rejects_an_end_before_its_start() -> None:
    with pytest.raises(FieldError, match=r"is before segment.start_ms"):
        make_segment(end_ms=500)


def test_segment_rejects_blank_text() -> None:
    with pytest.raises(FieldError, match=r"segment.text must not be blank"):
        make_segment(text="  ")


def test_segment_from_dict_rejects_an_unknown_field() -> None:
    data = make_segment().to_dict()
    data["reocrder"] = "typo"
    with pytest.raises(FieldError, match=r"unknown field"):
        Segment.from_dict(data)


# --- Cue -------------------------------------------------------------------------------


def make_cue(**overrides: object) -> Cue:
    fields: dict[str, object] = {
        "id": 1,
        "start_ms": 1000,
        "end_ms": 2000,
        "lines": ("You came early.",),
    }
    fields.update(overrides)
    return Cue(**fields)  # type: ignore[arg-type]


def test_cue_rejects_a_zero_length_span() -> None:
    with pytest.raises(FieldError, match=r"not after its start"):
        make_cue(end_ms=1000)


def test_cue_rejects_no_display_lines() -> None:
    with pytest.raises(FieldError, match=r"has no display lines"):
        make_cue(lines=())


def test_cue_text_joins_its_lines() -> None:
    cue = make_cue(lines=("You came", "early today."))
    assert cue.text == "You came\nearly today."


def test_cue_shift_moves_both_edges_and_leaves_the_stored_cue_alone() -> None:
    cue = make_cue(start_ms=1000, end_ms=2000)
    shifted = cue.shift(400)
    assert (shifted.start_ms, shifted.end_ms) == (1400, 2400)
    assert (cue.start_ms, cue.end_ms) == (1000, 2000), "FT5.7: stored cues never move"
    assert cue.shift(0) is cue


def test_cue_shift_refuses_a_negative_start() -> None:
    with pytest.raises(FieldError, match=r"cue.start_ms must not be negative"):
        make_cue(start_ms=100, end_ms=900).shift(-400)


def test_cue_carries_its_adjustment_log() -> None:
    trim = Adjustment(kind="trim", cue_id=1, detail="cut 4 characters")
    cue = make_cue(adjustments=(trim,))
    assert cue.adjustments == (trim,)
    assert cue.adjustments[0].kind == "trim"


def test_cue_rejects_an_unknown_adjustment_kind() -> None:
    with pytest.raises(FieldError, match=r"adjustment.kind"):
        Adjustment(kind="shrink", cue_id=1)  # type: ignore[arg-type]


def test_cue_round_trips_through_json() -> None:
    cue = make_cue(adjustments=(Adjustment(kind="split", cue_id=1, detail="at 1400"),))
    restored = Cue.from_dict(json.loads(json.dumps(cue.to_dict())))
    assert restored == cue


def test_cue_keeps_graphics_first_and_dialogue_last() -> None:
    cue = make_cue(lines=("A CARD", "what he said"), graphics_count=1)
    assert cue.graphics_lines == ("A CARD",)
    assert cue.dialogue_lines == ("what he said",)


def test_cue_allows_a_graphics_only_block() -> None:
    cue = make_cue(lines=("A CARD", "AND ANOTHER"), graphics_count=2)
    assert cue.dialogue_lines == ()


def test_cue_refuses_more_than_three_lines() -> None:
    with pytest.raises(FieldError, match=r"screen budget is 3"):
        make_cue(lines=("one", "two", "three", "four"))


def test_cue_refuses_two_dialogue_lines_plus_two_graphics_lines() -> None:
    with pytest.raises(FieldError, match=r"screen budget is 3"):
        make_cue(lines=("card one", "card two", "said one", "said two"), graphics_count=2)


def test_cue_refuses_more_than_two_graphics_lines() -> None:
    with pytest.raises(FieldError, match=r"graphics lines"):
        make_cue(lines=("card one", "card two", "card three"), graphics_count=3)


def test_cue_refuses_a_graphics_count_larger_than_its_lines() -> None:
    with pytest.raises(FieldError, match=r"more lines than it has"):
        make_cue(lines=("only line",), graphics_count=2)


def test_cue_round_trips_the_graphics_count() -> None:
    cue = make_cue(lines=("A CARD", "what he said"), graphics_count=1)
    restored = Cue.from_dict(json.loads(json.dumps(cue.to_dict())))
    assert restored.graphics_count == 1
    assert restored.lines == cue.lines


# --- Probe -----------------------------------------------------------------------------

AUDIO = Stream(index=1, codec_type="audio", codec_name="aac", language="kor", start_time_ms=400)
VIDEO = Stream(index=0, codec_type="video", codec_name="h264")
SRT_TRACK = Stream(index=2, codec_type="subtitle", codec_name="subrip", language="kor")
PGS_TRACK = Stream(index=3, codec_type="subtitle", codec_name="hdmv_pgs_subtitle", usable=False)


def test_probe_reports_both_offsets_and_applies_only_the_audio_one() -> None:
    # The MP4 edit-list case: format and audio stream both report 400 ms. Adding both
    # would double the offset, so start_offset_ms is the audio stream's own value.
    probe = Probe(
        container="mov,mp4,m4a",
        duration_ms=60_000,
        format_start_time_ms=400,
        audio_start_time_ms=400,
        streams=(VIDEO, AUDIO),
    )
    assert probe.format_start_time_ms == 400
    assert probe.audio_start_time_ms == 400
    assert probe.start_offset_ms == 400


def test_probe_offset_follows_the_audio_stream_not_the_container() -> None:
    # A remuxed transport stream can report a container offset the audio stream does not
    # share. The extracted wav starts at the audio stream's time, so that is the offset.
    probe = Probe(
        container="mpegts",
        duration_ms=60_000,
        format_start_time_ms=1400,
        audio_start_time_ms=400,
        streams=(AUDIO,),
    )
    assert probe.format_start_time_ms == 1400
    assert probe.audio_start_time_ms == 400
    assert probe.start_offset_ms == 400


def test_probe_finds_the_audio_stream() -> None:
    probe = Probe(
        container="matroska", duration_ms=1000, audio_start_time_ms=7, streams=(VIDEO, AUDIO)
    )
    assert probe.has_audio
    assert probe.audio_stream is AUDIO


def test_probe_without_audio_says_so() -> None:
    probe = Probe(container="matroska", duration_ms=1000, streams=(VIDEO, SRT_TRACK))
    assert not probe.has_audio
    assert probe.audio_stream is None


def test_probe_lists_text_subtitles_and_skips_image_tracks() -> None:
    probe = Probe(
        container="matroska",
        duration_ms=1000,
        streams=(VIDEO, AUDIO, SRT_TRACK, PGS_TRACK),
    )
    assert probe.subtitle_streams == (SRT_TRACK, PGS_TRACK)
    assert probe.usable_subtitle_streams == (SRT_TRACK,)


def test_probe_round_trips_through_json() -> None:
    probe = Probe(
        container="matroska",
        duration_ms=61_200,
        format_start_time_ms=0,
        audio_start_time_ms=400,
        streams=(VIDEO, AUDIO, PGS_TRACK),
        device="cpu",
        model="large-v3",
    )
    restored = Probe.from_dict(json.loads(json.dumps(probe.to_dict())))
    assert restored == probe


def test_stream_rejects_an_unknown_usable_flag() -> None:
    with pytest.raises(FieldError, match=r"stream.usable must be a bool"):
        Stream(index=1, codec_type="subtitle", codec_name="subrip", usable=1)  # type: ignore[arg-type]


# --- JobConfig -------------------------------------------------------------------------

JOB: dict[str, object] = {
    "input_path": "/media/show.mkv",
    "job_dir": "/jobs/20261203-1730-show",
    "source_lang": "ko",
    "target_lang": "en",
}


def test_job_config_defaults() -> None:
    config = JobConfig.from_dict(dict(JOB))
    assert config.input_path == Path("/media/show.mkv")
    assert config.job_dir == Path("/jobs/20261203-1730-show")
    assert (config.source_lang, config.target_lang) == ("ko", "en")
    assert config.context == ""
    assert config.model == "large-v3"
    assert config.device == "auto"
    assert config.overwrite is False


def test_job_config_round_trips_through_json() -> None:
    config = JobConfig.from_dict({**JOB, "context": "variety show", "device": "cuda"})
    restored = JobConfig.from_dict(json.loads(json.dumps(config.to_dict())))
    assert restored == config


@pytest.mark.parametrize("field", ["input_path", "job_dir", "source_lang", "target_lang"])
def test_job_config_names_the_missing_field(field: str) -> None:
    data = {key: value for key, value in JOB.items() if key != field}
    with pytest.raises(FieldError, match=f"missing required field '{field}'"):
        JobConfig.from_dict(data)


def test_job_config_rejects_an_unknown_field() -> None:
    with pytest.raises(FieldError, match=r"unknown field"):
        JobConfig.from_dict({**JOB, "targetlang": "en"})


def test_job_config_rejects_an_unknown_device() -> None:
    with pytest.raises(FieldError, match=r"job.device must be one of"):
        JobConfig.from_dict({**JOB, "device": "tpu"})


def test_job_config_rejects_a_blank_input_path() -> None:
    with pytest.raises(FieldError, match=r"job.input_path must not be blank"):
        JobConfig.from_dict({**JOB, "input_path": "  "})
