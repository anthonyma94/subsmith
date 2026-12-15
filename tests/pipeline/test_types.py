"""Invariants of the pipeline data shapes.

Each test is named after the behaviour it protects: segment bounds and word containment,
cue duration, the display offset, the probe offsets, image subtitle tracks, a file with
no audio, and a job description that names a missing field.

Only what a user can observe is asserted here: the text, timing and line layout that
reach the subtitle file, and the error text that reaches the job report for a file a user
or another program wrote.
"""

from __future__ import annotations

import json

import pytest

from subsmith.pipeline.types import (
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


# --- Word -----------------------------------------------------------------------------


def test_word_from_dict_names_the_missing_field() -> None:
    with pytest.raises(FieldError, match="end_ms"):
        Word.from_dict({"text": "x", "start_ms": 0})


# --- Segment --------------------------------------------------------------------------


def test_segment_round_trips_through_json() -> None:
    segment = make_segment()
    restored = Segment.from_dict(json.loads(json.dumps(segment.to_dict())))
    assert restored == segment


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"words": (Word(text="안녕", start_ms=900, end_ms=1400),)}, "does not contain"),
        ({"words": (Word(text="하세요", start_ms=1900, end_ms=2100),)}, "does not contain"),
        ({"words": (KOREAN_WORDS[1], KOREAN_WORDS[0])}, "out of order"),
        ({"end_ms": 500}, "before segment.start_ms"),
        ({"text": "  "}, "segment.text"),
    ],
    ids=["word-before-start", "word-past-end", "words-shuffled", "inverted-span", "blank-text"],
)
def test_segment_refuses_words_or_a_span_a_cue_could_not_be_trusted_with(
    overrides: dict[str, object], fragment: str
) -> None:
    # A word outside its segment, or out of order, would let a cue edge escape its
    # own block; an inverted span has no duration to write.
    with pytest.raises(FieldError, match=fragment):
        make_segment(**overrides)


def test_segment_from_dict_rejects_an_unknown_field() -> None:
    data = make_segment().to_dict()
    data["reocrder"] = "typo"
    with pytest.raises(FieldError, match="reocrder"):
        Segment.from_dict(data)


# --- Cue ------------------------------------------------------------------------------


def make_cue(**overrides: object) -> Cue:
    fields: dict[str, object] = {
        "id": 1,
        "start_ms": 1000,
        "end_ms": 2000,
        "lines": ("You came early.",),
    }
    fields.update(overrides)
    return Cue(**fields)  # type: ignore[arg-type]


def test_cue_text_joins_its_lines() -> None:
    cue = make_cue(lines=("You came", "early today."))
    assert cue.text == "You came\nearly today."


@pytest.mark.parametrize(
    ("lines", "graphics_count", "graphics", "dialogue"),
    [
        (("A CARD", "what he said"), 1, ("A CARD",), ("what he said",)),
        (("A CARD", "AND ANOTHER"), 2, ("A CARD", "AND ANOTHER"), ()),
        (("A CARD", "said one", "said two"), 1, ("A CARD",), ("said one", "said two")),
    ],
    ids=["one-graphic", "graphics-only", "one-graphic-two-dialogue"],
)
def test_cue_keeps_graphics_first_and_dialogue_last(
    lines: tuple[str, ...],
    graphics_count: int,
    graphics: tuple[str, ...],
    dialogue: tuple[str, ...],
) -> None:
    cue = make_cue(lines=lines, graphics_count=graphics_count)
    assert cue.graphics_lines == graphics
    assert cue.dialogue_lines == dialogue


def test_cue_shift_moves_both_edges_and_leaves_the_stored_cue_alone() -> None:
    cue = make_cue(start_ms=1000, end_ms=2000)
    shifted = cue.shift(400)
    assert (shifted.start_ms, shifted.end_ms) == (1400, 2400)
    assert (cue.start_ms, cue.end_ms) == (1000, 2000), "stored cues never move"
    assert cue.shift(0) is cue


def test_cue_shift_refuses_a_negative_start() -> None:
    with pytest.raises(FieldError, match="start_ms"):
        make_cue(start_ms=100, end_ms=900).shift(-400)


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"end_ms": 1000}, "not after its start"),
        ({"lines": ()}, "no display lines"),
        ({"lines": ("one", "two", "three", "four")}, "screen budget"),
        (
            {"lines": ("card one", "card two", "said one", "said two"), "graphics_count": 2},
            "screen budget",
        ),
        ({"lines": ("card one", "card two", "card three"), "graphics_count": 3}, "graphics lines"),
        ({"lines": ("only line",), "graphics_count": 2}, "more lines than it has"),
    ],
    ids=[
        "zero-length",
        "no-lines",
        "four-lines",
        "two-dialogue-plus-two-graphics",
        "three-graphics",
        "more-graphics-than-lines",
    ],
)
def test_cue_refuses_a_block_it_could_not_draw(overrides: dict[str, object], fragment: str) -> None:
    # The cue budget: an empty span, an empty block or a fourth line
    # is refused here rather than written to the subtitle file.
    with pytest.raises(FieldError, match=fragment):
        make_cue(**overrides)


def test_cue_round_trips_through_json() -> None:
    cue = make_cue(
        lines=("A CARD", "what he said"),
        graphics_count=1,
        adjustments=(Adjustment(kind="split", cue_id=1, detail="at 1400"),),
    )
    restored = Cue.from_dict(json.loads(json.dumps(cue.to_dict())))
    assert restored == cue


# --- Probe ----------------------------------------------------------------------------

AUDIO = Stream(index=1, codec_type="audio", codec_name="aac", language="kor", start_time_ms=400)
VIDEO = Stream(index=0, codec_type="video", codec_name="h264")
SRT_TRACK = Stream(index=2, codec_type="subtitle", codec_name="subrip", language="kor")
PGS_TRACK = Stream(index=3, codec_type="subtitle", codec_name="hdmv_pgs_subtitle", usable=False)
MARKED_FORCED_TRACK = Stream(
    index=4,
    codec_type="subtitle",
    codec_name="subrip",
    language="kor",
    language_ietf="ko-KR",
    title="Korean (Forced)",
    forced=True,
)
MARKED_COMMENTARY_TRACK = Stream(
    index=5,
    codec_type="subtitle",
    codec_name="subrip",
    language="eng",
    language_ietf="en-US",
    title="English Commentary",
    commentary=True,
)
ATTACHED_COVER = Stream(index=1, codec_type="video", codec_name="mjpeg", attached_pic=True)


@pytest.mark.parametrize(
    ("format_start_ms", "audio_start_ms", "expected_offset_ms"),
    [
        # All streams shifted alike in the container: format and audio both report 400 ms.
        # The cue offset is the audio start alone, never the sum of the two.
        (400, 400, 400),
        # A remuxed transport stream can report a container offset the audio stream does
        # not share. The extracted wav starts at the audio stream's time, so that wins.
        (1400, 400, 400),
        (0, 400, 400),
        # And a container offset the audio does not have must not be added either.
        (400, 0, 0),
    ],
    ids=["both-400", "container-ahead", "audio-only", "container-only"],
)
def test_probe_offset_follows_the_audio_stream_not_the_container(
    format_start_ms: int, audio_start_ms: int, expected_offset_ms: int
) -> None:
    probe = Probe(
        container="mov,mp4,m4a",
        duration_ms=60_000,
        format_start_time_ms=format_start_ms,
        audio_start_time_ms=audio_start_ms,
        streams=(VIDEO, AUDIO),
    )
    assert probe.start_offset_ms == expected_offset_ms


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


def test_probe_does_not_read_cover_art_as_a_video_stream() -> None:
    # An mp3 or m4a carries its album art as a video stream flagged attached_pic; the
    # picture to read is not there, and sampling the artwork would read a card from it.
    probe = Probe(container="mp3", duration_ms=3000, streams=(AUDIO, ATTACHED_COVER))
    assert probe.video_streams == ()
    assert probe.has_audio


def test_probe_keeps_a_real_video_stream_beside_cover_art() -> None:
    probe = Probe(container="mp4", duration_ms=3000, streams=(VIDEO, ATTACHED_COVER, AUDIO))
    assert probe.video_streams == (VIDEO,)


def test_an_attached_picture_flag_round_trips_through_probe_json() -> None:
    probe = Probe(container="mp3", duration_ms=3000, streams=(AUDIO, ATTACHED_COVER))
    restored = Probe.from_dict(json.loads(json.dumps(probe.to_dict())))
    assert restored == probe
    assert restored.streams[1].attached_pic is True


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


def test_a_probe_record_round_trips_every_stream_marker() -> None:
    # The skip rule reads these markers back out of `probe.json`, so each one has to
    # survive the file; a stream built on the defaults round-trips with them dropped.
    probe = Probe(
        container="matroska",
        duration_ms=61_200,
        format_start_time_ms=0,
        audio_start_time_ms=400,
        streams=(VIDEO, AUDIO, MARKED_FORCED_TRACK, MARKED_COMMENTARY_TRACK),
    )
    restored = Probe.from_dict(json.loads(json.dumps(probe.to_dict())))

    assert restored == probe
    forced, commentary = restored.subtitle_streams
    assert (forced.language_ietf, forced.title, forced.forced, forced.commentary) == (
        "ko-KR",
        "Korean (Forced)",
        True,
        False,
    )
    assert (
        commentary.language_ietf,
        commentary.title,
        commentary.forced,
        commentary.commentary,
    ) == ("en-US", "English Commentary", False, True)


def test_a_probe_record_written_before_the_stream_markers_loads_with_empty_markers() -> None:
    # A job directory outlives an upgrade: `probe.json` written before the marker fields
    # existed must still load, with no marker rather than a refusal.
    recorded = {
        "container": "matroska",
        "duration_ms": 2400,
        "format_start_time_ms": 400,
        "audio_start_time_ms": 400,
        "streams": [
            {
                "index": 1,
                "codec_type": "audio",
                "codec_name": "aac",
                "language": "kor",
                "start_time_ms": 400,
                "usable": True,
            },
            {
                "index": 2,
                "codec_type": "subtitle",
                "codec_name": "subrip",
                "language": "kor",
                "start_time_ms": 0,
                "usable": True,
            },
        ],
    }

    probe = Probe.from_dict(recorded)

    track = probe.subtitle_streams[0]
    assert (
        track.language_ietf,
        track.title,
        track.forced,
        track.commentary,
    ) == (None, None, False, False)


# --- JobConfig ------------------------------------------------------------------------

JOB: dict[str, object] = {
    "input_path": "/media/show.mkv",
    "job_dir": "/jobs/20261203-1730-show",
    "source_lang": "ko",
    "target_lang": "en",
}


def test_job_config_round_trips_through_json() -> None:
    config = JobConfig.from_dict({**JOB, "context": "variety show", "device": "cuda"})
    restored = JobConfig.from_dict(json.loads(json.dumps(config.to_dict())))
    assert restored == config


@pytest.mark.parametrize("field", ["input_path", "job_dir", "source_lang", "target_lang"])
def test_job_config_names_the_missing_field(field: str) -> None:
    data = {key: value for key, value in JOB.items() if key != field}
    with pytest.raises(FieldError, match=field):
        JobConfig.from_dict(data)


def test_job_config_rejects_an_unknown_field() -> None:
    with pytest.raises(FieldError, match="targetlang"):
        JobConfig.from_dict({**JOB, "targetlang": "en"})


@pytest.mark.parametrize(
    ("change", "fragment"),
    [({"device": "tpu"}, "device"), ({"input_path": "  "}, "input_path")],
    ids=["unknown-device", "blank-input-path"],
)
def test_job_config_refuses_a_value_it_cannot_use(change: dict[str, object], fragment: str) -> None:
    with pytest.raises(FieldError, match=fragment):
        JobConfig.from_dict({**JOB, **change})
