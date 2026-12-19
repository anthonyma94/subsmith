"""On-screen text: sampling, classification, grouping, hold and attribution.

Each test is named after the behaviour it protects: the sample times; one card for text
on consecutive frames; dialogue captions discarded and other text kept; the 2200 ms hold,
the 8000 ms cap and the 100 ms stop before a collision; engine off; the whole stage on
the fake engine; attribution; and a frame with no text.

Every test drives the fakes from `tests/onscreen/fakes.py`. No model, no network and no
ffmpeg binary is touched by any of them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from subsmith.languages import load_pair
from subsmith.onscreen import (
    ONSCREEN_FILENAME,
    attribution_cards,
    is_attribution,
    is_dialogue_caption,
    sample_times,
    translated_cards,
)
from subsmith.onscreen.run import OnscreenError, OnscreenResult, OnscreenStage
from subsmith.onscreen.run import run_onscreen as run_lane
from subsmith.onscreen.types import Box, Frame
from subsmith.pipeline.types import EngineName, Probe, Segment, Stream
from tests.onscreen.fakes import FakeEngine, FakeFrameSource, blank_frame, fragment

DURATION_MS = 12_000
SPOKEN = Segment(id=1, start_ms=1240, end_ms=2800, text="오늘은 진짜 일찍 왔네요.")
NOTICE_TEXT = "구독과 좋아요"

# The on-screen stage takes the source profile, which supplies the attribution rule. Every
# test in this file runs the shipped Korean source profile, so the language is stated once
# here rather than at seventeen call sites.
PROFILE = load_pair("ko", "en").source


def run_onscreen(
    probe_value: Probe, segments: tuple[Segment, ...], job_dir: Path, **kwargs: Any
) -> OnscreenResult:
    """The stage, with the source profile this file runs."""
    return run_lane(probe_value, segments, job_dir, profile=PROFILE, **kwargs)


def probe(duration_ms: int = DURATION_MS, *, video: bool = True) -> Probe:
    """The ingest record of a file with a picture, or of an audio-only one."""
    streams = (
        (Stream(index=0, codec_type="video", codec_name="h264"),)
        if video
        else (Stream(index=0, codec_type="audio", codec_name="aac"),)
    )
    return Probe(container="matroska,webm", duration_ms=duration_ms, streams=streams)


def onscreen_json(job_dir: Path) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = json.loads(
        (job_dir / ONSCREEN_FILENAME).read_text(encoding="utf-8")
    )
    return payload


# --- sample times ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("duration_ms", "expected"),
    [
        (0, ()),
        (1, (0,)),
        (999, (0,)),
        (1000, (0,)),
        (1001, (0, 1000)),
        (4500, (0, 1000, 2000, 3000, 4000)),
        (5000, (0, 1000, 2000, 3000, 4000)),
        (12_000, (0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10_000, 11_000)),
    ],
)
def test_sample_times_are_whole_seconds_inside_the_duration(
    duration_ms: int, expected: tuple[int, ...]
) -> None:
    assert sample_times(duration_ms) == expected


def test_dialogue_caption_matching_speech_in_the_same_second_is_discarded(
    tmp_path: Path,
) -> None:
    engine = FakeEngine(
        {
            2000: (
                fragment("오늘은 진짜 일찍 왔네요"),
                fragment(NOTICE_TEXT, box=Box(x=40, y=100, width=300, height=60)),
            )
        }
    )
    result = run_onscreen(
        probe(), (SPOKEN,), tmp_path, engine=EngineName.LOCAL, ocr=engine, frames=FakeFrameSource()
    )

    assert [card.text for card in result.cards] == [NOTICE_TEXT]
    assert result.qa.dialogue_discarded == 1
    assert result.qa.fragments_read == 2
    assert [record["text"] for record in onscreen_json(tmp_path)] == [NOTICE_TEXT]


def test_the_same_text_is_kept_when_the_speech_is_in_another_second(tmp_path: Path) -> None:
    engine = FakeEngine({6000: (fragment("오늘은 진짜 일찍 왔네요"),)})
    result = run_onscreen(
        probe(), (SPOKEN,), tmp_path, engine=EngineName.LOCAL, ocr=engine, frames=FakeFrameSource()
    )

    assert [card.text for card in result.cards] == ["오늘은 진짜 일찍 왔네요"]
    assert result.qa.dialogue_discarded == 0


def test_a_dialogue_caption_survives_case_and_punctuation_differences(
    tmp_path: Path,
) -> None:
    spoken = Segment(id=1, start_ms=0, end_ms=1500, text="Oh, really?")
    engine = FakeEngine({0: (fragment("OH REALLY"), fragment("SOURCE: MBC 뉴스"))})

    result = run_onscreen(
        probe(), (spoken,), tmp_path, engine=EngineName.LOCAL, ocr=engine, frames=FakeFrameSource()
    )

    assert [card.text for card in result.cards] == ["SOURCE: MBC 뉴스"]


def test_a_caption_split_across_two_segments_matches_the_joined_speech() -> None:
    split = (
        Segment(id=1, start_ms=0, end_ms=500, text="구독과"),
        Segment(id=2, start_ms=500, end_ms=1000, text="좋아요"),
    )

    assert is_dialogue_caption(fragment("구독과 좋아요"), split, 0) is True


def test_a_graphic_whose_text_occurs_inside_speech_is_kept(tmp_path: Path) -> None:
    spoken = Segment(id=1, start_ms=0, end_ms=1500, text="Kim arrived at the station.")
    engine = FakeEngine({0: (fragment("Kim"),)})

    result = run_onscreen(
        probe(), (spoken,), tmp_path, engine=EngineName.LOCAL, ocr=engine, frames=FakeFrameSource()
    )

    assert [card.text for card in result.cards] == ["Kim"]
    assert result.qa.dialogue_discarded == 0


# --- grouping -------------------------------------------------------------------------


def test_identical_text_on_consecutive_frames_is_one_card(tmp_path: Path) -> None:
    engine = FakeEngine(
        {
            0: (fragment(NOTICE_TEXT),),
            1000: (fragment(NOTICE_TEXT),),
            2000: (fragment(NOTICE_TEXT),),
        }
    )
    result = run_onscreen(
        probe(), (), tmp_path, engine=EngineName.LOCAL, ocr=engine, frames=FakeFrameSource()
    )

    assert len(result.cards) == 1
    card = result.cards[0]
    assert (card.start_ms, card.first_frame, card.last_frame) == (0, 0, 2)
    assert card.end_ms == 2200


def test_ocr_spacing_and_case_jitter_still_groups_as_one_card(tmp_path: Path) -> None:
    engine = FakeEngine({0: (fragment(NOTICE_TEXT),), 1000: (fragment("구독과  좋아요."),)})
    result = run_onscreen(
        probe(), (), tmp_path, engine=EngineName.LOCAL, ocr=engine, frames=FakeFrameSource()
    )

    assert len(result.cards) == 1
    assert result.cards[0].text == NOTICE_TEXT
    assert result.cards[0].last_frame == 1


def test_a_gap_of_one_frame_starts_a_second_card(tmp_path: Path) -> None:
    engine = FakeEngine(
        {
            0: (fragment(NOTICE_TEXT),),
            1000: (fragment(NOTICE_TEXT),),
            3000: (fragment(NOTICE_TEXT),),
        }
    )
    result = run_onscreen(
        probe(), (), tmp_path, engine=EngineName.LOCAL, ocr=engine, frames=FakeFrameSource()
    )

    assert [
        (card.start_ms, card.end_ms, card.first_frame, card.last_frame) for card in result.cards
    ] == [
        (0, 2200, 0, 1),
        (3000, 5200, 3, 3),
    ]


def test_two_texts_on_one_frame_become_two_cards_that_start_together(tmp_path: Path) -> None:
    engine = FakeEngine(
        {
            0: (
                fragment("첫 번째 안내문", box=Box(x=40, y=100, width=300, height=60)),
                fragment("두 번째 안내문", box=Box(x=40, y=300, width=300, height=60)),
            )
        }
    )
    result = run_onscreen(
        probe(), (), tmp_path, engine=EngineName.LOCAL, ocr=engine, frames=FakeFrameSource()
    )

    assert [(card.start_ms, card.end_ms) for card in result.cards] == [(0, 2200), (0, 2200)]


def test_a_card_seen_on_one_frame_is_held_for_2200_ms(tmp_path: Path) -> None:
    engine = FakeEngine({2000: (fragment(NOTICE_TEXT),)})
    result = run_onscreen(
        probe(), (), tmp_path, engine=EngineName.LOCAL, ocr=engine, frames=FakeFrameSource()
    )

    card = result.cards[0]
    assert (card.start_ms, card.end_ms) == (2000, 4200)


def test_a_card_is_never_held_longer_than_8000_ms(tmp_path: Path) -> None:
    engine = FakeEngine({time_ms: (fragment(NOTICE_TEXT),) for time_ms in range(0, 10_000, 1000)})
    result = run_onscreen(
        probe(), (), tmp_path, engine=EngineName.LOCAL, ocr=engine, frames=FakeFrameSource()
    )

    card = result.cards[0]
    assert (card.start_ms, card.end_ms, card.last_frame) == (0, 8000, 9)


def test_a_card_stops_100_ms_before_the_next_card_starts(tmp_path: Path) -> None:
    engine = FakeEngine({0: (fragment("첫 번째 자막"),), 1000: (fragment("두 번째 자막"),)})
    result = run_onscreen(
        probe(), (), tmp_path, engine=EngineName.LOCAL, ocr=engine, frames=FakeFrameSource()
    )

    first, second = result.cards
    assert (first.start_ms, first.end_ms) == (0, 900)
    assert (second.start_ms, second.end_ms) == (1000, 3200)


def test_same_frame_cards_each_stop_before_a_later_card(tmp_path: Path) -> None:
    engine = FakeEngine(
        {
            0: (fragment("첫 번째 안내문"), fragment("두 번째 안내문")),
            1000: (fragment("세 번째 안내문"),),
        }
    )
    result = run_onscreen(
        probe(), (), tmp_path, engine=EngineName.LOCAL, ocr=engine, frames=FakeFrameSource()
    )

    assert [(card.text, card.start_ms, card.end_ms) for card in result.cards] == [
        ("첫 번째 안내문", 0, 900),
        ("두 번째 안내문", 0, 900),
        ("세 번째 안내문", 1000, 3200),
    ]


# --- attribution ----------------------------------------------------------------------


def test_attribution_cards_are_kept_out_of_the_translated_set(tmp_path: Path) -> None:
    engine = FakeEngine(
        {
            3000: (fragment(NOTICE_TEXT),),
            4000: (fragment("출처: MBC 뉴스"),),
            5000: (fragment("Video: MBC"),),
            6000: (fragment("Photo by Kim"),),
        }
    )
    result = run_onscreen(
        probe(), (), tmp_path, engine=EngineName.LOCAL, ocr=engine, frames=FakeFrameSource()
    )

    assert {card.text: card.kind for card in result.cards} == {
        NOTICE_TEXT: "graphic",
        "출처: MBC 뉴스": "attribution",
        "Video: MBC": "attribution",
        "Photo by Kim": "attribution",
    }
    assert [card.text for card in translated_cards(result.cards)] == [NOTICE_TEXT]
    assert [card.text for card in attribution_cards(result.cards)] == [
        "출처: MBC 뉴스",
        "Video: MBC",
        "Photo by Kim",
    ]
    assert result.qa.attribution == ("출처: MBC 뉴스", "Video: MBC", "Photo by Kim")
    kinds = [record["kind"] for record in onscreen_json(tmp_path)]
    assert kinds == ["graphic", "attribution", "attribution", "attribution"]


def test_every_word_the_profile_carries_is_honoured() -> None:
    rules = PROFILE.attribution
    assert rules is not None
    for word in rules.words:
        assert is_attribution(f"{word.upper()}: nobody", rules) is True, word
    assert is_attribution(NOTICE_TEXT, rules) is False


def test_compound_credit_lines_leave_the_translated_set(tmp_path: Path) -> None:
    engine = FakeEngine(
        {
            3000: (fragment("Photo Zone"),),
            4000: (fragment("Photo Credit: Jane Doe"),),
            5000: (fragment("Image Source: Unsplash"),),
        }
    )
    result = run_onscreen(
        probe(), (), tmp_path, engine=EngineName.LOCAL, ocr=engine, frames=FakeFrameSource()
    )

    assert {card.text: card.kind for card in result.cards} == {
        "Photo Zone": "graphic",
        "Photo Credit: Jane Doe": "attribution",
        "Image Source: Unsplash": "attribution",
    }
    assert [card.text for card in translated_cards(result.cards)] == ["Photo Zone"]
    assert result.qa.attribution == ("Photo Credit: Jane Doe", "Image Source: Unsplash")


def test_japanese_credit_cards_are_attribution_and_kept_out_of_translation(
    tmp_path: Path,
) -> None:
    japanese = load_pair("ja", "ja").source
    plain = "今日はいい天気ですね。"
    credits = ("提供：NHK", "写真提供：共同通信", "映像提供 NHK")  # noqa: RUF001
    engine = FakeEngine(
        {
            3000: (fragment(credits[0]),),
            4000: (fragment(credits[1]),),
            5000: (fragment(credits[2]),),
            6000: (fragment(plain),),
        }
    )
    result = run_lane(
        probe(),
        (),
        tmp_path,
        profile=japanese,
        engine=EngineName.LOCAL,
        ocr=engine,
        frames=FakeFrameSource(),
    )

    assert {card.text: card.kind for card in result.cards} == {
        credits[0]: "attribution",
        credits[1]: "attribution",
        credits[2]: "attribution",
        plain: "graphic",
    }
    assert [card.text for card in translated_cards(result.cards)] == [plain]
    assert result.qa.attribution == credits


# --- engine off -----------------------------------------------------------------------


def test_engine_off_writes_an_empty_list_and_a_qa_note_that_names_the_omission(
    tmp_path: Path,
) -> None:
    result = run_onscreen(probe(), (SPOKEN,), tmp_path, engine=EngineName.OFF)

    assert onscreen_json(tmp_path) == []
    assert result.cards == ()
    assert result.qa.engine == "off"
    assert result.qa.frames_sampled == 0
    assert len(result.qa.notes) == 1
    note = result.qa.notes[0]
    assert "off" in note and "empty" in note


def test_a_frame_with_no_text_produces_no_card_and_no_error(tmp_path: Path) -> None:
    engine = FakeEngine()
    result = run_onscreen(
        probe(), (), tmp_path, engine=EngineName.LOCAL, ocr=engine, frames=FakeFrameSource()
    )

    assert result.cards == ()
    assert onscreen_json(tmp_path) == []
    assert result.qa.cards == 0
    assert len(engine.frames) == len(sample_times(DURATION_MS))


# --- the QA block and the engines this build runs -------------------------------------


def test_the_qa_block_carries_the_provider_the_engine_ran_on(tmp_path: Path) -> None:
    engine = FakeEngine({0: (fragment(NOTICE_TEXT),)}, provider="cuda")

    result = run_onscreen(
        probe(), (), tmp_path, engine=EngineName.LOCAL, ocr=engine, frames=FakeFrameSource()
    )

    assert result.qa.engine == "local"
    assert result.qa.provider == "cuda"
    assert result.qa.to_dict()["provider"] == "cuda"
    assert result.qa.notes == ()


def test_a_cpu_run_says_once_that_it_ran_on_the_cpu(tmp_path: Path) -> None:
    engine = FakeEngine({0: (fragment(NOTICE_TEXT),)}, provider="cpu")

    result = run_onscreen(
        probe(), (), tmp_path, engine=EngineName.LOCAL, ocr=engine, frames=FakeFrameSource()
    )

    assert result.qa.provider == "cpu"
    assert len(result.qa.notes) == 1
    assert "CPU" in result.qa.notes[0]


def test_the_vision_engine_is_refused_before_a_frame_is_read(tmp_path: Path) -> None:
    engine = FakeEngine({0: (fragment(NOTICE_TEXT),)})
    frames = FakeFrameSource()

    with pytest.raises(OnscreenError) as refusal:
        run_onscreen(probe(), (), tmp_path, engine=EngineName.LLM, ocr=engine, frames=frames)

    assert '"llm"' in str(refusal.value)
    assert "not in this build" in str(refusal.value)
    assert frames.times == []
    assert engine.frames == []
    assert not (tmp_path / ONSCREEN_FILENAME).exists()


def test_an_engine_name_this_build_does_not_know_is_refused_by_name(tmp_path: Path) -> None:
    with pytest.raises(OnscreenError, match="must be one of"):
        run_onscreen(
            probe(),
            (),
            tmp_path,
            engine="cloud",  # a settings file can name any string
            ocr=FakeEngine(),
            frames=FakeFrameSource(),
        )


def test_a_stage_needs_an_engine_and_frames_only_when_it_reads() -> None:
    assert OnscreenStage(engine=EngineName.OFF).ocr is None
    with pytest.raises(OnscreenError, match="needs an OcrEngine and a FrameSource"):
        OnscreenStage(engine=EngineName.LOCAL)
    with pytest.raises(OnscreenError, match="not in this build"):
        OnscreenStage(engine=EngineName.LLM, ocr=FakeEngine(), frames=FakeFrameSource())


# --- a picture the stage cannot read ---------------------------------------------------


def test_an_input_with_no_picture_reads_nothing_and_says_so(tmp_path: Path) -> None:
    frames = FakeFrameSource()
    engine = FakeEngine({0: (fragment(NOTICE_TEXT),)})

    result = run_onscreen(
        probe(video=False), (), tmp_path, engine=EngineName.LOCAL, ocr=engine, frames=frames
    )

    assert result.cards == ()
    assert onscreen_json(tmp_path) == []
    assert result.qa.frames_sampled == 0
    assert len(result.qa.notes) == 1
    assert "no video stream" in result.qa.notes[0]
    assert frames.times == []
    assert engine.frames == []


def test_a_sample_past_the_end_of_the_picture_is_counted_and_named(tmp_path: Path) -> None:
    frames = FakeFrameSource(fail_on=(3000,))
    engine = FakeEngine({0: (fragment(NOTICE_TEXT),)})

    result = run_onscreen(
        probe(4000), (), tmp_path, engine=EngineName.LOCAL, ocr=engine, frames=frames
    )

    assert [card.text for card in result.cards] == [NOTICE_TEXT]
    assert result.qa.frames_sampled == 4
    note = next(note for note in result.qa.notes if "could be decoded" in note)
    assert "3000 ms" in note
    assert "1 of 4" in note


def test_a_picture_that_cannot_be_read_at_all_is_refused_by_name(tmp_path: Path) -> None:
    frames = FakeFrameSource(fail_on=(0, 1000, 2000))

    with pytest.raises(OnscreenError, match="could not be read at any of the 3 sampled"):
        run_onscreen(
            probe(3000), (), tmp_path, engine=EngineName.LOCAL, ocr=FakeEngine(), frames=frames
        )


def test_a_picture_with_no_sampled_second_writes_an_empty_list_and_names_the_zero_duration(
    tmp_path: Path,
) -> None:
    # A container header can report 0 ms while its audio runs for seconds: there is a
    # video stream and no second to sample, which must not be refused as an unreadable
    # picture.
    frames = FakeFrameSource()
    engine = FakeEngine({0: (fragment(NOTICE_TEXT),)})

    result = run_onscreen(
        probe(0), (), tmp_path, engine=EngineName.LOCAL, ocr=engine, frames=frames
    )

    assert result.cards == ()
    assert onscreen_json(tmp_path) == []
    assert result.qa.frames_sampled == 0
    assert len(result.qa.notes) == 1
    assert "duration of 0 ms" in result.qa.notes[0]
    assert frames.times == []
    assert engine.frames == []


def test_a_frame_stamped_for_another_second_is_refused_and_writes_no_card_file(
    tmp_path: Path,
) -> None:
    class MisstampedFrames:
        """Answers every request with a frame stamped a second later."""

        def frame_at(self, time_ms: int) -> Frame:
            return blank_frame(time_ms + 1000)

    with pytest.raises(OnscreenError, match=r"frame source answered 1000 ms for the 0 ms sample"):
        run_onscreen(
            probe(3000),
            (),
            tmp_path,
            engine=EngineName.LOCAL,
            ocr=FakeEngine(),
            frames=MisstampedFrames(),
        )

    assert not (tmp_path / ONSCREEN_FILENAME).exists()


def test_an_input_whose_only_video_stream_is_cover_art_reads_nothing_and_says_so(
    tmp_path: Path,
) -> None:
    cover_probe = Probe(
        container="mp3",
        duration_ms=3000,
        streams=(
            Stream(index=0, codec_type="audio", codec_name="mp3"),
            Stream(index=1, codec_type="video", codec_name="mjpeg", attached_pic=True),
        ),
    )
    frames = FakeFrameSource()
    engine = FakeEngine({0: (fragment(NOTICE_TEXT),)})

    result = run_onscreen(
        cover_probe, (), tmp_path, engine=EngineName.LOCAL, ocr=engine, frames=frames
    )

    assert result.cards == ()
    assert onscreen_json(tmp_path) == []
    assert result.qa.frames_sampled == 0
    assert len(result.qa.notes) == 1
    assert "no video stream" in result.qa.notes[0]
    assert frames.times == []
    assert engine.frames == []
