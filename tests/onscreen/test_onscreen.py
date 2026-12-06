"""On-screen text: sampling, classification, grouping, hold and attribution.

Named after the acceptance assertion each test protects: OS10.1 the sample times,
OS10.2 one card for text on consecutive frames, OS10.3 dialogue captions discarded and
other text kept, OS10.4 the 2200 ms hold, the 8000 ms cap and the 100 ms stop before a
collision, OS10.5 engine off, OS10.8 the whole stage on the fake engine, OS10.9
attribution, OS10.10 a frame with no text.

Every test drives the fakes from `tests/onscreen/fakes.py`. No model, no network and no
ffmpeg binary is touched by any of them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from subsmith.onscreen import (
    ATTRIBUTION_WORDS,
    ONSCREEN_FILENAME,
    attribution_cards,
    is_attribution,
    is_dialogue_caption,
    run_onscreen,
    sample_times,
    translated_cards,
)
from subsmith.onscreen.types import Box
from subsmith.pipeline.types import Probe, Segment
from tests.onscreen.fakes import FakeEngine, FakeFrameSource, fragment

DURATION_MS = 12_000
SPOKEN = Segment(id=1, start_ms=1240, end_ms=2800, text="오늘은 진짜 일찍 왔네요.")
NOTICE_TEXT = "구독과 좋아요"


def probe(duration_ms: int = DURATION_MS) -> Probe:
    return Probe(container="matroska,webm", duration_ms=duration_ms)


def onscreen_json(job_dir: Path) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = json.loads(
        (job_dir / ONSCREEN_FILENAME).read_text(encoding="utf-8")
    )
    return payload


# --- OS10.1: sample times --------------------------------------------------------------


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
        probe(), (SPOKEN,), tmp_path, engine="local", ocr=engine, frames=FakeFrameSource()
    )

    assert [card.text for card in result.cards] == [NOTICE_TEXT]
    assert result.qa.dialogue_discarded == 1
    assert result.qa.fragments_read == 2
    assert [record["text"] for record in onscreen_json(tmp_path)] == [NOTICE_TEXT]


def test_the_same_text_is_kept_when_the_speech_is_in_another_second(tmp_path: Path) -> None:
    engine = FakeEngine({6000: (fragment("오늘은 진짜 일찍 왔네요"),)})
    result = run_onscreen(
        probe(), (SPOKEN,), tmp_path, engine="local", ocr=engine, frames=FakeFrameSource()
    )

    assert [card.text for card in result.cards] == ["오늘은 진짜 일찍 왔네요"]
    assert result.qa.dialogue_discarded == 0


def test_a_dialogue_caption_survives_case_and_punctuation_differences(
    tmp_path: Path,
) -> None:
    spoken = Segment(id=1, start_ms=0, end_ms=1500, text="Oh, really?")
    engine = FakeEngine({0: (fragment("OH REALLY"), fragment("SOURCE: MBC 뉴스"))})

    result = run_onscreen(
        probe(), (spoken,), tmp_path, engine="local", ocr=engine, frames=FakeFrameSource()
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
        probe(), (spoken,), tmp_path, engine="local", ocr=engine, frames=FakeFrameSource()
    )

    assert [card.text for card in result.cards] == ["Kim"]
    assert result.qa.dialogue_discarded == 0


# --- OS10.2: grouping ------------------------------------------------------------------


def test_identical_text_on_consecutive_frames_is_one_card(tmp_path: Path) -> None:
    engine = FakeEngine(
        {
            0: (fragment(NOTICE_TEXT),),
            1000: (fragment(NOTICE_TEXT),),
            2000: (fragment(NOTICE_TEXT),),
        }
    )
    result = run_onscreen(
        probe(), (), tmp_path, engine="local", ocr=engine, frames=FakeFrameSource()
    )

    assert len(result.cards) == 1
    card = result.cards[0]
    assert (card.start_ms, card.first_frame, card.last_frame) == (0, 0, 2)
    assert card.end_ms == 2200


def test_ocr_spacing_and_case_jitter_still_groups_as_one_card(tmp_path: Path) -> None:
    engine = FakeEngine({0: (fragment(NOTICE_TEXT),), 1000: (fragment("구독과  좋아요."),)})
    result = run_onscreen(
        probe(), (), tmp_path, engine="local", ocr=engine, frames=FakeFrameSource()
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
        probe(), (), tmp_path, engine="local", ocr=engine, frames=FakeFrameSource()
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
        probe(), (), tmp_path, engine="local", ocr=engine, frames=FakeFrameSource()
    )

    assert [(card.start_ms, card.end_ms) for card in result.cards] == [(0, 2200), (0, 2200)]


def test_a_card_seen_on_one_frame_is_held_for_2200_ms(tmp_path: Path) -> None:
    engine = FakeEngine({2000: (fragment(NOTICE_TEXT),)})
    result = run_onscreen(
        probe(), (), tmp_path, engine="local", ocr=engine, frames=FakeFrameSource()
    )

    card = result.cards[0]
    assert (card.start_ms, card.end_ms) == (2000, 4200)


def test_a_card_is_never_held_longer_than_8000_ms(tmp_path: Path) -> None:
    engine = FakeEngine({time_ms: (fragment(NOTICE_TEXT),) for time_ms in range(0, 10_000, 1000)})
    result = run_onscreen(
        probe(), (), tmp_path, engine="local", ocr=engine, frames=FakeFrameSource()
    )

    card = result.cards[0]
    assert (card.start_ms, card.end_ms, card.last_frame) == (0, 8000, 9)


def test_a_card_stops_100_ms_before_the_next_card_starts(tmp_path: Path) -> None:
    engine = FakeEngine({0: (fragment("첫 번째 자막"),), 1000: (fragment("두 번째 자막"),)})
    result = run_onscreen(
        probe(), (), tmp_path, engine="local", ocr=engine, frames=FakeFrameSource()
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
        probe(), (), tmp_path, engine="local", ocr=engine, frames=FakeFrameSource()
    )

    assert [(card.text, card.start_ms, card.end_ms) for card in result.cards] == [
        ("첫 번째 안내문", 0, 900),
        ("두 번째 안내문", 0, 900),
        ("세 번째 안내문", 1000, 3200),
    ]


# --- OS10.9: attribution ----------------------------------------------------------------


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
        probe(), (), tmp_path, engine="local", ocr=engine, frames=FakeFrameSource()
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


def test_every_attribution_word_matches_case_insensitively() -> None:
    for word in ATTRIBUTION_WORDS:
        assert is_attribution(f"{word.upper()}: nobody") is True, word
    assert is_attribution(NOTICE_TEXT) is False


def test_compound_credit_lines_leave_the_translated_set(tmp_path: Path) -> None:
    engine = FakeEngine(
        {
            3000: (fragment("Photo Zone"),),
            4000: (fragment("Photo Credit: Jane Doe"),),
            5000: (fragment("Image Source: Unsplash"),),
        }
    )
    result = run_onscreen(
        probe(), (), tmp_path, engine="local", ocr=engine, frames=FakeFrameSource()
    )

    assert {card.text: card.kind for card in result.cards} == {
        "Photo Zone": "graphic",
        "Photo Credit: Jane Doe": "attribution",
        "Image Source: Unsplash": "attribution",
    }
    assert [card.text for card in translated_cards(result.cards)] == ["Photo Zone"]
    assert result.qa.attribution == ("Photo Credit: Jane Doe", "Image Source: Unsplash")


@pytest.mark.parametrize(
    "text",
    [
        "Photo Credit: Jane Doe",
        "Image Source: Unsplash",
        "Credit Photo: Kim",
        "Photos: MBC",
        "자료 출처: MBC",
        "자료출처: MBC",
        "사진제공: MBC",
        "사진제공 MBC",
        "출처 MBC 뉴스",
        "• 출처: MBC",
    ],
)
def test_a_credit_label_with_a_qualifier_or_decoration_is_an_attribution(text: str) -> None:
    assert is_attribution(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "Resource Center",
        "Photo Zone",
        "Photography Class",
        "Credit card accepted",
        "Video Zone",
        "Source of the Nile",
        "A video about cats",
        "Image quality settings",
        "사진 잘 찍었네",
        "영상 통화 중",
        "이미지 없음",
    ],
)
def test_a_caption_that_only_contains_a_credit_word_is_a_graphic(text: str) -> None:
    assert is_attribution(text) is False


# --- OS10.5: engine off -----------------------------------------------------------------


def test_engine_off_writes_an_empty_list_and_a_qa_note_that_names_the_omission(
    tmp_path: Path,
) -> None:
    result = run_onscreen(probe(), (SPOKEN,), tmp_path, engine="off")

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
        probe(), (), tmp_path, engine="local", ocr=engine, frames=FakeFrameSource()
    )

    assert result.cards == ()
    assert onscreen_json(tmp_path) == []
    assert result.qa.cards == 0
    assert len(engine.frames) == len(sample_times(DURATION_MS))
