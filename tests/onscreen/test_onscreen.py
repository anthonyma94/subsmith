"""Lane 10: sampling, classification, grouping, hold and attribution.

Named after the acceptance assertion each test protects: OS10.1 the sample times,
OS10.2 one card for text on consecutive frames, OS10.3 dialogue captions discarded and
other text kept, OS10.4 the 2200 ms hold, the 8000 ms cap and the 100 ms stop before a
collision, OS10.5 engine off, OS10.8 the whole lane on the fake engine, OS10.9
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
    ATTRIBUTION_MARKERS,
    ONSCREEN_FILENAME,
    OnscreenError,
    attribution_cards,
    is_attribution,
    normalise,
    run_onscreen,
    sample_times,
    translated_cards,
)
from subsmith.onscreen.types import Box
from subsmith.pipeline.types import Probe, Segment
from tests.onscreen.fakes import FakeEngine, FakeFrameSource, fragment, read_once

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


def test_no_sample_time_is_past_the_duration() -> None:
    for duration_ms in (1, 999, 1000, 1001, 2500, 5000, 5001, 86_400_000):
        times = sample_times(duration_ms)
        assert all(time_ms % 1000 == 0 for time_ms in times), times
        assert all(time_ms < duration_ms for time_ms in times), (duration_ms, times)


def test_the_frame_source_is_asked_for_exactly_the_sampled_times(tmp_path: Path) -> None:
    frames = FakeFrameSource()
    run_onscreen(probe(3500), (), tmp_path, engine="local", ocr=FakeEngine(), frames=frames)
    assert frames.times == [0, 1000, 2000, 3000]


# --- OS10.3: dialogue captions discarded, everything else kept -------------------------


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


def test_normalisation_strips_case_spaces_and_punctuation() -> None:
    assert normalise("Oh, REALLY?") == "ohreally"
    assert normalise("오늘은  진짜,\t일찍 왔네요.") == "오늘은진짜일찍왔네요"
    assert normalise("출처: MBC") == "출처mbc"


def test_a_dialogue_caption_survives_case_and_punctuation_differences(
    tmp_path: Path,
) -> None:
    spoken = Segment(id=1, start_ms=0, end_ms=1500, text="Oh, really?")
    engine = FakeEngine({0: (fragment("OH REALLY"), fragment("SOURCE: MBC 뉴스"))})

    result = run_onscreen(
        probe(), (spoken,), tmp_path, engine="local", ocr=engine, frames=FakeFrameSource()
    )

    assert [card.text for card in result.cards] == ["SOURCE: MBC 뉴스"]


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


def test_onscreen_json_carries_one_record_with_every_field(tmp_path: Path) -> None:
    card_box = Box(x=120, y=760, width=640, height=90)
    engine = FakeEngine({2000: (fragment(NOTICE_TEXT, confidence=0.87, box=card_box),)})
    result = run_onscreen(
        probe(), (), tmp_path, engine="local", ocr=engine, frames=FakeFrameSource()
    )

    assert onscreen_json(tmp_path) == [
        {
            "start_ms": 2000,
            "end_ms": 4200,
            "text": NOTICE_TEXT,
            "confidence": 0.87,
            "box": {"x": 120, "y": 760, "width": 640, "height": 90},
            "first_frame": 2,
            "last_frame": 2,
            "kind": "graphic",
        }
    ]
    assert result.qa.cards == 1
    assert result.path == tmp_path / ONSCREEN_FILENAME


# --- OS10.4: the hold, the cap and the collision stop -----------------------------------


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
    assert second.start_ms - first.end_ms == 100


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


def test_every_attribution_marker_matches_case_insensitively() -> None:
    for marker in ATTRIBUTION_MARKERS:
        assert is_attribution(f"{marker.upper()}: nobody") is True, marker
    assert is_attribution(NOTICE_TEXT) is False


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


def test_a_running_engine_without_a_seam_is_refused(tmp_path: Path) -> None:
    with pytest.raises(OnscreenError, match="FrameSource"):
        run_onscreen(probe(), (), tmp_path, engine="local", ocr=FakeEngine())


# --- OS10.10: a frame with no text ------------------------------------------------------


def test_a_frame_with_no_text_produces_no_card_and_no_error(tmp_path: Path) -> None:
    engine = FakeEngine()
    result = run_onscreen(
        probe(), (), tmp_path, engine="local", ocr=engine, frames=FakeFrameSource()
    )

    assert result.cards == ()
    assert onscreen_json(tmp_path) == []
    assert result.qa.cards == 0
    assert len(engine.frames) == len(sample_times(DURATION_MS))


# --- OS10.8: the fake engine drives the protocol ----------------------------------------


def test_the_fake_engine_answers_through_the_protocol() -> None:
    engine = FakeEngine({0: (fragment(NOTICE_TEXT),)})
    frames = FakeFrameSource()

    read = read_once(engine, frames.frame_at(0))

    assert [item.text for item in read] == [NOTICE_TEXT]
    assert engine.provider == "fake"
