"""Repair of a flagged line: candidates from extended windows, meaning picker, acceptance."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from subsmith.pipeline.localization import LineFlag
from subsmith.pipeline.repair import RepairCandidate, repair_flagged
from subsmith.pipeline.types import Word
from tests.fakes import GOLDEN_SEGMENTS


class FakeRepairer:
    def __init__(self, candidates: Any) -> None:
        self._candidates = candidates
        self.calls: list[dict[str, Any]] = []

    def candidates(self, segment: Any, *, hotwords: Any = (), flag: Any = None) -> Any:
        self.calls.append({"segment": segment, "hotwords": tuple(hotwords), "flag": flag})
        return self._candidates


class FakePicker:
    def __init__(self, choice: Any) -> None:
        self.choice = choice
        self.calls: list[dict[str, Any]] = []

    def pick(self, segment: Any, candidates: Any, *, context: str = "", hotwords: Any = ()) -> Any:
        self.calls.append({"segment": segment, "candidates": tuple(candidates)})
        return self.choice


SEG = GOLDEN_SEGMENTS[1]
FLAG = LineFlag(line_id=SEG.id, reason="mis-heard name", term="ジヒョ", rendering="Jihyo")


def _candidate(text: str, origin: str, language: str = "ko") -> RepairCandidate:
    return RepairCandidate(
        text=text, language=language, start_ms=SEG.start_ms, end_ms=SEG.end_ms, origin=origin
    )


def test_the_pickers_choice_replaces_the_flagged_line_when_it_differs() -> None:
    candidates = (
        _candidate(SEG.text, "original"),
        _candidate("여러분 안녕하세요 트와이스의 지효입니다", "forward"),
    )
    picker = FakePicker(1)
    repaired, outcome = repair_flagged(
        SEG, flag=FLAG, repairer=FakeRepairer(candidates), picker=picker, hotwords=("TWICE",)
    )

    assert repaired.text == "여러분 안녕하세요 트와이스의 지효입니다"
    assert outcome is not None and outcome.chosen == "forward"
    assert picker.calls and picker.calls[0]["candidates"] == candidates


def test_an_original_choice_or_no_differing_candidate_keeps_the_line() -> None:
    candidates = (_candidate(SEG.text, "original"), _candidate("other", "back"))
    kept, outcome = repair_flagged(
        SEG, flag=FLAG, repairer=FakeRepairer(candidates), picker=FakePicker(0)
    )
    assert kept is SEG and outcome is None

    same, none = repair_flagged(
        SEG,
        flag=FLAG,
        repairer=FakeRepairer((_candidate(SEG.text, "original"), _candidate(SEG.text, "back"))),
        picker=FakePicker(1),
    )
    assert same is SEG and none is None


def test_without_a_picker_no_repair_is_accepted() -> None:
    candidates = (_candidate(SEG.text, "original"), _candidate("other", "back"))
    kept, outcome = repair_flagged(SEG, flag=FLAG, repairer=FakeRepairer(candidates), picker=None)
    assert kept is SEG and outcome is None


def test_a_failing_repairer_or_picker_leaves_the_line() -> None:
    class Boom:
        def candidates(self, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("model gone")

    kept, outcome = repair_flagged(SEG, flag=FLAG, repairer=Boom(), picker=FakePicker(1))
    assert kept is SEG and outcome is None


def test_the_repaired_segment_keeps_the_line_span_and_takes_the_candidates_words() -> None:
    words = (Word("여러분", SEG.start_ms, SEG.start_ms + 300),)
    candidate = replace(_candidate("new text", "back"), words=words)
    repaired, outcome = repair_flagged(
        SEG,
        flag=FLAG,
        repairer=FakeRepairer((_candidate(SEG.text, "original"), candidate)),
        picker=FakePicker(1),
    )
    assert (repaired.start_ms, repaired.end_ms) == (SEG.start_ms, SEG.end_ms)
    assert repaired.words == words
    assert outcome is not None


def test_a_repaired_lines_words_are_clamped_to_its_span() -> None:
    # A wider-window decode word-times the neighbouring lines too; words outside the
    # flagged span are dropped and words straddling an edge are clamped to it.
    words = (
        Word("전", SEG.start_ms - 600, SEG.start_ms - 100),
        Word("앞", SEG.start_ms - 300, SEG.start_ms + 200),
        Word("안", SEG.start_ms + 400, SEG.end_ms - 400),
        Word("뒤", SEG.end_ms - 200, SEG.end_ms + 300),
        Word("밖", SEG.end_ms + 500, SEG.end_ms + 900),
    )
    candidate = replace(_candidate("new text", "back"), words=words)
    repaired, outcome = repair_flagged(
        SEG,
        flag=FLAG,
        repairer=FakeRepairer((_candidate(SEG.text, "original"), candidate)),
        picker=FakePicker(1),
    )

    assert (repaired.start_ms, repaired.end_ms) == (SEG.start_ms, SEG.end_ms)
    assert [(word.text, word.start_ms, word.end_ms) for word in repaired.words] == [
        ("앞", SEG.start_ms, SEG.start_ms + 200),
        ("안", SEG.start_ms + 400, SEG.end_ms - 400),
        ("뒤", SEG.end_ms - 200, SEG.end_ms),
    ]
    assert outcome is not None
