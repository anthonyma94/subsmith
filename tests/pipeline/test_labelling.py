"""Labelling: the validated label set and the detector fallback's pure half.

The gateway reply is one allowed label per decoded line; the local speech-run detector
maps a run's token to a shipped tag, keeps an unsupported token raw, and answers
`unknown` when it could not name a language. Both halves are pure functions over the
decoded lines, so these tests need no gateway and no audio.
"""

import pytest

from subsmith.pipeline.interpretation import UNKNOWN_LANGUAGE, SpeechRun
from subsmith.pipeline.labelling import (
    LabelRejected,
    apply_labels,
    detector_labels,
    label_vocabulary,
    validate_labels,
)
from subsmith.pipeline.types import FieldError, Segment


def segments(count: int, *, language: str | None = None) -> list[Segment]:
    return [
        Segment(
            id=index,
            start_ms=(index - 1) * 1_000,
            end_ms=(index - 1) * 1_000 + 800,
            text=f"line {index}",
            language=language,
        )
        for index in range(1, count + 1)
    ]


def test_the_vocabulary_is_the_shipped_tags_plus_other() -> None:
    assert label_vocabulary(("en", "ja", "ko")) == ("en", "ja", "ko", "other")


def test_validate_labels_returns_one_folded_label_per_requested_id() -> None:
    assert validate_labels({"1": "KO", "2": "other"}, (1, 2), allowed=("en", "ko")) == {
        1: "ko",
        2: "other",
    }
    assert validate_labels({1: "en"}, (1,), allowed=("en", "ko")) == {1: "en"}


def test_validate_labels_refuses_a_missing_extra_or_disallowed_label() -> None:
    cases: list[tuple[object, tuple[int, ...], str]] = [
        ({"1": "ko"}, (1, 2), "missing ids: 2"),
        ({"1": "ko", "2": "en", "9": "ko"}, (1, 2), "unexpected ids: 9"),
        ({"1": "fr"}, (1,), "not one of the allowed labels"),
        ({"1": 3}, (1,), "has no label"),
        ({"01": "ko"}, (1,), "not a canonical id"),
        (["ko"], (1,), "not a JSON object"),
    ]
    for payload, ids, reason in cases:
        with pytest.raises(LabelRejected, match=reason):
            validate_labels(payload, ids, allowed=("en", "ko"))


def test_detector_labels_use_the_run_a_line_sits_in_and_resolve_through_the_registry() -> None:
    lines = (
        Segment(1, 0, 800, "English.", language="en"),
        Segment(2, 1_000, 1_800, "한국어.", language="ko"),
        Segment(3, 2_000, 2_800, "Bonjour.", language="fr"),
    )
    runs = (SpeechRun(0, 900), SpeechRun(950, 1_900), SpeechRun(1_950, 2_900))
    labels = detector_labels(
        lines,
        runs,
        ("en", "ko", "FR"),
        tag_for=lambda token: token if token in {"en", "ko"} else None,
        shipped=("en", "ko"),
    )
    assert labels == {1: "en", 2: "ko", 3: "fr"}


def test_detector_labels_keep_an_unnamed_run_as_unknown_and_refuse_a_mismatch() -> None:
    line = Segment(1, 0, 800, "line", language="ko")
    assert detector_labels(
        (line,), (SpeechRun(0, 900),), (None,), tag_for=None, shipped=("en", "ko")
    ) == {1: UNKNOWN_LANGUAGE}
    assert detector_labels(
        (line,), (SpeechRun(0, 900),), ("  ",), tag_for=None, shipped=("en", "ko")
    ) == {1: UNKNOWN_LANGUAGE}
    with pytest.raises(FieldError, match="detection"):
        detector_labels(
            (line,),
            (SpeechRun(0, 900), SpeechRun(1_000, 1_900)),
            ("ko",),
            tag_for=None,
            shipped=("en", "ko"),
        )


def test_apply_labels_attaches_the_label_to_every_line_and_refuses_a_missing_id() -> None:
    applied = apply_labels(segments(2), {1: "KO", 2: "Other"})
    assert [segment.language for segment in applied] == ["ko", "other"]
    with pytest.raises(FieldError, match="missing ids: 2"):
        apply_labels(segments(2), {1: "ko"})
