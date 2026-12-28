"""The final-output audit: language re-decode, text review, coverage, and what a fix records."""

from __future__ import annotations

from typing import Any

from subsmith.pipeline.audit import (
    FIX_NONE,
    FIX_REDECODED,
    FIX_TRANSLATED,
    AuditFlag,
    LanguageFinding,
    OutputLine,
    audit_cues,
    audit_language,
    audit_text,
    mark_fixed,
)
from subsmith.pipeline.types import Cue, Word
from tests.fakes import GOLDEN_SEGMENTS, FakeLanguageAuditor, FakeReviewer


def _cue(cue_id: int, start_ms: int, end_ms: int, text: str = "line") -> Cue:
    return Cue(id=cue_id, start_ms=start_ms, end_ms=end_ms, lines=(text,))


# --- the language check: a line whose own audio fits another language ------------------


def test_a_line_matching_another_language_is_replaced_and_flagged() -> None:
    segment = GOLDEN_SEGMENTS[0]
    finding = LanguageFinding(
        line_id=segment.id,
        language="ja",
        text="皆さんこんにちは",
        words=(Word(text="皆さん", start_ms=segment.start_ms, end_ms=segment.end_ms),),
        margin=0.5,
    )
    auditor = FakeLanguageAuditor({segment.id: finding})

    flags, replacements = audit_language(GOLDEN_SEGMENTS, auditor)

    assert auditor.calls == list(GOLDEN_SEGMENTS)
    assert [flag.line_id for flag in flags] == [segment.id]
    assert flags[0].kind == "language"
    assert flags[0].fix == FIX_REDECODED
    assert flags[0].reason == "its own audio matches ja better than the label ko"
    assert len(replacements) == 1
    replaced = replacements[0]
    assert replaced.id == segment.id
    assert (replaced.start_ms, replaced.end_ms) == (segment.start_ms, segment.end_ms)
    assert replaced.language == "ja"
    assert replaced.text == "皆さんこんにちは"
    assert replaced.words == (
        Word(text="皆さん", start_ms=segment.start_ms, end_ms=segment.end_ms),
    )


def test_a_line_that_agrees_with_its_label_or_lacks_a_finding_is_untouched() -> None:
    first = GOLDEN_SEGMENTS[0]
    same_text = LanguageFinding(
        line_id=first.id, language="ko", text=first.text, words=first.words, margin=0.0
    )
    flags, replacements = audit_language(
        GOLDEN_SEGMENTS, FakeLanguageAuditor({first.id: same_text})
    )

    assert flags == ()
    assert replacements == ()

    # A blank finding text is not a replacement.
    blank = LanguageFinding(line_id=first.id, language="ja", text="   ", margin=0.9)
    flags, replacements = audit_language(GOLDEN_SEGMENTS, FakeLanguageAuditor({first.id: blank}))
    assert flags == ()
    assert replacements == ()


def test_without_an_auditor_or_when_it_fails_the_lines_are_left_alone() -> None:
    assert audit_language(GOLDEN_SEGMENTS, None) == ((), ())

    class Broken:
        def better(self, segment: Any) -> Any:
            raise RuntimeError("model gone")

    assert audit_language(GOLDEN_SEGMENTS, Broken()) == ((), ())


# --- the text check: the reviewer call, blank text, and the re-translation work ---------


def test_every_blank_line_is_flagged_without_a_model_call() -> None:
    texts = {segment.id: "hook" for segment in GOLDEN_SEGMENTS}
    texts[GOLDEN_SEGMENTS[0].id] = "  "

    flags, retranslate = audit_text(GOLDEN_SEGMENTS, texts, context="ctx")

    assert [(flag.line_id, flag.kind) for flag in flags] == [(GOLDEN_SEGMENTS[0].id, "uncovered")]
    assert retranslate == (
        (
            GOLDEN_SEGMENTS[0].id,
            f"the line at {GOLDEN_SEGMENTS[0].start_ms}-{GOLDEN_SEGMENTS[0].end_ms} ms has no "
            "subtitle text",
        ),
    )


def test_the_reviewer_sees_the_source_beside_the_subtitle_and_flags_become_meaning_flags() -> None:
    texts = {segment.id: f"English {segment.id}" for segment in GOLDEN_SEGMENTS}
    reviewer = FakeReviewer({GOLDEN_SEGMENTS[1].id: "it says the wrong name"})

    flags, retranslate = audit_text(GOLDEN_SEGMENTS, texts, reviewer=reviewer, context="a stage")

    assert len(reviewer.calls) == 1
    call = reviewer.calls[0]
    assert call["context"] == "a stage"
    lines = call["lines"]
    assert isinstance(lines, tuple)
    assert lines == tuple(
        OutputLine(
            line_id=segment.id,
            language=segment.language or "",
            source=segment.text,
            text=f"English {segment.id}",
        )
        for segment in GOLDEN_SEGMENTS
    )
    assert [(flag.line_id, flag.kind, flag.reason) for flag in flags] == [
        (GOLDEN_SEGMENTS[1].id, "meaning", "it says the wrong name")
    ]
    assert retranslate == ((GOLDEN_SEGMENTS[1].id, "it says the wrong name"),)


def test_a_failing_reviewer_or_an_id_it_was_never_given_adds_no_flag() -> None:
    texts = {segment.id: "ok" for segment in GOLDEN_SEGMENTS}

    class Broken:
        def review(self, lines: Any, *, context: str = "") -> Any:
            raise RuntimeError("gateway down")

    assert audit_text(GOLDEN_SEGMENTS, texts, reviewer=Broken()) == ((), ())

    stranger = FakeReviewer({9999: "not asked about"})
    assert audit_text(GOLDEN_SEGMENTS, texts, reviewer=stranger) == ((), ())


def test_a_blank_line_and_a_meaning_flag_on_the_same_line_yield_one_retranslation() -> None:
    texts = {segment.id: "ok" for segment in GOLDEN_SEGMENTS}
    texts[GOLDEN_SEGMENTS[0].id] = ""
    reviewer = FakeReviewer({GOLDEN_SEGMENTS[0].id: "still in Korean"})

    flags, retranslate = audit_text(GOLDEN_SEGMENTS, texts, reviewer=reviewer)

    assert [flag.kind for flag in flags] == ["uncovered", "meaning"]
    assert [line_id for line_id, _reason in retranslate] == [GOLDEN_SEGMENTS[0].id]


# --- the coverage checks over the finished cues ----------------------------------------


# GOLDEN_SEGMENTS spans and a cue per line, from the golden run's own timing.
def test_covered_lines_and_cues_produce_no_flags() -> None:
    segments = GOLDEN_SEGMENTS[:2]
    cues = (
        _cue(1, segments[0].start_ms, segments[0].end_ms),
        _cue(2, segments[1].start_ms, segments[1].end_ms),
    )
    assert audit_cues(segments, cues) == ()


def test_a_line_reaching_no_cue_and_a_cue_over_no_line_are_both_flagged() -> None:
    segments = GOLDEN_SEGMENTS[:2]
    dropped = segments[1]
    cues = (
        _cue(1, segments[0].start_ms, segments[0].end_ms),
        _cue(9, dropped.end_ms + 5_000, dropped.end_ms + 6_000),
    )

    flags = audit_cues(segments, cues)

    assert {(flag.line_id, flag.kind) for flag in flags} == {
        (dropped.id, "uncovered"),
        (9, "invented"),
    }
    assert all(flag.fix == FIX_NONE for flag in flags)


# --- recording what was done about a flag -----------------------------------------------


def test_marking_a_fix_touches_only_the_uncovered_and_meaning_flags_of_that_line() -> None:
    flags = (
        AuditFlag(1, "language", "matches ja better", FIX_REDECODED),
        AuditFlag(2, "meaning", "wrong name"),
        AuditFlag(2, "uncovered", "no text"),
        AuditFlag(3, "meaning", "another line"),
    )

    marked = mark_fixed(flags, 2, FIX_TRANSLATED)

    assert marked == (
        AuditFlag(1, "language", "matches ja better", FIX_REDECODED),
        AuditFlag(2, "meaning", "wrong name", FIX_TRANSLATED),
        AuditFlag(2, "uncovered", "no text", FIX_TRANSLATED),
        AuditFlag(3, "meaning", "another line"),
    )
    assert marked[0] is flags[0]


def test_an_audit_flag_dict_carries_its_kind_reason_and_fix() -> None:
    flag = AuditFlag(7, "invented", "no recognised line", "")
    assert flag.to_dict() == {
        "id": 7,
        "kind": "invented",
        "reason": "no recognised line",
        "fix": "",
    }
