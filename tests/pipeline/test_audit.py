"""The final-output audit: language re-decode, text review, coverage, and what a fix records."""

from __future__ import annotations

from typing import Any

from subsmith.pipeline.audit import (
    FIX_NONE,
    FIX_REDECODED,
    FIX_TRANSLATED,
    AuditFlag,
    EarlierFlag,
    GlossaryRow,
    LanguageFinding,
    OutputLine,
    audit_cues,
    audit_language,
    audit_text,
    correction_conflicts,
    glossary_note,
    mark_fixed,
    recheck_evidence,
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
    reason = (
        f"the line at {GOLDEN_SEGMENTS[0].start_ms}-{GOLDEN_SEGMENTS[0].end_ms} ms has no "
        "subtitle text"
    )
    assert retranslate == (EarlierFlag(GOLDEN_SEGMENTS[0].id, "uncovered", reason),)


def test_the_reviewer_sees_the_source_beside_the_subtitle_and_flags_become_meaning_flags() -> None:
    from subsmith.pipeline.localization import LineFlag

    texts = {segment.id: f"English {segment.id}" for segment in GOLDEN_SEGMENTS}
    rows = (GlossaryRow("무슨", "what", "term"),)
    reviewer = FakeReviewer(
        [
            LineFlag(
                GOLDEN_SEGMENTS[1].id,
                "it says the wrong name",
                term="정답",
                rendering="right",
                kind="term",
            )
        ]
    )

    flags, retranslate = audit_text(
        GOLDEN_SEGMENTS,
        texts,
        reviewer=reviewer,
        context="a stage",
        target_language="English",
        glossary=rows,
    )

    assert len(reviewer.calls) == 1
    call = reviewer.calls[0]
    assert call["context"] == "a stage"
    assert call["target_language"] == "English"
    assert call["glossary"] == rows
    assert call["earlier"] is None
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
    assert retranslate == (
        EarlierFlag(
            GOLDEN_SEGMENTS[1].id,
            "term",
            "it says the wrong name",
            term="정답",
            rendering="right",
        ),
    )


def test_a_failing_reviewer_or_an_id_it_was_never_given_adds_no_flag() -> None:
    texts = {segment.id: "ok" for segment in GOLDEN_SEGMENTS}

    class Broken:
        def review(
            self,
            lines: Any,
            *,
            context: str = "",
            target_language: str = "",
            glossary: Any = (),
            earlier: Any = None,
        ) -> Any:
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
    assert [task.line_id for task in retranslate] == [GOLDEN_SEGMENTS[0].id]
    assert retranslate[0].kind == "uncovered"


# --- the recheck evidence set and the correction guard ---------------------------------


def _line(segment_id: int, text: str, language: str = "ja") -> Any:
    from subsmith.pipeline.types import Segment

    return Segment(
        id=segment_id,
        start_ms=segment_id * 1000,
        end_ms=segment_id * 1000 + 900,
        text=text,
        language=language,
    )


def test_glossary_note_matches_the_flag_correction_or_rendering() -> None:
    rows = (
        GlossaryRow("ツウィ", "Tzuyu", "person"),
        GlossaryRow("東京", "Tokyo", "place"),
        GlossaryRow("ついて来い", "", ""),
    )

    assert glossary_note(EarlierFlag(1, "term", "r", term="ツウィ"), rows) == "person"
    assert glossary_note(EarlierFlag(1, "term", "r", rendering="tzuyu"), rows) == "person"
    assert glossary_note(EarlierFlag(1, "term", "r", term="東京"), rows) == "place"
    assert glossary_note(EarlierFlag(1, "term", "r", term="unknown"), rows) == ""
    assert glossary_note(EarlierFlag(1, "meaning", "r"), rows) == ""


def test_recheck_evidence_is_the_window_plus_same_kind_glossary_lines() -> None:
    segments = (
        _line(1, "I'm Jihyo from TWICE"),
        _line(2, "hello"),
        _line(3, "hello"),
        _line(4, "hello"),
        _line(5, "hello"),
        _line(6, "hello"),
        _line(7, "hello"),
        _line(8, "hello"),
        _line(9, "TWICEのJUHIです"),
        _line(10, "Tokyo is far"),
    )
    rows = (
        GlossaryRow("ジヒョ", "Jihyo", "person"),
        GlossaryRow("ツウィ", "Tzuyu", "person"),
        GlossaryRow("東京", "Tokyo", "place"),
    )
    texts = {segment.id: f"sub {segment.id}" for segment in segments}
    texts[9] = "Hello, I'm Tzuyu from TWICE"
    flag = EarlierFlag(9, "term", "wrong member", term="ツウィ", rendering="Tzuyu")

    evidence = recheck_evidence(segments, texts, 9, earlier=flag, glossary=rows)

    # Window around line 9 is 6..10 (review neighbours = 3); line 1 carries a person row,
    # so it is pulled in even though it sits eight lines before. Line 10 is both a
    # neighbour and a place row; no other line carries a person row.
    assert [line.line_id for line in evidence] == [1, 6, 7, 8, 9, 10]
    candidate = next(line for line in evidence if line.line_id == 9)
    assert candidate.text == "Hello, I'm Tzuyu from TWICE"
    assert candidate.source == "TWICEのJUHIです"


def test_recheck_evidence_finds_a_same_kind_name_in_another_capitalisation() -> None:
    segments = tuple(
        _line(index, "TZUYU is here" if index == 2 else "hello") for index in range(1, 11)
    )
    rows = (
        GlossaryRow("지효", "Jihyo", "person"),
        GlossaryRow("ツウィ", "Tzuyu", "person"),
        GlossaryRow("東京", "Tokyo", "place"),
    )
    texts = {segment.id: f"sub {segment.id}" for segment in segments}
    texts[1] = "Hello, I'm JIHYO from TWICE"
    texts[9] = "Hello, I'm Tzuyu from TWICE"
    flag = EarlierFlag(9, "term", "wrong member", term="ツウィ", rendering="Tzuyu")

    evidence = recheck_evidence(segments, texts, 9, earlier=flag, glossary=rows)

    # Lines 1 and 2 sit far outside the window around 9 and carry person rows only in a
    # different capitalisation, one in the subtitle and one in the source text.
    assert [line.line_id for line in evidence] == [1, 2, 6, 7, 8, 9, 10]


def test_recheck_evidence_without_a_glossary_row_is_only_the_window() -> None:
    segments = tuple(_line(index, "plain text") for index in range(1, 11))
    rows = (GlossaryRow("ツウィ", "Tzuyu", "person"),)
    texts = {segment.id: "plain text" for segment in segments}
    flag = EarlierFlag(5, "meaning", "wrong meaning")

    evidence = recheck_evidence(segments, texts, 5, earlier=flag, glossary=rows)

    assert [line.line_id for line in evidence] == [2, 3, 4, 5, 6, 7, 8]


def test_recheck_evidence_for_an_unknown_line_is_empty() -> None:
    flag = EarlierFlag(99, "meaning", "wrong")
    assert recheck_evidence(GOLDEN_SEGMENTS, {}, 99, earlier=flag) == ()


def test_correction_conflicts_only_when_both_corrections_are_named_and_differ() -> None:
    from subsmith.pipeline.localization import LineFlag

    original = EarlierFlag(1, "term", "wrong", term="ツウィ", rendering="Tzuyu")

    assert correction_conflicts(original, LineFlag(1, "r", term="ジヒョ", rendering="Jihyo"))
    assert correction_conflicts(original, LineFlag(1, "r", rendering="Jihyo"))
    assert correction_conflicts(original, LineFlag(1, "r", term="ツウィ!!"))
    assert not correction_conflicts(original, LineFlag(1, "r", term="ツウィ", rendering="tzuyu"))
    assert not correction_conflicts(original, LineFlag(1, "r", term="ツウィ"))
    assert not correction_conflicts(original, LineFlag(1, "r"))
    # A flag with no correction of its own never conflicts with anything.
    bare = EarlierFlag(1, "meaning", "wrong")
    assert not correction_conflicts(bare, LineFlag(1, "r", term="ツウィ", rendering="Tzuyu"))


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
