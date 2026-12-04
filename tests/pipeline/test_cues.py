"""Fit: word times plus translated text become readable, non-overlapping cues.

Named after the acceptance assertion each test protects: FT5.1 no overlap and a positive
duration, FT5.2 the line budget or a logged trim, FT5.3 a merge's outer word edges,
FT5.4 an untouched cue within 200 ms of its first and last word, FT5.7 the display offset
is a write-time concern, plus the fit chain's own rules (split only inside a real pause,
extend only into silence, condense only when it keeps digits and glossary terms, trim as
the last resort that never moves a time).

All fixtures are literal; nothing here reads the network, a model, Qt or ffmpeg.
"""

from __future__ import annotations

import itertools

import pytest

from subsmith.pipeline.cues import (
    CueDraft,
    CuePolicy,
    FitError,
    build_drafts,
    condense,
    extend,
    fit_cues,
    merge,
    split,
    trim,
    wrap_text,
)
from subsmith.pipeline.types import FieldError, Segment, Word

# The English defaults from the design doc, expressed only as data: nothing in the
# module under test knows this is English.
POLICY = CuePolicy(
    max_chars_per_line=42,
    max_lines=2,
    max_cps=21.0,
    min_duration_ms=800,
    max_duration_ms=7000,
)


def word(text: str, start_ms: int, end_ms: int) -> Word:
    return Word(text=text, start_ms=start_ms, end_ms=end_ms)


def segment(
    id: int,
    text: str,
    words: tuple[Word, ...],
    *,
    end_ms: int | None = None,
) -> Segment:
    return Segment(
        id=id,
        start_ms=words[0].start_ms,
        end_ms=words[-1].end_ms if end_ms is None else end_ms,
        text=text,
        words=words,
    )


def draft(
    id: int,
    text: str,
    words: tuple[Word, ...],
    *,
    end_ms: int | None = None,
) -> CueDraft:
    return CueDraft(
        id=id,
        start_ms=words[0].start_ms,
        end_ms=words[-1].end_ms if end_ms is None else end_ms,
        text=text,
        words=words,
    )


EARLY_WORDS = (
    word("You", 1240, 1300),
    word("came", 1320, 1680),
    word("early.", 1700, 2100),
)

# The split fixture: two clause groups with a one second pause between them. The source
# span is 8.5 s, longer than the policy maximum, and the text needs three display lines.
SPLIT_LEFT_WORDS = (
    word("When", 0, 300),
    word("the", 320, 500),
    word("first", 520, 900),
    word("clause", 920, 1400),
    word("runs", 1420, 1900),
    word("long", 1920, 2400),
    word("and", 2420, 2800),
    word("slow,", 2820, 3500),
)
SPLIT_RIGHT_WORDS = (
    word("it", 4500, 4700),
    word("needs", 4720, 5200),
    word("a", 5220, 5350),
    word("break,", 5370, 6000),
    word("and", 6020, 6300),
    word("the", 6320, 6500),
    word("rest", 6520, 7000),
    word("follows", 7020, 7800),
    word("later.", 7820, 8500),
)
SPLIT_TEXT = (
    "When the first clause runs long and slow, it needs a break, and the rest follows later."
)

# The long single-clause fixture: 143 characters over seven seconds, no internal pause,
# so no split is possible and the text has to be condensed or trimmed.
LONG_WORDS = (
    word("A", 0, 300),
    word("translation", 320, 1200),
    word("that", 1220, 1500),
    word("is", 1520, 1700),
    word("far", 1720, 2000),
    word("too", 2020, 2200),
    word("long", 2220, 2600),
    word("for", 2620, 2800),
    word("two", 2820, 3100),
    word("lines", 3120, 3600),
    word("has", 3620, 3900),
    word("to", 3920, 4050),
    word("be", 4070, 4200),
    word("split,", 4220, 4700),
    word("extended,", 4720, 5300),
    word("condensed,", 5320, 6000),
    word("or", 6020, 6200),
    word("finally", 6220, 6600),
    word("trimmed.", 6620, 7000),
)
LONG_TEXT = (
    "A translation that is far too long for two lines has to be split, extended, "
    "condensed, or finally trimmed, and the log says which one happened."
)
CONDENSED_TEXT = "Too long for two lines, so it is condensed for the screen."

DIGIT_WORDS = (
    word("It", 0, 200),
    word("costs", 220, 700),
    word("42", 720, 1000),
    word("dollars", 1020, 1600),
    word("and", 1620, 1900),
    word("Subsmith", 1920, 2600),
    word("needs", 2620, 3100),
    word("to", 3120, 3250),
    word("keep", 3270, 3600),
    word("every", 3620, 4000),
    word("number", 4020, 4600),
    word("and", 4620, 4900),
    word("term", 4920, 5300),
    word("in", 5320, 5500),
    word("the", 5520, 5700),
    word("final", 5720, 6200),
    word("line", 6220, 6500),
    word("of", 6520, 6700),
    word("this", 6720, 7000),
)
DIGIT_TEXT = (
    "It costs 42 dollars and Subsmith needs to keep every number and term in the final "
    "line of this very long translation."
)


# --- policy ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_chars_per_line", 0),
        ("max_lines", 0),
        ("max_cps", 0.0),
        ("min_duration_ms", 0),
        ("split_gap_ms", -1),
        ("extend_gap_ms", -1),
    ],
)
def test_policy_refuses_a_value_that_cannot_shape_a_cue(field: str, value: float) -> None:
    values: dict[str, float] = {
        "max_chars_per_line": 42,
        "max_lines": 2,
        "max_cps": 21.0,
        "min_duration_ms": 800,
        "max_duration_ms": 7000,
        "split_gap_ms": 120,
        "extend_gap_ms": 40,
    }
    values[field] = value
    with pytest.raises(FieldError):
        CuePolicy(**values)  # type: ignore[arg-type]


def test_policy_refuses_a_minimum_longer_than_the_maximum() -> None:
    with pytest.raises(FieldError):
        CuePolicy(
            max_chars_per_line=42,
            max_lines=2,
            max_cps=21.0,
            min_duration_ms=8000,
            max_duration_ms=7000,
        )


def test_policy_is_only_data_so_a_tighter_profile_changes_the_lines() -> None:
    touch = (word("one", 0, 1000), word("two", 1000, 2000))
    source = segment(1, "one two", touch)
    wide = fit_cues([source], {1: "one two"}, POLICY)
    narrow = fit_cues(
        [source],
        {1: "one two"},
        CuePolicy(
            max_chars_per_line=3,
            max_lines=1,
            max_cps=21.0,
            min_duration_ms=800,
            max_duration_ms=7000,
        ),
    )
    assert wide.cues[0].lines == ("one two",)
    assert len(narrow.cues[0].lines) == 1
    assert narrow.cues[0].lines[0] == "one"
    assert any(adjustment.kind == "trim" for adjustment in narrow.adjustments)


# --- building and wrapping ------------------------------------------------------------


def test_wrap_fills_the_profile_width_without_splitting_words() -> None:
    text = "one two three four five six seven eight"
    lines = wrap_text(
        text,
        CuePolicy(
            max_chars_per_line=12,
            max_lines=3,
            max_cps=21.0,
            min_duration_ms=800,
            max_duration_ms=7000,
        ),
    )
    assert lines == ("one two", "three four", "five six", "seven eight")
    assert all(len(line) <= 12 for line in lines)
    assert " ".join(lines) == text


def test_wrap_breaks_a_token_that_is_wider_than_the_line() -> None:
    policy = CuePolicy(
        max_chars_per_line=10,
        max_lines=2,
        max_cps=21.0,
        min_duration_ms=800,
        max_duration_ms=7000,
    )
    assert wrap_text("abcdefghijklmnop", policy) == ("abcdefghij", "klmnop")


def test_build_takes_cue_edges_from_words_not_the_segment() -> None:
    # The segment runs to 2800 ms but its last word ends at 2100 ms. FT5.4 wants the word.
    source = segment(1, "You came early.", EARLY_WORDS, end_ms=2800)
    drafts = build_drafts([source], {1: "You came early."})
    assert len(drafts) == 1
    assert drafts[0].start_ms == 1240
    assert drafts[0].end_ms == 2100
    assert drafts[0].text == "You came early."


def test_build_falls_back_to_the_source_text_when_a_translation_is_missing() -> None:
    # XL4.6: a chunk that failed permanently still produces a cue, in the source language.
    source = segment(1, "You came early.", EARLY_WORDS)
    drafts = build_drafts([source], {})
    assert drafts[0].text == "You came early."


def test_build_refuses_a_segment_without_word_times() -> None:
    source = Segment(id=1, start_ms=0, end_ms=1000, text="no words", words=())
    with pytest.raises(FitError):
        build_drafts([source], {1: "no words"})


def test_build_sorts_by_word_start_and_clamps_an_overlap_by_moving_only_the_end() -> None:
    first = segment(
        1,
        "first",
        (word("first", 0, 600), word("part", 620, 2000)),
    )
    second = segment(2, "second", (word("second", 1500, 2500),))
    drafts = build_drafts([second, first], {1: "first part", 2: "second"})
    assert [item.id for item in drafts] == [1, 2]
    assert drafts[0].start_ms == 0
    assert drafts[0].end_ms == 1500
    assert drafts[1].start_ms == 1500
    assert any(adjustment.kind == "trim" for adjustment in drafts[0].adjustments)
    result = fit_cues([second, first], {1: "first part", 2: "second"}, POLICY)
    assert [cue.start_ms for cue in result.cues] == [0, 1500]
    assert result.cues[0].end_ms == 1500


# --- merge ----------------------------------------------------------------------------


def test_merge_takes_the_earliest_word_start_and_latest_word_end() -> None:
    # FT5.3. The left draft's end was extended into silence; the merge must use words.
    left = draft(
        7,
        "Yes.",
        (word("Yes.", 100, 900),),
        end_ms=1500,
    )
    right = draft(9, "No.", (word("No.", 1200, 2000),))
    merged = merge(left, right)
    assert merged.start_ms == 100
    assert merged.end_ms == 2000
    assert merged.text == "Yes. No."
    assert merged.id == 7
    assert merged.adjustments[-1].kind == "merge"
    assert merged.adjustments[-1].cue_id == 7


# --- split ----------------------------------------------------------------------------


def test_split_divides_at_the_word_gap_and_keeps_word_edges() -> None:
    source = draft(
        3,
        SPLIT_TEXT,
        SPLIT_LEFT_WORDS + SPLIT_RIGHT_WORDS,
    )
    left, right = split(source, len(SPLIT_LEFT_WORDS), right_id=4)
    assert (left.start_ms, left.end_ms) == (0, 3500)
    assert (right.start_ms, right.end_ms) == (4500, 8500)
    assert left.id == 3
    assert right.id == 4
    assert left.adjustments[-1].kind == "split"
    assert left.adjustments[-1].cue_id == 3
    assert " ".join(left.text.split() + right.text.split()) == " ".join(SPLIT_TEXT.split())


def test_fit_splits_a_cue_that_is_too_long_into_two_fitting_cues() -> None:
    source = segment(1, SPLIT_TEXT, SPLIT_LEFT_WORDS + SPLIT_RIGHT_WORDS)
    result = fit_cues([source], {1: SPLIT_TEXT}, POLICY)
    assert len(result.cues) == 2
    assert [cue.id for cue in result.cues] == [1, 2]
    first, second = result.cues
    assert (first.start_ms, first.end_ms) == (0, 3500)
    assert (second.start_ms, second.end_ms) == (4500, 8500)
    assert first.end_ms <= second.start_ms
    assert result.adjustments[0].kind == "split"
    assert not any(adjustment.kind == "trim" for adjustment in result.adjustments)
    for cue in result.cues:
        assert 1 <= len(cue.lines) <= POLICY.max_lines
        assert all(len(line) <= POLICY.max_chars_per_line for line in cue.lines)


def test_split_is_refused_when_the_pause_is_too_short() -> None:
    # The same eight words packed together leave no 120 ms gap to divide inside.
    tight_words = tuple(
        Word(text=item.text, start_ms=index * 400, end_ms=index * 400 + 380)
        for index, item in enumerate(SPLIT_LEFT_WORDS + SPLIT_RIGHT_WORDS)
    )
    source = segment(1, SPLIT_TEXT, tight_words)
    result = fit_cues([source], {1: SPLIT_TEXT}, POLICY)
    assert len(result.cues) == 1
    assert not any(adjustment.kind == "split" for adjustment in result.adjustments)
    assert any(adjustment.kind == "trim" for adjustment in result.adjustments)
    cue = result.cues[0]
    assert 1 <= len(cue.lines) <= POLICY.max_lines
    assert all(len(line) <= POLICY.max_chars_per_line for line in cue.lines)


def shifted(words: tuple[Word, ...], delta_ms: int) -> tuple[Word, ...]:
    return tuple(
        word(item.text, item.start_ms + delta_ms, item.end_ms + delta_ms) for item in words
    )


def test_split_is_refused_when_a_half_would_be_shorter_than_the_minimum() -> None:
    # The only pause arrives 400 ms into the cue, so the left half could not stand alone.
    # The text still overflows, so the chain falls through to a trim instead of a split.
    early_pause = (
        word("one", 0, 150),
        word("two", 170, 250),
        word("three", 270, 320),
        word("four", 340, 400),
        word("five", 600, 1800),
        word("six", 1820, 3000),
    )
    source = segment(1, DIGIT_TEXT, early_pause)
    result = fit_cues([source], {1: DIGIT_TEXT}, POLICY)
    assert len(result.cues) == 1
    assert not any(adjustment.kind == "split" for adjustment in result.adjustments)
    assert any(adjustment.kind == "trim" for adjustment in result.adjustments)


# --- extend ---------------------------------------------------------------------------


def test_extend_moves_only_the_end_into_following_silence() -> None:
    cue = draft(1, "Yes.", (word("Yes.", 0, 400),))
    extended = extend(cue, next_start_ms=2000, policy=POLICY)
    assert extended.start_ms == 0
    assert extended.end_ms == 800
    assert extended.adjustments[-1].kind == "extend"


def test_extend_stops_one_gap_before_the_next_cue() -> None:
    cue = draft(1, "Yes.", (word("Yes.", 0, 400),))
    extended = extend(cue, next_start_ms=500, policy=POLICY)
    assert extended.end_ms == 500 - POLICY.extend_gap_ms
    assert extended.start_ms == 0


def test_extend_never_shortens_a_cue_that_already_ends_later() -> None:
    cue = draft(1, "Yes.", (word("Yes.", 0, 400),), end_ms=1000)
    assert extend(cue, next_start_ms=300, policy=POLICY) == cue


def test_fit_extends_a_short_cue_without_moving_its_start() -> None:
    first = segment(1, "Yes.", (word("Yes.", 0, 400),))
    second = segment(2, "No.", (word("No.", 2000, 2500),))
    result = fit_cues([first, second], {1: "Yes.", 2: "No."}, POLICY)
    short = result.cues[0]
    assert short.start_ms == 0
    assert short.end_ms == 800
    assert any(
        adjustment.kind == "extend" and adjustment.cue_id == short.id
        for adjustment in result.adjustments
    )


def test_fit_merges_a_short_cue_when_the_next_one_starts_too_soon_to_extend() -> None:
    first = segment(1, "Yes.", (word("Yes.", 0, 300),))
    second = segment(2, "No.", (word("No.", 320, 900),))
    result = fit_cues([first, second], {1: "Yes.", 2: "No."}, POLICY)
    assert len(result.cues) == 1
    assert result.cues[0].text == "Yes. No."
    assert result.adjustments[0].kind == "merge"


# --- condense -------------------------------------------------------------------------


def test_condense_accepts_a_shorter_candidate_that_keeps_digits_and_terms() -> None:
    cue = draft(1, DIGIT_TEXT, DIGIT_WORDS)
    accepted = condense(
        cue,
        "It costs 42 dollars and Subsmith stays.",
        glossary=("Subsmith",),
    )
    assert accepted is not None
    assert accepted.text == "It costs 42 dollars and Subsmith stays."
    assert accepted.adjustments[-1].kind == "condense"
    assert (accepted.start_ms, accepted.end_ms) == (cue.start_ms, cue.end_ms)


@pytest.mark.parametrize(
    "candidate",
    [
        "It costs forty dollars and Subsmith stays.",
        "It costs 42 dollars and the company stays.",
    ],
)
def test_condense_is_rejected_when_it_drops_a_digit_or_a_glossary_term(
    candidate: str,
) -> None:
    # FT5.6. The first candidate loses "42", the second loses "Subsmith".
    cue = draft(1, DIGIT_TEXT, DIGIT_WORDS)
    assert condense(cue, candidate, glossary=("Subsmith",)) is None


def test_condense_is_rejected_when_it_is_not_shorter() -> None:
    cue = draft(1, "Short enough.", (word("Short", 0, 500), word("enough.", 520, 900)))
    assert condense(cue, "Short enough.", glossary=()) is None
    assert condense(cue, "   ", glossary=()) is None


def test_fit_condenses_before_it_trims() -> None:
    source = segment(1, LONG_TEXT, LONG_WORDS)
    result = fit_cues(
        [source],
        {1: LONG_TEXT},
        POLICY,
        condenser=lambda text, policy: CONDENSED_TEXT,
    )
    assert len(result.cues) == 1
    cue = result.cues[0]
    assert " ".join(cue.lines) == CONDENSED_TEXT
    assert (cue.start_ms, cue.end_ms) == (0, 7000)
    assert any(adjustment.kind == "condense" for adjustment in result.adjustments)
    assert not any(adjustment.kind == "trim" for adjustment in result.adjustments)


# --- trim -----------------------------------------------------------------------------


def test_trim_is_the_last_resort_and_is_logged_with_both_lengths() -> None:
    # FT5.2: the line budget is met, and the cut is not silent.
    source = segment(1, LONG_TEXT, LONG_WORDS)
    result = fit_cues([source], {1: LONG_TEXT}, POLICY)
    cue = result.cues[0]
    trims = [item for item in result.adjustments if item.kind == "trim"]
    assert len(trims) == 1
    assert trims[0].cue_id == cue.id
    assert f"{len(LONG_TEXT)} ->" in trims[0].detail
    assert 1 <= len(cue.lines) <= POLICY.max_lines
    assert all(len(line) <= POLICY.max_chars_per_line for line in cue.lines)
    assert len(" ".join(cue.lines)) < len(LONG_TEXT)


def test_trim_never_moves_a_time() -> None:
    cue = draft(1, LONG_TEXT, LONG_WORDS)
    trimmed = trim(cue, POLICY)
    assert trimmed.start_ms == cue.start_ms
    assert trimmed.end_ms == cue.end_ms
    assert trimmed.adjustments[-1].kind == "trim"


def test_fit_keeps_the_numbers_when_a_condense_is_rejected() -> None:
    source = segment(1, DIGIT_TEXT, DIGIT_WORDS)

    def drops_the_number(text: str, policy: CuePolicy) -> str:
        return "It costs forty dollars and Subsmith stays."

    result = fit_cues(
        [source],
        {1: DIGIT_TEXT},
        POLICY,
        condenser=drops_the_number,
        glossary=("Subsmith",),
    )
    text = result.cues[0].text
    assert "42" in text
    assert not any(adjustment.kind == "condense" for adjustment in result.adjustments)


# --- whole-fit invariants -------------------------------------------------------------


def test_fit_produces_no_overlap_and_a_positive_duration_for_every_cue() -> None:
    # FT5.1. One cue is extended, one is split, one is short and merged.
    sources = [
        segment(1, "Yes.", (word("Yes.", 0, 300),)),
        segment(2, "No.", (word("No.", 320, 900),)),
        segment(3, SPLIT_TEXT, shifted(SPLIT_LEFT_WORDS + SPLIT_RIGHT_WORDS, 10_000)),
        segment(4, LONG_TEXT, shifted(LONG_WORDS, 20_000)),
    ]
    translations = {1: "Yes.", 2: "No.", 3: SPLIT_TEXT, 4: LONG_TEXT}
    result = fit_cues(sources, translations, POLICY)
    assert len(result.cues) >= 3
    for cue in result.cues:
        assert cue.end_ms > cue.start_ms
        assert cue.lines
        assert all(line.strip() for line in cue.lines)
    for earlier, later in itertools.pairwise(result.cues):
        assert earlier.end_ms <= later.start_ms


def test_fit_keeps_untouched_cues_within_200_ms_of_their_words() -> None:
    # FT5.4. This cue fits on arrival, so it carries no adjustment and must keep word edges.
    source = segment(1, "You came early.", EARLY_WORDS)
    result = fit_cues([source], {1: "You came early."}, POLICY)
    cue = result.cues[0]
    assert not cue.adjustments
    assert abs(cue.start_ms - EARLY_WORDS[0].start_ms) <= 200
    assert abs(cue.end_ms - EARLY_WORDS[-1].end_ms) <= 200


def test_fit_numbers_cues_from_one_in_time_order() -> None:
    late = segment(
        20,
        "You came early.",
        (
            word("You", 5000, 5060),
            word("came", 5080, 5260),
            word("early.", 5280, 5600),
        ),
    )
    early = segment(10, "You came early.", EARLY_WORDS)
    result = fit_cues([late, early], {10: "You came early.", 20: "You came early."}, POLICY)
    assert [cue.id for cue in result.cues] == [1, 2]
    assert [cue.start_ms for cue in result.cues] == [1240, 5000]


def test_fit_does_not_mutate_the_input_segments() -> None:
    source = segment(1, SPLIT_TEXT, SPLIT_LEFT_WORDS + SPLIT_RIGHT_WORDS)
    before = source.to_dict()
    fit_cues([source], {1: SPLIT_TEXT}, POLICY)
    assert source.to_dict() == before
