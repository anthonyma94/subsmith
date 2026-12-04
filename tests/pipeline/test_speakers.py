"""FT5.10: two speakers share one cue, one line each, the second marked with `»`.

A cue may hold one speaker or two. Every line after the first begins with `»` and a
space, and those two characters count inside the line's character budget. Two speakers
is the ceiling because the dialogue budget is two lines, so a third turn forces the pair
to stay split instead of growing a third line. A segment with no speaker never gains the
prefix, and two turns of the same speaker keep the ordinary single-block behaviour.

The fixtures are literal; nothing here reads the network, a model, Qt or ffmpeg.
"""

from __future__ import annotations

import itertools
import json

import pytest

from subsmith.pipeline.cues import (
    CueDraft,
    CuePolicy,
    CueTurn,
    FitError,
    can_merge,
    fit_cues,
    merge,
    wrap_turns,
)
from subsmith.pipeline.srt import render_srt
from subsmith.pipeline.types import FieldError, Segment, Word

POLICY = CuePolicy(
    max_chars_per_line=42,
    max_lines=2,
    max_cps=21.0,
    min_duration_ms=800,
    max_duration_ms=7000,
)

NARROW = CuePolicy(
    max_chars_per_line=12,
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
    speaker: str | None = None,
) -> Segment:
    return Segment(
        id=id,
        start_ms=words[0].start_ms,
        end_ms=words[-1].end_ms,
        text=text,
        words=words,
        speaker=speaker,
    )


def draft(
    id: int,
    text: str,
    words: tuple[Word, ...],
    *,
    speaker: str | None = None,
) -> CueDraft:
    return CueDraft(
        id=id,
        start_ms=words[0].start_ms,
        end_ms=words[-1].end_ms,
        text=text,
        words=words,
        speaker=speaker,
    )


# --- the segment record ---------------------------------------------------------------


def test_segment_carries_an_optional_speaker_through_json() -> None:
    source = segment(
        1,
        "You came early.",
        (word("You", 0, 300), word("came", 320, 600), word("early.", 620, 900)),
        speaker="Mira",
    )
    restored = Segment.from_dict(json.loads(json.dumps(source.to_dict())))
    assert restored.speaker == "Mira"
    assert restored == source


def test_segment_without_a_speaker_stays_missing() -> None:
    source = segment(1, "You came early.", (word("You", 0, 900),))
    assert source.speaker is None
    restored = Segment.from_dict(json.loads(json.dumps(source.to_dict())))
    assert restored.speaker is None


def test_segment_refuses_a_blank_speaker() -> None:
    with pytest.raises(FieldError, match=r"segment\.speaker"):
        segment(1, "You came early.", (word("You", 0, 900),), speaker="   ")


# --- wrapping -------------------------------------------------------------------------


def test_wrap_turns_puts_each_speaker_on_its_own_line_with_the_prefix() -> None:
    turns = (CueTurn(speaker="Mira", text="You came early."), CueTurn(speaker="Jon", text="I did."))
    assert wrap_turns(turns, POLICY) == ("You came early.", "» I did.")


def test_wrap_turns_counts_the_prefix_inside_the_line_width() -> None:
    # `» ` is two characters, so the second turn gets 10 columns of a 12 column line.
    turns = (CueTurn(speaker="Mira", text="one."), CueTurn(speaker="Jon", text="two three."))
    lines = wrap_turns(turns, NARROW)
    assert lines == ("one.", "» two three.")
    assert len(lines[1]) == NARROW.max_chars_per_line


def test_wrap_turns_refuses_a_line_budget_that_cannot_hold_the_prefix() -> None:
    cramped = CuePolicy(
        max_chars_per_line=2,
        max_lines=2,
        max_cps=21.0,
        min_duration_ms=800,
        max_duration_ms=7000,
    )
    turns = (CueTurn(speaker="Mira", text="a"), CueTurn(speaker="Jon", text="b"))
    with pytest.raises(FitError):
        wrap_turns(turns, cramped)


# --- merging turns --------------------------------------------------------------------


def test_merge_different_speakers_keeps_one_turn_per_speaker() -> None:
    left = draft(
        1, "You came early.", (word("You", 0, 300), word("came", 320, 600)), speaker="Mira"
    )
    right = draft(2, "I did.", (word("I", 620, 700), word("did.", 720, 900)), speaker="Jon")
    merged = merge(left, right)
    assert [turn.speaker for turn in merged.turns] == ["Mira", "Jon"]
    assert merged.text == "You came early. I did."


def test_merge_same_speaker_coalesces_into_one_turn() -> None:
    left = draft(1, "Yes.", (word("Yes.", 0, 300),), speaker="Mira")
    right = draft(2, "No.", (word("No.", 320, 900),), speaker="Mira")
    merged = merge(left, right)
    assert merged.turns == (CueTurn(speaker="Mira", text="Yes. No."),)
    assert merged.speaker == "Mira"


def test_merge_a_missing_speaker_never_creates_a_turn_boundary() -> None:
    left = draft(1, "Yes.", (word("Yes.", 0, 300),), speaker="Mira")
    right = draft(2, "No.", (word("No.", 320, 900),))
    assert merge(left, right).turns == (CueTurn(speaker="Mira", text="Yes. No."),)


def test_merge_refuses_a_third_turn_because_two_lines_is_the_ceiling() -> None:
    first = draft(1, "One.", (word("One.", 0, 300),), speaker="Mira")
    second = draft(2, "Two.", (word("Two.", 320, 600),), speaker="Jon")
    third = draft(3, "Three.", (word("Three.", 620, 900),), speaker="Ari")
    pair = merge(first, second)
    assert not can_merge(pair, third)
    with pytest.raises(FitError, match=r"two lines"):
        merge(pair, third)


def test_a_third_speaker_stays_a_separate_cue_instead_of_a_third_line() -> None:
    sources = [
        segment(1, "One.", (word("One.", 0, 300),), speaker="Mira"),
        segment(2, "Two.", (word("Two.", 320, 600),), speaker="Jon"),
        segment(3, "Three.", (word("Three.", 620, 900),), speaker="Ari"),
    ]
    result = fit_cues(sources, {1: "One.", 2: "Two.", 3: "Three."}, POLICY)
    assert len(result.cues) == 2
    for cue in result.cues:
        assert len(cue.lines) <= 2
        assert sum(line.startswith("» ") for line in cue.lines) <= 1
    assert result.cues[0].lines == ("One.", "» Two.")
    assert result.cues[1].lines == ("Three.",)


# --- fitting and rendering ------------------------------------------------------------


def test_two_speakers_share_one_cue_with_one_line_each() -> None:
    sources = [
        segment(1, "Yes.", (word("Yes.", 0, 300),), speaker="Mira"),
        segment(2, "No.", (word("No.", 320, 900),), speaker="Jon"),
    ]
    result = fit_cues(sources, {1: "Yes.", 2: "No."}, POLICY)
    assert len(result.cues) == 1
    cue = result.cues[0]
    assert cue.lines == ("Yes.", "» No.")
    assert cue.text == "Yes.\n» No."
    assert cue.end_ms > cue.start_ms


def test_same_speaker_keeps_todays_single_block() -> None:
    sources = [
        segment(1, "Yes.", (word("Yes.", 0, 300),), speaker="Mira"),
        segment(2, "No.", (word("No.", 320, 900),), speaker="Mira"),
    ]
    result = fit_cues(sources, {1: "Yes.", 2: "No."}, POLICY)
    assert len(result.cues) == 1
    assert result.cues[0].lines == ("Yes. No.",)
    assert "» " not in result.cues[0].text


@pytest.mark.parametrize("first,second", [(None, "Jon"), ("Mira", None), (None, None)])
def test_a_missing_speaker_never_produces_the_prefix(first: str | None, second: str | None) -> None:
    sources = [
        segment(1, "Yes.", (word("Yes.", 0, 300),), speaker=first),
        segment(2, "No.", (word("No.", 320, 900),), speaker=second),
    ]
    result = fit_cues(sources, {1: "Yes.", 2: "No."}, POLICY)
    assert "» " not in result.cues[0].text


def test_the_prefix_is_inside_the_profile_width_when_it_fits() -> None:
    sources = [
        segment(1, "one.", (word("one.", 0, 400),), speaker="Mira"),
        segment(2, "two three.", (word("two", 420, 600), word("three.", 620, 900)), speaker="Jon"),
    ]
    result = fit_cues(sources, {1: "one.", 2: "two three."}, NARROW)
    assert len(result.cues) == 1
    assert result.cues[0].lines == ("one.", "» two three.")
    assert all(len(line) <= NARROW.max_chars_per_line for line in result.cues[0].lines)


def test_a_second_turn_that_overflows_with_the_prefix_stays_a_separate_cue() -> None:
    # 11 characters plus the 2 character prefix is 13 on a 12 column line, so the pair
    # cannot share a cue; the second speaker keeps a plain block of its own.
    sources = [
        segment(1, "one.", (word("one.", 0, 400),), speaker="Mira"),
        segment(
            2, "two three!!", (word("two", 420, 600), word("three!!", 620, 900)), speaker="Jon"
        ),
    ]
    result = fit_cues(sources, {1: "one.", 2: "two three!!"}, NARROW)
    assert len(result.cues) == 2
    assert all("» " not in line for cue in result.cues for line in cue.lines)
    assert all(len(line) <= NARROW.max_chars_per_line for cue in result.cues for line in cue.lines)


def test_a_two_speaker_cue_keeps_the_whole_fit_invariants() -> None:
    # FT5.1 to FT5.9 on the union: no overlap, positive duration, profile widths.
    sources = [
        segment(1, "Yes.", (word("Yes.", 0, 300),), speaker="Mira"),
        segment(2, "No.", (word("No.", 320, 900),), speaker="Jon"),
        segment(3, "Later.", (word("Later.", 2000, 2600),), speaker="Ari"),
    ]
    result = fit_cues(sources, {1: "Yes.", 2: "No.", 3: "Later."}, POLICY)
    for earlier, later in itertools.pairwise(result.cues):
        assert earlier.end_ms <= later.start_ms
    for cue in result.cues:
        assert cue.end_ms > cue.start_ms
        assert len(cue.lines) <= POLICY.max_lines
        assert all(len(line) <= POLICY.max_chars_per_line for line in cue.lines)


def test_two_speaker_cue_renders_one_srt_block_with_the_prefix_on_line_two() -> None:
    sources = [
        segment(1, "Yes.", (word("Yes.", 0, 300),), speaker="Mira"),
        segment(2, "No.", (word("No.", 320, 900),), speaker="Jon"),
    ]
    result = fit_cues(sources, {1: "Yes.", 2: "No."}, POLICY)
    assert render_srt(result.cues) == ("1\n00:00:00,000 --> 00:00:00,900\nYes.\n» No.\n")
