"""The embedded-track path: the container's cues become the delivered cues (IN1.3).

Named after the rule each test protects: a converted track is read back with its own
times, a track that is only signs is declined with the coverage named, the shaping pass
keeps every edge and only does what a span alone can settle (two dialogue lines, no dash,
no overlap, no empty span), and what it produces is a well-formed SRT.

All fixtures are literal; nothing here reads the network, a model or a container.
"""

from __future__ import annotations

import itertools

import pytest

from subsmith.pipeline.cues import CuePolicy
from subsmith.pipeline.embedded import (
    SOURCE_COVERAGE_FLOOR,
    EmbeddedError,
    TrackCue,
    covered_ms,
    fold_empty_cues,
    parse_track_cues,
    shape_cues,
    source_is_usable,
)
from subsmith.pipeline.srt import render_srt
from subsmith.pipeline.types import MAX_DIALOGUE_LINES

POLICY = CuePolicy(
    max_chars_per_line=42,
    max_cps=21.0,
    min_duration_ms=800,
    max_duration_ms=7000,
)

TRACK = (
    "1\n"
    "00:00:01,240 --> 00:00:02,800\n"
    "오늘은 진짜 일찍 왔네요.\n"
    "\n"
    "2\n"
    "00:00:03,400 --> 00:00:05,600\n"
    "무슨 일 있어서 그래요?\n"
)

TRANSLATIONS = {1: "You really came early today.", 2: "Is something going on?"}


def cue(cue_id: int, start_ms: int, end_ms: int, text: str) -> TrackCue:
    return TrackCue(id=cue_id, start_ms=start_ms, end_ms=end_ms, text=text)


# --- reading the converted track -------------------------------------------------------


def test_parse_reads_each_cue_with_its_own_times() -> None:
    cues = parse_track_cues(TRACK)

    assert [(item.id, item.start_ms, item.end_ms) for item in cues] == [
        (1, 1240, 2800),
        (2, 3400, 5600),
    ]
    assert [item.text for item in cues] == ["오늘은 진짜 일찍 왔네요.", "무슨 일 있어서 그래요?"]


def test_parse_reads_a_crlf_file_with_a_bom_and_a_wrapped_cue() -> None:
    text = (
        "\ufeff1\r\n00:00:01,240 --> 00:00:02,800\r\n오늘은 진짜\r\n일찍 왔네요.\r\n\r\n"
        "2\r\n00:00:03,400 --> 00:00:05,600\r\n무슨 일 있어서 그래요?\r\n"
    )

    cues = parse_track_cues(text)

    assert cues[0].text == "오늘은 진짜 일찍 왔네요."
    assert len(cues) == 2


def test_parse_numbers_from_one_when_the_track_renumbers_itself() -> None:
    text = "7\n00:00:01,000 --> 00:00:02,000\nfirst\n\n7\n00:00:03,000 --> 00:00:04,000\nsecond\n"

    cues = parse_track_cues(text)

    assert [item.id for item in cues] == [1, 2]


def test_parse_refuses_a_block_with_no_timing_line() -> None:
    text = "1\nnot a timing line\nhello\n"

    with pytest.raises(EmbeddedError, match="block 1 has no timing line"):
        parse_track_cues(text, where="job/source.srt")


def test_parse_skips_a_cue_with_no_dialogue_and_refuses_a_file_with_none() -> None:
    skipped = "1\n00:00:01,000 --> 00:00:02,000\n\n2\n00:00:03,000 --> 00:00:04,000\nworld\n"
    assert [item.text for item in parse_track_cues(skipped)] == ["world"]

    with pytest.raises(EmbeddedError, match="holds no cue with dialogue"):
        parse_track_cues("1\n00:00:01,000 --> 00:00:02,000\n\n")


# --- is the track the dialogue? --------------------------------------------------------


def test_covered_time_counts_an_overlap_once() -> None:
    cues = (cue(1, 0, 2000, "a"), cue(2, 1500, 3000, "b"), cue(3, 4000, 5000, "c"))

    assert covered_ms(cues) == 3000 + 1000


def test_a_signs_only_track_is_declined_with_its_coverage_named() -> None:
    usable, reason = source_is_usable((cue(1, 0, 1500, "sign here"),), 600_000)

    assert not usable
    assert "0%" in reason or "1%" in reason
    assert "50%" in reason


def test_a_track_covering_half_the_audio_or_more_is_usable() -> None:
    cues = (cue(1, 0, 3000, "a"), cue(2, 4000, 6000, "b"))

    assert covered_ms(cues) == 5000
    assert source_is_usable(cues, 10_000) == (True, "")
    assert source_is_usable(cues, 16_000)[0] is False


def test_an_unmeasurable_duration_does_not_decline_the_track() -> None:
    assert source_is_usable((cue(1, 0, 1000, "a"),), 0) == (True, "")


def test_the_floor_is_a_share_of_the_audio_not_a_cue_count() -> None:
    assert 0 < SOURCE_COVERAGE_FLOOR < 1


# --- cues with no display time ---------------------------------------------------------


def test_fold_joins_a_cue_with_no_display_time_into_the_cue_before_it() -> None:
    cues = (cue(1, 1000, 2000, "first"), cue(2, 2000, 2000, "empty"), cue(3, 3000, 4000, "last"))

    folded = fold_empty_cues(cues)

    assert [(item.start_ms, item.end_ms, item.text) for item in folded] == [
        (1000, 2000, "first empty"),
        (3000, 4000, "last"),
    ]
    assert [item.id for item in folded] == [1, 2]


def test_fold_joins_a_leading_cue_with_no_display_time_into_the_next_one() -> None:
    folded = fold_empty_cues((cue(1, 0, 0, "first"), cue(2, 500, 1500, "second")))

    # The survivor keeps its own edge: an empty cue contributes no start to inherit.
    assert [(item.start_ms, item.end_ms, item.text) for item in folded] == [
        (500, 1500, "first second")
    ]
    assert folded[0].folded_at == (0,)


def test_fold_joins_a_cue_with_no_display_time_to_the_nearest_neighbour() -> None:
    # Four seconds from the cue before it and one second from the cue after, so joining
    # backwards would put "far away" on screen four seconds early.
    cues = (
        cue(1, 0, 1000, "first"),
        cue(2, 5000, 5000, "far away"),
        cue(3, 6000, 7000, "last"),
    )

    folded = fold_empty_cues(cues)

    assert [(item.start_ms, item.end_ms, item.text) for item in folded] == [
        (0, 1000, "first"),
        (6000, 7000, "far away last"),
    ]
    assert folded[1].folded_at == (5000,)


def test_fold_never_stretches_the_survivor_to_an_empty_cues_timestamp() -> None:
    cues = (cue(1, 0, 1000, "first"), cue(2, 5000, 5000, "far away"))

    folded = fold_empty_cues(cues)

    assert (folded[0].start_ms, folded[0].end_ms) == (0, 1000)
    assert folded[0].text == "first far away"


def test_fold_refuses_a_track_whose_cues_all_have_no_display_time() -> None:
    with pytest.raises(EmbeddedError, match="positive duration"):
        fold_empty_cues((cue(1, 500, 500, "a"),))


# --- shaping: the track's times, the translated text -----------------------------------


def test_shape_keeps_the_tracks_own_times() -> None:
    cues = parse_track_cues(TRACK)

    delivered = shape_cues(cues, TRANSLATIONS, POLICY)

    assert [(item.start_ms, item.end_ms) for item in delivered] == [(1240, 2800), (3400, 5600)]
    assert [item.id for item in delivered] == [1, 2]


def test_shape_uses_the_translation_and_falls_back_to_the_source_text() -> None:
    cues = (cue(1, 0, 2000, "source one"), cue(2, 3000, 5000, "source two"))

    delivered = shape_cues(cues, {1: "translated one", 2: "   "}, POLICY)

    assert delivered[0].text == "translated one"
    assert delivered[1].text == "source two"


def test_shape_wraps_at_the_profile_width_and_trims_to_two_lines() -> None:
    long_text = (
        "This is a deliberately long translation that keeps going well past the room two"
        " lines of forty two characters can hold on the screen"
    )

    delivered = shape_cues((cue(1, 0, 6000, "source"),), {1: long_text}, POLICY)

    assert len(delivered[0].lines) <= MAX_DIALOGUE_LINES
    assert all(len(line) <= POLICY.max_chars_per_line for line in delivered[0].lines)
    assert delivered[0].text
    assert delivered[0].text.startswith("This is a deliberately long")
    assert [adjustment.kind for adjustment in delivered[0].adjustments] == ["trim"]
    assert (delivered[0].start_ms, delivered[0].end_ms) == (0, 6000)


@pytest.mark.parametrize("dash", ["\u2014", "\u2013", "\u2015", "--"])
def test_shape_replaces_every_dash_the_output_rule_forbids(dash: str) -> None:
    delivered = shape_cues(
        (cue(1, 0, 2000, "source"),), {1: f"You {dash} really {dash} came early."}, POLICY
    )

    assert delivered[0].text == "You, really, came early."
    for forbidden in ("\u2014", "\u2013", "\u2015", "--"):
        assert forbidden not in delivered[0].text


def test_shape_drops_a_leading_dash_instead_of_delivering_a_boundary_comma() -> None:
    delivered = shape_cues((cue(1, 0, 2000, "source"),), {1: "\u2014 that is what I said"}, POLICY)

    assert delivered[0].text == "that is what I said"


def test_shape_falls_back_to_the_source_when_the_translation_is_only_a_dash() -> None:
    delivered = shape_cues((cue(1, 0, 2000, "source text"),), {1: "\u2014"}, POLICY)

    assert delivered[0].text == "source text"


def test_shape_does_not_deliver_a_cue_whose_own_text_is_only_dashes() -> None:
    cues = (cue(1, 0, 2000, "\u2014 \u2014"), cue(2, 3000, 5000, "second"))

    delivered = shape_cues(cues, {2: "second"}, POLICY)

    assert [item.text for item in delivered] == ["second"]


def test_shape_logs_a_fold_as_a_merge_of_the_surviving_cue() -> None:
    folded = fold_empty_cues((cue(1, 1000, 2000, "first"), cue(2, 2000, 2000, "empty")))

    delivered = shape_cues(folded, {}, POLICY)

    assert [adjustment.kind for adjustment in delivered[0].adjustments] == ["merge"]
    assert delivered[0].adjustments[0].cue_id == 1
    assert "2000 ms" in delivered[0].adjustments[0].detail
    assert "no display time" in delivered[0].adjustments[0].detail


def test_shape_names_a_folded_cue_by_time_so_it_cannot_point_at_a_delivered_cue() -> None:
    # The absorbed cue is the second of three, so its ordinal on the track (2) is also the
    # id of a cue that is delivered. The merge must not name that cue.
    cues = (
        cue(1, 1000, 4000, "one"),
        cue(2, 4500, 4500, "two"),
        cue(3, 5000, 8000, "three"),
    )

    delivered = shape_cues(fold_empty_cues(cues), {}, POLICY)

    assert [item.id for item in delivered] == [1, 2]
    assert delivered[0].text == "one two"
    detail = delivered[0].adjustments[0].detail
    assert detail == "joined a cue starting at 4500 ms, which had no display time"
    assert all(f"cue {item.id}" not in detail for item in delivered)


def test_shape_pulls_a_cue_end_back_to_the_next_cue_start() -> None:
    cues = (cue(1, 1000, 3000, "first"), cue(2, 2500, 4000, "second"))

    delivered = shape_cues(cues, {1: "first line", 2: "second line"}, POLICY)

    assert [(item.start_ms, item.end_ms) for item in delivered] == [(1000, 2500), (2500, 4000)]
    assert [adjustment.kind for adjustment in delivered[0].adjustments] == ["trim"]
    assert "2500" in delivered[0].adjustments[0].detail


def test_shape_joins_a_pair_that_starts_at_the_same_millisecond() -> None:
    cues = (cue(1, 1000, 3000, "first"), cue(2, 1000, 2000, "second"))

    delivered = shape_cues(cues, {1: "first line", 2: "second line"}, POLICY)

    assert len(delivered) == 1
    assert (delivered[0].start_ms, delivered[0].end_ms) == (1000, 3000)
    assert delivered[0].text == "first line second line"
    assert [adjustment.kind for adjustment in delivered[0].adjustments] == ["merge"]


def test_shaped_cues_write_a_well_formed_srt() -> None:
    cues = parse_track_cues(TRACK)

    delivered = shape_cues(cues, TRANSLATIONS, POLICY)
    text = render_srt(delivered, offset_ms=0)
    read_back = parse_track_cues(text)

    assert [item.text for item in read_back] == [item.text for item in delivered]
    assert [(item.start_ms, item.end_ms) for item in read_back] == [
        (item.start_ms, item.end_ms) for item in delivered
    ]
    assert [item.start_ms for item in delivered] == sorted(item.start_ms for item in delivered)
    assert all(previous.end_ms <= item.start_ms for previous, item in itertools.pairwise(delivered))
    assert all(item.end_ms > item.start_ms for item in delivered)
