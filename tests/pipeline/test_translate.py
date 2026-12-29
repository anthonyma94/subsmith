"""Translate: chunking, the exact id set, one retry, and per-id fallback.

Each test is named after the behaviour it protects: chunks of the given size and the
exact id set; one retry carrying the validation error; extra, renumbered and non-string
values rejected before they reach `translated.json`; a permanently failed chunk recorded
and left in the source language; and every one of these proven by a canned fake with no
network.

Everything here drives `FakeTranslator` from `tests/fakes.py`. The wire format, prompt
composition and the SDK boundary belong to `openai_client.py` and are tested in
`test_openai_client.py`.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import pytest

from subsmith.pipeline.translate import (
    ProviderRefusal,
    RequestFailed,
    ResponseRejected,
    chunk_segments,
    translate_segments,
    validate_translation,
)
from subsmith.pipeline.types import FieldError, Segment
from tests.fakes import GOLDEN_SEGMENTS, GOLDEN_TRANSLATIONS, FakeTranslator


def segments(count: int, *, first: int = 1, language: str = "ko") -> list[Segment]:
    """`count` synthetic segments, one second apart, ids running from `first`."""
    return [
        Segment(
            id=index,
            start_ms=index * 1000,
            end_ms=index * 1000 + 800,
            text=f"line {index}",
            language=language,
        )
        for index in range(first, first + count)
    ]


def document(path: Path) -> dict[str, Any]:
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


def run(
    source_segments: Sequence[Segment],
    translator: Any,
    path: Path,
    **kwargs: Any,
) -> Any:
    return translate_segments(
        source_segments,
        translator,
        target_lang="en",
        output_path=path,
        **kwargs,
    )


# --- a glossary row reaches the chunk whose text mentions it --------------------------


def test_every_glossary_row_reaches_every_chunk(tmp_path: Path) -> None:
    # GL3.3: every glossary row with a rendering is in every chunk's prompt, whether or not
    # the chunk's text spells the term (a homophone the recogniser spelled differently is
    # exactly the row a chunk needs).
    pairs = (("Minjun", "Min-jun"), ("Seoul", "Seoul"))
    mentions = [
        Segment(1, 0, 800, "Minjun arrived early.", language="ko"),
        Segment(2, 1_000, 1_800, "no name here.", language="ko"),
        Segment(3, 2_000, 2_800, "Seoul is far.", language="ko"),
    ]
    translator = FakeTranslator()

    run(mentions, translator, tmp_path / "translated.json", glossary=pairs, chunk_size=2)

    assert len(translator.requests) == 2
    assert [request.glossary for request in translator.requests] == [
        (("Minjun", "Min-jun"), ("Seoul", "Seoul")),
        (("Minjun", "Min-jun"), ("Seoul", "Seoul")),
    ]


# --- chunks of a given size, the exact id set -----------------------------------------


def test_chunks_split_at_the_given_size_and_carry_ids_and_text_only() -> None:
    chunks = chunk_segments(segments(45), size=10)

    assert all(len(chunk.ids) <= 10 for chunk in chunks)
    flat = [unit.id for chunk in chunks for unit in chunk.units]
    assert flat == list(range(1, 46))
    assert all(chunk.ids == tuple(unit.id for unit in chunk.units) for chunk in chunks)
    assert all(chunk.language == "ko" for chunk in chunks)

    (golden,) = chunk_segments(GOLDEN_SEGMENTS)
    assert golden.ids == (1, 2, 3)
    assert [unit.text for unit in golden.units] == [segment.text for segment in GOLDEN_SEGMENTS]


def test_chunks_are_cut_in_transcript_order_and_name_every_source_language() -> None:
    mixed = [
        Segment(1, 0, 800, "one", language="ko"),
        Segment(2, 1_000, 1_800, "two", language="ko"),
        Segment(3, 2_000, 2_800, "three", language="ja"),
        Segment(4, 3_000, 3_800, "four", language="ko"),
    ]
    chunks = chunk_segments(mixed, size=10)

    assert [(chunk.language, chunk.ids) for chunk in chunks] == [
        ("ja+ko", (1, 2, 3, 4)),
    ]
    assert [unit.language for unit in chunks[0].units] == ["ko", "ko", "ja", "ko"]


# --- refusals, one FieldError per unusable segment list -------------------------------


@pytest.mark.parametrize(
    ("case_segments", "reason"),
    [
        ([], "no segments"),
        ([segments(2)[0], segments(2)[0]], "repeat"),
    ],
)
def test_an_unusable_segment_list_is_refused(case_segments: Any, reason: str) -> None:
    with pytest.raises(FieldError, match=reason):
        chunk_segments(case_segments)


def test_a_segment_without_a_language_label_is_refused() -> None:
    with pytest.raises(FieldError, match="language label"):
        chunk_segments([Segment(1, 0, 800, "no label")])


# --- the validator rejects anything that is not the exact id set ----------------------


def test_the_validator_maps_valid_ids_and_rejects_anything_outside_the_set() -> None:
    assert validate_translation({"1": "one", "2": "two"}, (1, 2)) == {1: "one", 2: "two"}

    cases: list[tuple[Any, tuple[int, ...], str]] = [
        ({"1": "one", "3": "three"}, (1, 2, 3), "missing ids: 2"),
        ({"1": "one", "2": "two", "99": "invented"}, (1, 2), "unexpected ids: 99"),
        ({"1": "one", "start_ms": 0}, (1,), "not a canonical id"),
        ({"1": "one", "2": 42, "3": "three"}, (1, 2, 3), "id 2 has a non-string value"),
        ({"1": "one", "2": "   ", "3": "three"}, (1, 2, 3), "id 2 is blank"),
        (["one", "two"], (1, 2), "not a JSON object"),
    ]
    for payload, ids, reason in cases:
        with pytest.raises(ResponseRejected, match=reason):
            validate_translation(payload, ids)


# --- one retry carrying the validation error ------------------------------------------


def test_a_missing_id_triggers_one_retry_that_carries_the_error_and_recovers(
    tmp_path: Path,
) -> None:
    path = tmp_path / "translated.json"
    translator = FakeTranslator(GOLDEN_TRANSLATIONS, mode="missing_once", broken_ids=[2])

    result = run(GOLDEN_SEGMENTS, translator, path)

    assert translator.call_count == 2
    assert "missing ids: 2" in translator.requests[1].feedback
    assert result.translations[2] == GOLDEN_TRANSLATIONS[2]
    assert document(path)["translations"]["2"]["text"] == GOLDEN_TRANSLATIONS[2]


# --- a bad id never reaches translated.json -------------------------------------------


def test_a_bad_answer_never_reaches_translated_json(tmp_path: Path) -> None:
    cases: list[tuple[Literal["extra", "non_string"], tuple[int, ...], list[int]]] = [
        ("extra", (), [1, 2, 3]),
        ("non_string", (2,), [2]),
    ]
    for mode, broken_ids, failed_ids in cases:
        path = tmp_path / f"{mode}.json"
        translator = FakeTranslator(GOLDEN_TRANSLATIONS, mode=mode, broken_ids=broken_ids)

        result = run(GOLDEN_SEGMENTS, translator, path)

        written = document(path)
        assert sorted(written["translations"]) == ["1", "2", "3"]
        assert sorted(result.translations) == [1, 2, 3]
        assert written["chunks"][0]["status"] == "failed"
        assert written["chunks"][0]["failed_ids"] == failed_ids
        allowed = {*GOLDEN_TRANSLATIONS.values(), *(segment.text for segment in GOLDEN_SEGMENTS)}
        assert {entry["text"] for entry in written["translations"].values()} <= allowed


# --- a permanently failed chunk is recorded and kept in the source language -----------


def test_a_permanently_missing_id_falls_back_per_id_and_keeps_the_source(
    tmp_path: Path,
) -> None:
    path = tmp_path / "translated.json"
    translator = FakeTranslator(GOLDEN_TRANSLATIONS, mode="missing", broken_ids=[2])

    result = run(GOLDEN_SEGMENTS, translator, path)

    # Two chunk attempts, then one call for each of the three ids.
    assert translator.call_count == 5
    assert result.translations[1] == GOLDEN_TRANSLATIONS[1]
    assert result.translations[3] == GOLDEN_TRANSLATIONS[3]
    assert result.translations[2] == GOLDEN_SEGMENTS[1].text
    assert result.failed_ids == (2,)
    (record,) = result.chunks
    assert record.status == "failed"
    assert record.ids == (1, 2, 3)
    assert record.failed_ids == (2,)
    assert "missing ids: 2" in record.error

    written = document(path)
    assert written["translations"]["2"]["text"] == GOLDEN_SEGMENTS[1].text
    assert written["translations"]["2"]["qa_flags"] == ["untranslated"]
    assert written["translations"]["1"]["qa_flags"] == []
    assert written["chunks"][0]["status"] == "failed"
    assert written["chunks"][0]["failed_ids"] == [2]


def test_the_job_continues_after_a_failed_chunk(tmp_path: Path) -> None:
    path = tmp_path / "translated.json"
    source_segments = segments(25)
    translator = FakeTranslator(mode="missing", broken_ids=[15])

    result = run(source_segments, translator, path, chunk_size=10)

    assert result.translations[1] == "[en] line 1"
    assert result.translations[25] == "[en] line 25"
    assert result.translations[15] == "line 15"
    assert result.failed_ids == (15,)
    written = document(path)
    assert [record["status"] for record in written["chunks"]] == ["ok", "failed", "ok"]
    assert len(written["translations"]) == 25


def test_a_dead_endpoint_leaves_the_chunk_in_source_and_finishes(tmp_path: Path) -> None:
    path = tmp_path / "translated.json"
    translator = FakeTranslator(raises=RequestFailed("connection reset by peer"))

    result = run(GOLDEN_SEGMENTS, translator, path)

    assert translator.call_count == 5
    assert result.failed_ids == (1, 2, 3)
    assert result.translations == {
        1: GOLDEN_SEGMENTS[0].text,
        2: GOLDEN_SEGMENTS[1].text,
        3: GOLDEN_SEGMENTS[2].text,
    }
    assert all(entry.qa_flags == ("untranslated",) for entry in result.entries.values())


# --- each chunk is appended as it finishes --------------------------------------------


def test_each_chunk_is_written_to_translated_json_as_it_finishes(tmp_path: Path) -> None:
    path = tmp_path / "translated.json"
    snapshots: list[dict[str, Any] | None] = []
    translator = FakeTranslator(
        on_request=lambda _: snapshots.append(document(path) if path.exists() else None)
    )

    run(segments(25), translator, path, chunk_size=10)

    first, second = snapshots[:2]
    assert first is None
    assert second is not None
    written = second["translations"]
    assert 0 < len(written) < 25
    assert set(written) == {str(value) for value in second["chunks"][0]["ids"]}
    assert [record["index"] for record in second["chunks"]] == [0]
    assert len(document(path)["translations"]) == 25


def test_the_second_chunk_carries_the_previous_three_finished_lines(tmp_path: Path) -> None:
    path = tmp_path / "translated.json"
    translator = FakeTranslator()

    run(segments(25), translator, path, chunk_size=10)

    # Chunk 0 is lines 1 to 10, so the lookbehind is its last three translations.
    assert translator.requests[1].previous_lines == (
        "[en] line 8",
        "[en] line 9",
        "[en] line 10",
    )


# --- a provider refusal stops the run -------------------------------------------------


def test_a_provider_refusal_is_not_retried_and_writes_nothing(tmp_path: Path) -> None:
    path = tmp_path / "translated.json"
    translator = FakeTranslator(
        raises=ProviderRefusal("content_policy_violation", call="translate")
    )

    with pytest.raises(ProviderRefusal):
        run(segments(5), translator, path)

    assert len(translator.requests) == 1
    assert not path.exists()


def test_progress_reports_each_finished_chunk_against_the_planned_count(tmp_path: Path) -> None:
    seen: list[tuple[int, int]] = []

    run(
        segments(5),
        FakeTranslator(),
        tmp_path / "translated.json",
        chunk_size=2,
        on_progress=lambda current, total: seen.append((current, total)),
    )

    assert seen == [(1, 3), (2, 3), (3, 3)]


# --- one line asked again with a reviewer's reason -------------------------------------


def test_a_retranslated_line_takes_the_new_text_when_it_differs() -> None:
    from subsmith.pipeline.translate import retranslate_line

    segment = GOLDEN_SEGMENTS[1]
    translator = FakeTranslator({segment.id: "Something else entirely."})

    text = retranslate_line(
        segment,
        translator,
        target_lang="en",
        current="Is something going on?",
        feedback="it says the wrong thing",
        context="a stage",
        glossary=(("지효", "Jihyo"),),
        previous_lines=("You really came early today.",),
    )

    assert text == "Something else entirely."
    request = translator.requests[0]
    assert [unit.id for unit in request.units] == [segment.id]
    assert request.feedback == "it says the wrong thing"
    assert request.context == "a stage"
    assert request.glossary == (("지효", "Jihyo"),)
    assert request.previous_lines == ("You really came early today.",)


def test_a_retranslated_line_that_repeats_itself_or_is_blank_is_not_accepted() -> None:
    from subsmith.pipeline.translate import retranslate_line

    segment = GOLDEN_SEGMENTS[1]
    same = retranslate_line(
        segment,
        FakeTranslator({segment.id: "Is something going on?"}),
        target_lang="en",
        current="Is something going on?",
        feedback="wrong",
    )
    assert same is None

    blank = retranslate_line(
        segment,
        FakeTranslator({segment.id: "   "}),
        target_lang="en",
        current="Is something going on?",
        feedback="wrong",
    )
    assert blank is None

    dead = retranslate_line(
        segment,
        FakeTranslator(raises=RequestFailed("gateway down")),
        target_lang="en",
        current="Is something going on?",
        feedback="wrong",
    )
    assert dead is None


def test_a_saved_translation_from_before_file_metadata_is_not_reused(tmp_path: Path) -> None:
    """A translated.json hashed from the user's context alone is rebuilt once."""
    from subsmith.pipeline.context import compose_scene_context
    from subsmith.pipeline.translate import load_translated

    path = tmp_path / "translated.json"
    run(GOLDEN_SEGMENTS, FakeTranslator(GOLDEN_TRANSLATIONS), path, context="a variety show")
    composed = compose_scene_context(
        Path("/videos/Interview.mkv"),
        video_title="TWICE MISAMO Interview",
        user_context="a variety show",
    )

    assert (
        load_translated(
            path,
            segments=GOLDEN_SEGMENTS,
            target_lang="en",
            context=composed,
            glossary=(),
        )
        is None
    )

    run(GOLDEN_SEGMENTS, FakeTranslator(GOLDEN_TRANSLATIONS), path, context=composed)
    reused = load_translated(
        path,
        segments=GOLDEN_SEGMENTS,
        target_lang="en",
        context=composed,
        glossary=(),
    )
    assert reused is not None
    assert reused.translations == GOLDEN_TRANSLATIONS
