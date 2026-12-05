"""Translate: chunking, the exact id set, one retry, and per-id fallback.

Named after the acceptance assertion each test protects: XL4.1 chunks of the given size
and the exact id set, XL4.2 one retry carrying the validation error, XL4.3 extra,
renumbered and non-string values rejected before they reach `translated.json`, XL4.6 a
permanently failed chunk recorded and left in the source language, XL4.7 every one of
these proven by a canned fake with no network.

Everything here drives `FakeTranslator` from `tests/fakes.py`. The wire format, prompt
composition and the SDK boundary belong to `openai_client.py` and are tested in
`test_openai_client.py`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from subsmith.pipeline.protocols import TranslationRequest
from subsmith.pipeline.translate import (
    RequestFailed,
    ResponseRejected,
    chunk_segments,
    translate_segments,
    validate_translation,
)
from subsmith.pipeline.types import FieldError, Segment
from tests.fakes import GOLDEN_SEGMENTS, GOLDEN_TRANSLATIONS, FakeTranslator


def segments(count: int, *, first: int = 1) -> list[Segment]:
    """`count` synthetic segments, one second apart, ids running from `first`."""
    return [
        Segment(id=index, start_ms=index * 1000, end_ms=index * 1000 + 800, text=f"line {index}")
        for index in range(first, first + count)
    ]


def document(path: Path) -> dict[str, Any]:
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return loaded


class PeekingTranslator:
    """Reads `translated.json` before answering, to prove each chunk is written as it ends."""

    def __init__(self, path: Path, inner: FakeTranslator) -> None:
        self.path = path
        self.inner = inner
        self.snapshots: list[dict[str, Any] | None] = []
        self.requests: list[TranslationRequest] = []

    def translate(self, request: TranslationRequest) -> Mapping[str, object]:
        self.snapshots.append(document(self.path) if self.path.exists() else None)
        self.requests.append(request)
        return self.inner.translate(request)


def run(
    source_segments: Sequence[Segment],
    translator: Any,
    path: Path,
    **kwargs: Any,
) -> Any:
    return translate_segments(
        source_segments,
        translator,
        source_lang="ko",
        target_lang="en",
        output_path=path,
        **kwargs,
    )


# --- XL4.1: chunks of a given size, the exact id set ----------------------------------


def test_forty_five_cues_split_into_chunks_of_the_given_size_and_cover_every_id_once() -> None:
    chunks = chunk_segments(segments(45), size=10)

    assert [len(chunk.units) for chunk in chunks] == [10, 10, 10, 10, 5]
    assert [chunk.index for chunk in chunks] == [0, 1, 2, 3, 4]
    flat = [unit.id for chunk in chunks for unit in chunk.units]
    assert flat == list(range(1, 46))
    assert all(chunk.ids == tuple(unit.id for unit in chunk.units) for chunk in chunks)


def test_a_chunk_carries_ids_and_text_only() -> None:
    (chunk,) = chunk_segments(GOLDEN_SEGMENTS)

    assert chunk.ids == (1, 2, 3)
    assert [unit.text for unit in chunk.units] == [segment.text for segment in GOLDEN_SEGMENTS]


def test_a_duplicate_segment_id_is_refused() -> None:
    repeated = [segments(2)[0], segments(2)[0]]

    with pytest.raises(FieldError, match="repeat"):
        chunk_segments(repeated)


def test_an_empty_job_is_refused() -> None:
    with pytest.raises(FieldError, match="no segments"):
        chunk_segments([])


def test_a_chunk_size_below_one_is_refused() -> None:
    with pytest.raises(FieldError, match="chunk size"):
        chunk_segments(GOLDEN_SEGMENTS, size=0)


# --- XL4.3: the validator rejects anything that is not the exact id set ----------------


def test_a_valid_response_becomes_an_int_keyed_map() -> None:
    validated = validate_translation({"1": "one", "2": "two"}, (1, 2))

    assert validated == {1: "one", 2: "two"}


def test_a_missing_id_is_rejected_and_named() -> None:
    with pytest.raises(ResponseRejected, match="missing ids: 2"):
        validate_translation({"1": "one", "3": "three"}, (1, 2, 3))


def test_an_extra_id_is_rejected_and_named() -> None:
    with pytest.raises(ResponseRejected, match="unexpected ids: 99"):
        validate_translation({"1": "one", "2": "two", "99": "invented"}, (1, 2))


def test_a_renumbered_id_is_rejected() -> None:
    with pytest.raises(ResponseRejected, match="missing ids: 1"):
        validate_translation({"2": "one", "3": "two", "4": "three"}, (1, 2, 3))


def test_a_non_canonical_key_is_rejected() -> None:
    with pytest.raises(ResponseRejected, match="canonical"):
        validate_translation({"01": "one", "2": "two", "3": "three"}, (1, 2, 3))


def test_a_non_string_value_is_rejected() -> None:
    with pytest.raises(ResponseRejected, match="id 2 has a non-string value"):
        validate_translation({"1": "one", "2": 42, "3": "three"}, (1, 2, 3))


def test_a_blank_value_is_rejected() -> None:
    with pytest.raises(ResponseRejected, match="id 2 is blank"):
        validate_translation({"1": "one", "2": "   ", "3": "three"}, (1, 2, 3))


def test_a_response_that_is_not_an_object_is_rejected() -> None:
    with pytest.raises(ResponseRejected, match="not a JSON object"):
        validate_translation(["one", "two"], (1, 2))


# --- XL4.2 and XL4.7: one retry carrying the validation error -------------------------


def test_a_missing_id_triggers_one_retry_that_carries_the_error_and_recovers(
    tmp_path: Path,
) -> None:
    path = tmp_path / "translated.json"
    translator = FakeTranslator(GOLDEN_TRANSLATIONS, mode="missing_once", broken_ids=[2])

    result = run(GOLDEN_SEGMENTS, translator, path)

    assert translator.call_count == 2
    assert translator.requests[1].feedback != ""
    assert "missing ids: 2" in translator.requests[1].feedback
    assert result.translations[2] == GOLDEN_TRANSLATIONS[2]
    (record,) = result.chunks
    assert record.status == "ok"
    assert record.attempts == 2


def test_a_retry_that_succeeds_is_recorded_as_attempt_two(tmp_path: Path) -> None:
    path = tmp_path / "translated.json"
    translator = FakeTranslator(GOLDEN_TRANSLATIONS, mode="missing_once", broken_ids=[2])

    run(GOLDEN_SEGMENTS, translator, path)

    written = document(path)
    assert written["translations"]["2"] == {
        "text": GOLDEN_TRANSLATIONS[2],
        "chunk": 0,
        "attempt": 2,
        "qa_flags": [],
    }
    assert written["translations"]["1"]["attempt"] == 2


# --- XL4.3 end to end: a bad id never reaches translated.json -------------------------


def test_an_extra_id_never_reaches_translated_json(tmp_path: Path) -> None:
    path = tmp_path / "translated.json"
    translator = FakeTranslator(GOLDEN_TRANSLATIONS, mode="extra")

    result = run(GOLDEN_SEGMENTS, translator, path)

    written = document(path)
    assert sorted(written["translations"]) == ["1", "2", "3"]
    # The invented id survives only as the reason the chunk was rejected, never as a line.
    assert "unexpected ids: 999999" in written["chunks"][0]["error"]
    assert written["chunks"][0]["status"] == "failed"
    assert written["chunks"][0]["failed_ids"] == [1, 2, 3]
    assert sorted(result.translations) == [1, 2, 3]


def test_a_non_string_value_never_reaches_translated_json(tmp_path: Path) -> None:
    path = tmp_path / "translated.json"
    translator = FakeTranslator(GOLDEN_TRANSLATIONS, mode="non_string", broken_ids=[2])

    result = run(GOLDEN_SEGMENTS, translator, path)

    assert result.translations[2] == GOLDEN_SEGMENTS[1].text
    assert "42" not in document(path)["translations"]["2"]["text"]


# --- XL4.6: a permanently failed chunk is recorded and kept in the source language ----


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
    assert written["translations"]["2"] == {
        "text": GOLDEN_SEGMENTS[1].text,
        "chunk": 0,
        "attempt": 3,
        "qa_flags": ["untranslated"],
    }
    assert written["translations"]["1"]["qa_flags"] == []
    assert written["chunks"] == [
        {
            "index": 0,
            "ids": [1, 2, 3],
            "status": "failed",
            "attempts": 2,
            "failed_ids": [2],
            "error": record.error,
        }
    ]


def test_fallback_requests_ask_for_one_id_each_without_the_chunk_error(
    tmp_path: Path,
) -> None:
    path = tmp_path / "translated.json"
    translator = FakeTranslator(GOLDEN_TRANSLATIONS, mode="missing", broken_ids=[2])

    run(GOLDEN_SEGMENTS, translator, path)

    assert [request.ids for request in translator.requests[2:]] == [(1,), (2,), (3,)]
    assert all(request.feedback == "" for request in translator.requests[2:])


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

    class DeadTranslator:
        def __init__(self) -> None:
            self.calls = 0

        def translate(self, request: TranslationRequest) -> Mapping[str, object]:
            self.calls += 1
            raise RequestFailed("connection reset by peer")

    translator = DeadTranslator()

    result = run(GOLDEN_SEGMENTS, translator, path)

    assert translator.calls == 5
    assert result.failed_ids == (1, 2, 3)
    assert result.translations == {
        1: GOLDEN_SEGMENTS[0].text,
        2: GOLDEN_SEGMENTS[1].text,
        3: GOLDEN_SEGMENTS[2].text,
    }
    assert all(entry.qa_flags == ("untranslated",) for entry in result.entries.values())


# --- XL4.1: each chunk is appended as it finishes -------------------------------------


def test_each_chunk_is_written_to_translated_json_as_it_finishes(tmp_path: Path) -> None:
    path = tmp_path / "translated.json"
    translator = PeekingTranslator(path, FakeTranslator())

    run(segments(25), translator, path, chunk_size=10)

    first, second = translator.snapshots[:2]
    assert first is None
    assert second is not None
    written = second["translations"]
    assert 0 < len(written) < 25
    assert set(written) == {str(value) for value in second["chunks"][0]["ids"]}
    assert [record["index"] for record in second["chunks"]] == [0]
    assert len(document(path)["translations"]) == 25


def test_the_second_chunk_carries_the_previous_three_finished_lines(tmp_path: Path) -> None:
    path = tmp_path / "translated.json"
    translator = PeekingTranslator(path, FakeTranslator())

    run(segments(25), translator, path, chunk_size=10)

    # Chunk 0 is lines 1 to 10, so the lookbehind is its last three translations.
    assert translator.requests[1].previous_lines == (
        "[en] line 8",
        "[en] line 9",
        "[en] line 10",
    )


def test_calls_are_counted_across_chunks(tmp_path: Path) -> None:
    path = tmp_path / "translated.json"
    translator = FakeTranslator()

    result = run(segments(25), translator, path, chunk_size=10)

    assert result.calls == 3
    assert translator.call_count == 3
