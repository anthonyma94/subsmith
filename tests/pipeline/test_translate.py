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

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from subsmith.pipeline.protocols import TranslationRequest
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


# --- the glossary reaches every chunk's prompt ----------------------------------------


def test_every_chunk_carries_every_glossary_row_into_its_request(tmp_path: Path) -> None:
    pairs = (("Minjun", "민준"), ("Seoul", "서울"))
    translator = FakeTranslator()

    run(segments(5), translator, tmp_path / "translated.json", glossary=pairs, chunk_size=2)

    assert len(translator.requests) == 3
    assert [request.glossary for request in translator.requests] == [pairs, pairs, pairs]


# --- chunks of a given size, the exact id set -----------------------------------------


def test_forty_five_cues_split_into_chunks_of_the_given_size_and_cover_every_id_once() -> None:
    chunks = chunk_segments(segments(45), size=10)

    assert all(len(chunk.ids) <= 10 for chunk in chunks)
    flat = [unit.id for chunk in chunks for unit in chunk.units]
    assert flat == list(range(1, 46))
    assert all(chunk.ids == tuple(unit.id for unit in chunk.units) for chunk in chunks)


def test_a_chunk_carries_ids_and_text_only() -> None:
    (chunk,) = chunk_segments(GOLDEN_SEGMENTS)

    assert chunk.ids == (1, 2, 3)
    assert [unit.text for unit in chunk.units] == [segment.text for segment in GOLDEN_SEGMENTS]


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


# --- the validator rejects anything that is not the exact id set ----------------------


def test_a_valid_response_becomes_an_int_keyed_map() -> None:
    validated = validate_translation({"1": "one", "2": "two"}, (1, 2))

    assert validated == {1: "one", 2: "two"}


@pytest.mark.parametrize(
    ("payload", "ids", "reason"),
    [
        ({"1": "one", "3": "three"}, (1, 2, 3), "missing ids: 2"),
        ({"1": "one", "2": "two", "99": "invented"}, (1, 2), "unexpected ids: 99"),
        ({"1": "one", "start_ms": 0}, (1,), "not a canonical id"),
        ({"1": "one", "2": 42, "3": "three"}, (1, 2, 3), "id 2 has a non-string value"),
        ({"1": "one", "2": "   ", "3": "three"}, (1, 2, 3), "id 2 is blank"),
        (["one", "two"], (1, 2), "not a JSON object"),
    ],
)
def test_an_answer_outside_the_id_set_is_rejected_with_the_reason_the_retry_needs(
    payload: Any, ids: tuple[int, ...], reason: str
) -> None:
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


@pytest.mark.parametrize(
    ("mode", "broken_ids", "failed_ids"),
    [("extra", (), [1, 2, 3]), ("non_string", (2,), [2])],
)
def test_a_bad_answer_never_reaches_translated_json(
    tmp_path: Path, mode: Any, broken_ids: tuple[int, ...], failed_ids: list[int]
) -> None:
    path = tmp_path / "translated.json"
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


# --- each chunk is appended as it finishes --------------------------------------------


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


# --- a provider refusal stops the run -------------------------------------------------


class RefusingTranslator:
    """Refuses the first request on content policy and counts what it was asked."""

    def __init__(self) -> None:
        self.requests = 0

    def translate(self, request: TranslationRequest) -> Mapping[str, object]:
        self.requests += 1
        raise ProviderRefusal("content_policy_violation", call="translate")


def test_a_provider_refusal_is_not_retried_and_writes_nothing(tmp_path: Path) -> None:
    path = tmp_path / "translated.json"
    translator = RefusingTranslator()

    with pytest.raises(ProviderRefusal):
        run(segments(5), translator, path)

    assert translator.requests == 1
    assert not path.exists()
