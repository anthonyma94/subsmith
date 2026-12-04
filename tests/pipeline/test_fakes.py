"""What the two fakes promise, so every later lane can test without a model or a network.

Named after the assertion each fake has to be able to exercise: TR2.3 for the recorder
field, TR2.4 for silence, TR2.6 for the pass-two spelling, XL4.1 for the id set, XL4.2
for one retry that carries the validation error, XL4.3 for a malformed response, XL4.4
for the absence of timestamps, and XL4.7 for no network at all.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from subsmith.pipeline.protocols import (
    Transcriber,
    TranslationRequest,
    TranslationUnit,
    Translator,
)
from subsmith.pipeline.types import PASS_ONE, PASS_TWO, FieldError, Segment
from tests.fakes import (
    EXTRA_ID,
    GOLDEN_SEGMENTS,
    GOLDEN_SEGMENTS_PASS_TWO,
    GOLDEN_TRANSLATIONS,
    NON_STRING_VALUE,
    FakeTranscriber,
    FakeTranslator,
)

AUDIO = Path("audio.wav")


def transcribe_once(transcriber: Transcriber) -> list[Segment]:
    """Call through the protocol, so a fake that drifts from it fails type checking."""
    return transcriber.transcribe(AUDIO, language="ko")


def make_request(ids: Sequence[int] = (1, 2, 3), **overrides: object) -> TranslationRequest:
    fields: dict[str, object] = {
        "units": tuple(TranslationUnit(id=value, text=f"source {value}") for value in ids),
        "source_lang": "ko",
        "target_lang": "en",
    }
    fields.update(overrides)
    return TranslationRequest(**fields)  # type: ignore[arg-type]


def translate_once(translator: Translator, request: TranslationRequest) -> Mapping[str, object]:
    """Call through the protocol, so a fake that drifts from it fails type checking."""
    return translator.translate(request)


# --- golden fixtures -------------------------------------------------------------------


def test_golden_segments_are_well_formed() -> None:
    ids = [segment.id for segment in GOLDEN_SEGMENTS]
    assert ids == sorted(set(ids)), "ids are unique and ordered"
    for segment in GOLDEN_SEGMENTS:
        assert segment.words, f"segment {segment.id} carries word times"
        first, last = segment.words[0], segment.words[-1]
        assert abs(first.start_ms - segment.start_ms) <= 200
        assert abs(last.end_ms - segment.end_ms) <= 200


def test_golden_translations_cover_every_golden_segment() -> None:
    assert set(GOLDEN_TRANSLATIONS) == {segment.id for segment in GOLDEN_SEGMENTS}


# --- FakeTranscriber -------------------------------------------------------------------


def test_fake_transcriber_satisfies_the_seam() -> None:
    transcriber = FakeTranscriber()
    assert transcribe_once(transcriber) == list(GOLDEN_SEGMENTS)
    assert transcriber.device == "cpu"
    assert transcriber.model == "fake-whisper"


def test_fake_transcriber_records_every_call() -> None:
    transcriber = FakeTranscriber()
    transcribe_once(transcriber)
    transcriber.transcribe(AUDIO, language="ko", hotwords=["김민준"], pass_index=PASS_TWO)
    assert [call.pass_index for call in transcriber.calls] == [PASS_ONE, PASS_TWO]
    assert transcriber.calls[0].hotwords == ()
    assert transcriber.calls[1].hotwords == ("김민준",)
    assert transcriber.calls[1].audio_path == AUDIO


def test_fake_transcriber_labels_the_pass_it_ran() -> None:
    segments = FakeTranscriber().transcribe(AUDIO, language="ko", pass_index=PASS_TWO)
    assert {segment.pass_index for segment in segments} == {PASS_TWO}


def test_fake_transcriber_returns_the_pass_two_spelling() -> None:
    transcriber = FakeTranscriber(segments_pass_two=GOLDEN_SEGMENTS_PASS_TWO)
    first = transcriber.transcribe(AUDIO, language="ko")
    second = transcriber.transcribe(AUDIO, language="ko", hotwords=["일이"], pass_index=PASS_TWO)
    assert first[1].text == "무슨 일 있어서 그래요?"
    assert second[1].text == "무슨 일이 있어서 그래요?"


def test_fake_transcriber_reports_silence_as_no_segments() -> None:
    assert transcribe_once(FakeTranscriber([])) == []


def test_fake_transcriber_reports_progress_to_its_total() -> None:
    seen: list[tuple[int, int]] = []
    FakeTranscriber().transcribe(
        AUDIO, language="ko", on_progress=lambda current, total: seen.append((current, total))
    )
    assert seen == [(len(GOLDEN_SEGMENTS), len(GOLDEN_SEGMENTS))]


def test_fake_transcriber_rejects_an_unknown_pass() -> None:
    with pytest.raises(FieldError, match="pass_index"):
        FakeTranscriber().transcribe(AUDIO, language="ko", pass_index=3)


# --- FakeTranslator --------------------------------------------------------------------


def test_fake_translator_answers_the_exact_id_set() -> None:
    translator = FakeTranslator(GOLDEN_TRANSLATIONS)
    response = dict(translate_once(translator, make_request([1, 2, 3])))
    assert set(response) == {"1", "2", "3"}
    assert response["2"] == GOLDEN_TRANSLATIONS[2]


def test_fake_translator_accepts_string_and_int_keys() -> None:
    translator = FakeTranslator({"1": "one", 2: "two"})
    response = dict(translate_once(translator, make_request([1, 2])))
    assert response == {"1": "one", "2": "two"}


def test_fake_translator_falls_back_outside_the_canned_map() -> None:
    translator = FakeTranslator({1: "one"})
    response = dict(translate_once(translator, make_request([1, 2])))
    assert response["1"] == "one"
    fallback = response["2"]
    assert isinstance(fallback, str)
    assert fallback.startswith("[en] ")


def test_fake_translator_records_every_request() -> None:
    translator = FakeTranslator(GOLDEN_TRANSLATIONS)
    translate_once(translator, make_request([1, 2]))
    translate_once(translator, make_request([3]))
    assert translator.call_count == 2
    assert [request.ids for request in translator.requests] == [(1, 2), (3,)]


def test_missing_mode_never_completes_the_id_set() -> None:
    translator = FakeTranslator(GOLDEN_TRANSLATIONS, mode="missing", broken_ids=[2])
    request = make_request([1, 2, 3])
    for _ in range(2):
        assert "2" not in translate_once(translator, request)


def test_missing_once_recovers_on_the_retry_and_carries_the_error() -> None:
    translator = FakeTranslator(GOLDEN_TRANSLATIONS, mode="missing_once", broken_ids=[2])
    request = make_request([1, 2, 3])
    first = translate_once(translator, request)
    assert "2" not in first
    retry = make_request([1, 2, 3], feedback="id 2 is missing from the response")
    second = translate_once(translator, retry)
    assert set(second) == {"1", "2", "3"}
    assert translator.call_count == 2
    assert translator.requests[-1].feedback == "id 2 is missing from the response"


def test_extra_mode_adds_an_id_nobody_requested() -> None:
    translator = FakeTranslator(GOLDEN_TRANSLATIONS, mode="extra")
    response = dict(translate_once(translator, make_request([1, 2, 3])))
    assert set(response) == {"1", "2", "3", str(EXTRA_ID)}


def test_non_string_mode_returns_a_value_the_validator_must_reject() -> None:
    translator = FakeTranslator(GOLDEN_TRANSLATIONS, mode="non_string", broken_ids=[2])
    response = dict(translate_once(translator, make_request([1, 2, 3])))
    assert response["2"] == NON_STRING_VALUE
    assert not isinstance(response["2"], str)


def test_fake_translator_rejects_an_unknown_mode() -> None:
    with pytest.raises(FieldError, match="mode"):
        FakeTranslator(GOLDEN_TRANSLATIONS, mode="renumbered")  # type: ignore[arg-type]


def test_fake_translator_requires_the_ids_its_mode_breaks() -> None:
    with pytest.raises(FieldError, match="needs at least one id"):
        FakeTranslator(GOLDEN_TRANSLATIONS, mode="missing")


# --- the request shape -----------------------------------------------------------------


def test_translation_request_carries_no_timestamps() -> None:
    """XL4.4: a request that names a time invites the model to answer with one."""
    names = {field.name for field in dataclasses.fields(TranslationUnit)}
    names |= {field.name for field in dataclasses.fields(TranslationRequest)}
    offenders = [
        name
        for name in sorted(names)
        if "time" in name or name.endswith("_ms") or "start" in name or "end" in name
    ]
    assert not offenders, f"timestamp-shaped fields in the translate seam: {offenders}"


def test_translation_request_keeps_the_glossary_and_previous_lines() -> None:
    request = make_request(
        [1],
        context="variety show",
        glossary=(("김민준", "Kim Minjun"),),
        previous_lines=("the previous line",),
    )
    assert request.glossary == (("김민준", "Kim Minjun"),)
    assert request.previous_lines == ("the previous line",)
    assert request.context == "variety show"


def test_translation_request_rejects_a_repeated_id() -> None:
    with pytest.raises(FieldError, match="repeats an id"):
        make_request([1, 1])


def test_translation_request_rejects_no_units() -> None:
    with pytest.raises(FieldError, match="has no units"):
        make_request([])
