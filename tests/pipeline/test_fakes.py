"""What the two fakes promise, so every later lane can test without a model or a network.

Named after the assertion each fake has to be able to exercise: TR2.3 for the recorder
field, TR2.4 for silence, TR2.6 for the pass-two spelling, XL4.1 for the id set, XL4.2
for one retry that carries the validation error, XL4.3 for a malformed response, and
XL4.7 for no network at all.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from subsmith.pipeline.protocols import (
    Transcriber,
    TranslationRequest,
    TranslationUnit,
    Translator,
)
from subsmith.pipeline.types import PASS_TWO, Segment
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


# --- FakeTranscriber -------------------------------------------------------------------


def test_fake_transcriber_satisfies_the_seam() -> None:
    assert transcribe_once(FakeTranscriber()) == list(GOLDEN_SEGMENTS)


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
