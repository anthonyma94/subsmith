"""Language routing: keep every decoded line, write target and unsupported lines as spoken.

The rule lives in `pipeline/interpretation.py`: every decoded line carries one language
label and every line is kept. A shipped non-target line is translated into every differing
target; a target-language line and a line in a language with no shipped profile are
written as spoken and reported under `dropped` with reason `kept` when the file is mixed
(more than one label, or a label outside the targets). A file whose speech has no shipped
profile is refused naming the detected languages. The tests drive the pure rule and the
job boundary with fake speech, labelling and translation seams.
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from subsmith.languages import load_pair
from subsmith.languages.profiles import REGISTRY
from subsmith.pipeline.interpretation import (
    DROP_REASON_KEPT,
    DROP_REASON_TARGET,
    DroppedSpan,
    InterpretationError,
    Routing,
    SpeechRun,
    route_lines,
)
from subsmith.pipeline.output import CUES_FILENAME, QA_FILENAME, SEGMENTS_FILENAME
from subsmith.pipeline.run import RunResult, run_job, run_targets
from subsmith.pipeline.types import FieldError, JobConfig, Segment, Word
from tests.fakes import (
    GOLDEN_SEGMENTS,
    GOLDEN_TRANSLATIONS,
    FakeLabeller,
    FakeLanguageDetector,
    FakeMediaRunner,
    FakeTranscriber,
    FakeTranslator,
    RunDetection,
)

SHIPPED = ("en", "ja", "ko")


# --- the pure rule --------------------------------------------------------------------


def test_a_target_line_is_kept_and_reported_and_a_shipped_non_target_line_is_translated() -> None:
    segments = (
        Segment(1, 1_000, 2_000, "The interview starts.", language="en"),
        Segment(2, 3_000, 4_000, "오늘은 진짜 일찍 왔네요.", language="ko"),
    )
    result = route_lines(segments, targets=("en",), shipped=SHIPPED)
    assert [segment.id for segment in result.kept] == [1, 2]
    assert result.dropped == (DroppedSpan(1_000, 2_000, "en", DROP_REASON_KEPT),)
    assert result.same_language is False


def test_an_unsupported_language_line_is_kept_written_as_spoken_and_reported() -> None:
    segments = (
        Segment(1, 0, 1_000, "Bonjour tout le monde.", language="fr"),
        Segment(2, 2_000, 3_000, "오늘은 진짜 일찍 왔네요.", language="ko"),
    )
    result = route_lines(segments, targets=("en",), shipped=SHIPPED)
    assert [segment.id for segment in result.kept] == [1, 2]
    assert result.dropped == (DroppedSpan(0, 1_000, "fr", DROP_REASON_KEPT),)


def test_adjacent_spoken_only_lines_of_one_language_merge_into_one_span() -> None:
    segments = (
        Segment(1, 1_000, 2_000, "First English line.", language="en"),
        Segment(2, 2_100, 3_000, "Second English line.", language="en"),
        Segment(3, 3_500, 4_500, "A Korean line.", language="ko"),
        Segment(4, 5_000, 6_000, "Third English line.", language="en"),
    )
    result = route_lines(segments, targets=("en",), shipped=SHIPPED)
    # The two adjacent English lines are one span; the one after the Korean line is
    # another, because the Korean line sits between them.
    assert result.dropped == (
        DroppedSpan(1_000, 3_000, "en", DROP_REASON_KEPT),
        DroppedSpan(5_000, 6_000, "en", DROP_REASON_KEPT),
    )


def test_a_file_spoken_only_in_the_target_takes_the_same_language_path() -> None:
    segments = (
        Segment(1, 1_000, 2_000, "Spoken English.", language="en"),
        Segment(2, 3_000, 4_000, "More spoken English.", language="en"),
    )
    result = route_lines(segments, targets=("en",), shipped=SHIPPED)
    assert [segment.id for segment in result.kept] == [1, 2]
    assert result.dropped == ()
    assert result.same_language is True


def test_a_file_whose_only_speech_is_unsupported_is_refused_naming_it() -> None:
    segments = (
        Segment(1, 0, 1_000, "Bonjour.", language="fr"),
        Segment(2, 1_500, 2_500, "Hola.", language="fr"),
    )
    with pytest.raises(InterpretationError, match="fr"):
        route_lines(segments, targets=("en",), shipped=SHIPPED)


def test_a_line_without_a_language_label_is_refused() -> None:
    with pytest.raises(FieldError, match="language"):
        route_lines((Segment(1, 0, 1_000, "No label."),), targets=("en",), shipped=SHIPPED)


def test_a_dropped_span_round_trips_through_its_dict_and_validates_its_fields() -> None:
    span = DroppedSpan(10_000, 19_000, "ja", DROP_REASON_TARGET)
    assert DroppedSpan.from_dict(span.to_dict()) == span
    assert span.to_dict() == {
        "start_ms": 10_000,
        "end_ms": 19_000,
        "language": "ja",
        "reason": "target language",
    }
    with pytest.raises(FieldError):
        DroppedSpan(2_000, 1_000, "ja")
    with pytest.raises(FieldError):
        DroppedSpan(0, 1_000, "")
    with pytest.raises(FieldError):
        DroppedSpan.from_dict({"start_ms": 0, "end_ms": 1, "language": "ja"})


def test_a_routing_with_a_same_language_flag_is_reachable_from_the_rule() -> None:
    segment = Segment(1, 0, 500, "spoken", language="ko")
    routing = route_lines((segment,), targets=("ko",), shipped=SHIPPED)
    assert routing == Routing(kept=(segment,), dropped=(), same_language=True)


def test_a_mixed_file_reports_every_spoken_only_line_with_reason_kept() -> None:
    segments = (
        Segment(1, 0, 800, "The interview starts.", language="en"),
        Segment(2, 1_000, 1_800, "Bonjour tout le monde.", language="fr"),
        Segment(3, 2_000, 2_800, "오늘은 진짜 일찍 왔네요.", language="ko"),
    )
    result = route_lines(segments, targets=("en",), shipped=SHIPPED)
    assert [segment.id for segment in result.kept] == [1, 2, 3]
    assert result.dropped == (
        DroppedSpan(0, 800, "en", DROP_REASON_KEPT),
        DroppedSpan(1_000, 1_800, "fr", DROP_REASON_KEPT),
    )
    assert result.same_language is False


def test_a_file_whose_speech_has_no_shipped_label_is_refused_naming_it() -> None:
    segments = (
        Segment(1, 0, 800, "Bonjour tout le monde.", language="fr"),
        Segment(2, 1_000, 1_800, "Hola a todos.", language="es"),
    )
    with pytest.raises(InterpretationError, match="es, fr"):
        route_lines(segments, targets=("en",), shipped=SHIPPED)


# --- the job: routing at the boundary -------------------------------------------------

MIXED_SEGMENTS: tuple[Segment, ...] = (
    Segment(
        id=1,
        start_ms=1_000,
        end_ms=1_900,
        text="The interview starts now.",
        words=(
            Word("The", 1_000, 1_150),
            Word("interview", 1_200, 1_600),
            Word("now.", 1_700, 1_900),
        ),
        language="en",
    ),
    Segment(
        id=2,
        start_ms=3_000,
        end_ms=4_500,
        text="오늘은 진짜 일찍 왔네요.",
        words=(
            Word("오늘은", 3_000, 3_400),
            Word("진짜", 3_500, 3_700),
            Word("일찍", 3_800, 4_100),
            Word("왔네요.", 4_200, 4_500),
        ),
        language="ko",
    ),
    Segment(
        id=3,
        start_ms=5_000,
        end_ms=6_000,
        text="Thanks for coming.",
        words=(
            Word("Thanks", 5_000, 5_300),
            Word("for", 5_400, 5_600),
            Word("coming.", 5_700, 6_000),
        ),
        language="en",
    ),
)

JAPANESE_SEGMENTS: tuple[Segment, ...] = (
    Segment(
        id=1,
        start_ms=1_000,
        end_ms=2_000,
        text="今日は本当に早く来ましたね。",
        words=(Word("今日は", 1_000, 1_500), Word("早く", 1_600, 2_000)),
        language="ja",
    ),
    Segment(
        id=2,
        start_ms=3_000,
        end_ms=4_000,
        text="何かあったんですか。",
        words=(Word("何か", 3_000, 3_500), Word("あったんですか。", 3_600, 4_000)),
        language="ja",
    ),
)


def make_job(folder: Path, **overrides: object) -> JobConfig:
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / "input.mkv"
    if not source.exists():
        source.write_bytes(b"not really media")
    fields: dict[str, object] = {
        "input_path": source,
        "job_dir": folder / "job",
        "target_lang": "en",
        "model": "tiny",
        "device": "cpu",
    }
    fields.update(overrides)
    return JobConfig(**fields)  # type: ignore[arg-type]


def run_mixed(
    folder: Path,
    *,
    segments: Sequence[Segment],
    labels: dict[int, str] | None = None,
    labeller: FakeLabeller | None = None,
    detector: FakeLanguageDetector | None = None,
    translator: FakeTranslator | None = None,
    language_tag_for: Callable[[str], str | None] | None = None,
) -> tuple[RunResult, FakeLabeller, FakeTranslator]:
    job = make_job(folder)
    made_labeller = labeller if labeller is not None else FakeLabeller(labels)
    made_translator = translator or FakeTranslator(GOLDEN_TRANSLATIONS)
    result = run_job(
        job,
        transcriber=FakeTranscriber(segments),
        translator=made_translator,
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        labeller=made_labeller,
        detector=detector,
        language_tag_for=language_tag_for or REGISTRY.tag_for_whisper,
    )
    return result, made_labeller, made_translator


def srt_text(result: RunResult) -> str:
    assert result.srt_path is not None
    return result.srt_path.read_text(encoding="utf-8")


def test_an_unsupported_language_line_is_written_as_spoken_and_reported(
    tmp_path: Path,
) -> None:
    segments = (
        Segment(
            1,
            1_000,
            2_000,
            "Bonjour tout le monde.",
            words=(Word("Bonjour", 1_000, 1_400), Word("monde.", 1_500, 2_000)),
            language="ko",
        ),
        Segment(
            2,
            3_000,
            4_500,
            "오늘은 진짜 일찍 왔네요.",
            words=(
                Word("오늘은", 3_000, 3_400),
                Word("진짜", 3_500, 3_700),
                Word("일찍", 3_800, 4_100),
                Word("왔네요.", 4_200, 4_500),
            ),
            language="ko",
        ),
    )
    result, _, translator = run_mixed(
        tmp_path,
        segments=segments,
        labels={1: "other", 2: "ko"},
    )
    assert result.dropped == (DroppedSpan(1_000, 2_000, "other", DROP_REASON_KEPT),)
    qa = json.loads(result.qa_path.read_text(encoding="utf-8"))
    assert qa["dropped"] == [
        {
            "start_ms": 1_000,
            "end_ms": 2_000,
            "language": "other",
            "reason": "kept",
        }
    ]
    body = srt_text(result)
    assert "Bonjour" in body
    assert GOLDEN_TRANSLATIONS[2] in body
    assert [unit.id for request in translator.requests for unit in request.units] == [2]


def test_every_decoded_line_carries_its_language_label_and_hangul_sits_next_to_english(
    tmp_path: Path,
) -> None:
    result, _, _ = run_mixed(
        tmp_path,
        segments=MIXED_SEGMENTS,
        labels={1: "en", 2: "ko", 3: "en"},
    )
    stored = json.loads((result.job.job_dir / SEGMENTS_FILENAME).read_text(encoding="utf-8"))
    rows = stored["segments"]
    assert [row["language"] for row in rows] == ["en", "ko", "en"]
    # The decoded transcript carried the Korean in Hangul beside the English lines; the
    # Korean line is what survived routing into the translated cue.
    assert "오늘은 진짜 일찍 왔네요." in {row["text"] for row in rows}
    assert "The interview starts now." in {row["text"] for row in rows}
    assert [segment.language for segment in result.segments] == ["en", "ko", "en"]


def test_each_target_routes_on_its_own_tag_and_translates_the_others_language(
    tmp_path: Path,
) -> None:
    """A target keeps speech in another target's language and drops only its own."""
    english = REGISTRY.profile("en")
    japanese = REGISTRY.profile("ja")
    translators = {
        "en": FakeTranslator({2: "You really came early today."}),
        "ja": FakeTranslator(
            {1: "インタビューは今始まります。", 2: "今日は本当に早く来ましたね。"}
        ),
    }
    job = make_job(tmp_path)
    result = run_targets(
        job,
        targets=[english, japanese],
        transcriber=FakeTranscriber(MIXED_SEGMENTS[:2]),
        translator_for=lambda target: translators[str(target.tag)],
        labeller=FakeLabeller({1: "en", 2: "ko"}),
        runner=FakeMediaRunner(),
        language_tag_for=REGISTRY.tag_for_whisper,
    )
    assert [request.source_lang for request in translators["en"].requests] == ["ko"]
    assert all(request.target_lang == "en" for request in translators["en"].requests)
    assert all(request.target_lang == "ja" for request in translators["ja"].requests)
    assert [request.source_lang for request in translators["ja"].requests] == ["en+ko"]
    assert [unit.text for request in translators["ja"].requests for unit in request.units] == [
        "The interview starts now.",
        "오늘은 진짜 일찍 왔네요.",
    ]
    assert result.targets[0].dropped == (DroppedSpan(1_000, 1_900, "en", DROP_REASON_KEPT),)
    assert result.targets[1].dropped == ()
    english_srt = result.targets[0].srt_path
    japanese_srt = result.targets[1].srt_path
    assert english_srt is not None and english_srt.is_file()
    assert japanese_srt is not None and japanese_srt.is_file()
    english_body = english_srt.read_text(encoding="utf-8")
    japanese_body = japanese_srt.read_text(encoding="utf-8")
    assert "You really came early today." in english_body
    assert "The interview starts now." in english_body
    assert "インタビューは今始まります。" in japanese_body
    assert "今日は本当に早く来ましたね。" in japanese_body


def test_target_language_lines_are_written_as_spoken_and_reported(tmp_path: Path) -> None:
    result, labeller, translator = run_mixed(
        tmp_path,
        segments=MIXED_SEGMENTS,
        labels={1: "en", 2: "ko", 3: "en"},
    )
    # The Korean line was translated into English; the two English lines were not asked
    # for at all, are written as spoken and are listed in qa.json with reason `kept`.
    assert [request.source_lang for request in translator.requests] == ["ko"]
    assert result.dropped == (
        DroppedSpan(1_000, 1_900, "en", DROP_REASON_KEPT),
        DroppedSpan(5_000, 6_000, "en", DROP_REASON_KEPT),
    )
    body = srt_text(result)
    assert "오늘은" not in body
    assert GOLDEN_TRANSLATIONS[2] in body
    assert "The interview starts now." in body
    assert "Thanks for coming." in body
    qa = json.loads(result.qa_path.read_text(encoding="utf-8"))
    assert qa["dropped"] == [
        {"start_ms": 1_000, "end_ms": 1_900, "language": "en", "reason": "kept"},
        {"start_ms": 5_000, "end_ms": 6_000, "language": "en", "reason": "kept"},
    ]
    assert labeller.calls[0]["segments"] == MIXED_SEGMENTS


def test_the_labeller_receives_the_transcript_text_and_the_composed_scene_context(
    tmp_path: Path,
) -> None:
    labeller = FakeLabeller({1: "en", 2: "ko", 3: "en"})
    job = make_job(tmp_path, context="a variety show interview")
    run_job(
        job,
        transcriber=FakeTranscriber(MIXED_SEGMENTS),
        translator=FakeTranslator(GOLDEN_TRANSLATIONS),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        labeller=labeller,
    )
    assert labeller.calls[0]["context"] == (
        "Video file name: input\nUser scene context: a variety show interview"
    )
    sent = labeller.calls[0]["segments"]
    assert isinstance(sent, tuple)
    assert [segment.text for segment in sent] == [segment.text for segment in MIXED_SEGMENTS]


def test_a_failed_gateway_falls_back_to_the_speech_run_detector_with_the_same_routing(
    tmp_path: Path,
) -> None:
    runs = (
        RunDetection(SpeechRun(0, 2_500), "en"),
        RunDetection(SpeechRun(2_800, 4_800), "ko"),
        RunDetection(SpeechRun(4_900, 6_500), "en"),
    )
    gateway, _, gateway_translator = run_mixed(
        tmp_path / "gateway",
        segments=MIXED_SEGMENTS,
        labels={1: "en", 2: "ko", 3: "en"},
    )
    detector = FakeLanguageDetector(runs)
    fallback, _, fallback_translator = run_mixed(
        tmp_path / "fallback",
        segments=MIXED_SEGMENTS,
        labeller=FakeLabeller(error="the gateway was unreachable"),
        detector=detector,
    )
    assert len(detector.detect_calls) == len(runs)
    assert fallback.dropped == gateway.dropped
    assert fallback.fit.cues == gateway.fit.cues
    assert srt_text(fallback) == srt_text(gateway)
    assert [segment.language for segment in fallback.segments] == ["en", "ko", "en"]
    assert [request.source_lang for request in fallback_translator.requests] == ["ko"]
    assert [request.source_lang for request in gateway_translator.requests] == ["ko"]


def test_an_invalid_labeller_reply_falls_back_instead_of_being_trusted(tmp_path: Path) -> None:
    runs = (
        RunDetection(SpeechRun(0, 2_500), "en"),
        RunDetection(SpeechRun(2_800, 4_800), "ko"),
        RunDetection(SpeechRun(4_900, 6_500), "en"),
    )
    result, _, translator = run_mixed(
        tmp_path,
        segments=MIXED_SEGMENTS,
        # Id 3 is missing, which the validator refuses; the detector then labels all three.
        labeller=FakeLabeller({1: "en", 2: "ko"}),
        detector=FakeLanguageDetector(runs),
    )
    assert result.dropped == (
        DroppedSpan(1_000, 1_900, "en", DROP_REASON_KEPT),
        DroppedSpan(5_000, 6_000, "en", DROP_REASON_KEPT),
    )
    assert [request.source_lang for request in translator.requests] == ["ko"]


def test_a_file_spoken_in_english_then_korean_translates_the_korean_and_keeps_the_english(
    tmp_path: Path,
) -> None:
    # English speech followed by Korean speech: the Korean line is translated while the
    # two English lines are written as spoken.
    result, _, translator = run_mixed(
        tmp_path,
        segments=MIXED_SEGMENTS,
        labels={1: "en", 2: "ko", 3: "en"},
    )
    assert [cue.text for cue in result.fit.cues] == [
        "The interview starts now.",
        GOLDEN_TRANSLATIONS[2],
        "Thanks for coming.",
    ]
    body = srt_text(result)
    assert "The interview starts now." in body
    assert "Thanks for coming." in body
    assert [segment.text for segment in result.segments] == [
        "The interview starts now.",
        "오늘은 진짜 일찍 왔네요.",
        "Thanks for coming.",
    ]
    assert [unit.text for request in translator.requests for unit in request.units] == [
        "오늘은 진짜 일찍 왔네요."
    ]


def shifted(segments: Sequence[Segment], delta_ms: int, *, first_id: int) -> tuple[Segment, ...]:
    """The same words moved `delta_ms` later on the timeline, with fresh ids."""
    return tuple(
        replace(
            segment,
            id=first_id + index,
            start_ms=segment.start_ms + delta_ms,
            end_ms=segment.end_ms + delta_ms,
            words=tuple(
                replace(word, start_ms=word.start_ms + delta_ms, end_ms=word.end_ms + delta_ms)
                for word in segment.words
            ),
        )
        for index, segment in enumerate(segments)
    )


def test_alternating_two_shipped_non_target_languages_yields_cues_for_both(
    tmp_path: Path,
) -> None:
    alternating = (
        JAPANESE_SEGMENTS[0],
        *shifted(GOLDEN_SEGMENTS[:2], 2_000, first_id=2),
        *shifted((JAPANESE_SEGMENTS[1],), 4_000, first_id=4),
    )
    canned = {
        1: "Today I really came early.",
        2: "You really came early today.",
        3: "Is something going on?",
        4: "Did something happen?",
    }
    translator = FakeTranslator(canned)
    result, _, _ = run_mixed(
        tmp_path,
        segments=alternating,
        labels={1: "ja", 2: "ko", 3: "ko", 4: "ja"},
        translator=translator,
    )
    assert [request.source_lang for request in translator.requests] == ["ja+ko"]
    body = srt_text(result)
    for line in canned.values():
        assert line in body
    assert result.dropped == ()


def test_a_file_spoken_only_in_the_target_language_is_subtitled_as_spoken_with_no_call(
    tmp_path: Path,
) -> None:
    spoken_only = tuple(segment for segment in MIXED_SEGMENTS if segment.language == "en")
    translator = FakeTranslator()
    result, _, _ = run_mixed(
        tmp_path,
        segments=spoken_only,
        labels={segment.id: "en" for segment in spoken_only},
        translator=translator,
    )
    assert translator.requests == []
    assert result.translation.calls == 0
    assert result.dropped == ()
    assert not (result.job.job_dir / "translated.json").exists()
    body = srt_text(result)
    assert "The interview starts now." in body
    assert "Thanks for coming." in body
    qa = json.loads(result.qa_path.read_text(encoding="utf-8"))
    assert qa["dropped"] == []


def test_a_file_whose_only_speech_has_no_shipped_profile_is_refused_naming_it(
    tmp_path: Path,
) -> None:
    job = make_job(tmp_path)
    french = (
        Segment(
            1,
            1_000,
            2_000,
            "Bonjour tout le monde.",
            words=(Word("Bonjour", 1_000, 1_400), Word("monde.", 1_500, 2_000)),
            language="fr",
        ),
    )
    with pytest.raises(InterpretationError, match="fr") as raised:
        run_job(
            job,
            transcriber=FakeTranscriber(french),
            translator=FakeTranslator(),
            pair=load_pair("ko", "en"),
            runner=FakeMediaRunner(),
            labeller=FakeLabeller(error="gateway unavailable"),
            detector=FakeLanguageDetector((RunDetection(SpeechRun(0, 2_500), "fr"),)),
            language_tag_for=REGISTRY.tag_for_whisper,
        )
    assert job.input_path.name in str(raised.value)
    for name in (SEGMENTS_FILENAME, CUES_FILENAME, QA_FILENAME):
        assert not (job.job_dir / name).exists(), name
    assert list(job.input_path.parent.glob("*.srt")) == []


def test_a_single_language_file_keeps_the_same_cues_and_times_and_reports_no_dropped(
    tmp_path: Path,
) -> None:
    control, _, _ = run_mixed(
        tmp_path / "control",
        segments=GOLDEN_SEGMENTS,
        labels={1: "ko", 2: "ko", 3: "ko"},
    )
    detected, _, _ = run_mixed(
        tmp_path / "detected",
        segments=GOLDEN_SEGMENTS,
        labels={1: "ko", 2: "ko", 3: "ko"},
    )
    assert detected.fit.cues == control.fit.cues
    assert srt_text(detected) == srt_text(control)
    assert detected.dropped == ()
    qa = json.loads(detected.qa_path.read_text(encoding="utf-8"))
    assert qa["dropped"] == []
    assert qa["source_tag"] == "ko"


def test_a_resumed_job_keeps_the_dropped_spans_without_labelling_again(tmp_path: Path) -> None:
    first, _, _ = run_mixed(
        tmp_path,
        segments=MIXED_SEGMENTS,
        labels={1: "en", 2: "ko", 3: "en"},
    )
    job = make_job(tmp_path)
    labeller = FakeLabeller(error="the labeller must not be asked on resume")
    transcriber = FakeTranscriber(MIXED_SEGMENTS)
    resumed = run_job(
        replace(job, overwrite=True),
        transcriber=transcriber,
        translator=FakeTranslator(GOLDEN_TRANSLATIONS),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        labeller=labeller,
    )
    assert resumed.dropped == first.dropped
    assert json.loads(resumed.qa_path.read_text(encoding="utf-8"))["dropped"] == [
        DroppedSpan(1_000, 1_900, "en", DROP_REASON_KEPT).to_dict(),
        DroppedSpan(5_000, 6_000, "en", DROP_REASON_KEPT).to_dict(),
    ]
    assert transcriber.calls == []
    assert labeller.calls == []
