"""Interpretation: keep the declared source language and drop every other speech span.

The rule lives in `pipeline/interpretation.py`: a job on interpreted audio decodes and
subtitles only the speech runs whose detected language is the declared source, records
each other span as dropped, and refuses a file whose only speech is not the source.
The speech adapter supplies the runs and their detected languages through
`LanguageDetector`; these tests drive both halves with fakes for speech and translation,
so the rule is proven at the job boundary as well as in the pure classification.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from subsmith.languages import load_pair
from subsmith.languages.profiles import REGISTRY
from subsmith.pipeline.interpretation import (
    UNKNOWN_LANGUAGE,
    DroppedSpan,
    Interpretation,
    InterpretationError,
    SpeechRun,
    interpret_runs,
)
from subsmith.pipeline.output import CUES_FILENAME, QA_FILENAME, SEGMENTS_FILENAME
from subsmith.pipeline.run import RunResult, run_job
from subsmith.pipeline.types import FieldError, JobConfig, Segment, Word
from tests.fakes import (
    GOLDEN_SEGMENTS,
    GOLDEN_TRANSLATIONS,
    FakeLanguageDetector,
    FakeMediaRunner,
    FakeTranscriber,
    FakeTranslator,
    RunDetection,
)

# --- the classification rule ----------------------------------------------------------


def test_a_run_detected_as_the_declared_source_is_kept_and_the_rest_dropped() -> None:
    runs = (SpeechRun(0, 9_000), SpeechRun(10_000, 19_000))
    result = interpret_runs(
        runs,
        ("ko", "ja"),
        source_language="ko",
        tag_for=lambda token: token if token in {"ja", "en"} else None,
    )
    assert result == Interpretation(
        kept=(SpeechRun(0, 9_000),),
        dropped=(DroppedSpan(10_000, 19_000, "ja", "not the declared source language"),),
    )


def test_every_run_detected_as_the_source_is_kept_and_nothing_is_dropped() -> None:
    runs = (SpeechRun(0, 4_000), SpeechRun(5_000, 9_000))
    result = interpret_runs(runs, ("ko", "ko"), source_language="ko")
    assert result.kept == runs
    assert result.dropped == ()


def test_no_speech_run_is_nothing_to_classify() -> None:
    assert interpret_runs((), (), source_language="ko") == Interpretation((), ())


def test_an_interpreter_speaking_the_target_language_is_dropped_the_same_way() -> None:
    # The keep decision compares with the declared source, never the target: an
    # interpreter repeating the speaker in the target language is still a repeat.
    runs = (SpeechRun(0, 9_000), SpeechRun(10_000, 19_000))
    result = interpret_runs(runs, ("ko", "en"), source_language="ko")
    assert result.kept == (SpeechRun(0, 9_000),)
    assert result.dropped == (DroppedSpan(10_000, 19_000, "en"),)


def test_a_dropped_language_resolves_when_a_profile_exists_and_keeps_the_raw_token_otherwise() -> (
    None
):
    tags = {"ja": "ja"}
    runs = (SpeechRun(0, 4_000), SpeechRun(5_000, 9_000))
    resolved = interpret_runs(runs, ("ko", "ja"), source_language="ko", tag_for=tags.get)
    raw = interpret_runs(runs, ("ko", "xx"), source_language="ko", tag_for=tags.get)
    assert resolved.dropped[0].language == "ja"
    assert raw.dropped[0].language == "xx"


def test_a_run_the_detector_could_not_name_is_dropped_as_unknown() -> None:
    runs = (SpeechRun(0, 4_000), SpeechRun(5_000, 9_000))
    result = interpret_runs(runs, ("ko", None), source_language="ko")
    assert result.kept == (SpeechRun(0, 4_000),)
    assert result.dropped[0].language == UNKNOWN_LANGUAGE


def test_a_blank_token_is_unknown_and_uppercase_compares_as_the_same_language() -> None:
    tokens = interpret_runs(
        (SpeechRun(0, 2_000), SpeechRun(3_000, 5_000)), ("KO", "  "), source_language="ko"
    )
    assert tokens.kept == (SpeechRun(0, 2_000),)
    assert tokens.dropped[0].language == UNKNOWN_LANGUAGE


def test_a_file_whose_only_speech_is_the_interpreters_is_refused_naming_it() -> None:
    with pytest.raises(InterpretationError, match="ja"):
        interpret_runs(
            (SpeechRun(0, 9_000),),
            ("ja",),
            source_language="ko",
            tag_for={"ja": "ja"}.get,
        )


def test_a_drop_count_that_disagrees_with_the_runs_is_refused() -> None:
    with pytest.raises(FieldError, match="detection"):
        interpret_runs(
            (SpeechRun(0, 9_000), SpeechRun(10_000, 19_000)),
            ("ko",),
            source_language="ko",
        )


def test_a_speech_run_with_a_non_positive_span_is_refused() -> None:
    with pytest.raises(FieldError, match="speech"):
        SpeechRun(1_000, 1_000)
    with pytest.raises(FieldError, match="speech"):
        SpeechRun(-1, 10)


def test_a_dropped_span_round_trips_through_its_dict_and_validates_its_fields() -> None:
    span = DroppedSpan(10_000, 19_000, "ja")
    assert DroppedSpan.from_dict(span.to_dict()) == span
    assert span.to_dict() == {
        "start_ms": 10_000,
        "end_ms": 19_000,
        "language": "ja",
        "reason": "not the declared source language",
    }
    with pytest.raises(FieldError):
        DroppedSpan(2_000, 1_000, "ja")
    with pytest.raises(FieldError):
        DroppedSpan(0, 1_000, "")
    with pytest.raises(FieldError):
        DroppedSpan.from_dict({"start_ms": 0, "end_ms": 1, "language": "ja"})


# --- the job: speaker and interpreter in one file -------------------------------------

# Speaker first: ten seconds of Korean speech, then ten seconds of a Japanese interpreter.
SPEAKER_RUN = SpeechRun(0, 9_000)
INTERPRETER_RUN = SpeechRun(10_000, 19_000)

INTERPRETER_SEGMENTS: tuple[Segment, ...] = (
    Segment(
        id=4,
        start_ms=10_000,
        end_ms=11_400,
        text="今日は本当に早く来ましたね",
        words=(
            Word(text="今日は", start_ms=10_000, end_ms=10_500),
            Word(text="本当に", start_ms=10_600, end_ms=11_000),
            Word(text="早く", start_ms=11_000, end_ms=11_200),
            Word(text="来ましたね", start_ms=11_200, end_ms=11_400),
        ),
    ),
    Segment(
        id=5,
        start_ms=12_000,
        end_ms=13_000,
        text="何かあったんですか",
        words=(
            Word(text="何か", start_ms=12_000, end_ms=12_400),
            Word(text="あったんですか", start_ms=12_400, end_ms=13_000),
        ),
    ),
)


def make_job(folder: Path) -> JobConfig:
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / "input.mkv"
    if not source.exists():
        source.write_bytes(b"not really media")
    return JobConfig(
        input_path=source,
        job_dir=folder / "job",
        source_lang="ko",
        target_lang="en",
        model="tiny",
        device="cpu",
    )


def run_detected(
    folder: Path,
    *,
    detections: Sequence[RunDetection],
    segments: Sequence[Segment],
    tag_for: Callable[[str], str | None] | None = None,
    overwrite: bool = False,
) -> tuple[RunResult, FakeTranscriber, FakeLanguageDetector]:
    job = make_job(folder)
    transcriber = FakeTranscriber(segments)
    detector = FakeLanguageDetector(detections)
    result = run_job(
        replace(job, overwrite=overwrite),
        transcriber=transcriber,
        translator=FakeTranslator(GOLDEN_TRANSLATIONS),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        detector=detector,
        language_tag_for=tag_for,
    )
    return result, transcriber, detector


def run_control(folder: Path, *, segments: Sequence[Segment]) -> RunResult:
    """The same job with no interpreter in the audio: the reference cues and times."""
    job = make_job(folder)
    return run_job(
        job,
        transcriber=FakeTranscriber(segments),
        translator=FakeTranslator(GOLDEN_TRANSLATIONS),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
    )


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


def srt_text(result: RunResult) -> str:
    assert result.srt_path is not None
    return result.srt_path.read_text(encoding="utf-8")


def test_a_job_on_interpreted_audio_writes_exactly_the_speakers_cues(tmp_path: Path) -> None:
    interpreted, transcriber, detector = run_detected(
        tmp_path / "interpreted",
        detections=(RunDetection(SPEAKER_RUN, "ko"), RunDetection(INTERPRETER_RUN, "ja")),
        segments=GOLDEN_SEGMENTS + INTERPRETER_SEGMENTS,
        tag_for=REGISTRY.tag_for_whisper,
    )
    control = run_control(tmp_path / "control", segments=GOLDEN_SEGMENTS)

    # Only the speaker's speech run is decoded, and every cue matches the same audio
    # with no interpreter in it: same text, same times.
    assert [call.spans for call in transcriber.calls] == [
        (SPEAKER_RUN,),
        (SPEAKER_RUN,),
    ]
    assert interpreted.fit.cues == control.fit.cues
    assert srt_text(interpreted) == srt_text(control)
    body = srt_text(interpreted)
    assert "今日は" not in body
    assert "何かあったんですか" not in body
    # The detector read the extracted audio once and answered once per speech run.
    assert detector.run_calls == [interpreted.audio.path]
    assert [run for _, run in detector.detect_calls] == [SPEAKER_RUN, INTERPRETER_RUN]
    assert interpreted.dropped == (DroppedSpan(10_000, 19_000, "ja"),)


def test_each_dropped_span_appears_in_qa_json_and_in_the_result(tmp_path: Path) -> None:
    second_interpreter_run = SpeechRun(20_000, 25_000)
    result, _, _ = run_detected(
        tmp_path,
        detections=(
            RunDetection(SPEAKER_RUN, "ko"),
            RunDetection(INTERPRETER_RUN, "ja"),
            RunDetection(second_interpreter_run, "ja"),
        ),
        segments=GOLDEN_SEGMENTS + INTERPRETER_SEGMENTS,
        tag_for=REGISTRY.tag_for_whisper,
    )

    expected = [
        {
            "start_ms": 10_000,
            "end_ms": 19_000,
            "language": "ja",
            "reason": "not the declared source language",
        },
        {
            "start_ms": 20_000,
            "end_ms": 25_000,
            "language": "ja",
            "reason": "not the declared source language",
        },
    ]
    assert result.dropped == (
        DroppedSpan(10_000, 19_000, "ja"),
        DroppedSpan(20_000, 25_000, "ja"),
    )
    qa = json.loads(result.qa_path.read_text(encoding="utf-8"))
    assert qa["dropped"] == expected
    # The decoder was restricted to the kept run: no dropped run carries a cue.
    assert "今日は" not in srt_text(result)


def test_a_job_whose_only_speech_is_the_interpreters_is_refused_naming_it(
    tmp_path: Path,
) -> None:
    job = make_job(tmp_path)
    transcriber = FakeTranscriber(INTERPRETER_SEGMENTS)
    detector = FakeLanguageDetector((RunDetection(INTERPRETER_RUN, "ja"),))

    with pytest.raises(InterpretationError, match="ja") as raised:
        run_job(
            job,
            transcriber=transcriber,
            translator=FakeTranslator(GOLDEN_TRANSLATIONS),
            pair=load_pair("ko", "en"),
            runner=FakeMediaRunner(),
            detector=detector,
            language_tag_for=REGISTRY.tag_for_whisper,
        )

    assert "ko" in str(raised.value)
    assert job.input_path.name in str(raised.value)
    assert transcriber.calls == []
    for name in (SEGMENTS_FILENAME, CUES_FILENAME, QA_FILENAME):
        assert not (job.job_dir / name).exists(), name
    assert list(job.input_path.parent.glob("*.srt")) == []


def test_interpreter_first_and_speaker_first_keep_the_source_and_drop_the_same_language(
    tmp_path: Path,
) -> None:
    speaker_first, first_transcriber, _ = run_detected(
        tmp_path / "speaker-first",
        detections=(RunDetection(SPEAKER_RUN, "ko"), RunDetection(INTERPRETER_RUN, "ja")),
        segments=GOLDEN_SEGMENTS + INTERPRETER_SEGMENTS,
    )

    # Interpreter first: Japanese at 1.0 to 3.9 s, the speaker's Korean at 5.0 to 14.0 s.
    interpreter_run = SpeechRun(1_000, 3_900)
    speaker_run = SpeechRun(5_000, 14_000)
    interpreter_first_segments: tuple[Segment, ...] = (
        Segment(
            id=1,
            start_ms=1_000,
            end_ms=2_000,
            text="通訳の文です",
            words=(
                Word(text="通訳の", start_ms=1_000, end_ms=1_500),
                Word(text="文です", start_ms=1_500, end_ms=2_000),
            ),
        ),
        Segment(
            id=2,
            start_ms=2_600,
            end_ms=3_800,
            text="何かあったんですか",
            words=(
                Word(text="何か", start_ms=2_600, end_ms=3_000),
                Word(text="あったんですか", start_ms=3_000, end_ms=3_800),
            ),
        ),
    )
    shifted_speaker = shifted(GOLDEN_SEGMENTS, 5_000, first_id=3)
    interpreter_first, second_transcriber, _ = run_detected(
        tmp_path / "interpreter-first",
        detections=(RunDetection(interpreter_run, "ja"), RunDetection(speaker_run, "ko")),
        segments=interpreter_first_segments + shifted_speaker,
    )

    # Both orders decode only the run detected as the source and report the dropped
    # interpreter run as the same language; the interpretation never reaches a cue.
    assert [call.spans for call in first_transcriber.calls] == [
        (SPEAKER_RUN,),
        (SPEAKER_RUN,),
    ]
    assert [call.spans for call in second_transcriber.calls] == [
        (speaker_run,),
        (speaker_run,),
    ]
    assert first_transcriber.calls[0].language == "ko"
    assert second_transcriber.calls[0].language == "ko"
    assert [(span.language, span.reason) for span in speaker_first.dropped] == [
        ("ja", "not the declared source language")
    ]
    assert [(span.language, span.reason) for span in interpreter_first.dropped] == [
        ("ja", "not the declared source language")
    ]
    assert "今日は" not in srt_text(speaker_first)
    assert "通訳の文です" not in srt_text(interpreter_first)
    # The speaker's lines survive in both orders, with the same wording.
    assert [cue.lines for cue in speaker_first.fit.cues] == [
        cue.lines for cue in interpreter_first.fit.cues
    ]


def test_a_single_language_file_keeps_the_same_cues_and_times_and_reports_no_dropped(
    tmp_path: Path,
) -> None:
    control = run_control(tmp_path / "control", segments=GOLDEN_SEGMENTS)
    detected, transcriber, _ = run_detected(
        tmp_path / "detected",
        detections=(
            RunDetection(SpeechRun(0, 4_000), "ko"),
            RunDetection(SpeechRun(5_000, 9_000), "ko"),
        ),
        segments=GOLDEN_SEGMENTS,
        tag_for=REGISTRY.tag_for_whisper,
    )

    assert detected.dropped == ()
    assert detected.fit.cues == control.fit.cues
    assert srt_text(detected) == srt_text(control)
    qa = json.loads(detected.qa_path.read_text(encoding="utf-8"))
    assert qa["dropped"] == []
    # Nothing was dropped, so recognition decoded the whole audio exactly as before.
    assert [call.spans for call in transcriber.calls] == [None, None]


@pytest.mark.parametrize(
    ("token", "expected"),
    [("ja", "ja"), ("xx", "xx"), (None, UNKNOWN_LANGUAGE), ("  ", UNKNOWN_LANGUAGE)],
)
def test_a_dropped_language_in_a_job_resolves_through_the_registry_and_keeps_the_raw_token(
    tmp_path: Path, token: str | None, expected: str
) -> None:
    result, _, _ = run_detected(
        tmp_path,
        detections=(
            RunDetection(SPEAKER_RUN, "ko"),
            RunDetection(INTERPRETER_RUN, token),
        ),
        segments=GOLDEN_SEGMENTS + INTERPRETER_SEGMENTS,
        tag_for=REGISTRY.tag_for_whisper,
    )
    assert result.dropped[0].language == expected
    qa = json.loads(result.qa_path.read_text(encoding="utf-8"))
    assert qa["dropped"][0]["language"] == expected


def test_the_kept_cues_are_identical_whether_or_not_the_dropped_language_resolves(
    tmp_path: Path,
) -> None:
    resolved, _, _ = run_detected(
        tmp_path / "resolved",
        detections=(RunDetection(SPEAKER_RUN, "ko"), RunDetection(INTERPRETER_RUN, "ja")),
        segments=GOLDEN_SEGMENTS + INTERPRETER_SEGMENTS,
        tag_for=REGISTRY.tag_for_whisper,
    )
    unresolved, _, _ = run_detected(
        tmp_path / "unresolved",
        detections=(RunDetection(SPEAKER_RUN, "ko"), RunDetection(INTERPRETER_RUN, "xx")),
        segments=GOLDEN_SEGMENTS + INTERPRETER_SEGMENTS,
        tag_for=REGISTRY.tag_for_whisper,
    )
    assert resolved.fit.cues == unresolved.fit.cues
    assert resolved.dropped[0].language == "ja"
    assert unresolved.dropped[0].language == "xx"


def test_an_interpreter_speaking_the_target_language_is_dropped_too(tmp_path: Path) -> None:
    english_interpreter: tuple[Segment, ...] = (
        Segment(
            id=4,
            start_ms=10_000,
            end_ms=12_000,
            text="I really came early today.",
            words=(
                Word(text="I", start_ms=10_000, end_ms=10_200),
                Word(text="really", start_ms=10_300, end_ms=10_800),
                Word(text="came", start_ms=10_900, end_ms=11_200),
                Word(text="early", start_ms=11_300, end_ms=11_600),
                Word(text="today.", start_ms=11_700, end_ms=12_000),
            ),
        ),
    )
    result, transcriber, _ = run_detected(
        tmp_path,
        detections=(RunDetection(SPEAKER_RUN, "ko"), RunDetection(INTERPRETER_RUN, "en")),
        segments=GOLDEN_SEGMENTS + english_interpreter,
        tag_for=REGISTRY.tag_for_whisper,
    )

    # The target language is not the source, so the English span is a repeat as well.
    assert result.dropped == (DroppedSpan(10_000, 19_000, "en"),)
    assert [call.spans for call in transcriber.calls] == [(SPEAKER_RUN,), (SPEAKER_RUN,)]
    assert "I really came early today." not in srt_text(result)


def test_a_resumed_job_keeps_the_dropped_spans_without_detecting_again(tmp_path: Path) -> None:
    first, _, detector = run_detected(
        tmp_path,
        detections=(RunDetection(SPEAKER_RUN, "ko"), RunDetection(INTERPRETER_RUN, "ja")),
        segments=GOLDEN_SEGMENTS + INTERPRETER_SEGMENTS,
        tag_for=REGISTRY.tag_for_whisper,
    )
    job = make_job(tmp_path)
    transcriber = FakeTranscriber(GOLDEN_SEGMENTS + INTERPRETER_SEGMENTS)
    resumed_detector = FakeLanguageDetector(())
    resumed = run_job(
        replace(job, overwrite=True),
        transcriber=transcriber,
        translator=FakeTranslator(GOLDEN_TRANSLATIONS),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        detector=resumed_detector,
        language_tag_for=REGISTRY.tag_for_whisper,
    )

    assert resumed.dropped == first.dropped
    assert json.loads(resumed.qa_path.read_text(encoding="utf-8"))["dropped"] == [
        DroppedSpan(10_000, 19_000, "ja").to_dict()
    ]
    assert transcriber.calls == []
    assert resumed_detector.run_calls == []
    assert resumed_detector.detect_calls == []
    assert detector.run_calls == [first.audio.path]
