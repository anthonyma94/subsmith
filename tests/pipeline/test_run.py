"""The headless chain: one job directory from a job description, with fakes for the seams.

Each test is named after the step it protects, in the order a run produces them: probe,
extract, transcribe twice with the glossary built before the second pass, translate, fit,
write. The container offset is recorded once and applied at write time only, and a job
whose audio carries no speech fails by name before anything is written.

Everything media-related goes through `FakeMediaRunner`, so this file needs neither
ffmpeg nor a model.
"""

import json
import os
import wave
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from subsmith.languages import load_pair
from subsmith.languages.profile import CueSettings, LanguagePair, LanguageProfile
from subsmith.languages.tags import Tag
from subsmith.onscreen import OnscreenError, OnscreenStage, translated_cards
from subsmith.paths import JobLock
from subsmith.pipeline.audit import EarlierFlag, GlossaryRow
from subsmith.pipeline.cues import CuePolicy
from subsmith.pipeline.glossary import (
    GLOSSARY_FILENAME,
    Glossary,
    GlossaryEntry,
    NominatedTerm,
    load_glossary,
    write_glossary,
)
from subsmith.pipeline.output import CUES_FILENAME, QA_FILENAME, SEGMENTS_FILENAME
from subsmith.pipeline.run import (
    Deliverables,
    EmptyTranscriptError,
    RunError,
    RunResult,
    StageProgress,
    merge_passes,
    run_job,
    run_targets,
)
from subsmith.pipeline.srt import SrtExistsError
from subsmith.pipeline.transcribe import FasterWhisperTranscriber
from subsmith.pipeline.types import PASS_ONE, PASS_TWO, EngineName, JobConfig, Segment, Word
from subsmith.settings import load_settings
from tests.fakes import (
    GOLDEN_SEGMENTS,
    GOLDEN_SEGMENTS_PASS_TWO,
    GOLDEN_TRANSLATIONS,
    FakeLabeller,
    FakeLanguageAuditor,
    FakeLocalizer,
    FakeMediaRunner,
    FakeNominator,
    FakeRescueModel,
    FakeRescueTools,
    FakeReviewer,
    FakeTranscriber,
    FakeTranslator,
)
from tests.onscreen.fakes import FakeEngine, FakeFrameSource, fragment

JOB_FILES = (
    "job.json",
    "probe.json",
    "audio.wav",
    "segments.json",
    "glossary.tsv",
    "translated.json",
    "cues.json",
    "qa.json",
)


JAPANESE_SEGMENTS: tuple[Segment, ...] = (
    Segment(
        id=1,
        start_ms=1240,
        end_ms=2740,
        text="こんにちは世界",
        words=(
            Word(text="こんにちは", start_ms=1240, end_ms=1900),
            Word(text="世界", start_ms=1940, end_ms=2740),
        ),
        language="ja",
    ),
)


# One Japanese line to translate and one English line already in the target language,
# which the pipeline writes as spoken (to_translate holds only line 1).
MIXED_SEGMENTS: tuple[Segment, ...] = (
    JAPANESE_SEGMENTS[0],
    Segment(
        id=2,
        start_ms=3400,
        end_ms=4900,
        text="hello there",
        words=(Word(text="hello there", start_ms=3400, end_ms=4900),),
        language="en",
    ),
)


@pytest.fixture
def source(tmp_path: Path) -> Path:
    path = tmp_path / "input.mkv"
    path.write_bytes(b"not really media")
    return path


def make_job(source: Path, tmp_path: Path, **overrides: object) -> JobConfig:
    fields: dict[str, object] = {
        "input_path": source,
        "job_dir": tmp_path / "job",
        "source_lang": "ko",
        "target_lang": "en",
        "model": "tiny",
        "device": "cpu",
    }
    fields.update(overrides)
    return JobConfig(**fields)  # type: ignore[arg-type]


def run(
    job: JobConfig,
    *,
    translator: FakeTranslator | None = None,
    segments: Sequence[Segment] | None = None,
    nominator: FakeNominator | None = None,
    pair: LanguagePair | None = None,
    cue: CueSettings | None = None,
    onscreen: OnscreenStage | None = None,
    media: FakeMediaRunner | None = None,
) -> tuple[RunResult, list[str]]:
    stages: list[str] = []
    transcriber = FakeTranscriber() if segments is None else FakeTranscriber(segments)
    result = run_job(
        job,
        transcriber=transcriber,
        translator=translator or FakeTranslator(),
        nominator=nominator,
        pair=pair or load_pair("ko", "en"),
        cue=cue,
        runner=media if media is not None else FakeMediaRunner(),
        on_stage=lambda stage, status: stages.append(stage),
        onscreen=onscreen,
    )
    return result, stages


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def stage_recorder(stages: list[str]) -> Callable[[str, str], None]:
    def record(stage: str, status: str) -> None:
        stages.append(stage)

    return record


# --- The job directory ----------------------------------------------------------------


def test_a_second_run_on_the_same_job_directory_is_refused(source: Path, tmp_path: Path) -> None:
    job = make_job(source, tmp_path)
    job.job_dir.mkdir(parents=True, exist_ok=True)
    lock = JobLock(job.job_dir)
    lock.acquire()
    try:
        with pytest.raises(RunError, match="another run holds"):
            run(job)
    finally:
        lock.release()
    result, _ = run(job)
    assert result.srt_path is not None
    assert result.srt_path.is_file()


# --- what a finished run exposes and where it writes it -------------------------------


def test_deliverables_land_beside_the_video_and_working_files_stay_in_the_job_directory(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)

    result, _ = run(job)

    assert result.srt_path == source.parent / "input.en.srt"
    assert result.srt_path is not None and result.srt_path.is_file()
    assert result.qa_path == job.job_dir / "qa.json"
    for name in JOB_FILES:
        assert (job.job_dir / name).is_file(), name
    assert not (job.job_dir / "input.en.srt").exists()
    assert not (source.parent / "qa.json").exists()


def test_a_successful_run_exposes_only_the_deliverables_and_the_qa_report(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)
    pair = load_pair("ko", "en")
    out = tmp_path / "deliverables"

    result = run_targets(
        job,
        targets=[pair.target],
        transcriber=FakeTranscriber(),
        translator_for=lambda target: FakeTranslator(),
        runner=FakeMediaRunner(),
        deliverables=Deliverables(out, ("srt", "ass")),
    )

    expected = (out / "input.en.srt", out / "input.en.ass")
    assert result.deliverables == expected
    assert result.targets[0].deliverables == expected
    assert result.qa_reports == (job.job_dir / "qa.json",)
    working = {
        "job.json",
        "probe.json",
        "audio.wav",
        "segments.json",
        "glossary.tsv",
        "translated.json",
        "cues.json",
    }
    exposed = {*result.deliverables, *result.qa_reports}
    assert not {path.name for path in exposed} & working


def test_run_targets_without_deliverables_writes_beside_the_input(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)
    pair = load_pair("ko", "en")

    result = run_targets(
        job,
        targets=[pair.target],
        transcriber=FakeTranscriber(),
        translator_for=lambda target: FakeTranslator(),
        runner=FakeMediaRunner(),
    )

    expected = (source.parent / "input.en.srt", source.parent / "input.en.ass")
    assert result.deliverables == expected
    for path in expected:
        assert path.is_file(), path
    assert result.qa_reports == (job.job_dir / "qa.json",)
    assert (job.job_dir / "qa.json").is_file()
    for name in JOB_FILES:
        assert (job.job_dir / name).is_file(), name
    assert not (job.job_dir / "input.en.srt").exists()
    assert not (job.job_dir / "input.en.ass").exists()
    assert not (source.parent / "qa.json").exists()


def test_the_deliverable_list_holds_only_the_formats_the_run_selected(
    source: Path, tmp_path: Path
) -> None:
    pair = load_pair("ko", "en")
    cases = [
        (("srt",), ("input.en.srt",)),
        (("ass",), ("input.en.ass",)),
        (("srt", "ass"), ("input.en.srt", "input.en.ass")),
    ]
    for index, (formats, expected) in enumerate(cases):
        job = make_job(source, tmp_path, job_dir=tmp_path / f"job-{index}")

        result = run_targets(
            job,
            targets=[pair.target],
            transcriber=FakeTranscriber(),
            translator_for=lambda target: FakeTranslator(),
            runner=FakeMediaRunner(),
            deliverables=Deliverables(tmp_path / f"deliverables-{index}", formats),
        )

        assert tuple(path.name for path in result.deliverables) == expected
        assert tuple(path.name for path in result.targets[0].deliverables) == expected


def test_the_stages_run_in_order_and_transcribing_happens_twice(
    source: Path, tmp_path: Path
) -> None:
    transcriber = FakeTranscriber()
    stages: list[str] = []
    run_job(
        make_job(source, tmp_path),
        transcriber=transcriber,
        translator=FakeTranslator(),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        on_stage=lambda stage, status: stages.append(stage),
    )
    assert stages == [
        "probe",
        "extract",
        "transcribe",
        "glossary",
        "transcribe",
        "translate",
        "fit",
        "write",
    ]
    assert [call.pass_index for call in transcriber.calls] == [PASS_ONE, PASS_TWO]
    assert transcriber.calls[1].hotwords == ()


def test_a_second_run_on_a_complete_job_directory_skips_the_completed_stages(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)
    run(job)
    transcriber = FakeTranscriber()
    translator = FakeTranslator()
    stages: list[str] = []

    result = run_job(
        replace(job, overwrite=True),
        transcriber=transcriber,
        translator=translator,
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        on_stage=lambda stage, status: stages.append(stage),
    )

    assert stages == ["write"]
    assert transcriber.calls == []
    assert translator.requests == []
    assert result.srt_path is not None
    assert result.srt_path.is_file()


def test_a_resumed_job_with_missing_translated_artifact_reruns_only_the_tail(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)
    run(job)
    (job.job_dir / "translated.json").unlink()
    transcriber = FakeTranscriber()
    translator = FakeTranslator()
    stages: list[str] = []

    result = run_job(
        replace(job, overwrite=True),
        transcriber=transcriber,
        translator=translator,
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        on_stage=lambda stage, status: stages.append(stage),
    )

    assert stages == ["translate", "fit", "write"]
    assert transcriber.calls == []
    assert translator.requests
    assert result.srt_path is not None
    assert result.srt_path.is_file()


def test_a_corrupt_segments_artifact_reruns_recognition_and_builds_new_segments(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)
    run(job)
    (job.job_dir / SEGMENTS_FILENAME).write_text("{not json", encoding="utf-8")
    transcriber = FakeTranscriber()
    translator = FakeTranslator()
    stages: list[str] = []

    result = run_job(
        replace(job, overwrite=True),
        transcriber=transcriber,
        translator=translator,
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        on_stage=lambda stage, status: stages.append(stage),
    )

    assert [call.pass_index for call in transcriber.calls] == [PASS_ONE, PASS_TWO]
    assert stages == ["transcribe", "glossary", "transcribe", "translate", "fit", "write"]
    assert translator.requests
    assert result.srt_path is not None


def test_a_non_utf8_working_artifact_reruns_its_stage(source: Path, tmp_path: Path) -> None:
    cases: list[tuple[str, list[str]]] = [
        (
            "segments.json",
            ["transcribe", "glossary", "transcribe", "translate", "fit", "write"],
        ),
        ("translated.json", ["translate", "fit", "write"]),
        ("cues.json", ["fit", "write"]),
        (
            "probe.json",
            [
                "probe",
                "extract",
                "transcribe",
                "glossary",
                "transcribe",
                "translate",
                "fit",
                "write",
            ],
        ),
        (
            "job.json",
            [
                "probe",
                "extract",
                "transcribe",
                "glossary",
                "transcribe",
                "translate",
                "fit",
                "write",
            ],
        ),
    ]
    for index, (artifact, expected_stages) in enumerate(cases):
        job = make_job(source, tmp_path, job_dir=tmp_path / f"job-{index}")
        for deliverable in source.parent.glob("input.en.*"):
            deliverable.unlink()
        run(job)
        (job.job_dir / artifact).write_bytes(b"\xff\xfe\x00 not utf-8")
        transcriber = FakeTranscriber()
        translator = FakeTranslator()
        stages: list[str] = []

        result = run_job(
            replace(job, overwrite=True),
            transcriber=transcriber,
            translator=translator,
            pair=load_pair("ko", "en"),
            runner=FakeMediaRunner(),
            on_stage=stage_recorder(stages),
        )

        assert stages == expected_stages
        if "transcribe" in expected_stages:
            assert [call.pass_index for call in transcriber.calls] == [PASS_ONE, PASS_TWO]
        else:
            assert transcriber.calls == []
        if "translate" in expected_stages:
            assert translator.requests
        assert result.srt_path is not None
        assert result.srt_path.is_file()


def test_a_replaced_input_file_invalidates_the_job_directory_artifacts(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)
    run(job)
    original = source.stat()
    content = source.read_bytes()
    # Same size and modification time, different content: only a content identity
    # catches a replacement that leaves the directory entry looking unchanged.
    source.write_bytes(content[:-1] + bytes([content[-1] ^ 0xFF]))
    os.utime(source, ns=(original.st_atime_ns, original.st_mtime_ns))
    transcriber = FakeTranscriber()
    translator = FakeTranslator()
    stages: list[str] = []

    result = run_job(
        replace(job, overwrite=True),
        transcriber=transcriber,
        translator=translator,
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        on_stage=lambda stage, status: stages.append(stage),
    )

    assert stages == [
        "probe",
        "extract",
        "transcribe",
        "glossary",
        "transcribe",
        "translate",
        "fit",
        "write",
    ]
    assert [call.pass_index for call in transcriber.calls] == [PASS_ONE, PASS_TWO]
    assert translator.requests
    assert result.srt_path is not None


def test_a_failed_recognition_after_a_snapshot_change_retranscribes_on_the_next_run(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)
    run(job)

    class EmptyFirstPass(FakeTranscriber):
        def transcribe(self, *args: Any, **kwargs: Any) -> list[Segment]:
            if kwargs.get("pass_index", PASS_ONE) == PASS_ONE:
                return []
            return super().transcribe(*args, **kwargs)

    changed = replace(job, model="base", overwrite=True)
    with pytest.raises(EmptyTranscriptError):
        run_job(
            changed,
            transcriber=EmptyFirstPass(),
            translator=FakeTranslator(),
            pair=load_pair("ko", "en"),
            runner=FakeMediaRunner(),
        )

    transcriber = FakeTranscriber()
    stages: list[str] = []
    result = run_job(
        changed,
        transcriber=transcriber,
        translator=FakeTranslator(),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        on_stage=lambda stage, status: stages.append(stage),
    )

    assert stages == ["transcribe", "glossary", "transcribe", "translate", "fit", "write"]
    assert [call.pass_index for call in transcriber.calls] == [PASS_ONE, PASS_TWO]
    assert result.srt_path is not None and result.srt_path.is_file()


def test_a_malformed_or_non_utf8_working_glossary_is_rebuilt_with_the_error_in_the_warning(
    source: Path, tmp_path: Path
) -> None:
    cases: list[tuple[bytes, str]] = [
        (b"only one column\n", "line 1"),
        (b"term\trender\tnote\n\xff\xfe\tx\ty\n", "utf-8"),
    ]
    for index, (payload, detail) in enumerate(cases):
        job = make_job(source, tmp_path, job_dir=tmp_path / f"job-{index}")
        for deliverable in source.parent.glob("input.en.*"):
            deliverable.unlink()
        run(job)
        glossary_path = job.job_dir / GLOSSARY_FILENAME
        glossary_path.write_bytes(payload)
        stages: list[str] = []

        result = run_job(
            replace(job, overwrite=True),
            transcriber=FakeTranscriber(),
            translator=FakeTranslator(),
            nominator=FakeNominator((NominatedTerm("무슨", "what"),)),
            pair=load_pair("ko", "en"),
            runner=FakeMediaRunner(),
            on_stage=stage_recorder(stages),
        )

        assert stages == ["transcribe", "glossary", "transcribe", "translate", "fit", "write"]
        assert load_glossary(glossary_path).entries == (GlossaryEntry("무슨", "what", ""),)
        warning = read_json(result.qa_path)["glossary_warning"]
        assert "glossary.tsv" in warning
        assert detail in warning
        assert result.srt_path is not None and result.srt_path.is_file()


def test_editing_the_working_glossary_reruns_translate_and_fit(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)
    run(job)
    glossary_path = job.job_dir / GLOSSARY_FILENAME
    with glossary_path.open("a", encoding="utf-8") as stream:
        stream.write("일찍\tearly\tterm\n")
    transcriber = FakeTranscriber()
    translator = FakeTranslator()
    stages: list[str] = []

    result = run_job(
        replace(job, overwrite=True),
        transcriber=transcriber,
        translator=translator,
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        on_stage=lambda stage, status: stages.append(stage),
    )

    assert stages == ["translate", "fit", "write"]
    assert transcriber.calls == []
    assert translator.requests
    # The row occurs in the first line's text, so it reaches that line's chunk prompt.
    assert ("일찍", "early") in translator.requests[0].glossary
    assert result.srt_path is not None


def test_the_localization_check_is_asked_before_translation_and_its_flags_land_in_qa(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)
    localizer = FakeLocalizer({2: "mis-heard name"})

    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=FakeTranslator(),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        localizer=localizer,
    )

    assert len(localizer.calls) == 1
    call = localizer.calls[0]
    segments = call["segments"]
    assert isinstance(segments, tuple)
    assert [segment.id for segment in segments] == [1, 2, 3]
    # The check runs on the recognised lines, before any translation exists.
    assert call["translations"] == {}
    assert read_json(result.qa_path)["flagged"] == [
        {"id": 2, "reason": "mis-heard name", "term": "", "rendering": "", "repair": ""}
    ]
    assert result.flagged == ((2, "mis-heard name", "", "", ""),)


def test_an_unavailable_localization_check_leaves_the_run_unflagged(
    source: Path, tmp_path: Path
) -> None:
    from subsmith.pipeline.localization import LocalizationUnavailable

    job = make_job(source, tmp_path)
    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=FakeTranslator(),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        localizer=FakeLocalizer(error=LocalizationUnavailable("gateway down")),
    )

    assert "flagged" not in read_json(result.qa_path)
    assert result.srt_path is not None


def test_a_line_whose_audio_fits_another_language_is_redecoded_before_translation(
    source: Path, tmp_path: Path
) -> None:
    from subsmith.pipeline.audit import LanguageFinding

    job = make_job(source, tmp_path)
    segment = GOLDEN_SEGMENTS[2]
    finding = LanguageFinding(
        line_id=segment.id,
        language="ja",
        text="今日来てくださって",
        words=(Word(text="今日来てくださって", start_ms=segment.start_ms, end_ms=segment.end_ms),),
        margin=0.5,
    )
    translator = FakeTranslator()

    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=translator,
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        language_auditor=FakeLanguageAuditor({segment.id: finding}),
    )

    assert read_json(result.qa_path)["audit"] == [
        {
            "id": segment.id,
            "kind": "language",
            "reason": "its own audio matches ja better than the label ko",
            "fix": "redecoded",
        }
    ]
    # The replaced line is what the translator was asked to translate.
    texts = {unit.id: unit.text for request in translator.requests for unit in request.units}
    assert texts[segment.id] == "今日来てくださって"
    assert result.srt_path is not None
    assert "今日来てくださって" in result.srt_path.read_text(encoding="utf-8")


def test_the_output_reviewer_flag_is_retranslated_and_recorded_in_qa(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)
    translator = FakeTranslator(dict(GOLDEN_TRANSLATIONS))
    reviewer = FakeReviewer(script=[{2: "it says the wrong thing"}, None])

    def swap_on_reask(inner: FakeTranslator) -> None:
        if len(inner.requests) == 2:
            inner.canned[2] = "Is something the matter?"

    translator.on_request = swap_on_reask
    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=translator,
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        reviewer=reviewer,
    )

    assert len(reviewer.calls) == 2
    recheck_lines = reviewer.calls[1]["lines"]
    assert isinstance(recheck_lines, tuple)
    assert [line.text for line in recheck_lines] == [
        "You really came early today.",
        "Is something the matter?",
        "I just could not sleep.",
    ]
    recheck_call = reviewer.calls[1]
    assert recheck_call["target_language"] == "English"
    assert recheck_call["glossary"] == ()
    earlier = recheck_call["earlier"]
    assert earlier == EarlierFlag(2, "meaning", "it says the wrong thing")
    qa = read_json(result.qa_path)
    assert qa["audit"] == [
        {
            "id": 2,
            "kind": "meaning",
            "reason": "it says the wrong thing",
            "fix": "translated",
        }
    ]
    request = translator.requests[1]
    assert [unit.id for unit in request.units] == [2]
    assert request.feedback == "it says the wrong thing"
    assert result.srt_path is not None
    assert "Is something the matter?" in result.srt_path.read_text(encoding="utf-8")
    assert "Is something going on?" not in result.srt_path.read_text(encoding="utf-8")


def test_a_retranslation_is_rechecked_three_times_with_each_new_reason_then_left_unfixed(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)
    translator = FakeTranslator(dict(GOLDEN_TRANSLATIONS))

    def reword_each_time(inner: FakeTranslator) -> None:
        if len(inner.requests) >= 2:
            inner.canned[2] = f"Reworded {len(inner.requests) - 1}."

    translator.on_request = reword_each_time
    reviewer = FakeReviewer(
        script=[{2: "wrong"}, {2: "still wrong 1"}, {2: "still wrong 2"}, {2: "still wrong 3"}]
    )
    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=translator,
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        reviewer=reviewer,
    )

    assert len(translator.requests) == 4
    assert [request.feedback for request in translator.requests[1:]] == [
        "wrong",
        "still wrong 1",
        "still wrong 2",
    ]
    assert len(reviewer.calls) == 4
    rechecks = [call["lines"] for call in reviewer.calls[1:]]
    for lines in rechecks:
        assert isinstance(lines, tuple)
    assert [[line.text for line in lines] for lines in rechecks if isinstance(lines, tuple)] == [
        ["You really came early today.", "Reworded 1.", "I just could not sleep."],
        ["You really came early today.", "Reworded 2.", "I just could not sleep."],
        ["You really came early today.", "Reworded 3.", "I just could not sleep."],
    ]
    assert read_json(result.qa_path)["audit"] == [
        {"id": 2, "kind": "meaning", "reason": "wrong", "fix": ""}
    ]
    assert result.srt_path is not None
    assert "Reworded 3." in result.srt_path.read_text(encoding="utf-8")


def test_a_recheck_that_contradicts_the_earlier_correction_stops_for_rescue(
    source: Path, tmp_path: Path
) -> None:
    from subsmith.pipeline.localization import LineFlag
    from subsmith.pipeline.rescue import RescueAction

    job = make_job(source, tmp_path)
    translator = FakeTranslator(dict(GOLDEN_TRANSLATIONS))

    def reword_once(inner: FakeTranslator) -> None:
        if len(inner.requests) == 2:
            inner.canned[2] = "Hello, I'm Tzuyu from TWICE."

    translator.on_request = reword_once
    reviewer = FakeReviewer(
        script=[
            [
                LineFlag(
                    2,
                    "says Juri, the speaker is Tzuyu",
                    term="ツウィ",
                    rendering="Tzuyu",
                    kind="term",
                )
            ],
            [
                LineFlag(
                    2,
                    "the speaker is Jihyo",
                    term="ジヒョ",
                    rendering="Jihyo",
                    kind="term",
                )
            ],
        ]
    )
    rescue_model = FakeRescueModel([RescueAction(kind="accept", text="Rescued member name.")])
    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=translator,
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        reviewer=reviewer,
        rescue_model=rescue_model,
        rescue_tools=FakeRescueTools(),
    )

    # The contradicting recheck reason is never fed back: one retranslation only.
    assert len(translator.requests) == 2
    assert len(reviewer.calls) == 2
    assert reviewer.calls[1]["earlier"] == EarlierFlag(
        2, "term", "says Juri, the speaker is Tzuyu", term="ツウィ", rendering="Tzuyu"
    )
    # The latest candidate is what the rescue step is offered.
    assert rescue_model.requests[0].subtitle == "Hello, I'm Tzuyu from TWICE."
    assert read_json(result.qa_path)["audit"] == [
        {"id": 2, "kind": "meaning", "reason": "says Juri, the speaker is Tzuyu", "fix": "rescued"}
    ]


def test_a_contradicting_recheck_without_rescue_keeps_the_candidate_unfixed(
    source: Path, tmp_path: Path
) -> None:
    from subsmith.pipeline.localization import LineFlag

    job = make_job(source, tmp_path)
    translator = FakeTranslator(dict(GOLDEN_TRANSLATIONS))

    def reword_once(inner: FakeTranslator) -> None:
        if len(inner.requests) == 2:
            inner.canned[2] = "Hello, I'm Tzuyu from TWICE."

    translator.on_request = reword_once
    reviewer = FakeReviewer(
        script=[
            [
                LineFlag(
                    2,
                    "says Juri, the speaker is Tzuyu",
                    term="ツウィ",
                    rendering="Tzuyu",
                    kind="term",
                )
            ],
            [
                LineFlag(
                    2,
                    "the speaker is Jihyo",
                    term="ジヒョ",
                    rendering="Jihyo",
                    kind="term",
                )
            ],
        ]
    )
    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=translator,
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        reviewer=reviewer,
    )

    assert len(translator.requests) == 2
    assert read_json(result.qa_path)["audit"] == [
        {"id": 2, "kind": "meaning", "reason": "says Juri, the speaker is Tzuyu", "fix": ""}
    ]
    assert result.srt_path is not None
    assert "Hello, I'm Tzuyu from TWICE." in result.srt_path.read_text(encoding="utf-8")


def test_a_recheck_with_the_same_correction_feeds_the_new_reason_back(
    source: Path, tmp_path: Path
) -> None:
    from subsmith.pipeline.localization import LineFlag

    job = make_job(source, tmp_path)
    translator = FakeTranslator(dict(GOLDEN_TRANSLATIONS))

    def reword_each_time(inner: FakeTranslator) -> None:
        if len(inner.requests) >= 2:
            inner.canned[2] = f"Reworded {len(inner.requests) - 1}."

    translator.on_request = reword_each_time
    same = {"term": "ツウィ", "rendering": "Tzuyu", "kind": "term"}
    reviewer = FakeReviewer(
        script=[
            [LineFlag(2, "wrong", **same)],
            [LineFlag(2, "still wrong", **same)],
            None,
        ]
    )
    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=translator,
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        reviewer=reviewer,
    )

    assert len(translator.requests) == 3
    assert [request.feedback for request in translator.requests[1:]] == ["wrong", "still wrong"]
    assert len(reviewer.calls) == 3
    assert read_json(result.qa_path)["audit"] == [
        {"id": 2, "kind": "meaning", "reason": "wrong", "fix": "translated"}
    ]


def test_the_review_receives_the_glossary_rows_and_the_target_language_name(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)
    translator = FakeTranslator(dict(GOLDEN_TRANSLATIONS))

    def swap_on_reask(inner: FakeTranslator) -> None:
        if len(inner.requests) == 2:
            inner.canned[2] = "What is going on?"

    translator.on_request = swap_on_reask
    reviewer = FakeReviewer(script=[{2: "wrong"}, None])
    run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=translator,
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        nominator=FakeNominator((NominatedTerm("무슨", "what", "term"),)),
        reviewer=reviewer,
    )

    rows = (GlossaryRow("무슨", "what", "term"),)
    assert reviewer.calls[0]["glossary"] == rows
    assert reviewer.calls[0]["target_language"] == "English"
    assert reviewer.calls[1]["glossary"] == rows
    assert reviewer.calls[1]["target_language"] == "English"


def test_a_line_still_flagged_after_three_retries_is_offered_to_the_rescue_model(
    source: Path, tmp_path: Path
) -> None:
    from subsmith.pipeline.rescue import RescueAction

    job = make_job(source, tmp_path)
    translator = FakeTranslator(dict(GOLDEN_TRANSLATIONS))

    def reword_each_time(inner: FakeTranslator) -> None:
        if len(inner.requests) >= 2:
            inner.canned[2] = f"Reworded {len(inner.requests) - 1}."

    translator.on_request = reword_each_time
    reviewer = FakeReviewer(
        script=[{2: "wrong"}, {2: "still wrong 1"}, {2: "still wrong 2"}, {2: "still wrong 3"}]
    )
    rescue_model = FakeRescueModel([RescueAction(kind="accept", text="Rescued wording.")])
    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=translator,
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        reviewer=reviewer,
        rescue_model=rescue_model,
        rescue_tools=FakeRescueTools(),
    )

    assert len(rescue_model.requests) == 1
    assert rescue_model.requests[0].subtitle == "Reworded 3."
    assert read_json(result.qa_path)["audit"] == [
        {"id": 2, "kind": "meaning", "reason": "wrong", "fix": "rescued"}
    ]
    assert result.srt_path is not None
    assert "Rescued wording." in result.srt_path.read_text(encoding="utf-8")


def test_a_retranslation_that_satisfies_the_reviewer_on_the_second_try_is_accepted(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)
    translator = FakeTranslator(dict(GOLDEN_TRANSLATIONS))

    def reword_each_time(inner: FakeTranslator) -> None:
        if len(inner.requests) >= 2:
            inner.canned[2] = f"Reworded {len(inner.requests) - 1}."

    translator.on_request = reword_each_time
    reviewer = FakeReviewer(script=[{2: "wrong"}, {2: "still wrong"}, None])
    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=translator,
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        reviewer=reviewer,
    )

    assert len(translator.requests) == 3
    assert len(reviewer.calls) == 3
    assert read_json(result.qa_path)["audit"] == [
        {"id": 2, "kind": "meaning", "reason": "wrong", "fix": "translated"}
    ]
    assert result.srt_path is not None
    assert "Reworded 2." in result.srt_path.read_text(encoding="utf-8")


def test_a_reviewer_flag_the_translator_answers_the_same_way_stays_unfixed_and_recorded(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)
    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=FakeTranslator(dict(GOLDEN_TRANSLATIONS)),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        reviewer=FakeReviewer({2: "still wrong"}),
    )

    assert read_json(result.qa_path)["audit"] == [
        {"id": 2, "kind": "meaning", "reason": "still wrong", "fix": ""}
    ]
    assert result.srt_path is not None
    assert "Is something going on?" in result.srt_path.read_text(encoding="utf-8")


def test_the_rescue_model_can_accept_a_new_text_for_a_line_the_audit_left_unfixed(
    source: Path, tmp_path: Path
) -> None:
    from subsmith.pipeline.rescue import RescueAction

    job = make_job(source, tmp_path)
    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=FakeTranslator(dict(GOLDEN_TRANSLATIONS)),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        reviewer=FakeReviewer({2: "still wrong"}),
        rescue_model=FakeRescueModel(
            [
                RescueAction(kind="listen", language="ko"),
                RescueAction(kind="translate", text=GOLDEN_SEGMENTS[1].text),
                RescueAction(kind="accept", text="Is something bothering you?"),
            ]
        ),
        rescue_tools=FakeRescueTools(
            heard={GOLDEN_SEGMENTS[1].text: GOLDEN_SEGMENTS[1].text},
            translated={GOLDEN_SEGMENTS[1].text: "Is something bothering you?"},
        ),
    )

    assert read_json(result.qa_path)["audit"] == [
        {"id": 2, "kind": "meaning", "reason": "still wrong", "fix": "rescued"}
    ]
    assert result.srt_path is not None
    assert "Is something bothering you?" in result.srt_path.read_text(encoding="utf-8")


def test_the_rescue_model_that_gives_up_leaves_the_flag_unfixed(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)
    rescue_model = FakeRescueModel()
    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=FakeTranslator(dict(GOLDEN_TRANSLATIONS)),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        reviewer=FakeReviewer({2: "still wrong"}),
        rescue_model=rescue_model,
        rescue_tools=FakeRescueTools(),
    )

    assert len(rescue_model.requests) == 1
    assert read_json(result.qa_path)["audit"] == [
        {"id": 2, "kind": "meaning", "reason": "still wrong", "fix": ""}
    ]
    assert result.srt_path is not None
    assert "Is something going on?" in result.srt_path.read_text(encoding="utf-8")


def test_a_mixed_target_rescue_writes_only_the_translated_ids(source: Path, tmp_path: Path) -> None:
    from subsmith.pipeline.rescue import RescueAction

    job = make_job(source, tmp_path, source_lang="ja", target_lang="en")
    rescue_model = FakeRescueModel([RescueAction(kind="accept", text="Rescued greeting.")])
    result = run_job(
        job,
        transcriber=FakeTranscriber(MIXED_SEGMENTS),
        translator=FakeTranslator({1: "Hello, world."}),
        pair=load_pair("ja", "en"),
        runner=FakeMediaRunner(),
        labeller=FakeLabeller({1: "ja", 2: "en"}),
        localizer=FakeLocalizer({1: "mis-heard name"}),
        rescue_model=rescue_model,
        rescue_tools=FakeRescueTools(),
    )

    assert len(rescue_model.requests) == 1
    payload = read_json(job.job_dir / "translated.json")
    assert sorted(payload["translations"]) == ["1"]
    assert payload["translations"]["1"]["text"] == "Rescued greeting."
    assert read_json(result.qa_path)["audit"] == [
        {"id": 1, "kind": "meaning", "reason": "mis-heard name", "fix": "rescued"}
    ]
    assert result.srt_path is not None
    assert "Rescued greeting." in result.srt_path.read_text(encoding="utf-8")

    resumed_translator = FakeTranslator()
    stages: list[str] = []
    resumed = run_job(
        replace(job, overwrite=True),
        transcriber=FakeTranscriber(MIXED_SEGMENTS),
        translator=resumed_translator,
        pair=load_pair("ja", "en"),
        runner=FakeMediaRunner(),
        labeller=FakeLabeller({1: "ja", 2: "en"}),
        localizer=FakeLocalizer({1: "mis-heard name"}),
        rescue_model=FakeRescueModel([RescueAction(kind="accept", text="Rescued greeting.")]),
        rescue_tools=FakeRescueTools(),
        on_stage=lambda stage, status: stages.append(stage),
    )

    assert resumed_translator.requests == []
    assert stages == ["write"]
    assert resumed.srt_path is not None
    assert "Rescued greeting." in resumed.srt_path.read_text(encoding="utf-8")


def test_a_mixed_target_retranslation_writes_only_the_translated_ids(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path, source_lang="ja", target_lang="en")
    translator = FakeTranslator({1: "Hello, world."})

    def swap_on_reask(inner: FakeTranslator) -> None:
        if len(inner.requests) == 2:
            inner.canned[1] = "Good evening, world."

    translator.on_request = swap_on_reask
    result = run_job(
        job,
        transcriber=FakeTranscriber(MIXED_SEGMENTS),
        translator=translator,
        pair=load_pair("ja", "en"),
        runner=FakeMediaRunner(),
        labeller=FakeLabeller({1: "ja", 2: "en"}),
        reviewer=FakeReviewer(script=[{1: "it says the wrong thing"}, None]),
    )

    payload = read_json(job.job_dir / "translated.json")
    assert sorted(payload["translations"]) == ["1"]
    assert payload["translations"]["1"]["text"] == "Good evening, world."
    assert read_json(result.qa_path)["audit"] == [
        {"id": 1, "kind": "meaning", "reason": "it says the wrong thing", "fix": "translated"}
    ]
    assert result.srt_path is not None
    assert "Good evening, world." in result.srt_path.read_text(encoding="utf-8")

    resumed_translator = FakeTranslator()
    stages: list[str] = []
    resumed = run_job(
        replace(job, overwrite=True),
        transcriber=FakeTranscriber(MIXED_SEGMENTS),
        translator=resumed_translator,
        pair=load_pair("ja", "en"),
        runner=FakeMediaRunner(),
        labeller=FakeLabeller({1: "ja", 2: "en"}),
        on_stage=lambda stage, status: stages.append(stage),
    )

    assert resumed_translator.requests == []
    assert stages == ["write"]
    assert resumed.srt_path is not None
    assert "Good evening, world." in resumed.srt_path.read_text(encoding="utf-8")


def test_a_mixed_target_post_fit_rescue_writes_only_the_translated_ids(
    source: Path, tmp_path: Path, monkeypatch: Any
) -> None:
    from subsmith.pipeline import run as pipeline_run
    from subsmith.pipeline.cues import FitResult
    from subsmith.pipeline.cues import fit_cues as real_fit_cues
    from subsmith.pipeline.rescue import RescueAction

    job = make_job(source, tmp_path, source_lang="ja", target_lang="en")
    rescue_model = FakeRescueModel([RescueAction(kind="accept", text="Rescued greeting.")])
    fitted_once = False

    def fit_dropping_line_one(
        segments: Any, translations: Any, policy: Any, *, condenser: Any = None, glossary: Any = ()
    ) -> FitResult:
        nonlocal fitted_once
        fitted = real_fit_cues(
            segments, translations, policy, condenser=condenser, glossary=glossary
        )
        if not fitted_once:
            fitted_once = True
            # The first fit leaves the translated line under no cue, as a dropped line does.
            cues = tuple(cue for cue in fitted.cues if cue.id != 1)
            return FitResult(cues=cues, adjustments=())
        return fitted

    monkeypatch.setattr(pipeline_run, "fit_cues", fit_dropping_line_one)
    result = run_job(
        job,
        transcriber=FakeTranscriber(MIXED_SEGMENTS),
        translator=FakeTranslator({1: "Hello, world."}),
        pair=load_pair("ja", "en"),
        runner=FakeMediaRunner(),
        labeller=FakeLabeller({1: "ja", 2: "en"}),
        rescue_model=rescue_model,
        rescue_tools=FakeRescueTools(),
    )

    assert len(rescue_model.requests) == 1
    assert "reaches no subtitle cue" in rescue_model.requests[0].reason
    payload = read_json(job.job_dir / "translated.json")
    assert sorted(payload["translations"]) == ["1"]
    assert payload["translations"]["1"]["text"] == "Rescued greeting."
    assert read_json(result.qa_path)["audit"] == [
        {
            "id": 1,
            "kind": "uncovered",
            "reason": "the line at 1240-2740 ms reaches no subtitle cue",
            "fix": "rescued",
        }
    ]
    assert result.srt_path is not None
    assert "Rescued greeting." in result.srt_path.read_text(encoding="utf-8")

    resumed_translator = FakeTranslator()
    stages: list[str] = []
    resumed = run_job(
        replace(job, overwrite=True),
        transcriber=FakeTranscriber(MIXED_SEGMENTS),
        translator=resumed_translator,
        pair=load_pair("ja", "en"),
        runner=FakeMediaRunner(),
        labeller=FakeLabeller({1: "ja", 2: "en"}),
        on_stage=lambda stage, status: stages.append(stage),
    )

    assert resumed_translator.requests == []
    assert stages == ["write"]
    assert resumed.srt_path is not None
    assert "Rescued greeting." in resumed.srt_path.read_text(encoding="utf-8")


def test_without_an_auditor_or_reviewer_the_run_records_no_audit_field(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)
    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=FakeTranslator(),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
    )

    assert "audit" not in read_json(result.qa_path)
    assert result.audit == ()
    assert result.srt_path is not None


def test_changing_the_cue_policy_reruns_only_fit(source: Path, tmp_path: Path) -> None:
    job = make_job(source, tmp_path)
    pair = load_pair("ko", "en")
    run(job)
    changed = pair.target.cue.model_copy(
        update={"max_chars_per_line": pair.target.cue.max_chars_per_line - 1}
    )
    transcriber = FakeTranscriber()
    translator = FakeTranslator()
    stages: list[str] = []

    result = run_job(
        replace(job, overwrite=True),
        transcriber=transcriber,
        translator=translator,
        pair=pair,
        cue=changed,
        runner=FakeMediaRunner(),
        on_stage=lambda stage, status: stages.append(stage),
    )

    assert stages == ["fit", "write"]
    assert transcriber.calls == []
    assert translator.requests == []
    assert result.srt_path is not None


def test_a_truncated_or_duration_mismatched_audio_artifact_is_not_reused(
    source: Path, tmp_path: Path
) -> None:
    for index, wrong_duration in enumerate([False, True]):
        job = make_job(source, tmp_path, job_dir=tmp_path / f"job-{index}")
        for deliverable in source.parent.glob("input.en.*"):
            deliverable.unlink()
        run(job)
        audio_path = job.job_dir / "audio.wav"
        if wrong_duration:
            with wave.open(str(audio_path), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(16_000)
                stream.writeframes(bytes(2 * 16_000 * 5))
        else:
            payload = audio_path.read_bytes()
            audio_path.write_bytes(payload[: len(payload) // 2])
        transcriber = FakeTranscriber()
        stages: list[str] = []

        result = run_job(
            replace(job, overwrite=True),
            transcriber=transcriber,
            translator=FakeTranslator(),
            pair=load_pair("ko", "en"),
            runner=FakeMediaRunner(),
            on_stage=stage_recorder(stages),
        )

        assert stages == [
            "probe",
            "extract",
            "transcribe",
            "glossary",
            "transcribe",
            "translate",
            "fit",
            "write",
        ]
        assert [call.pass_index for call in transcriber.calls] == [PASS_ONE, PASS_TWO]
        assert result.srt_path is not None


def test_a_resumed_job_whose_probe_record_has_no_audio_duration_reruns_ingest(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)
    run(job)
    probe_path = job.job_dir / "probe.json"
    stored = read_json(probe_path)
    stored["audio_duration_ms"] = None
    probe_path.write_text(json.dumps(stored), encoding="utf-8")
    transcriber = FakeTranscriber()
    stages: list[str] = []

    run_job(
        replace(job, overwrite=True),
        transcriber=transcriber,
        translator=FakeTranslator(),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        on_stage=lambda stage, status: stages.append(stage),
    )

    assert stages[:2] == ["probe", "extract"]
    assert [call.pass_index for call in transcriber.calls] == [PASS_ONE, PASS_TWO]


def test_a_resumed_run_keeps_the_glossary_warning_in_qa_json(source: Path, tmp_path: Path) -> None:
    job = make_job(source, tmp_path)
    run(job, nominator=FakeNominator(error="glossary endpoint unreachable"))
    first_qa = read_json(job.job_dir / "qa.json")
    assert first_qa["glossary_warning"] == "glossary endpoint unreachable"

    result, stages = run(replace(job, overwrite=True))

    assert stages == ["write"]
    assert read_json(result.qa_path)["glossary_warning"] == "glossary endpoint unreachable"


# --- the on-screen stage inside a job -------------------------------------------------


def onscreen_stage(engine: FakeEngine | None = None) -> OnscreenStage:
    return OnscreenStage(
        engine=EngineName.LOCAL,
        ocr=engine if engine is not None else FakeEngine(),
        frames=FakeFrameSource(),
    )


def test_a_job_reads_the_picture_and_puts_the_qa_block_in_the_report(
    source: Path, tmp_path: Path
) -> None:
    engine = FakeEngine({2000: (fragment("구독과 좋아요"),)}, provider="cuda")

    result, stages = run(make_job(source, tmp_path), onscreen=onscreen_stage(engine))

    block = read_json(result.qa_path)["onscreen"]
    assert block["engine"] == "local"
    assert block["provider"] == "cuda"
    assert block["cards"] == 1
    assert block["notes"] == []
    assert (result.job.job_dir / "onscreen.json").is_file()
    assert stages.index("transcribe") < stages.index("onscreen") < stages.index("fit")
    assert stages.index("transcribe") < stages.index("translate") < stages.index("fit")


def test_an_attribution_card_is_named_in_the_report_and_kept_out_of_translation(
    source: Path, tmp_path: Path
) -> None:
    engine = FakeEngine(
        {
            3000: (fragment("구독과 좋아요"),),
            4000: (fragment("출처: MBC 뉴스"),),
        }
    )

    result, _ = run(make_job(source, tmp_path), onscreen=onscreen_stage(engine))

    assert result.onscreen is not None
    cards = result.onscreen.cards
    assert {card.text: card.kind for card in cards} == {
        "구독과 좋아요": "graphic",
        "출처: MBC 뉴스": "attribution",
    }
    assert [card.text for card in translated_cards(cards)] == ["구독과 좋아요"]
    assert read_json(result.qa_path)["onscreen"]["attribution"] == ["출처: MBC 뉴스"]


def test_a_job_refuses_the_vision_engine_before_it_makes_a_job_directory(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)
    # A stage built by another caller: the job refuses it rather than trusting the caller.
    stage = SimpleNamespace(engine="llm", ocr=FakeEngine(), frames=FakeFrameSource())

    with pytest.raises(OnscreenError, match="not in this build"):
        run_job(
            job,
            transcriber=FakeTranscriber(),
            translator=FakeTranslator(),
            pair=load_pair("ko", "en"),
            runner=FakeMediaRunner(),
            onscreen=stage,  # type: ignore[arg-type]
        )

    assert not job.job_dir.exists()


def test_a_job_given_no_stage_writes_neither_the_file_nor_the_block(
    source: Path, tmp_path: Path
) -> None:
    result, stages = run(make_job(source, tmp_path))

    assert result.srt_path is not None
    assert result.srt_path.is_file()
    assert not (result.job.job_dir / "onscreen.json").exists()
    assert "onscreen" not in read_json(result.qa_path)
    assert "onscreen" not in stages


def test_a_job_whose_input_has_no_picture_still_writes_its_subtitle(
    source: Path, tmp_path: Path
) -> None:
    result, _ = run(
        make_job(source, tmp_path),
        onscreen=onscreen_stage(),
        media=FakeMediaRunner(video=False),
    )

    assert result.srt_path is not None
    assert result.srt_path.is_file()
    block = read_json(result.qa_path)["onscreen"]
    assert block["frames_sampled"] == 0
    assert block["cards"] == 0
    assert any("no video stream" in note for note in block["notes"])
    assert read_json(result.job.job_dir / "onscreen.json") == []


def test_a_job_whose_picture_ends_before_the_container_still_writes_its_subtitle(
    source: Path, tmp_path: Path
) -> None:
    stage = OnscreenStage(
        engine=EngineName.LOCAL,
        ocr=FakeEngine({0: (fragment("구독과 좋아요"),)}),
        frames=FakeFrameSource(fail_on=(3000,)),
    )

    result, _ = run(
        make_job(source, tmp_path),
        onscreen=stage,
        media=FakeMediaRunner(duration="3.050000"),
    )

    assert result.srt_path is not None
    assert result.srt_path.is_file()
    block = read_json(result.qa_path)["onscreen"]
    assert block["frames_sampled"] == 4
    assert block["cards"] == 1
    assert any("3000 ms" in note for note in block["notes"])


def test_the_job_description_is_snapshotted_into_the_job_directory(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)
    run(job)
    snapshot = read_json(job.job_dir / "job.json")
    expected = job.to_dict()
    expected.pop("overwrite", None)
    assert snapshot == expected
    assert "overwrite" not in snapshot


def test_probe_json_records_the_device_and_model_that_ran(source: Path, tmp_path: Path) -> None:
    result, _ = run(make_job(source, tmp_path))
    probe = read_json(result.job.job_dir / "probe.json")
    assert probe["device"] == "cpu"
    assert probe["model"] == "fake-whisper"
    assert probe["audio_start_time_ms"] == 400


def test_probe_json_names_the_device_that_was_chosen_not_the_one_requested(
    source: Path, tmp_path: Path
) -> None:
    # The file records what ran. A job asking for `auto` on a machine without CUDA
    # must read `cpu`; `auto` in the file would be the request echoed back, not an answer.
    raw = SimpleNamespace(
        start=0.0,
        end=1.0,
        text=" hello",
        words=[SimpleNamespace(word=" hello", start=0.0, end=1.0)],
    )

    class OneSegment:
        def detect_language(self, *, audio: Any) -> tuple[str, float, list[tuple[str, float]]]:
            return "ko", 0.95, [("ko", 0.95)]

        def transcribe(self, audio: Any, **options: object) -> tuple[Any, Any]:
            return iter([raw]), SimpleNamespace(duration=1.0, language="ko")

    transcriber = FasterWhisperTranscriber(
        "tiny",
        device="auto",
        cuda_devices=0,
        model_factory=lambda *args, **kwargs: OneSegment(),
        audio_loader=lambda _path: [0.0] * 16_000,
        speech_segmenter=lambda samples: [{"start": 0, "end": len(samples)}],
    )
    result = run_job(
        make_job(source, tmp_path, device="auto"),
        transcriber=transcriber,
        translator=FakeTranslator(),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        labeller=FakeLabeller({1: "ko"}),
    )
    probe = read_json(result.job.job_dir / "probe.json")
    assert (probe["device"], probe["model"]) == ("cpu", "tiny")


# --- The second pass and the glossary -------------------------------------------------


class GlossaryPeeker:
    """Wraps `FakeTranscriber` and reads `glossary.tsv` as each pass is called."""

    def __init__(self, path: Path, inner: FakeTranscriber) -> None:
        self.path = path
        self.inner = inner
        self.seen: list[str | None] = []

    @property
    def device(self) -> str:
        return self.inner.device

    @property
    def model(self) -> str:
        return self.inner.model

    def transcribe(
        self,
        audio_path: Path,
        *,
        hotwords: Sequence[str] = (),
        window_hotwords: Any = None,
        pass_index: int = PASS_ONE,
        on_progress: Any = None,
        on_phase: Any = None,
    ) -> list[Segment]:
        self.seen.append(self.path.read_text(encoding="utf-8-sig") if self.path.is_file() else None)
        return self.inner.transcribe(
            audio_path,
            hotwords=hotwords,
            pass_index=pass_index,
            on_progress=on_progress,
            on_phase=on_phase,
        )


def test_glossary_tsv_is_written_after_pass_one_with_a_header(source: Path, tmp_path: Path) -> None:
    job = make_job(source, tmp_path)
    peeker = GlossaryPeeker(job.job_dir / GLOSSARY_FILENAME, FakeTranscriber())
    run_job(
        job,
        transcriber=peeker,
        translator=FakeTranslator(),
        nominator=FakeNominator((NominatedTerm("일찍", "early", "term"),)),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
    )

    assert peeker.seen[0] is None
    second = peeker.seen[1]
    assert second is not None
    lines = second.splitlines()
    assert lines[0] == "source_term\ttarget_term\tnote"
    assert lines[1] == "일찍\tearly\tterm"


class WindowHintPeeker:
    """Wraps `FakeTranscriber` and keeps the `window_hotwords` callback pass two got."""

    def __init__(self, inner: FakeTranscriber) -> None:
        self.inner = inner
        self.callbacks: list[Any] = []

    @property
    def device(self) -> str:
        return self.inner.device

    @property
    def model(self) -> str:
        return self.inner.model

    def transcribe(
        self,
        audio_path: Path,
        *,
        hotwords: Sequence[str] = (),
        window_hotwords: Any = None,
        pass_index: int = PASS_ONE,
        on_progress: Any = None,
        on_phase: Any = None,
    ) -> list[Segment]:
        if pass_index == PASS_TWO:
            self.callbacks.append(window_hotwords)
        return self.inner.transcribe(
            audio_path,
            hotwords=hotwords,
            pass_index=pass_index,
            on_progress=on_progress,
            on_phase=on_phase,
        )


def test_pass_two_is_handed_a_per_window_hotword_callback_from_the_merged_glossary(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path, context="TWICE is the group")
    peeker = WindowHintPeeker(FakeTranscriber())
    nominator = FakeNominator(
        (
            NominatedTerm("일찍", "early", "term", lines=(1,)),
            NominatedTerm("TWICE", "", "term", lines=()),
        )
    )

    run_job(
        job,
        transcriber=peeker,
        translator=FakeTranslator(),
        nominator=nominator,
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
    )

    assert len(peeker.callbacks) == 1
    callback = peeker.callbacks[0]
    assert callback is not None
    # The term placed on line 1 hints the window holding line 1; the context-only term
    # is a hint in every window.
    assert tuple(callback(0, 6000)) == ("일찍", "early", "TWICE")
    assert tuple(callback(6000, 9000)) == ("TWICE",)


def test_an_existing_glossary_in_the_job_directory_is_loaded_and_extended(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)
    job.job_dir.mkdir(parents=True, exist_ok=True)
    write_glossary(
        job.job_dir / GLOSSARY_FILENAME,
        Glossary(entries=(GlossaryEntry("일찍", "early", "kept"),)),
    )
    nominator = FakeNominator((NominatedTerm("일찍", "at once"), NominatedTerm("무슨", "what")))

    result, _ = run(job, nominator=nominator)

    assert load_glossary(result.job.job_dir / GLOSSARY_FILENAME).entries == (
        GlossaryEntry("일찍", "early", "kept"),
        GlossaryEntry("무슨", "what", ""),
    )


def test_the_glossary_gets_the_nominated_terms(source: Path, tmp_path: Path) -> None:
    nominator = FakeNominator((NominatedTerm("일찍", "early", "term"),))
    result, _ = run(make_job(source, tmp_path), nominator=nominator)
    glossary = load_glossary(result.job.job_dir / "glossary.tsv")
    assert glossary.entries == (GlossaryEntry("일찍", "early", "term"),)
    assert read_json(result.qa_path)["glossary_warning"] == ""


def test_the_glossary_reaches_the_translator_and_the_qa_audit(source: Path, tmp_path: Path) -> None:
    nominator = FakeNominator((NominatedTerm("일찍", "early", "term"),))
    translator = FakeTranslator()
    result, _ = run(make_job(source, tmp_path), translator=translator, nominator=nominator)
    assert translator.requests[0].glossary == (("일찍", "early"),)
    assert read_json(result.qa_path)["glossary_warnings"] == ["cue 1: 일찍 should read early"]


def test_a_nominator_failure_leaves_the_job_green_and_notes_it(
    source: Path, tmp_path: Path
) -> None:
    result, _ = run(
        make_job(source, tmp_path), nominator=FakeNominator(error="the endpoint refused")
    )
    assert result.srt_path is not None
    assert result.srt_path.is_file()
    body = (result.job.job_dir / "glossary.tsv").read_text(encoding="utf-8-sig")
    assert body == "source_term\ttarget_term\tnote\n"
    assert read_json(result.qa_path)["glossary_warning"] == "the endpoint refused"


def test_deleting_the_glossary_and_rerunning_produces_a_valid_job(
    source: Path, tmp_path: Path
) -> None:
    terms = (NominatedTerm("일찍", "early"),)
    first, _ = run(make_job(source, tmp_path), nominator=FakeNominator(terms))
    glossary_path = first.job.job_dir / GLOSSARY_FILENAME
    assert glossary_path.is_file()
    glossary_path.unlink()

    second, _ = run(make_job(source, tmp_path, overwrite=True), nominator=FakeNominator(terms))

    for name in JOB_FILES:
        assert (second.job.job_dir / name).is_file(), name
    assert second.srt_path is not None
    assert second.srt_path.is_file()
    assert load_glossary(glossary_path).entries == (GlossaryEntry("일찍", "early"),)


def test_a_pass_two_disagreement_keeps_the_pass_two_spelling() -> None:
    second = tuple(replace(segment, pass_index=2) for segment in GOLDEN_SEGMENTS_PASS_TWO)
    merged, disagreements = merge_passes(GOLDEN_SEGMENTS, second)
    assert "일이" in merged[1].text
    assert merged[1].pass_index == 2
    assert merged[0].text == GOLDEN_SEGMENTS[0].text
    assert disagreements == (2,)


def test_pass_two_spells_one_glossary_name_the_same_way_in_every_segment(
    source: Path, tmp_path: Path
) -> None:
    # The glossary pass is there so one name reads one way everywhere. Pass one
    # hears it two ways; pass two, given the term as a hotword, writes it the same in both
    # segments, and the merged transcript carries no trace of either mishearing.
    job = make_job(source, tmp_path)
    job.job_dir.mkdir(parents=True, exist_ok=True)
    write_glossary(
        job.job_dir / GLOSSARY_FILENAME, Glossary((GlossaryEntry("민준", "Minjun", "name"),))
    )
    misheard = (
        replace(GOLDEN_SEGMENTS[0], text="민중아, 오늘은 진짜 일찍 왔네요."),
        replace(GOLDEN_SEGMENTS[1], text="민쥰이 무슨 일 있어서 그래요?"),
        GOLDEN_SEGMENTS[2],
    )
    corrected = (
        replace(misheard[0], text="민준아, 오늘은 진짜 일찍 왔네요."),
        replace(misheard[1], text="민준이가 무슨 일 있어서 그래요?"),
        misheard[2],
    )
    transcriber = FakeTranscriber(misheard, segments_pass_two=corrected)

    result = run_job(
        job,
        transcriber=transcriber,
        translator=FakeTranslator(),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
    )

    spoken = [segment.text for segment in result.segments]
    assert [text.count("민준") for text in spoken] == [1, 1, 0]
    assert not any("민중" in text or "민쥰" in text for text in spoken)
    assert [segment.pass_index for segment in result.segments] == [PASS_TWO, PASS_TWO, PASS_ONE]
    assert transcriber.calls[1].hotwords == ("민준",)


def test_a_pass_two_with_a_different_segment_count_is_not_merged_word_by_word() -> None:
    merged, disagreements = merge_passes(GOLDEN_SEGMENTS, GOLDEN_SEGMENTS[:1])
    assert merged == GOLDEN_SEGMENTS
    assert disagreements == ()


def test_a_pass_two_with_the_same_count_but_different_spans_is_paired_by_overlap() -> None:
    # Two passes cut lines at slightly different times. The lines are paired by greatest
    # time overlap, not by index, so one line's language label never attaches to another
    # line's text; an unchanged line keeps pass one's text and is not a disagreement.
    shifted = (
        *GOLDEN_SEGMENTS[:-1],
        replace(GOLDEN_SEGMENTS[-1], end_ms=GOLDEN_SEGMENTS[-1].end_ms + 20),
    )
    assert len(shifted) == len(GOLDEN_SEGMENTS)
    merged, disagreements = merge_passes(GOLDEN_SEGMENTS, shifted)
    assert merged == GOLDEN_SEGMENTS
    assert disagreements == ()


def test_a_hint_echo_or_a_wrong_script_pass_two_line_is_not_taken() -> None:
    first = replace(GOLDEN_SEGMENTS[0], text="今日は本当に早く来ましたね。")
    echo = replace(first, text="TWICE ONCE 今日は本当に早く来ましたね。")
    merged, disagreements = merge_passes((first,), (echo,), hotwords=("TWICE", "ONCE"))
    assert merged[0].text == first.text
    assert disagreements == ()

    latin = replace(first, text="Today I really came early.")
    merged, disagreements = merge_passes((first,), (latin,))
    assert merged[0].text == first.text
    assert disagreements == ()


def test_a_pass_two_line_with_no_overlapping_segment_keeps_pass_one() -> None:
    far = replace(GOLDEN_SEGMENTS[0], id=99, start_ms=30_000, end_ms=31_000, words=())
    merged, disagreements = merge_passes(GOLDEN_SEGMENTS[:1], (far,))
    assert merged == GOLDEN_SEGMENTS[:1]
    assert disagreements == ()


# --- Offset and output ----------------------------------------------------------------


def test_the_srt_carries_the_container_offset_and_the_cues_do_not(
    source: Path, tmp_path: Path
) -> None:
    result, _ = run(make_job(source, tmp_path))
    cues = read_json(result.job.job_dir / "cues.json")
    assert cues["cues"][0]["start_ms"] == 1240
    assert result.srt_path is not None
    assert "00:00:01,640 --> " in result.srt_path.read_text(encoding="utf-8")


def test_qa_reports_no_overlap_and_the_model_that_ran(source: Path, tmp_path: Path) -> None:
    result, _ = run(make_job(source, tmp_path))
    qa = read_json(result.qa_path)
    assert qa["overlap_count"] == 0
    assert qa["cue_count"] == 3
    assert qa["device"] == "cpu"
    assert qa["model"] == "fake-whisper"


def test_an_existing_srt_is_not_replaced_without_the_flag(source: Path, tmp_path: Path) -> None:
    run(make_job(source, tmp_path))
    with pytest.raises(SrtExistsError):
        run(make_job(source, tmp_path))


def test_the_overwrite_flag_preserves_the_previous_file_as_bak(
    source: Path, tmp_path: Path
) -> None:
    run(make_job(source, tmp_path))
    result, _ = run(make_job(source, tmp_path, overwrite=True))
    assert Path(f"{result.srt_path}.bak").is_file()


# --- the cue numbers the fit stage uses -----------------------------------------------


def test_the_fit_stage_reads_the_cue_numbers_from_the_settings_object(
    source: Path, tmp_path: Path
) -> None:
    """The four numbers a run fits against come from settings, not from a module constant."""
    settings_path = tmp_path / "settings.toml"
    settings_path.write_text(
        '[translate]\nbase_url = "https://x.test/v1"\nmodel = "m"\n\n'
        "[language.en.cue]\nmin_duration_ms = 2000\nmax_duration_ms = 2500\n",
        encoding="utf-8",
    )
    settings = load_settings(settings_path)

    result, _ = run(make_job(source, tmp_path), cue=settings.cue_for("en"))

    durations = [cue.duration_ms for cue in result.fit.cues]
    assert durations, "the fixture must produce cues"
    assert all(2000 <= duration <= 2500 for duration in durations), durations


def test_a_resumed_japanese_job_refits_when_the_settings_change_only_the_clause_marks(
    source: Path, tmp_path: Path
) -> None:
    """The marks are part of the cue policy a resumed run fits against, so changing
    only them reruns fit instead of delivering the split the old marks made."""
    base = '[translate]\nbase_url = "https://x.test/v1"\nmodel = "m"\n'
    first_settings = tmp_path / "first.toml"
    first_settings.write_text(base, encoding="utf-8")
    second_settings = tmp_path / "second.toml"
    second_settings.write_text(
        base + '\n[language.ja.cue]\nclause_marks = [","]\n', encoding="utf-8"
    )
    text = "今日はとても良い天気ですね。それでは一緒に公園へ行きましょう。"
    segments = (
        Segment(
            id=1,
            start_ms=0,
            end_ms=7800,
            text=text,
            words=(
                Word(text="今日は", start_ms=0, end_ms=400),
                Word(text="とても", start_ms=420, end_ms=800),
                Word(text="良い", start_ms=820, end_ms=1200),
                Word(text="天気", start_ms=1220, end_ms=1600),
                Word(text="ですね", start_ms=1620, end_ms=2000),
                Word(text="それでは", start_ms=2420, end_ms=4000),
                Word(text="一緒に", start_ms=4020, end_ms=4800),
                Word(text="公園へ", start_ms=4820, end_ms=5800),
                Word(text="行き", start_ms=5820, end_ms=7000),
                Word(text="ましょう", start_ms=7020, end_ms=7800),
            ),
            language="ja",
        ),
    )
    job = make_job(source, tmp_path, source_lang="ja", target_lang="ja", overwrite=True)
    first, first_stages = run(
        job,
        segments=segments,
        pair=load_pair("ja", "ja"),
        cue=load_settings(first_settings).cue_for("ja"),
    )
    assert first.srt_path is not None
    first_srt = first.srt_path.read_text(encoding="utf-8")
    second, second_stages = run(
        job,
        segments=segments,
        pair=load_pair("ja", "ja"),
        cue=load_settings(second_settings).cue_for("ja"),
    )

    assert "fit" in first_stages
    assert len(first.fit.cues) == 2
    assert second_stages == ["fit", "write"]
    assert len(second.fit.cues) == 1
    assert second.srt_path is not None
    assert second.srt_path.read_text(encoding="utf-8") != first_srt


def test_the_cue_policy_a_job_uses_is_the_target_s(source: Path, tmp_path: Path) -> None:
    """Source and target disagree, and the output language's numbers are the ones applied."""
    shipped = load_pair("ko", "en")
    pair = LanguagePair(
        source=shipped.source.model_copy(
            update={
                "cue": CueSettings(
                    max_chars_per_line=42,
                    max_cps=21.0,
                    min_duration_ms=3000,
                    max_duration_ms=7000,
                )
            }
        ),
        target=shipped.target.model_copy(
            update={
                "cue": CueSettings(
                    max_chars_per_line=42,
                    max_cps=21.0,
                    min_duration_ms=2000,
                    max_duration_ms=2500,
                )
            }
        ),
    )

    result, _ = run(make_job(source, tmp_path), pair=pair)

    durations = [cue.duration_ms for cue in result.fit.cues]
    assert durations, "the fixture must produce cues"
    assert all(2000 <= duration <= 2500 for duration in durations), durations


def test_a_job_with_several_targets_transcribes_once_and_writes_a_set_per_target(
    source: Path, tmp_path: Path
) -> None:
    """One recognition pass feeds both targets; each keeps its own cues and filenames."""
    shipped = load_pair("ko", "en")
    german = shipped.target.model_copy(
        update={
            "tag": Tag("de"),
            "name": "German",
            "cue": CueSettings(
                max_chars_per_line=42,
                max_cps=21.0,
                min_duration_ms=2000,
                max_duration_ms=2500,
            ),
        }
    )
    transcriber = FakeTranscriber()
    translators: dict[str, FakeTranslator] = {}

    def translator_for(target: LanguageProfile) -> FakeTranslator:
        tag = str(target.tag)
        translators[tag] = FakeTranslator()
        return translators[tag]

    stages: list[str] = []
    result = run_targets(
        make_job(source, tmp_path),
        targets=[shipped.target, german],
        transcriber=transcriber,
        translator_for=translator_for,
        runner=FakeMediaRunner(),
        on_stage=lambda stage, status: stages.append(stage),
    )

    assert [call.pass_index for call in transcriber.calls] == [PASS_ONE, PASS_TWO]
    assert stages.count("transcribe") == 2
    assert stages.count("translate") == 2
    assert stages.count("fit") == 2
    assert stages.count("write") == 2
    assert set(translators) == {"en", "de"}
    for tag, translator in translators.items():
        assert translator.requests, tag
        assert all(request.target_lang == tag for request in translator.requests)
    assert result.deliverables == (
        tmp_path / "input.en.srt",
        tmp_path / "input.en.ass",
        tmp_path / "input.de.srt",
        tmp_path / "input.de.ass",
    )
    for path in result.deliverables:
        assert path.is_file(), path
    english_cues = result.targets[0].fit.cues
    german_cues = result.targets[1].fit.cues
    assert german_cues
    assert all(2000 <= cue.duration_ms <= 2500 for cue in german_cues)
    assert any(not (2000 <= cue.duration_ms <= 2500) for cue in english_cues)


def test_a_same_language_target_writes_the_recognised_text_without_translating_or_nominating(
    source: Path, tmp_path: Path
) -> None:
    shipped = load_pair("ko", "ko")
    cue = CueSettings(
        max_chars_per_line=42,
        max_cps=21.0,
        min_duration_ms=2000,
        max_duration_ms=2500,
    )
    pair = LanguagePair(
        source=shipped.source,
        target=shipped.target.model_copy(update={"cue": cue}),
    )
    job = make_job(source, tmp_path, source_lang="ko", target_lang="ko")
    translator = FakeTranslator()
    nominator = FakeNominator((NominatedTerm("일찍", "early"),))
    stages: list[str] = []

    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=translator,
        nominator=nominator,
        pair=pair,
        runner=FakeMediaRunner(),
        on_stage=lambda stage, status: stages.append(stage),
    )

    assert translator.requests == []
    assert nominator.calls == []
    assert result.translation.calls == 0
    assert "translate" not in stages
    assert not (job.job_dir / "translated.json").exists()
    assert result.srt_path is not None
    assert result.srt_path == source.parent / "input.ko.srt"
    assert result.srt_path.is_file()
    body = result.srt_path.read_text(encoding="utf-8")
    assert "오늘은 진짜 일찍 왔네요." in body
    durations = [cue.duration_ms for cue in result.fit.cues]
    assert durations, "the fixture must produce cues"
    assert all(2000 <= duration <= 2500 for duration in durations), durations


def test_a_japanese_source_hands_the_transcriber_ja_and_writes_the_english_srt(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path, source_lang="ja", target_lang="en")
    transcriber = FakeTranscriber(JAPANESE_SEGMENTS)
    translator = FakeTranslator()

    result = run_job(
        job,
        transcriber=transcriber,
        translator=translator,
        pair=load_pair("ja", "en"),
        runner=FakeMediaRunner(),
    )

    # Recognition decodes without a forced language; the Japanese labels route the lines
    # into the English target.
    assert [call.pass_index for call in transcriber.calls] == [PASS_ONE, PASS_TWO]
    assert [request.source_lang for request in translator.requests] == ["ja"]
    assert result.srt_path == source.parent / "input.en.srt"
    assert result.srt_path is not None and result.srt_path.is_file()


def test_a_japanese_same_language_target_writes_ja_srt_without_translation_or_nomination(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path, source_lang="ja", target_lang="ja")
    translator = FakeTranslator()
    nominator = FakeNominator((NominatedTerm("こんにちは", "hello"),))

    result = run_job(
        job,
        transcriber=FakeTranscriber(JAPANESE_SEGMENTS),
        translator=translator,
        nominator=nominator,
        pair=load_pair("ja", "ja"),
        runner=FakeMediaRunner(),
    )

    assert translator.requests == []
    assert nominator.calls == []
    assert result.translation.calls == 0
    assert not (job.job_dir / "translated.json").exists()
    assert result.srt_path == source.parent / "input.ja.srt"
    assert result.srt_path is not None and result.srt_path.is_file()
    assert "こんにちは世界" in result.srt_path.read_text(encoding="utf-8")


def test_a_same_language_target_through_run_targets_needs_no_translator(
    source: Path, tmp_path: Path
) -> None:
    korean = load_pair("ko", "ko").source
    job = make_job(source, tmp_path, source_lang="ko", target_lang="ko")
    nominator = FakeNominator((NominatedTerm("일찍", "early"),))

    def unexpected(target: LanguageProfile) -> FakeTranslator:
        raise AssertionError("a same-language target must not build a translator")

    result = run_targets(
        job,
        targets=[korean],
        transcriber=FakeTranscriber(),
        translator_for=unexpected,
        nominator=nominator,
        runner=FakeMediaRunner(),
    )

    assert nominator.calls == []
    assert result.deliverables == (tmp_path / "input.ko.srt", tmp_path / "input.ko.ass")


def test_a_mixed_job_translates_only_the_target_that_differs_from_the_source(
    source: Path, tmp_path: Path
) -> None:
    korean = load_pair("ko", "ko").source
    english = load_pair("ko", "en").target
    job = make_job(source, tmp_path, source_lang="ko", target_lang="ko")
    transcriber = FakeTranscriber()
    nominator = FakeNominator((NominatedTerm("일찍", "early", "term"),))
    translators: dict[str, FakeTranslator] = {}

    def translator_for(target: LanguageProfile) -> FakeTranslator:
        tag = str(target.tag)
        translators[tag] = FakeTranslator(GOLDEN_TRANSLATIONS)
        return translators[tag]

    stages: list[str] = []
    result = run_targets(
        job,
        targets=[korean, english],
        transcriber=transcriber,
        translator_for=translator_for,
        nominator=nominator,
        runner=FakeMediaRunner(),
        on_stage=lambda stage, status: stages.append(stage),
    )

    assert set(translators) == {"en"}
    assert translators["en"].requests
    assert all(request.target_lang == "en" for request in translators["en"].requests)
    assert len(nominator.calls) == 1
    assert [call.pass_index for call in transcriber.calls] == [PASS_ONE, PASS_TWO]
    assert stages.count("translate") == 1
    assert result.targets[0].translation.calls == 0
    assert result.targets[1].translation.calls > 0
    assert not (job.job_dir / "ko" / "translated.json").exists()
    assert (job.job_dir / "en" / "translated.json").is_file()
    korean_srt = result.targets[0].srt_path
    english_srt = result.targets[1].srt_path
    assert korean_srt == source.parent / "input.ko.srt"
    assert english_srt == source.parent / "input.en.srt"
    assert korean_srt is not None and korean_srt.is_file()
    assert english_srt is not None and english_srt.is_file()
    assert "오늘은 진짜 일찍 왔네요." in korean_srt.read_text(encoding="utf-8")
    assert "You really came early today." in english_srt.read_text(encoding="utf-8")


def test_a_same_language_run_keeps_an_existing_glossary_as_hotwords_only(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path, source_lang="ko", target_lang="ko")
    job.job_dir.mkdir(parents=True, exist_ok=True)
    entries = (
        GlossaryEntry("진짜", "진짜", "kept"),
        GlossaryEntry("일찍", "early", "kept"),
    )
    write_glossary(job.job_dir / GLOSSARY_FILENAME, Glossary(entries=entries))
    transcriber = FakeTranscriber()
    nominator = FakeNominator((NominatedTerm("무슨", "what"),))
    cue = CueSettings(
        max_chars_per_line=42,
        max_cps=8.0,
        min_duration_ms=800,
        max_duration_ms=1500,
    )

    def condense_to_shorter(text: str, cue_policy: CuePolicy) -> str | None:
        return "오늘은 일찍 왔네요." if "진짜" in text else None

    result = run_job(
        job,
        transcriber=transcriber,
        translator=FakeTranslator(),
        nominator=nominator,
        pair=load_pair("ko", "ko"),
        cue=cue,
        runner=FakeMediaRunner(),
        condenser=condense_to_shorter,
    )

    assert nominator.calls == []
    assert load_glossary(job.job_dir / GLOSSARY_FILENAME).entries == entries
    assert transcriber.calls[0].hotwords == ()
    assert transcriber.calls[1].hotwords == ("진짜", "일찍")
    assert read_json(result.qa_path)["glossary_warnings"] == []
    condensed = [item for item in result.fit.adjustments if item.kind == "condense"]
    assert [item.cue_id for item in condensed] == [result.fit.cues[0].id]
    assert result.fit.cues[0].text == "오늘은 일찍 왔네요."
    assert result.srt_path is not None and result.srt_path.is_file()


# --- no speech is a named failure -----------------------------------------------------


def test_a_silent_fixture_yields_no_segments_and_fails_by_name_before_any_output(
    source: Path, tmp_path: Path
) -> None:
    # Recognition returned nothing, so there is no segment and no cue. The job names
    # the cause and stops before it writes a file a person could mistake for a subtitle.
    job = make_job(source, tmp_path)
    with pytest.raises(EmptyTranscriptError, match=r"input\.mkv"):
        run(job, segments=())
    for name in (SEGMENTS_FILENAME, CUES_FILENAME, QA_FILENAME, "input.en.srt"):
        assert not (job.job_dir / name).exists(), name


def test_run_targets_forwards_stage_progress_with_pass_and_target(
    source: Path, tmp_path: Path
) -> None:
    pair = load_pair("ko", "en")
    seen: list[Any] = []

    run_targets(
        make_job(source, tmp_path),
        targets=[pair.target],
        transcriber=FakeTranscriber(),
        translator_for=lambda target: FakeTranslator(),
        runner=FakeMediaRunner(),
        on_progress=seen.append,
    )

    transcribe = [item for item in seen if item.stage == "transcribe"]
    assert {item.pass_index for item in transcribe} == {PASS_ONE, PASS_TWO}
    assert all((item.current, item.total) == (3, 3) for item in transcribe)
    translate = [item for item in seen if item.stage == "translate"]
    assert translate and all(item.target == "en" for item in translate)
    assert not any(item.stage == "onscreen" for item in seen)


def test_run_targets_forwards_transcribe_phases_with_their_pass_and_marks_their_samples(
    source: Path, tmp_path: Path
) -> None:
    pair = load_pair("ko", "en")
    seen: list[StageProgress] = []

    run_targets(
        make_job(source, tmp_path),
        targets=[pair.target],
        transcriber=FakeTranscriber(report_phases=True),
        translator_for=lambda target: FakeTranslator(),
        runner=FakeMediaRunner(),
        on_progress=seen.append,
    )

    announced = [
        (item.pass_index, item.phase)
        for item in seen
        if item.phase and (item.current, item.total) == (0, 0)
    ]
    assert announced == [
        (PASS_ONE, "downloading"),
        (PASS_ONE, "loading"),
        (PASS_ONE, "recognizing"),
        # The model is loaded after pass one, so the recheck pass announces only recognizing.
        (PASS_TWO, "recognizing"),
    ]
    # Every recognition sample carries the phase that was announced before it.
    samples = [item for item in seen if item.stage == "transcribe" and item.total > 0]
    assert samples and {item.phase for item in samples} == {"recognizing"}


# --- a repaired line goes back to the localizer -----------------------------------------

REPAIR_SEG = GOLDEN_SEGMENTS[1]


def repair_candidates(text: str = "무슨 일 있어요?") -> tuple[Any, ...]:
    from subsmith.pipeline.repair import RepairCandidate

    original = RepairCandidate(
        text=REPAIR_SEG.text,
        language="ko",
        start_ms=REPAIR_SEG.start_ms,
        end_ms=REPAIR_SEG.end_ms,
        words=REPAIR_SEG.words,
        origin="original",
    )
    return (
        original,
        RepairCandidate(
            text=text,
            language="ko",
            start_ms=REPAIR_SEG.start_ms,
            end_ms=REPAIR_SEG.end_ms,
            words=REPAIR_SEG.words,
            origin="back",
        ),
    )


class RecordingRepairer:
    def __init__(self, candidates: Any) -> None:
        self._candidates = candidates
        self.calls: list[dict[str, Any]] = []

    def candidates(self, segment: Any, *, hotwords: Any = (), flag: Any = None) -> Any:
        self.calls.append({"segment": segment, "hotwords": tuple(hotwords), "flag": flag})
        return self._candidates


class RecordingPicker:
    def __init__(self, choice: int) -> None:
        self.choice = choice
        self.calls: list[dict[str, Any]] = []

    def pick(self, segment: Any, candidates: Any, *, context: str = "", hotwords: Any = ()) -> Any:
        self.calls.append({"segment": segment, "candidates": tuple(candidates), "context": context})
        return self.choice


def test_a_repaired_line_goes_back_to_the_localizer_and_is_accepted_when_cleared(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)
    localizer = FakeLocalizer(script=[{2: "mis-heard name"}, None])
    repairer = RecordingRepairer(repair_candidates())
    picker = RecordingPicker(1)

    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=FakeTranslator(),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        localizer=localizer,
        picker=picker,
        repairer=repairer,
    )

    assert len(localizer.calls) == 2
    recheck_segments = localizer.calls[1]["segments"]
    assert isinstance(recheck_segments, tuple)
    assert [segment.id for segment in recheck_segments] == [2]
    assert [segment.text for segment in recheck_segments] == ["무슨 일 있어요?"]
    assert len(repairer.calls) == 1
    assert len(picker.calls) == 1
    qa = read_json(result.qa_path)
    assert qa["flagged"] == [
        {"id": 2, "reason": "mis-heard name", "term": "", "rendering": "", "repair": "back"}
    ]
    assert "audit" not in qa
    assert result.srt_path is not None
    assert "무슨 일 있어요?" in result.srt_path.read_text(encoding="utf-8")


def test_a_repair_the_localizer_keeps_flagging_is_retried_three_times_then_offered_to_rescue(
    source: Path, tmp_path: Path
) -> None:
    from subsmith.pipeline.rescue import RescueAction

    job = make_job(source, tmp_path)
    localizer = FakeLocalizer(
        script=[{2: "wrong"}, {2: "still wrong 1"}, {2: "still wrong 2"}, {2: "still wrong 3"}]
    )
    repairer = RecordingRepairer(repair_candidates())
    picker = RecordingPicker(1)
    rescue_model = FakeRescueModel([RescueAction(kind="accept", text="Rescued wording.")])

    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=FakeTranslator(),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        localizer=localizer,
        picker=picker,
        repairer=repairer,
        rescue_model=rescue_model,
        rescue_tools=FakeRescueTools(),
    )

    assert len(localizer.calls) == 4
    assert len(repairer.calls) == 3
    assert len(picker.calls) == 3
    assert len(rescue_model.requests) == 1
    assert rescue_model.requests[0].reason == "still wrong 3"
    qa = read_json(result.qa_path)
    assert qa["flagged"] == [
        {"id": 2, "reason": "wrong", "term": "", "rendering": "", "repair": "back"}
    ]
    assert qa["audit"] == [
        {"id": 2, "kind": "meaning", "reason": "still wrong 3", "fix": "rescued"}
    ]
    assert result.srt_path is not None
    assert "Rescued wording." in result.srt_path.read_text(encoding="utf-8")


def test_a_localizer_flag_the_repair_never_changes_is_offered_to_rescue(
    source: Path, tmp_path: Path
) -> None:
    from subsmith.pipeline.rescue import RescueAction

    job = make_job(source, tmp_path)
    localizer = FakeLocalizer(script=[{2: "mis-heard name"}])
    repairer = RecordingRepairer(repair_candidates())
    rescue_model = FakeRescueModel([RescueAction(kind="accept", text="Rescued wording.")])

    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=FakeTranslator(),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        localizer=localizer,
        picker=None,
        repairer=repairer,
        rescue_model=rescue_model,
        rescue_tools=FakeRescueTools(),
    )

    assert len(localizer.calls) == 1
    assert len(repairer.calls) == 1
    qa = read_json(result.qa_path)
    assert qa["flagged"] == [
        {"id": 2, "reason": "mis-heard name", "term": "", "rendering": "", "repair": ""}
    ]
    assert qa["audit"] == [
        {"id": 2, "kind": "meaning", "reason": "mis-heard name", "fix": "rescued"}
    ]
    assert result.srt_path is not None
    assert "Rescued wording." in result.srt_path.read_text(encoding="utf-8")


def test_without_a_repairer_a_localizer_flag_becomes_an_unfixed_meaning_flag_for_rescue(
    source: Path, tmp_path: Path
) -> None:
    from subsmith.pipeline.rescue import RescueAction

    job = make_job(source, tmp_path)
    localizer = FakeLocalizer({2: "mis-heard name"})
    rescue_model = FakeRescueModel([RescueAction(kind="accept", text="Rescued wording.")])

    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=FakeTranslator(),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        localizer=localizer,
        rescue_model=rescue_model,
        rescue_tools=FakeRescueTools(),
    )

    assert len(rescue_model.requests) == 1
    assert rescue_model.requests[0].reason == "mis-heard name"
    qa = read_json(result.qa_path)
    assert qa["flagged"] == [
        {"id": 2, "reason": "mis-heard name", "term": "", "rendering": "", "repair": ""}
    ]
    assert qa["audit"] == [
        {"id": 2, "kind": "meaning", "reason": "mis-heard name", "fix": "rescued"}
    ]
    assert result.srt_path is not None
    assert "Rescued wording." in result.srt_path.read_text(encoding="utf-8")


class AlternatingRepairer:
    """Answers each repair attempt with its own candidate list, recording every ask."""

    def __init__(self, rounds: Sequence[tuple[Any, ...]]) -> None:
        self._rounds = list(rounds)
        self.calls: list[dict[str, Any]] = []

    def candidates(self, segment: Any, *, hotwords: Any = (), flag: Any = None) -> Any:
        self.calls.append({"segment": segment, "hotwords": tuple(hotwords), "flag": flag})
        return self._rounds[min(len(self.calls) - 1, len(self._rounds) - 1)]


def test_a_line_still_flagged_after_three_tries_keeps_its_latest_text_and_stays_unfixed(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)
    localizer = FakeLocalizer(
        script=[{2: "wrong"}, {2: "still wrong 1"}, {2: "still wrong 2"}, {2: "still wrong 3"}]
    )
    repairer = AlternatingRepairer(
        tuple(
            repair_candidates(text) for text in ("first repair", "second repair", "latest repair")
        )
    )
    rescue_model = FakeRescueModel()

    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=FakeTranslator(),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        localizer=localizer,
        picker=RecordingPicker(1),
        repairer=repairer,
        rescue_model=rescue_model,
        rescue_tools=FakeRescueTools(),
    )

    assert len(localizer.calls) == 4
    assert len(repairer.calls) == 3
    # The unfixed meaning flag is offered to rescue with the last reason; rescue gives up.
    assert len(rescue_model.requests) == 1
    assert rescue_model.requests[0].reason == "still wrong 3"
    qa = read_json(result.qa_path)
    assert qa["flagged"] == [
        {"id": 2, "reason": "wrong", "term": "", "rendering": "", "repair": "back"}
    ]
    assert qa["audit"] == [{"id": 2, "kind": "meaning", "reason": "still wrong 3", "fix": ""}]
    assert result.srt_path is not None
    assert "latest repair" in result.srt_path.read_text(encoding="utf-8")


def test_a_flag_the_repair_cannot_change_stays_unfixed_when_rescue_gives_up(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)
    localizer = FakeLocalizer({2: "mis-heard name"})
    repairer = RecordingRepairer(repair_candidates())
    rescue_model = FakeRescueModel()

    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=FakeTranslator(GOLDEN_TRANSLATIONS),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        localizer=localizer,
        picker=None,
        repairer=repairer,
        rescue_model=rescue_model,
        rescue_tools=FakeRescueTools(),
    )

    assert len(repairer.calls) == 1
    assert len(rescue_model.requests) == 1
    assert rescue_model.requests[0].reason == "mis-heard name"
    qa = read_json(result.qa_path)
    assert qa["flagged"] == [
        {"id": 2, "reason": "mis-heard name", "term": "", "rendering": "", "repair": ""}
    ]
    assert qa["audit"] == [{"id": 2, "kind": "meaning", "reason": "mis-heard name", "fix": ""}]
    assert result.srt_path is not None
    assert "Is something going on?" in result.srt_path.read_text(encoding="utf-8")


def test_a_same_language_target_offers_its_unfixed_flag_to_rescue(
    source: Path, tmp_path: Path
) -> None:
    from subsmith.pipeline.rescue import RescueAction

    class KoreanModel:
        """A recognition model whose one line is Korean speech."""

        def detect_language(self, *, audio: Any) -> tuple[str, float, list[tuple[str, float]]]:
            return "ko", 0.95, [("ko", 0.95)]

        def transcribe(self, audio: Any, **options: object) -> tuple[Any, Any]:
            raw = SimpleNamespace(
                start=0.0,
                end=1.0,
                text=" 안녕하세요",
                words=[SimpleNamespace(word=" 안녕하세요", start=0.0, end=1.0)],
            )
            return iter([raw]), SimpleNamespace(duration=1.0, language="ko")

    class NoRepair:
        def candidates(self, segment: Any, *, hotwords: Any = (), flag: Any = None) -> Any:
            return ()

    transcriber = FasterWhisperTranscriber(
        "tiny",
        device="cpu",
        model_factory=lambda *args, **kwargs: KoreanModel(),
        audio_loader=lambda _path: [0.0] * 16_000,
        speech_segmenter=lambda samples: [{"start": 0, "end": len(samples)}],
    )
    rescue_model = FakeRescueModel([RescueAction(kind="accept", text="안녕히 가세요")])
    job = make_job(source, tmp_path, source_lang="ko", target_lang="ko")

    result = run_job(
        job,
        transcriber=transcriber,
        translator=None,
        pair=load_pair("ko", "ko"),
        runner=FakeMediaRunner(),
        labeller=FakeLabeller({1: "ko"}),
        localizer=FakeLocalizer({1: "mis-heard name"}),
        repairer=NoRepair(),
        rescue_model=rescue_model,
    )

    # No translator exists for this target, and the listener still builds the rescue tools.
    assert len(rescue_model.requests) == 1
    assert rescue_model.requests[0].reason == "mis-heard name"
    assert read_json(result.qa_path)["audit"] == [
        {"id": 1, "kind": "meaning", "reason": "mis-heard name", "fix": "rescued"}
    ]
    assert result.srt_path == source.parent / "input.ko.srt"
    assert result.srt_path is not None
    assert "안녕히 가세요" in result.srt_path.read_text(encoding="utf-8")
    # Nothing was translated for a same-language target, so no translated.json exists.
    assert not (job.job_dir / "translated.json").exists()


def test_a_same_language_post_fit_rescue_writes_no_translated_json(
    source: Path, tmp_path: Path, monkeypatch: Any
) -> None:
    from subsmith.pipeline import run as pipeline_run
    from subsmith.pipeline.cues import FitResult
    from subsmith.pipeline.cues import fit_cues as real_fit_cues
    from subsmith.pipeline.rescue import RescueAction

    class KoreanModel:
        """A recognition model whose one line is Korean speech."""

        def detect_language(self, *, audio: Any) -> tuple[str, float, list[tuple[str, float]]]:
            return "ko", 0.95, [("ko", 0.95)]

        def transcribe(self, audio: Any, **options: object) -> tuple[Any, Any]:
            raw = SimpleNamespace(
                start=0.0,
                end=1.0,
                text=" 안녕하세요",
                words=[SimpleNamespace(word=" 안녕하세요", start=0.0, end=1.0)],
            )
            return iter([raw]), SimpleNamespace(duration=1.0, language="ko")

    transcriber = FasterWhisperTranscriber(
        "tiny",
        device="cpu",
        model_factory=lambda *args, **kwargs: KoreanModel(),
        audio_loader=lambda _path: [0.0] * 16_000,
        speech_segmenter=lambda samples: [{"start": 0, "end": len(samples)}],
    )
    rescue_model = FakeRescueModel([RescueAction(kind="accept", text="안녕히 가세요")])
    job = make_job(source, tmp_path, source_lang="ko", target_lang="ko")
    fitted_once = False

    def fit_dropping_the_only_line(
        segments: Any, translations: Any, policy: Any, *, condenser: Any = None, glossary: Any = ()
    ) -> FitResult:
        nonlocal fitted_once
        fitted = real_fit_cues(
            segments, translations, policy, condenser=condenser, glossary=glossary
        )
        if not fitted_once:
            fitted_once = True
            # The first fit leaves the only line under no cue, as a dropped line does.
            return FitResult(cues=(), adjustments=())
        return fitted

    monkeypatch.setattr(pipeline_run, "fit_cues", fit_dropping_the_only_line)
    result = run_job(
        job,
        transcriber=transcriber,
        translator=None,
        pair=load_pair("ko", "ko"),
        runner=FakeMediaRunner(),
        labeller=FakeLabeller({1: "ko"}),
        rescue_model=rescue_model,
    )

    assert len(rescue_model.requests) == 1
    assert "reaches no subtitle cue" in rescue_model.requests[0].reason
    assert read_json(result.qa_path)["audit"] == [
        {
            "id": 1,
            "kind": "uncovered",
            "reason": "the line at 0-1000 ms reaches no subtitle cue",
            "fix": "rescued",
        }
    ]
    assert result.srt_path is not None
    assert "안녕히 가세요" in result.srt_path.read_text(encoding="utf-8")
    # Nothing was translated for a same-language target, so no translated.json exists.
    assert not (job.job_dir / "translated.json").exists()


def test_a_coverage_flag_raised_after_fit_is_offered_to_rescue_and_refitted(
    source: Path, tmp_path: Path, monkeypatch: Any
) -> None:
    from subsmith.pipeline import run as pipeline_run
    from subsmith.pipeline.cues import FitResult
    from subsmith.pipeline.cues import fit_cues as real_fit_cues
    from subsmith.pipeline.rescue import RescueAction

    job = make_job(source, tmp_path)
    rescue_model = FakeRescueModel([RescueAction(kind="accept", text="Rescued wording.")])
    texts_seen: list[str | None] = []

    def fit_dropping_line_two(
        segments: Any, translations: Any, policy: Any, *, condenser: Any = None, glossary: Any = ()
    ) -> FitResult:
        fitted = real_fit_cues(
            segments, translations, policy, condenser=condenser, glossary=glossary
        )
        texts_seen.append(translations.get(2))
        if len(texts_seen) == 1:
            # The first fit leaves line 2 under no cue, as a dropped or condensed line does.
            cues = tuple(cue for cue in fitted.cues if cue.id != 2)
            return FitResult(cues=cues, adjustments=())
        return fitted

    monkeypatch.setattr(pipeline_run, "fit_cues", fit_dropping_line_two)
    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=FakeTranslator(dict(GOLDEN_TRANSLATIONS)),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        rescue_model=rescue_model,
        rescue_tools=FakeRescueTools(),
    )

    assert len(rescue_model.requests) == 1
    assert "reaches no subtitle cue" in rescue_model.requests[0].reason
    assert texts_seen == ["Is something going on?", "Rescued wording."]
    assert read_json(result.qa_path)["audit"] == [
        {
            "id": 2,
            "kind": "uncovered",
            "reason": "the line at 3400-4900 ms reaches no subtitle cue",
            "fix": "rescued",
        }
    ]
    assert result.srt_path is not None
    assert "Rescued wording." in result.srt_path.read_text(encoding="utf-8")


class StaticChatClient:
    """A `ChatClient` that answers every request with one canned reply."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.requests = 0

    def complete(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        response_format: Mapping[str, str] | None = None,
        temperature: float = 0.0,
    ) -> str:
        self.requests += 1
        return self.reply


def test_timing_is_written_only_when_switched_on(
    source: Path, tmp_path: Path, monkeypatch: Any
) -> None:
    from subsmith.pipeline.openai_client import OpenAITranslator

    pair = load_pair("ko", "en")
    reply = json.dumps(
        {str(key): value for key, value in GOLDEN_TRANSLATIONS.items()}, ensure_ascii=False
    )

    def translated_run(directory: Path) -> RunResult:
        directory.mkdir()
        input_path = directory / source.name
        input_path.write_bytes(source.read_bytes())
        return run_job(
            make_job(input_path, directory),
            transcriber=FakeTranscriber(),
            translator=OpenAITranslator(StaticChatClient(reply), pair.target, {"ko": pair.source}),
            pair=pair,
            runner=FakeMediaRunner(),
        )

    monkeypatch.delenv("SUBSMITH_TIMING", raising=False)
    off = translated_run(tmp_path / "off")
    assert not (off.job.job_dir / "timing.json").exists()

    monkeypatch.setenv("SUBSMITH_TIMING", "1")
    on = translated_run(tmp_path / "on")
    recorded = read_json(on.job.job_dir / "timing.json")
    assert recorded["whisper_pass1"]["calls"] == 1
    assert recorded["whisper_pass2"]["calls"] == 1
    assert recorded["translate_chunks"]["calls"] >= 1
    assert recorded["gateway_translate"]["calls"] == 1
    assert recorded["fit"]["calls"] == 1
    for span in (
        "whisper_pass1",
        "whisper_pass2",
        "translate_chunks",
        "gateway_translate",
        "fit",
    ):
        entry = recorded[span]
        assert set(entry) == {"calls", "total_s", "max_s"}
        assert 0 <= entry["max_s"] <= entry["total_s"]
    # Timing records wall times only: the subtitle and its report match an untimed run.
    assert off.srt_path is not None and on.srt_path is not None
    assert off.srt_path.read_text(encoding="utf-8") == on.srt_path.read_text(encoding="utf-8")
    assert read_json(off.qa_path) == read_json(on.qa_path)


def test_timing_records_every_named_phase_with_its_longest_call(
    source: Path, tmp_path: Path, monkeypatch: Any
) -> None:
    from subsmith.pipeline.rescue import RescueAction

    monkeypatch.setenv("SUBSMITH_TIMING", "1")
    job = make_job(source, tmp_path)
    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=FakeTranslator(),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        localizer=FakeLocalizer({2: "mis-heard name"}),
        language_auditor=FakeLanguageAuditor(),
        reviewer=FakeReviewer(),
        onscreen=onscreen_stage(),
        rescue_model=FakeRescueModel([RescueAction(kind="accept", text="Rescued wording.")]),
        rescue_tools=FakeRescueTools(),
    )
    recorded = read_json(result.job.job_dir / "timing.json")
    phases = (
        "whisper_pass1",
        "whisper_pass2",
        "audit_language",
        "onscreen",
        "translate_chunks",
        "audit_text",
        "rescue_loop",
    )
    for phase in phases:
        entry = recorded[phase]
        assert set(entry) == {"calls", "total_s", "max_s"}
        assert entry["calls"] >= 1
        assert 0 <= entry["max_s"] <= entry["total_s"]


# --- the file name and stored title in the scene context --------------------------------


def test_a_run_with_no_context_sends_the_file_name_and_stored_title_to_every_gateway_call(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path, context="")
    labeller = FakeLabeller()
    nominator = FakeNominator([NominatedTerm(term="TWICE", rendering="TWICE", kind="org")])
    localizer = FakeLocalizer(script=[{2: "mis-heard name"}, None])
    picker = RecordingPicker(1)
    repairer = RecordingRepairer(repair_candidates())
    translator = FakeTranslator(dict(GOLDEN_TRANSLATIONS))

    def swap_on_reask(inner: FakeTranslator) -> None:
        if len(inner.requests) == 2:
            inner.canned[2] = "Is something the matter?"

    translator.on_request = swap_on_reask
    reviewer = FakeReviewer(script=[{2: "the subtitle is wrong"}, None])

    run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=translator,
        nominator=nominator,
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(title="TWICE MISAMO Interview"),
        labeller=labeller,
        localizer=localizer,
        picker=picker,
        repairer=repairer,
        reviewer=reviewer,
    )

    expected = "Video file name: input\nStored video title: TWICE MISAMO Interview"
    assert labeller.calls[0]["context"] == expected
    assert nominator.calls[0]["context"] == expected
    assert len(translator.requests) >= 2
    assert all(call.context == expected for call in translator.requests)
    assert len(localizer.calls) == 2
    assert all(call["context"] == expected for call in localizer.calls)
    assert picker.calls[0]["context"] == expected
    assert len(reviewer.calls) == 2
    assert all(call["context"] == expected for call in reviewer.calls)
    assert "User scene context:" not in expected


def test_the_rescue_loop_translate_call_receives_the_file_metadata_context(
    source: Path, tmp_path: Path
) -> None:
    from subsmith.pipeline.rescue import RescueAction

    class KoreanModel:
        def detect_language(self, *, audio: Any) -> tuple[str, float, list[tuple[str, float]]]:
            return "ko", 0.95, [("ko", 0.95)]

        def transcribe(self, audio: Any, **options: object) -> tuple[Any, Any]:
            raw = SimpleNamespace(
                start=0.0,
                end=1.0,
                text=" 안녕하세요",
                words=[SimpleNamespace(word=" 안녕하세요", start=0.0, end=1.0)],
            )
            return iter([raw]), SimpleNamespace(duration=1.0, language="ko")

    class NoRepair:
        def candidates(self, segment: Any, *, hotwords: Any = (), flag: Any = None) -> Any:
            return ()

    transcriber = FasterWhisperTranscriber(
        "tiny",
        device="cpu",
        model_factory=lambda *args, **kwargs: KoreanModel(),
        audio_loader=lambda _path: [0.0] * 16_000,
        speech_segmenter=lambda samples: [{"start": 0, "end": len(samples)}],
    )
    translator = FakeTranslator({1: "You really came early today."})
    rescue_model = FakeRescueModel(
        [
            RescueAction(kind="translate", text="안녕하세요"),
            RescueAction(kind="accept", text="Hello there."),
        ]
    )
    job = make_job(source, tmp_path, context="")

    result = run_job(
        job,
        transcriber=transcriber,
        translator=translator,
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(title="TWICE MISAMO Interview"),
        labeller=FakeLabeller({1: "ko"}),
        localizer=FakeLocalizer({1: "mis-heard name"}),
        repairer=NoRepair(),
        language_auditor=FakeLanguageAuditor(),
        reviewer=FakeReviewer({1: "still wrong"}),
        rescue_model=rescue_model,
    )

    expected = "Video file name: input\nStored video title: TWICE MISAMO Interview"
    assert len(rescue_model.requests) == 2
    assert translator.requests[-1].units[0].text == "안녕하세요"
    assert translator.requests[-1].context == expected
    assert result.srt_path is not None
    assert "Hello there." in result.srt_path.read_text(encoding="utf-8")


def test_a_probe_json_without_a_video_title_resumes_with_the_file_name_and_no_title(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path, context="")
    run(job)
    probe_path = job.job_dir / "probe.json"
    stored = read_json(probe_path)
    stored.pop("video_title", None)
    probe_path.write_text(json.dumps(stored), encoding="utf-8")

    class NoProbe:
        def run(self, argv: Sequence[str]) -> Any:
            raise AssertionError("a resumed job directory must not probe the file again")

    reviewer = FakeReviewer()
    result = run_job(
        replace(job, overwrite=True),
        transcriber=FakeTranscriber(),
        translator=FakeTranslator(dict(GOLDEN_TRANSLATIONS)),
        pair=load_pair("ko", "en"),
        runner=NoProbe(),
        reviewer=reviewer,
    )

    assert reviewer.calls
    assert reviewer.calls[0]["context"] == "Video file name: input"
    assert "Stored video title" not in str(reviewer.calls[0]["context"])
    assert result.srt_path is not None and result.srt_path.is_file()


def test_the_derived_file_metadata_is_never_written_into_job_data(tmp_path: Path) -> None:
    source = tmp_path / "ZZ File Marker.mkv"
    source.write_bytes(b"not really media")
    job = make_job(source, tmp_path, context="a variety show interview")

    result, _ = run(job, media=FakeMediaRunner(title="ZZ Title Marker"))

    assert read_json(job.job_dir / "job.json")["context"] == "a variety show interview"
    stored_texts = {
        "job.json": (job.job_dir / "job.json").read_text(encoding="utf-8"),
        "glossary.tsv": (job.job_dir / "glossary.tsv").read_text(encoding="utf-8"),
        "qa.json": result.qa_path.read_text(encoding="utf-8"),
    }
    assert result.srt_path is not None
    stored_texts["deliverable"] = result.srt_path.read_text(encoding="utf-8")
    for name, text in stored_texts.items():
        assert "ZZ Title Marker" not in text, name
        assert "Video file name:" not in text, name
        assert "Stored video title:" not in text, name


def test_a_term_named_only_by_the_file_name_or_title_enters_the_glossary(tmp_path: Path) -> None:
    source = tmp_path / "TWICE.mkv"
    source.write_bytes(b"not really media")
    job = make_job(source, tmp_path, context="")
    nominator = FakeNominator(
        [
            NominatedTerm(term="TWICE", rendering="TWICE", kind="org"),
            NominatedTerm(term="MISAMO", rendering="MISAMO", kind="org"),
            NominatedTerm(term="Jihyo", rendering="Jihyo", kind="person"),
        ]
    )

    run(job, nominator=nominator, media=FakeMediaRunner(title="MISAMO Interview"))

    glossary = load_glossary(job.job_dir / GLOSSARY_FILENAME)
    terms = [entry.source_term for entry in glossary.entries]
    assert "TWICE" in terms
    assert "MISAMO" in terms
    assert "Jihyo" not in terms
