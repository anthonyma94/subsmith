"""The headless chain: one job directory from a job description, with fakes for the seams.

Named after what a run must produce and in what order: probe, extract, transcribe twice
(TR2.6), glossary before the second pass (GL3.1), translate, fit, write. The container
offset is recorded once and applied at write time only (IN1.5, FT5.7), and a fixture
with no speech fails by name before anything is written (TR2.4).

Everything media-related goes through `FakeMediaRunner`, so this file needs neither
ffmpeg nor a model.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from subsmith.languages import load_pair
from subsmith.paths import JobLock
from subsmith.pipeline.glossary import GlossaryEntry, NominatedTerm, load_glossary
from subsmith.pipeline.run import EmptyTranscriptError, RunError, RunResult, merge_passes, run_job
from subsmith.pipeline.srt import SrtExistsError
from subsmith.pipeline.types import JobConfig, Segment
from tests.fakes import (
    GOLDEN_SEGMENTS,
    GOLDEN_SEGMENTS_PASS_TWO,
    GOLDEN_TRANSLATIONS,
    FakeMediaRunner,
    FakeNominator,
    FakeTranscriber,
    FakeTranslator,
)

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
) -> tuple[RunResult, list[str]]:
    stages: list[str] = []
    transcriber = FakeTranscriber() if segments is None else FakeTranscriber(segments)
    result = run_job(
        job,
        transcriber=transcriber,
        translator=translator or FakeTranslator(),
        nominator=nominator,
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        on_stage=lambda stage, status: stages.append(stage),
    )
    return result, stages


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# --- The job directory ----------------------------------------------------------------


def test_a_run_leaves_every_artifact_the_design_lists(source: Path, tmp_path: Path) -> None:
    result, _ = run(make_job(source, tmp_path))
    for name in JOB_FILES:
        assert (result.job.job_dir / name).is_file(), name
    assert result.srt_path.name == "input.en.srt"
    assert result.srt_path.is_file()
    assert result.qa_path == result.job.job_dir / "qa.json"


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
    assert result.srt_path.is_file()


def test_the_stages_run_in_order_and_transcribing_happens_twice(
    source: Path, tmp_path: Path
) -> None:
    _, stages = run(make_job(source, tmp_path))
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


# --- The second pass and the glossary -------------------------------------------------


def test_the_second_pass_runs_with_the_glossary_hotwords(source: Path, tmp_path: Path) -> None:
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
    assert [call.pass_index for call in transcriber.calls] == [1, 2]
    assert transcriber.calls[1].hotwords == ()


def test_glossary_tsv_is_written_after_pass_one_with_a_header(source: Path, tmp_path: Path) -> None:
    result, _ = run(make_job(source, tmp_path))
    lines = (result.job.job_dir / "glossary.tsv").read_text(encoding="utf-8-sig").splitlines()
    assert lines[0] == "source_term\ttarget_term\tnote"


def test_the_glossary_gets_the_nominated_terms(source: Path, tmp_path: Path) -> None:
    nominator = FakeNominator((NominatedTerm("일찍", "early", "term"),))
    result, _ = run(make_job(source, tmp_path), nominator=nominator)
    glossary = load_glossary(result.job.job_dir / "glossary.tsv")
    assert glossary.entries == (GlossaryEntry("일찍", "early", "term"),)
    assert read_json(result.qa_path)["glossary_warning"] == ""


def test_a_nominator_failure_leaves_the_job_green_and_notes_it(
    source: Path, tmp_path: Path
) -> None:
    result, _ = run(
        make_job(source, tmp_path), nominator=FakeNominator(error="the endpoint refused")
    )
    assert result.srt_path.is_file()
    body = (result.job.job_dir / "glossary.tsv").read_text(encoding="utf-8-sig")
    assert body == "source_term\ttarget_term\tnote\n"
    assert read_json(result.qa_path)["glossary_warning"] == "the endpoint refused"


def test_a_pass_two_disagreement_keeps_the_pass_two_spelling() -> None:
    second = tuple(replace(segment, pass_index=2) for segment in GOLDEN_SEGMENTS_PASS_TWO)
    merged, disagreements = merge_passes(GOLDEN_SEGMENTS, second)
    assert "일이" in merged[1].text
    assert merged[1].pass_index == 2
    assert merged[0].text == GOLDEN_SEGMENTS[0].text
    assert disagreements == (2,)


def test_a_pass_two_with_a_different_segment_count_is_not_merged_word_by_word() -> None:
    merged, disagreements = merge_passes(GOLDEN_SEGMENTS, GOLDEN_SEGMENTS[:1])
    assert merged == GOLDEN_SEGMENTS
    assert disagreements == ()


# --- Offset and output ----------------------------------------------------------------


def test_the_srt_carries_the_container_offset_and_the_cues_do_not(
    source: Path, tmp_path: Path
) -> None:
    result, _ = run(make_job(source, tmp_path))
    cues = read_json(result.job.job_dir / "cues.json")
    assert cues["cues"][0]["start_ms"] == 1240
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


# --- TR2.4: no speech is a named failure ----------------------------------------------


def test_a_fixture_with_no_speech_fails_by_name_and_writes_no_srt(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)
    with pytest.raises(EmptyTranscriptError, match=r"input\.mkv"):
        run(job, segments=())
    assert not (job.job_dir / "input.en.srt").exists()


# --- IN1.3: the container already carries the dialogue --------------------------------

# The converted track of a Korean container: three cues, in their own times, covering
# 6.06 s of the 10 s the extracted audio runs for.
EMBEDDED_TRACK = (
    "1\n00:00:01,240 --> 00:00:02,800\n오늘은 진짜 일찍 왔네요.\n\n"
    "2\n00:00:03,400 --> 00:00:05,600\n무슨 일 있어서 그래요?\n\n"
    "3\n00:00:07,200 --> 00:00:09,500\n그냥 잠이 안 와서요.\n"
)


def test_a_matching_embedded_track_is_translated_with_its_own_cue_times(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)
    stages: list[str] = []
    transcriber = FakeTranscriber()
    runner = FakeMediaRunner(subtitle_lang="kor", source_srt=EMBEDDED_TRACK)

    result = run_job(
        job,
        transcriber=transcriber,
        translator=FakeTranslator(GOLDEN_TRANSLATIONS),
        pair=load_pair("ko", "en"),
        runner=runner,
        on_stage=lambda stage, status: stages.append(stage),
    )

    # No recognition pass ran at all, which is the whole point of the skip path.
    assert transcriber.calls == []
    assert stages == ["probe", "extract", "translate", "write"]
    assert result.skips_recognition
    assert result.source_declined == ""

    text = result.srt_path.read_text(encoding="utf-8")
    assert "00:00:01,240 --> 00:00:02,800" in text
    assert "00:00:03,400 --> 00:00:05,600" in text
    assert "00:00:07,200 --> 00:00:09,500" in text
    assert "You really came early today." in text
    # The audio of this container starts at 400 ms; the track's times are already final,
    # so the recognition path's display offset must not be applied on top of them.
    assert "00:00:01,640" not in text

    qa = read_json(result.qa_path)
    assert qa["cue_count"] == 3
    assert qa["offset_ms"] == 0
    assert qa["overlap_count"] == 0
    # No word times exist on this path, so the delta is not measured rather than perfect.
    assert qa["max_cue_to_word_delta_ms"] is None


def test_a_job_with_no_matching_track_records_why_it_stayed_on_recognition(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)

    result, _ = run(job)

    assert not result.skips_recognition
    # `source_declined` names the reason whether a track was absent or was turned down.
    assert "no usable subtitle track is tagged for ko" in result.source_declined


def test_a_signs_only_embedded_track_leaves_the_job_on_recognition(
    source: Path, tmp_path: Path
) -> None:
    job = make_job(source, tmp_path)
    stages: list[str] = []
    transcriber = FakeTranscriber()
    # One cue over ten seconds of audio: a signs or forced-narrative track, not the
    # dialogue (IN1.3's "more than a handful of cues", measured as coverage).
    runner = FakeMediaRunner(
        subtitle_lang="kor", source_srt="1\n00:00:01,000 --> 00:00:02,000\n한 줄\n\n"
    )

    result = run_job(
        job,
        transcriber=transcriber,
        translator=FakeTranslator(GOLDEN_TRANSLATIONS),
        pair=load_pair("ko", "en"),
        runner=runner,
        on_stage=lambda stage, status: stages.append(stage),
    )

    assert [call.pass_index for call in transcriber.calls] == [1, 2]
    assert not result.skips_recognition
    assert "covers" in result.source_declined
    assert "transcribe" in stages
    assert "00:00:01,640" in result.srt_path.read_text(encoding="utf-8")
