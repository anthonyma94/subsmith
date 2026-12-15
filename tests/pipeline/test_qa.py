"""The `qa.json` schema: the fields a finished run reports, and their validation.

The schema is what makes the report checkable: a run writes the file through it, and a
reader can refuse a report that lost a field or invented one instead of trusting it.
"""

import json
from pathlib import Path

import pytest

from subsmith.languages import load_pair
from subsmith.onscreen import OnscreenStage
from subsmith.pipeline.output import measure_qa
from subsmith.pipeline.qa import QaReport
from subsmith.pipeline.run import run_job
from subsmith.pipeline.types import EngineName, FieldError, JobConfig
from tests.fakes import FakeMediaRunner, FakeTranscriber, FakeTranslator
from tests.onscreen.fakes import FakeEngine, FakeFrameSource, fragment

REPORT_FIELDS = (
    "cue_count",
    "covered_duration_ms",
    "average_cps",
    "longest_line",
    "overlap_count",
    "max_cue_to_word_delta_ms",
    "trims",
    "condenses",
    "glossary_warnings",
    "glossary_warning",
    "first_speech_onset_ms",
    "first_cue_start_ms",
    "untranslated_count",
    "pass_disagreements",
    "offset_ms",
    "device",
    "model",
    "source_tag",
    "target_tag",
    "onscreen",
)


def make_job(tmp_path: Path) -> JobConfig:
    source = tmp_path / "input.mkv"
    source.write_bytes(b"not really media")
    return JobConfig(
        input_path=source,
        job_dir=tmp_path / "job",
        source_lang="ko",
        target_lang="en",
        model="tiny",
        device="cpu",
    )


def test_qa_json_carries_every_listed_field_and_validates_against_the_schema(
    tmp_path: Path,
) -> None:
    job = make_job(tmp_path)
    stage = OnscreenStage(
        engine=EngineName.LOCAL,
        ocr=FakeEngine(
            {
                3000: (fragment("구독과 좋아요"),),
                4000: (fragment("출처: MBC 뉴스"),),
            },
            provider="cuda",
        ),
        frames=FakeFrameSource(),
    )

    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=FakeTranslator(),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        onscreen=stage,
    )

    report = json.loads(result.qa_path.read_text(encoding="utf-8"))
    for field in REPORT_FIELDS:
        assert field in report, field
    assert report["source_tag"] == "ko"
    assert report["target_tag"] == "en"
    block = report["onscreen"]
    assert block["engine"] == "local"
    assert block["provider"] == "cuda"
    assert block["cards"] == 2
    assert block["attribution"] == ["출처: MBC 뉴스"]
    assert block["untranslated_attribution"] == 1

    validated = QaReport.from_dict(report)
    assert validated.to_dict() == report


def test_the_schema_refuses_a_report_that_does_not_match_it() -> None:
    report = measure_qa([], (), device="cpu", model="tiny", source_tag="ko", target_tag="en")
    missing = {key: value for key, value in report.items() if key != "source_tag"}
    with pytest.raises(FieldError, match="source_tag"):
        QaReport.from_dict(missing)
    with pytest.raises(FieldError, match="unknown field"):
        QaReport.from_dict({**report, "cue_ount": 0})

    block = {
        "engine": "local",
        "provider": "cpu",
        "frames_sampled": 1,
        "fragments_read": 1,
        "dialogue_discarded": 0,
        "cards": 1,
        "attribution": ["출처: MBC 뉴스"],
        "untranslated_attribution": 0,
        "notes": [],
    }
    with pytest.raises(FieldError, match="untranslated_attribution"):
        QaReport.from_dict({**report, "onscreen": block})
