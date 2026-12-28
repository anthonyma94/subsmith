"""The `qa.json` schema: the fields a finished run reports, and their validation.

The schema is what makes the report checkable: a run writes the file through it, and a
reader can refuse a report that lost a field or invented one instead of trusting it.
"""

import json
from pathlib import Path

import pytest

from subsmith.languages import load_pair
from subsmith.onscreen import OnscreenStage
from subsmith.pipeline.interpretation import DroppedSpan
from subsmith.pipeline.output import measure_qa
from subsmith.pipeline.qa import OnscreenReport, QaReport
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
    "dropped",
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


def test_qa_json_reports_localization_flags_and_round_trips() -> None:
    report = measure_qa(
        [],
        (),
        device="cpu",
        model="tiny",
        source_tag="ko",
        target_tag="en",
        flagged=((2, "mis-heard name", "ジヒョ", "Jihyo", "back"),),
    )
    assert report["flagged"] == [
        {
            "id": 2,
            "reason": "mis-heard name",
            "term": "ジヒョ",
            "rendering": "Jihyo",
            "repair": "back",
        }
    ]
    assert QaReport.from_dict(report).to_dict() == report

    # No flags: the field is absent, so older reports and the unchanged schema agree.
    plain = measure_qa([], (), device="cpu", model="tiny", source_tag="ko", target_tag="en")
    assert "flagged" not in plain
    with pytest.raises(FieldError, match="flagged"):
        QaReport.from_dict({**report, "flagged": [{"id": 2}]})


def test_qa_json_reports_audit_flags_and_round_trips() -> None:
    from subsmith.pipeline.audit import AuditFlag

    report = measure_qa(
        [],
        (),
        device="cpu",
        model="tiny",
        source_tag="ko",
        target_tag="en",
        audit=(
            AuditFlag(2, "meaning", "it says the wrong thing", "translated"),
            AuditFlag(
                3, "language", "its own audio matches ja better than the label ko", "redecoded"
            ),
        ),
    )
    assert report["audit"] == [
        {"id": 2, "kind": "meaning", "reason": "it says the wrong thing", "fix": "translated"},
        {
            "id": 3,
            "kind": "language",
            "reason": "its own audio matches ja better than the label ko",
            "fix": "redecoded",
        },
    ]
    assert QaReport.from_dict(report).to_dict() == report

    plain = measure_qa([], (), device="cpu", model="tiny", source_tag="ko", target_tag="en")
    assert "audit" not in plain
    with pytest.raises(FieldError, match="audit"):
        QaReport.from_dict({**report, "audit": [{"id": 2, "kind": "nonsense", "reason": "x"}]})
    with pytest.raises(FieldError, match="audit"):
        QaReport.from_dict(
            {**report, "audit": [{"id": 2, "kind": "meaning", "reason": "x", "extra": 1}]}
        )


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


NUMERIC_TYPE_CASES: list[tuple[str, object, str]] = [
    ("cue_count", "3", "cue_count"),
    ("cue_count", True, "cue_count"),
    ("cue_count", -1, "cue_count"),
    ("covered_duration_ms", -1, "covered_duration_ms"),
    ("average_cps", "fast", "average_cps"),
    ("average_cps", True, "average_cps"),
    ("average_cps", -0.5, "average_cps"),
    ("longest_line", -1, "longest_line"),
    ("max_cue_to_word_delta_ms", -1, "max_cue_to_word_delta_ms"),
    ("trims", -1, "trims"),
    ("condenses", True, "condenses"),
    ("untranslated_count", -1, "untranslated_count"),
    ("offset_ms", True, "offset_ms"),
    ("first_speech_onset_ms", -5, "first_speech_onset_ms"),
    ("first_cue_start_ms", "5", "first_cue_start_ms"),
]

STRING_TYPE_CASES: list[tuple[str, object, str]] = [
    ("device", 5, "device"),
    ("device", "   ", "device"),
    ("model", "", "model"),
    ("source_tag", " ", "source_tag"),
    ("target_tag", None, "target_tag"),
    ("glossary_warning", 1, "glossary_warning"),
]

LIST_TYPE_CASES: list[tuple[str, object, str]] = [
    ("glossary_warnings", "not a list", "glossary_warnings"),
    ("glossary_warnings", [1], "glossary_warnings"),
    ("pass_disagreements", "not a list", "pass_disagreements"),
    ("pass_disagreements", [True], "pass_disagreements"),
]


def assert_report_field_refused(field: str, value: object, expected: str) -> None:
    report = measure_qa([], (), device="cpu", model="tiny", source_tag="ko", target_tag="en")
    with pytest.raises(FieldError, match=expected):
        QaReport.from_dict({**report, field: value})


def test_the_schema_refuses_a_nonnegative_numeric_field_of_the_wrong_type() -> None:
    for field, value, expected in NUMERIC_TYPE_CASES:
        assert_report_field_refused(field, value, expected)


def test_the_schema_refuses_a_string_field_of_the_wrong_type() -> None:
    for field, value, expected in STRING_TYPE_CASES:
        assert_report_field_refused(field, value, expected)


def test_the_schema_refuses_a_list_field_of_the_wrong_type() -> None:
    for field, value, expected in LIST_TYPE_CASES:
        assert_report_field_refused(field, value, expected)


VALID_ONSCREEN_BLOCK = {
    "engine": "local",
    "provider": "cpu",
    "frames_sampled": 1,
    "fragments_read": 1,
    "dialogue_discarded": 0,
    "cards": 1,
    "attribution": ["출처: MBC 뉴스"],
    "untranslated_attribution": 1,
    "notes": [],
}

ONSCREEN_SCALAR_TYPE_CASES: list[tuple[str, object, str]] = [
    ("engine", " ", "onscreen.engine"),
    ("provider", 1, "onscreen.provider"),
    ("frames_sampled", "1", "onscreen.frames_sampled"),
    ("cards", True, "onscreen.cards"),
    ("dialogue_discarded", -1, "onscreen.dialogue_discarded"),
]

ONSCREEN_LIST_TYPE_CASES: list[tuple[str, object, str]] = [
    ("attribution", "not a list", "onscreen.attribution"),
    ("attribution", [1], "onscreen.attribution"),
    ("notes", 5, "onscreen.notes"),
    ("notes", [None], "onscreen.notes"),
]


def test_the_schema_refuses_a_malformed_onscreen_scalar_field() -> None:
    report = measure_qa([], (), device="cpu", model="tiny", source_tag="ko", target_tag="en")
    for field, value, expected in ONSCREEN_SCALAR_TYPE_CASES:
        with pytest.raises(FieldError, match=expected):
            QaReport.from_dict({**report, "onscreen": {**VALID_ONSCREEN_BLOCK, field: value}})


def test_the_schema_refuses_a_malformed_onscreen_list_field() -> None:
    report = measure_qa([], (), device="cpu", model="tiny", source_tag="ko", target_tag="en")
    for field, value, expected in ONSCREEN_LIST_TYPE_CASES:
        with pytest.raises(FieldError, match=expected):
            QaReport.from_dict({**report, "onscreen": {**VALID_ONSCREEN_BLOCK, field: value}})


def test_the_schema_refuses_an_onscreen_block_that_is_not_an_object() -> None:
    report = measure_qa([], (), device="cpu", model="tiny", source_tag="ko", target_tag="en")
    for block in [5, [], None, "onscreen"]:
        with pytest.raises(FieldError, match=r"qa\.onscreen must be an object"):
            QaReport.from_dict({**report, "onscreen": block})

    with pytest.raises(FieldError, match=r"onscreen must be an object"):
        OnscreenReport.from_dict(5)  # type: ignore[arg-type]


def test_qa_json_reports_an_empty_dropped_list_when_a_file_carries_one_language() -> None:
    report = measure_qa([], (), device="cpu", model="tiny", source_tag="ko", target_tag="en")
    assert report["dropped"] == []
    assert QaReport.from_dict(report).to_dict() == report


def test_qa_json_reports_each_dropped_span_under_dropped_and_round_trips() -> None:
    spans = (DroppedSpan(10_000, 19_000, "ja"), DroppedSpan(20_000, 25_000, "unknown"))
    report = measure_qa(
        [], (), device="cpu", model="tiny", source_tag="ko", target_tag="en", dropped=spans
    )
    assert report["dropped"] == [span.to_dict() for span in spans]
    assert QaReport.from_dict(report).to_dict() == report


def test_the_schema_refuses_a_malformed_dropped_span() -> None:
    report = measure_qa([], (), device="cpu", model="tiny", source_tag="ko", target_tag="en")
    cases: list[tuple[object, str]] = [
        ("not a list", "qa.dropped"),
        ([None], "qa.dropped"),
        ([{"start_ms": 0, "end_ms": 10, "language": "ja"}], "reason"),
        (
            [{"start_ms": 0, "end_ms": 10, "language": "ja", "reason": "x", "extra": 1}],
            "unknown field",
        ),
        ([{"start_ms": 10, "end_ms": 10, "language": "ja", "reason": "x"}], "dropped"),
        ([{"start_ms": 0, "end_ms": 10, "language": "", "reason": "x"}], "dropped.language"),
    ]
    for value, expected in cases:
        with pytest.raises(FieldError, match=expected):
            QaReport.from_dict({**report, "dropped": value})
