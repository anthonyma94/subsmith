"""The console command: `subsmith-cli job.json` and its exit codes.

Exit 0 is a finished job, 1 is a pipeline that refused the input, 2 is a job description
or configuration the command cannot use (the same split the check script uses). The two
seams are injectable so the command's own wiring is testable without a model or a
network, and the environment is passed as a mapping rather than read from the process.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import subsmith.cli
from subsmith.cli import API_KEY_ENV, BASE_URL_ENV, MODEL_ENV, build_translator, load_job, main
from subsmith.languages import load_pair
from subsmith.models import ModelFiles, ModelInstall, ModelSpec
from subsmith.onscreen import OnscreenStage
from subsmith.pipeline.glossary import NominatedTerm
from subsmith.pipeline.openai_client import OpenAIChatClient, OpenAITranslator
from subsmith.pipeline.types import EngineName, JobConfig
from tests.fakes import FakeMediaRunner, FakeNominator, FakeTranscriber, FakeTranslator
from tests.onscreen.fakes import FakeEngine, FakeFrameSource, fragment


def write_job(tmp_path: Path, **overrides: object) -> tuple[Path, JobConfig]:
    source = tmp_path / "input.mkv"
    source.write_bytes(b"not really media")
    fields: dict[str, object] = {
        "input_path": source,
        "job_dir": tmp_path / "job",
        "source_lang": "ko",
        "target_lang": "en",
        "model": "tiny",
        "device": "cpu",
    }
    fields.update(overrides)
    job = JobConfig(**fields)  # type: ignore[arg-type]
    path = tmp_path / "job.json"
    path.write_text(json.dumps(job.to_dict()), encoding="utf-8")
    return path, job


def run_main(
    path: Path, capsys: pytest.CaptureFixture[str], **kwargs: object
) -> tuple[int, str, str]:
    translator = kwargs.pop("translator", FakeTranslator())
    nominator = kwargs.pop("nominator", None)
    # The command builds the local on-screen stage by default, which needs models; a test
    # that is not about the picture asks for the engine that reads nothing.
    kwargs.setdefault("onscreen", OnscreenStage(engine=EngineName.OFF))
    code = main(
        [str(path)],
        transcriber=FakeTranscriber(),
        translator=translator,  # type: ignore[arg-type]
        nominator=nominator,  # type: ignore[arg-type]
        runner=FakeMediaRunner(),
        **kwargs,  # type: ignore[arg-type]
    )
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# --- The job description --------------------------------------------------------------


def test_relative_paths_resolve_against_the_job_file(tmp_path: Path) -> None:
    directory = tmp_path / "nested"
    directory.mkdir()
    (directory / "input.mkv").write_bytes(b"not really media")
    path = directory / "job.json"
    path.write_text(
        json.dumps(
            {
                "input_path": "input.mkv",
                "job_dir": "job",
                "source_lang": "ko",
                "target_lang": "en",
            }
        ),
        encoding="utf-8",
    )
    job = load_job(path)
    assert job.input_path == (directory / "input.mkv").resolve()
    assert job.job_dir == (directory / "job").resolve()


# --- A finished job -------------------------------------------------------------------


def test_a_job_description_runs_to_an_srt_and_exits_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path, job = write_job(tmp_path)
    code, out, err = run_main(path, capsys)
    assert code == 0, err
    assert (job.job_dir / "input.en.srt").is_file()
    assert "probe: ok" in out
    assert "write: ok" in out
    assert "wrote " in out


def test_the_command_wires_the_nominator_into_the_glossary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path, job = write_job(tmp_path)
    nominator = FakeNominator((NominatedTerm("일찍", "early", "term"),))
    code, _, err = run_main(path, capsys, nominator=nominator)
    assert code == 0, err
    assert "일찍\tearly\tterm" in (job.job_dir / "glossary.tsv").read_text(encoding="utf-8-sig")


def test_the_stage_lines_name_every_stage_in_order(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path, _ = write_job(tmp_path)
    _, out, _ = run_main(path, capsys)
    stages = [line.split(":")[0] for line in out.splitlines() if line.endswith(": ok")]
    assert stages == [
        "probe",
        "extract",
        "transcribe",
        "glossary",
        "transcribe",
        "onscreen",
        "translate",
        "fit",
        "write",
    ]


def test_the_report_carries_the_provider_the_onscreen_engine_ran_on(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path, job = write_job(tmp_path)
    stage = OnscreenStage(
        engine=EngineName.LOCAL,
        ocr=FakeEngine({2000: (fragment("구독과 좋아요"),)}, provider="cuda"),
        frames=FakeFrameSource(),
    )

    code, out, err = run_main(path, capsys, onscreen=stage)

    assert code == 0, err
    assert "onscreen: ok" in out
    report = json.loads((job.job_dir / "qa.json").read_text(encoding="utf-8"))
    assert report["onscreen"]["provider"] == "cuda"
    assert report["onscreen"]["cards"] == 1


def test_the_command_states_what_it_installed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    det, rec, config = (
        ModelSpec(
            sha256="0" * 64,
            size=10,
            filename=name,
            url=f"https://example.invalid/{name}",
            model=model,
            variant="mobile",
            role=role,
        )
        for name, model, role in (
            ("det.onnx", "ppocrv5_mobile_det", "det"),
            ("rec.onnx", "korean_mobile", "rec"),
            ("rec.yml", "korean_mobile", "rec-config"),
        )
    )
    files = ModelFiles(
        directory=tmp_path / "models",
        det=det,
        rec=rec,
        config=config,
    )
    monkeypatch.setattr(
        subsmith.cli, "resolve_for_pair", lambda pair, **kw: ModelInstall(files, (rec,))
    )
    monkeypatch.setattr(
        subsmith.cli.OnnxOcrEngine,
        "for_language",
        staticmethod(lambda *args, **kwargs: FakeEngine()),
    )
    _, job = write_job(tmp_path)

    stage = subsmith.cli.build_onscreen(load_pair("ko", "en"), job)

    out = capsys.readouterr().out
    assert "already installed det.onnx" in out
    assert "installed rec.onnx" in out
    assert "already installed rec.yml" in out
    assert stage.engine == EngineName.LOCAL


# --- Exit 2: the command cannot use the job description -------------------------------


def test_a_missing_job_file_is_refused_by_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run_main(tmp_path / "nowhere.json", capsys)
    assert code == 2
    assert "nowhere.json" in err


def test_job_json_that_is_not_json_names_the_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "job.json"
    path.write_text("{not json", encoding="utf-8")
    code, _, err = run_main(path, capsys)
    assert code == 2
    assert "job.json" in err


def test_a_job_json_missing_a_required_field_names_the_field(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path, _ = write_job(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["source_lang"]
    path.write_text(json.dumps(data), encoding="utf-8")
    code, _, err = run_main(path, capsys)
    assert code == 2
    assert "source_lang" in err


def test_a_job_whose_language_has_no_profile_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path, _ = write_job(tmp_path, target_lang="fr")
    code, _, err = run_main(path, capsys)
    assert code == 2
    assert "fr" in err


# --- The translation endpoint ---------------------------------------------------------


def test_a_translator_is_built_from_the_three_environment_variables() -> None:
    translator = build_translator(
        load_pair("ko", "en"),
        {
            BASE_URL_ENV: "https://example.test/v1",
            API_KEY_ENV: "sk-test",
            MODEL_ENV: "some-model",
        },
    )
    assert isinstance(translator, OpenAITranslator)
    assert isinstance(translator.client, OpenAIChatClient)
    assert translator.client.base_url == "https://example.test/v1"
    assert translator.client.model == "some-model"


def test_a_job_with_no_endpoint_configured_exits_two_naming_the_variables(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in (BASE_URL_ENV, API_KEY_ENV, MODEL_ENV):
        monkeypatch.delenv(name, raising=False)
    path, job = write_job(tmp_path)
    code = main(
        [str(path)],
        transcriber=FakeTranscriber(),
        translator=None,
        runner=FakeMediaRunner(),
    )
    err = capsys.readouterr().err
    assert code == 2
    for name in (BASE_URL_ENV, API_KEY_ENV, MODEL_ENV):
        assert name in err
    assert not (job.job_dir / "input.en.srt").exists()


def test_a_missing_endpoint_is_refused_before_the_model_set_is_resolved(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in (BASE_URL_ENV, API_KEY_ENV, MODEL_ENV):
        monkeypatch.delenv(name, raising=False)
    calls: list[str] = []

    def endpoint(environ: object) -> OpenAIChatClient:
        calls.append("endpoint")
        raise subsmith.cli.ConfigurationError("the translation endpoint is not configured")

    def stage(pair: object, job: object, paths: object = None) -> OnscreenStage:
        calls.append("onscreen")
        return OnscreenStage(engine=EngineName.OFF)

    monkeypatch.setattr(subsmith.cli, "build_endpoint", endpoint)
    monkeypatch.setattr(subsmith.cli, "build_onscreen", stage)
    path, job = write_job(tmp_path)

    code = main(
        [str(path)],
        transcriber=FakeTranscriber(),
        translator=None,
        runner=FakeMediaRunner(),
    )

    err = capsys.readouterr().err
    assert code == 2
    assert "translation endpoint is not configured" in err
    assert calls == ["endpoint"]
    assert not (job.job_dir / "input.en.srt").exists()


def test_the_command_builds_the_stage_itself_when_none_is_given(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[str] = []

    def stage(pair: object, job: object, paths: object = None) -> OnscreenStage:
        built.append("onscreen")
        return OnscreenStage(engine=EngineName.OFF)

    monkeypatch.setattr(subsmith.cli, "build_onscreen", stage)
    path, job = write_job(tmp_path)

    code = main(
        [str(path)],
        transcriber=FakeTranscriber(),
        translator=FakeTranslator(),
        runner=FakeMediaRunner(),
    )

    out = capsys.readouterr().out
    assert code == 0
    assert built == ["onscreen"]
    assert "onscreen: ok" in out
    report = json.loads((job.job_dir / "qa.json").read_text(encoding="utf-8"))
    assert report["onscreen"]["engine"] == "off"


# --- Exit 1: the pipeline refused the input -------------------------------------------


def test_a_fixture_with_no_speech_exits_one_with_the_reason(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path, _ = write_job(tmp_path)
    code = main(
        [str(path)],
        transcriber=FakeTranscriber(segments=()),
        translator=FakeTranslator(),
        runner=FakeMediaRunner(),
        onscreen=OnscreenStage(engine=EngineName.OFF),
    )
    err = capsys.readouterr().err
    assert code == 1
    assert "input.mkv" in err


def test_a_second_run_refuses_the_existing_srt_with_the_cli_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path, _ = write_job(tmp_path)
    first, _, _ = run_main(path, capsys)
    assert first == 0
    second, _, err = run_main(path, capsys)
    assert second == 1
    assert "--overwrite" in err
    assert "overwrite=True" not in err


def test_overwrite_is_not_persisted_into_the_snapshot(tmp_path: Path) -> None:
    path, job = write_job(tmp_path)
    code = main(
        [str(path), "--overwrite"],
        transcriber=FakeTranscriber(),
        translator=FakeTranslator(),
        runner=FakeMediaRunner(),
        onscreen=OnscreenStage(engine=EngineName.OFF),
    )
    assert code == 0
    snapshot = json.loads((job.job_dir / "job.json").read_text(encoding="utf-8"))
    assert "overwrite" not in snapshot


def test_a_source_job_inside_its_job_dir_is_not_rewritten(tmp_path: Path) -> None:
    source = tmp_path / "input.mkv"
    source.write_bytes(b"not really media")
    path = tmp_path / "job.json"
    path.write_text(
        json.dumps(
            {
                "input_path": "input.mkv",
                "job_dir": ".",
                "source_lang": "ko",
                "target_lang": "en",
                "model": "tiny",
                "device": "cpu",
            }
        ),
        encoding="utf-8",
    )
    original = path.read_text(encoding="utf-8")
    first = main(
        [str(path), "--overwrite"],
        transcriber=FakeTranscriber(),
        translator=FakeTranslator(),
        runner=FakeMediaRunner(),
        onscreen=OnscreenStage(engine=EngineName.OFF),
    )
    assert first == 0
    assert path.read_text(encoding="utf-8") == original
    second = main(
        [str(path)],
        transcriber=FakeTranscriber(),
        translator=FakeTranslator(),
        runner=FakeMediaRunner(),
        onscreen=OnscreenStage(engine=EngineName.OFF),
    )
    assert second == 1
