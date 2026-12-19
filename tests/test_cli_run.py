"""`subsmith-cli run`: a video or a job file into the deliverables the settings select.

One verb, two inputs. `run <video>` builds the job from the loaded settings file and the
flags; `run --job <file>` reads the `job.json` contract and resolves its relative paths
against the file's directory. Both go through the same runner, so a scripted run and a
typed one cannot drift.

The event stream is the stage list the lane specifies, printed as `<stage>: <status>` on
stdout. Recognition runs twice inside the transcribe stage (raw, then biased by the
glossary), and the stream names that stage once: the second pass is the same stage, not a
second one.

Exit codes are asserted here directly: 0 finished, 1 the pipeline refused the input, 2 an
unusable job description or settings file, 4 a provider refusal on content policy, 130
interrupted. Every seam is injectable, so no test needs a model, a socket or a media file.
"""

from __future__ import annotations

import json
import os
import signal
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

import subsmith.cli.run
import subsmith.pipeline.run
from subsmith.cli import main
from subsmith.cli.run import build_onscreen, load_job
from subsmith.languages import LanguageProfile, load_pair
from subsmith.languages.profile import Codes, OnscreenOcr, PromptRules
from subsmith.languages.profiles import REGISTRY, LanguageRegistry
from subsmith.languages.profiles._defaults import CUE_DEFAULTS
from subsmith.languages.script import LATIN
from subsmith.languages.tags import Tag
from subsmith.models import ModelFiles, ModelInstall, ModelSpec
from subsmith.onscreen import OnscreenStage
from subsmith.paths import JobLock
from subsmith.pipeline.glossary import NominatedTerm
from subsmith.pipeline.ingest import CommandResult, probe_media
from subsmith.pipeline.interpretation import SpeechRun
from subsmith.pipeline.protocols import ProgressCallback
from subsmith.pipeline.translate import ProviderRefusal
from subsmith.pipeline.types import PASS_ONE, PASS_TWO, EngineName, JobConfig, Segment, Word
from subsmith.watch.skip import decide
from tests.fakes import (
    GOLDEN_SEGMENTS,
    DetectingFakeTranscriber,
    FakeLanguageDetector,
    FakeMediaRunner,
    FakeNominator,
    FakeTranscriber,
    FakeTranslator,
    RunDetection,
)
from tests.onscreen.fakes import FakeEngine, FakeFrameSource, fragment

# A complete settings file: the translate table is what a run reads once at start, and the
# job root is redirected into the test's own tree. `engine = "off"` keeps a test that
# forgets to inject the stage from fetching a model.
SETTINGS = """\
[translate]
base_url = "https://example.test/v1"
model = "test-model"
api_key = "sk-test"

[transcribe]
model = "tiny"
device = "cpu"

[output]
format = "both"
name = "plex"
location = "same_dir"
target_languages = ["en"]

[paths]
job_root = {job_root}

[onscreen]
engine = "off"
"""


def write_home(
    tmp_path: Path,
    *,
    format: str | None = "both",
    job_root: Path | None = None,
    engine: str = "off",
    name: str = "plex",
    location: str = "same_dir",
) -> Path:
    """A `--home` layout with a complete settings file, and the job root inside the tree."""
    home = tmp_path / "home"
    root = tmp_path / "jobs" if job_root is None else job_root
    text = SETTINGS.format(job_root=json.dumps(str(root)))
    if format is None:
        text = text.replace('format = "both"\n', "")
    elif format != "both":
        text = text.replace('format = "both"', f'format = "{format}"')
    if engine != "off":
        text = text.replace('engine = "off"', f'engine = "{engine}"')
    if name != "plex":
        text = text.replace('name = "plex"', f'name = "{name}"')
    if location != "same_dir":
        text = text.replace('location = "same_dir"', f'location = "{location}"')
    path = home / "config" / "settings.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return home


def write_video(tmp_path: Path, name: str = "input.mkv") -> Path:
    path = tmp_path / name
    path.write_bytes(b"not really media")
    return path


class EmbeddedTrackRunner(FakeMediaRunner):
    """A container carrying one subtitle track tagged `eng`, beside its video and audio."""

    def _input_payload(self) -> dict[str, Any]:
        payload = super()._input_payload()
        streams = payload["streams"]
        streams.append(
            {
                "index": len(streams),
                "codec_type": "subtitle",
                "codec_name": "subrip",
                "tags": {"language": "eng"},
            }
        )
        return payload


class OneEmbeddedTrackRunner(FakeMediaRunner):
    """A media runner carrying the English subtitle track only in the named video."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self._name = name
        self._embedded = False

    def run(self, argv: Sequence[str]) -> Any:
        self._embedded = argv[0] == "ffprobe" and Path(argv[-1]).name == self._name
        try:
            return super().run(argv)
        finally:
            self._embedded = False

    def _input_payload(self) -> dict[str, Any]:
        payload = super()._input_payload()
        if self._embedded:
            streams = payload["streams"]
            streams.append(
                {
                    "index": len(streams),
                    "codec_type": "subtitle",
                    "codec_name": "subrip",
                    "tags": {"language": "eng"},
                }
            )
        return payload


def pretend_terminal(monkeypatch: pytest.MonkeyPatch, answer: str) -> list[str]:
    """Run as if on a terminal answering `answer`, recording each prompt shown."""
    prompts: list[str] = []

    def reply(prompt: str = "") -> str:
        prompts.append(prompt)
        return answer

    monkeypatch.setattr(subsmith.cli.run, "_is_terminal", lambda: True)
    monkeypatch.setattr("builtins.input", reply)
    return prompts


def refuse_a_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    def reply(prompt: str = "") -> str:
        raise AssertionError(f"prompted on a path that must not ask: {prompt}")

    monkeypatch.setattr("builtins.input", reply)


def write_job(tmp_path: Path, **overrides: object) -> tuple[Path, JobConfig]:
    source = write_video(tmp_path)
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


def run_cli(
    home: Path,
    arguments: list[str],
    capsys: pytest.CaptureFixture[str],
    **kwargs: object,
) -> tuple[int, str, str]:
    """Run one `run` invocation with every seam faked, and return code, out and err."""
    kwargs.setdefault("transcriber", FakeTranscriber())
    kwargs.setdefault("runner", FakeMediaRunner())
    kwargs.setdefault("translator_for", lambda target: FakeTranslator())
    kwargs.setdefault("onscreen", OnscreenStage(engine=EngineName.OFF))
    code = main(["--home", str(home), "run", *arguments], **kwargs)  # type: ignore[arg-type]
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def stages_of(out: str) -> list[str]:
    return [line.split(":")[0] for line in out.splitlines() if line.endswith(": ok")]


def synthetic_profile(tag: str, name: str) -> LanguageProfile:
    """A third language for the multi-target test, built as a module would build one.

    The shipped set is Korean and English; the mechanism is not limited to it, so the
    three-target assertion runs with this profile in the same injected registry the other
    seams come through.
    """
    return LanguageProfile(
        tag=Tag(tag),
        name=name,
        prompt=PromptRules(target_rules=f"Write {name} subtitles plainly."),
        cue=CUE_DEFAULTS,
        codes=Codes(whisper=tag[:2]),
        script=LATIN,
        attribution=None,
        onscreen=OnscreenOcr(recognisers=()),
    )


def three_languages() -> LanguageRegistry:
    return LanguageRegistry.from_profiles(
        [
            REGISTRY.profile("ko"),
            REGISTRY.profile("en"),
            synthetic_profile("de", "German"),
            synthetic_profile("fr", "French"),
        ]
    )


# --- CLI12.1: `run <video>` writes the deliverables the format selects ------------------


def test_run_a_video_writes_both_deliverables_beside_it_and_exits_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, out, err = run_cli(home, [str(video), "--source", "ko"], capsys)

    assert code == 0, err
    assert (video.parent / "input.en.srt").is_file()
    assert (video.parent / "input.en.ass").is_file()
    assert f"wrote {video.parent / 'input.en.srt'}" in out
    assert f"wrote {video.parent / 'input.en.ass'}" in out


@pytest.mark.parametrize(
    ("format", "expected"),
    [
        ("srt", ["input.en.srt"]),
        ("ass", ["input.en.ass"]),
        ("both", ["input.en.ass", "input.en.srt"]),
    ],
)
def test_the_format_setting_selects_which_deliverables_are_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], format: str, expected: list[str]
) -> None:
    home = write_home(tmp_path, format=format)
    video = write_video(tmp_path)

    code, _, err = run_cli(home, [str(video), "--source", "ko"], capsys)

    assert code == 0, err
    written = sorted(path.name for path in video.parent.glob("input.en.*"))
    assert written == expected


def test_the_format_setting_defaults_to_both_when_no_value_is_set(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path, format=None)
    video = write_video(tmp_path)

    code, _, err = run_cli(home, [str(video), "--source", "ko"], capsys)

    assert code == 0, err
    written = sorted(path.name for path in video.parent.glob("input.en.*"))
    assert written == ["input.en.ass", "input.en.srt"]


@pytest.mark.parametrize(
    ("name", "location", "expected"),
    [
        ("plex", "same_dir", "input.en.srt"),
        ("jellyfin", "same_dir", "input.en.srt"),
        ("iso", "same_dir", "input.eng.srt"),
        ("plain", "same_dir", "input.en.srt"),
        ("iso", "subs_folder", "Subs/input.eng.srt"),
        ("jellyfin", "subs_folder", "Subs/input.en.srt"),
    ],
)
def test_the_name_and_location_settings_select_the_deliverable_path(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    location: str,
    expected: str,
) -> None:
    home = write_home(tmp_path, name=name, location=location)
    video = write_video(tmp_path)

    code, out, err = run_cli(home, [str(video), "--source", "ko"], capsys)

    assert code == 0, err
    landed = tmp_path / expected
    assert landed.is_file()
    assert f"wrote {landed}" in out
    if location == "same_dir":
        assert not (tmp_path / "Subs").exists()


def test_run_keeps_the_working_files_in_a_job_directory_under_the_job_root(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, _, err = run_cli(home, [str(video), "--source", "ko"], capsys)

    assert code == 0, err
    job_dirs = [path for path in (tmp_path / "jobs").iterdir() if path.is_dir()]
    assert len(job_dirs) == 1
    job_dir = job_dirs[0]
    for name in ("job.json", "segments.json", "glossary.tsv", "translated.json", "cues.json"):
        assert (job_dir / name).is_file(), name
    assert (job_dir / "qa.json").is_file()


def test_the_event_stream_names_each_stage_once_in_order(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, out, err = run_cli(home, [str(video), "--source", "ko"], capsys)

    assert code == 0, err
    assert stages_of(out) == [
        "probe",
        "extract",
        "transcribe",
        "glossary",
        "onscreen",
        "translate",
        "fit",
        "write",
    ]


# --- CLI12.2: `run --job <file>` and its relative paths --------------------------------


def test_run_job_resolves_a_relative_input_against_the_job_file_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    home = write_home(tmp_path)
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "input.mkv").write_bytes(b"not really media")
    job = JobConfig(
        input_path=Path("input.mkv"),
        job_dir=Path("job"),
        source_lang="ko",
        target_lang="en",
        model="tiny",
        device="cpu",
    )
    path = nested / "job.json"
    path.write_text(json.dumps(job.to_dict()), encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    code, _, err = run_cli(home, ["--job", str(path)], capsys)

    assert code == 0, err
    assert (nested / "input.en.srt").is_file()
    assert not (elsewhere / "input.en.srt").exists()
    assert (nested / "job" / "segments.json").is_file()


def test_run_job_accepts_the_same_job_shape_as_an_in_memory_job(tmp_path: Path) -> None:
    job = JobConfig(
        input_path=Path("input.mkv"),
        job_dir=Path("job"),
        source_lang="ko",
        target_lang="en",
        context="a scene",
        model="small",
        device="cpu",
    )
    path = tmp_path / "job.json"
    path.write_text(json.dumps(job.to_dict()), encoding="utf-8")

    loaded = load_job(path)

    assert loaded.source_lang == job.source_lang
    assert loaded.target_lang == job.target_lang
    assert loaded.context == job.context
    assert loaded.model == job.model
    assert loaded.device == job.device
    assert loaded.input_path == (tmp_path / "input.mkv").resolve()
    assert loaded.job_dir == (tmp_path / "job").resolve()


def test_a_flag_overrides_the_job_file_for_one_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    path, job = write_job(tmp_path)
    other = tmp_path / "other"

    code, _, err = run_cli(
        home, ["--job", str(path), "--context", "a scene", "--job-dir", str(other)], capsys
    )

    assert code == 0, err
    assert (other / "job.json").is_file()
    assert not (job.job_dir / "job.json").exists()
    snapshot = json.loads((other / "job.json").read_text(encoding="utf-8"))
    assert snapshot["context"] == "a scene"


# --- CLI12.3: three targets, one transcription -----------------------------------------


def test_three_targets_transcribe_once_and_write_one_deliverable_set_each(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    single_video = write_video(tmp_path, "single.mkv")
    transcriber = FakeTranscriber()
    single = FakeTranscriber()

    code, out, err = run_cli(
        home,
        [
            str(video),
            "--source",
            "ko",
            "--target",
            "en",
            "--target",
            "de",
            "--target",
            "fr",
        ],
        capsys,
        registry=three_languages(),
        transcriber=transcriber,
    )
    single_code, _, single_err = run_cli(
        home, [str(single_video), "--source", "ko", "--target", "en"], capsys, transcriber=single
    )

    assert code == 0, err
    assert single_code == 0, single_err
    # Recognition is the job's, not the target's: three targets cost the same two passes.
    assert len(transcriber.calls) == len(single.calls)
    assert [call.pass_index for call in transcriber.calls] == [PASS_ONE, PASS_TWO]
    stages = stages_of(out)
    assert stages.count("transcribe") == 1
    for stage in ("translate", "fit", "write"):
        assert stages.count(stage) == 3, stage
    for tag in ("en", "de", "fr"):
        assert (video.parent / f"input.{tag}.srt").is_file(), tag
        assert (video.parent / f"input.{tag}.ass").is_file(), tag


def test_each_target_gets_its_own_working_directory_in_one_job(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, _, err = run_cli(
        home,
        [str(video), "--source", "ko", "--target", "en", "--target", "de"],
        capsys,
        registry=three_languages(),
    )

    assert code == 0, err
    job_dir = next(path for path in (tmp_path / "jobs").iterdir() if path.is_dir())
    for tag in ("en", "de"):
        assert (job_dir / tag / "qa.json").is_file(), tag
        assert (job_dir / tag / "cues.json").is_file(), tag


# --- CLI12.4: `--json` streams one JSON object per line on stdout -----------------------


def test_json_streams_one_json_object_per_line_on_stdout_and_human_text_on_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, out, err = run_cli(home, [str(video), "--source", "ko", "--json"], capsys, onscreen=None)

    assert code == 0, err
    lines = out.splitlines()
    assert lines
    events = [json.loads(line) for line in lines]
    assert all(isinstance(event, dict) for event in events)
    assert [event for event in events if event["event"] == "stage"] == [
        {"event": "stage", "stage": stage, "status": "ok"}
        for stage in (
            "probe",
            "extract",
            "transcribe",
            "glossary",
            "translate",
            "fit",
            "write",
        )
    ]
    assert [event["path"] for event in events if event["event"] == "wrote"] == [
        str(video.parent / "input.en.srt"),
        str(video.parent / "input.en.ass"),
    ]
    assert sum(1 for event in events if event["event"] == "wrote") == 2
    # The human rendering still exists, on stderr only.
    assert "probe: ok" in err
    assert f"wrote {video.parent / 'input.en.srt'}" in err
    assert "probe: ok" not in out


def test_json_keeps_the_model_install_lines_off_stdout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    home = write_home(tmp_path, engine="local")
    video = write_video(tmp_path)
    install = model_install(tmp_path)
    monkeypatch.setattr(subsmith.cli.run, "resolve_for_pair", lambda pair, **kw: install)
    monkeypatch.setattr(
        subsmith.cli.run.OnnxOcrEngine,
        "for_language",
        staticmethod(lambda *args, **kwargs: FakeEngine()),
    )
    monkeypatch.setattr(subsmith.cli.run, "FfmpegFrameSource", lambda path: FakeFrameSource())

    code, out, err = run_cli(home, [str(video), "--source", "ko", "--json"], capsys, onscreen=None)

    assert code == 0, err
    for line in out.splitlines():
        assert isinstance(json.loads(line), dict)
    assert "installed rec.onnx" in err
    assert "installed rec.onnx" not in out


# --- CLI12.5: the exit codes ------------------------------------------------------------


def test_exit_one_when_the_pipeline_refuses_the_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, _, err = run_cli(
        home, [str(video), "--source", "ko"], capsys, transcriber=FakeTranscriber(segments=())
    )

    assert code == 1
    assert "input.mkv" in err


def test_exit_one_when_the_deliverable_exists_without_overwrite(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    first, _, err = run_cli(home, [str(video), "--source", "ko"], capsys)
    assert first == 0, err

    second, _, err = run_cli(home, [str(video), "--source", "ko"], capsys)

    assert second == 1
    assert "--overwrite" in err


def test_overwrite_replaces_the_deliverable_and_keeps_the_previous_file_as_bak(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    assert run_cli(home, [str(video), "--source", "ko"], capsys)[0] == 0

    code, _, err = run_cli(home, [str(video), "--source", "ko", "--overwrite"], capsys)

    assert code == 0, err
    assert (video.parent / "input.en.srt").is_file()
    assert (video.parent / "input.en.srt.bak").is_file()


def test_exit_two_when_the_settings_file_is_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    video = write_video(tmp_path)

    code, _, err = run_cli(home, [str(video), "--source", "ko"], capsys)

    assert code == 2
    assert "settings.toml" in err


def test_exit_two_when_the_job_file_is_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)

    code, _, err = run_cli(home, ["--job", str(tmp_path / "nowhere.json")], capsys)

    assert code == 2
    assert "nowhere.json" in err


def test_exit_two_when_the_job_file_misses_a_required_field(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    path, _ = write_job(tmp_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    del payload["source_lang"]
    path.write_text(json.dumps(payload), encoding="utf-8")

    code, _, err = run_cli(home, ["--job", str(path)], capsys)

    assert code == 2
    assert "source_lang" in err


def test_exit_two_when_the_job_file_is_not_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    path = tmp_path / "job.json"
    path.write_text("{not json", encoding="utf-8")

    code, _, err = run_cli(home, ["--job", str(path)], capsys)

    assert code == 2
    assert "job.json" in err


def test_exit_two_when_the_job_file_is_not_utf8(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    path = tmp_path / "job.json"
    path.write_bytes("{not json}".encode("utf-16"))

    code, out, err = run_cli(home, ["--job", str(path)], capsys)

    assert code == 2
    assert "job.json" in err
    assert "cannot read the job description" in err
    assert "Traceback" not in err
    assert out == ""


def test_exit_two_when_a_job_file_target_has_no_shipped_profile(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    path, _ = write_job(tmp_path, target_lang="fr")

    code, _, err = run_cli(home, ["--job", str(path)], capsys)

    assert code == 2
    assert "fr" in err


def test_exit_two_when_a_target_has_no_shipped_profile(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, _, err = run_cli(home, [str(video), "--source", "ko", "--target", "fr"], capsys)

    assert code == 2
    assert "fr" in err


def test_exit_two_when_run_names_a_video_with_no_source_language(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, _, err = run_cli(home, [str(video)], capsys)

    assert code == 2
    assert "--source" in err


def test_exit_two_when_no_video_and_no_job_are_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)

    code, _, err = run_cli(home, [], capsys)

    assert code == 2
    assert "--job" in err


def test_exit_two_when_one_job_dir_is_named_with_several_videos(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    first = write_video(tmp_path, "first.mkv")
    second = write_video(tmp_path, "second.mkv")
    shared = tmp_path / "out"

    code, out, err = run_cli(
        home,
        [str(first), str(second), "--source", "ko", "--job-dir", str(shared)],
        capsys,
    )

    assert code == 2
    assert "--job-dir" in err
    assert not shared.exists()
    assert "wrote" not in out


def test_one_video_with_a_job_dir_keeps_state_there_and_deliverables_beside_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path, "single.mkv")
    chosen = tmp_path / "out"

    code, out, err = run_cli(home, [str(video), "--source", "ko", "--job-dir", str(chosen)], capsys)

    assert code == 0, err
    assert (chosen / "job.json").is_file()
    assert (chosen / "segments.json").is_file()
    assert (tmp_path / "single.en.srt").is_file()
    assert f"wrote {tmp_path / 'single.en.srt'}" in out
    assert not (chosen / "single.en.srt").exists()


def test_several_videos_run_with_a_job_directory_each(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    first = write_video(tmp_path, "first.mkv")
    second = write_video(tmp_path, "second.mkv")

    code, _, err = run_cli(home, [str(first), str(second), "--source", "ko"], capsys)

    assert code == 0, err
    assert (tmp_path / "first.en.srt").is_file()
    assert (tmp_path / "second.en.srt").is_file()
    job_dirs = [path for path in (tmp_path / "jobs").iterdir() if path.is_dir()]
    assert len(job_dirs) == 2


def test_a_second_run_on_the_same_job_directory_skips_completed_stages(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    chosen = tmp_path / "out"

    first_code, first_out, first_err = run_cli(
        home,
        [str(video), "--source", "ko", "--job-dir", str(chosen)],
        capsys,
        onscreen=None,
    )
    transcriber = FakeTranscriber()
    second_code, second_out, second_err = run_cli(
        home,
        [str(video), "--source", "ko", "--job-dir", str(chosen), "--overwrite"],
        capsys,
        transcriber=transcriber,
        onscreen=None,
    )

    assert first_code == 0, first_err
    assert stages_of(first_out) == [
        "probe",
        "extract",
        "transcribe",
        "glossary",
        "translate",
        "fit",
        "write",
    ]
    assert second_code == 0, second_err
    assert stages_of(second_out) == ["write"]
    assert transcriber.calls == []
    assert (video.parent / "input.en.srt").is_file()


def test_exit_four_when_the_provider_refuses_a_request(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    def refusing(target: LanguageProfile) -> FakeTranslator:
        raise ProviderRefusal("content_policy_violation", call="translate")

    code, _, err = run_cli(home, [str(video), "--source", "ko"], capsys, translator_for=refusing)

    assert code == 4
    assert "input.mkv" in err
    assert "content_policy_violation" in err


def test_exit_130_when_the_run_is_interrupted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class Interrupting(FakeTranscriber):
        def transcribe(self, *args: object, **kwargs: object) -> list:
            raise KeyboardInterrupt

    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, _, err = run_cli(home, [str(video), "--source", "ko"], capsys, transcriber=Interrupting())

    assert code == 130
    assert "interrupted" in err
    assert "Traceback" not in err


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal delivery")
def test_a_sigint_during_ffmpeg_ingest_exits_130_not_a_pipeline_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class InterruptingMedia(FakeMediaRunner):
        def run(self, argv: Sequence[str]) -> Any:
            if argv[0] == "ffmpeg":
                os.kill(os.getpid(), signal.SIGINT)
                return CommandResult(255, "", "")
            return super().run(argv)

    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, _, err = run_cli(
        home,
        [str(video), "--source", "ko"],
        capsys,
        runner=InterruptingMedia(),
        onscreen=None,
    )

    assert code == 130
    assert "interrupted" in err
    assert "ffmpeg could not extract" not in err
    assert "Traceback" not in err


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal delivery")
def test_a_sigint_during_ffprobe_ingest_exits_130_not_a_pipeline_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class InterruptingMedia(FakeMediaRunner):
        def run(self, argv: Sequence[str]) -> Any:
            if argv[0] == "ffprobe":
                os.kill(os.getpid(), signal.SIGINT)
                return CommandResult(1, "", "probe stopped by signal")
            return super().run(argv)

    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, _, err = run_cli(
        home,
        [str(video), "--source", "ko"],
        capsys,
        runner=InterruptingMedia(),
        onscreen=None,
    )

    assert code == 130
    assert "interrupted" in err
    assert "ffprobe could not read" not in err
    assert "Traceback" not in err


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal delivery")
def test_a_provider_refusal_after_a_pending_sigint_still_exits_130(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class RefusingAfterInterrupt(FakeTranslator):
        def translate(self, request: Any) -> Any:
            os.kill(os.getpid(), signal.SIGINT)
            raise ProviderRefusal("content_policy_violation", call="translate")

    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, _, err = run_cli(
        home,
        [str(video), "--source", "ko"],
        capsys,
        translator_for=lambda target: RefusingAfterInterrupt(),
        onscreen=None,
    )

    assert code == 130
    assert "interrupted" in err
    assert "content_policy_violation" not in err
    assert "Traceback" not in err


def test_the_interrupt_guard_module_keeps_python_314_annotations() -> None:
    from subsmith.cli.interrupts import InterruptGuard

    assert InterruptGuard.__enter__.__annotations__["return"] is InterruptGuard


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal delivery")
def test_one_sigint_finishes_the_stage_and_exits_130_with_a_resumable_job_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class Interrupting(FakeTranscriber):
        def transcribe(
            self,
            audio_path: Path,
            *,
            language: str,
            hotwords: Sequence[str] = (),
            pass_index: int = PASS_ONE,
            spans: Sequence[SpeechRun] | None = None,
            on_progress: ProgressCallback | None = None,
        ) -> list[Segment]:
            if pass_index == PASS_ONE:
                os.kill(os.getpid(), signal.SIGINT)
            return super().transcribe(
                audio_path,
                language=language,
                hotwords=hotwords,
                pass_index=pass_index,
                spans=spans,
                on_progress=on_progress,
            )

    home = write_home(tmp_path)
    video = write_video(tmp_path)
    chosen = tmp_path / "out"
    transcriber = Interrupting()

    code, _, err = run_cli(
        home,
        [str(video), "--source", "ko", "--job-dir", str(chosen)],
        capsys,
        transcriber=transcriber,
    )

    assert code == 130
    assert "interrupted" in err
    assert "Traceback" not in err
    # The stage that was running finished and reported its artifacts; the next never began.
    assert (chosen / "job.json").is_file()
    assert (chosen / "probe.json").is_file()
    assert (chosen / "audio.wav").is_file()
    assert not (chosen / "segments.json").exists()
    assert [call.pass_index for call in transcriber.calls] == [PASS_ONE]
    assert not list(chosen.glob("*.part"))
    assert not list(chosen.glob("*.tmp"))
    assert not (tmp_path / "input.en.srt").exists()
    # Resumable: the lock was released, and another run on the same directory completes.
    second_code, _, second_err = run_cli(
        home,
        [str(video), "--source", "ko", "--job-dir", str(chosen)],
        capsys,
        transcriber=FakeTranscriber(),
    )
    assert second_code == 0, second_err
    assert (tmp_path / "input.en.srt").is_file()


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal delivery")
def test_a_sigint_during_the_glossary_pass_keeps_segments_json_and_exits_130(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class InterruptingPassTwo(FakeTranscriber):
        def transcribe(
            self,
            audio_path: Path,
            *,
            language: str,
            hotwords: Sequence[str] = (),
            pass_index: int = PASS_ONE,
            spans: Sequence[SpeechRun] | None = None,
            on_progress: ProgressCallback | None = None,
        ) -> list[Segment]:
            if pass_index == PASS_TWO:
                os.kill(os.getpid(), signal.SIGINT)
            return super().transcribe(
                audio_path,
                language=language,
                hotwords=hotwords,
                pass_index=pass_index,
                spans=spans,
                on_progress=on_progress,
            )

    home = write_home(tmp_path)
    video = write_video(tmp_path)
    chosen = tmp_path / "out"
    transcriber = InterruptingPassTwo()

    code, _, err = run_cli(
        home,
        [str(video), "--source", "ko", "--job-dir", str(chosen)],
        capsys,
        transcriber=transcriber,
    )

    assert code == 130
    assert "interrupted" in err
    assert "Traceback" not in err
    assert [call.pass_index for call in transcriber.calls] == [PASS_ONE, PASS_TWO]
    assert (chosen / "glossary.tsv").is_file()
    # Both passes finished and merged, so the recognition artifact is kept for resume.
    assert (chosen / "segments.json").is_file()
    second_transcriber = FakeTranscriber()
    second_code, _, second_err = run_cli(
        home,
        [str(video), "--source", "ko", "--job-dir", str(chosen)],
        capsys,
        transcriber=second_transcriber,
    )
    assert second_code == 0, second_err
    assert second_transcriber.calls == []
    assert (video.parent / "input.en.srt").is_file()


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal delivery")
def test_a_sigint_during_ffmpeg_ingest_reports_probe_and_extract_before_exiting_130(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class InterruptingMedia(FakeMediaRunner):
        def run(self, argv: Sequence[str]) -> Any:
            if argv[0] == "ffmpeg":
                os.kill(os.getpid(), signal.SIGINT)
            return super().run(argv)

    home = write_home(tmp_path)
    video = write_video(tmp_path)
    chosen = tmp_path / "out"

    code, out, err = run_cli(
        home,
        [str(video), "--source", "ko", "--json", "--job-dir", str(chosen)],
        capsys,
        runner=InterruptingMedia(),
    )

    assert code == 130
    assert "interrupted" in err
    assert "Traceback" not in err
    events = [json.loads(line) for line in out.splitlines()]
    assert events == [
        {"event": "stage", "stage": "probe", "status": "ok"},
        {"event": "stage", "stage": "extract", "status": "ok"},
    ]
    assert (chosen / "probe.json").is_file()
    assert (chosen / "audio.wav").is_file()


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal delivery")
def test_a_sigint_during_fit_keeps_the_cues_artifact_and_exits_130(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_fit = subsmith.pipeline.run.fit_cues

    def interrupt_after_fitting(*args: Any, **kwargs: Any) -> Any:
        fitted = real_fit(*args, **kwargs)
        os.kill(os.getpid(), signal.SIGINT)
        return fitted

    monkeypatch.setattr("subsmith.pipeline.run.fit_cues", interrupt_after_fitting)
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    chosen = tmp_path / "out"

    code, out, err = run_cli(
        home,
        [str(video), "--source", "ko", "--job-dir", str(chosen)],
        capsys,
    )

    assert code == 130
    assert "interrupted" in err
    assert "Traceback" not in err
    assert "fit: ok" in out
    assert (chosen / "cues.json").is_file()
    assert not (video.parent / "input.en.srt").exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal delivery")
def test_a_second_sigint_exits_without_waiting_for_the_stage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    entered = threading.Event()
    finished = threading.Event()

    class Blocking(FakeTranscriber):
        def transcribe(
            self,
            audio_path: Path,
            *,
            language: str,
            hotwords: Sequence[str] = (),
            pass_index: int = PASS_ONE,
            spans: Sequence[SpeechRun] | None = None,
            on_progress: ProgressCallback | None = None,
        ) -> list[Segment]:
            entered.set()
            finished.wait(timeout=10)
            finished.set()
            return super().transcribe(
                audio_path,
                language=language,
                hotwords=hotwords,
                pass_index=pass_index,
                spans=spans,
                on_progress=on_progress,
            )

    def interrupt_twice() -> None:
        entered.wait(timeout=5)
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(0.1)
        os.kill(os.getpid(), signal.SIGINT)

    home = write_home(tmp_path)
    video = write_video(tmp_path)
    sender = threading.Thread(target=interrupt_twice)
    sender.start()
    try:
        started = time.monotonic()
        code, _, err = run_cli(home, [str(video), "--source", "ko"], capsys, transcriber=Blocking())
        elapsed = time.monotonic() - started
    finally:
        sender.join()

    assert code == 130
    assert "interrupted" in err
    assert "Traceback" not in err
    assert not finished.is_set()
    assert elapsed < 5


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal delivery")
def test_a_sigint_during_the_qa_report_exits_130_with_the_deliverables_written(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_measure = subsmith.pipeline.run.measure_qa

    def interrupt_after_measuring(*args: Any, **kwargs: Any) -> dict[str, Any]:
        report = real_measure(*args, **kwargs)
        os.kill(os.getpid(), signal.SIGINT)
        return report

    monkeypatch.setattr("subsmith.pipeline.run.measure_qa", interrupt_after_measuring)
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, out, err = run_cli(home, [str(video), "--source", "ko"], capsys, onscreen=None)

    assert code == 130
    assert "interrupted" in err
    assert "Traceback" not in err
    assert "write: ok" in out
    assert (video.parent / "input.en.srt").is_file()
    assert (video.parent / "input.en.ass").is_file()


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal delivery")
def test_a_sigint_during_one_target_stops_before_the_next_target_translates(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_measure = subsmith.pipeline.run.measure_qa

    def interrupt_after_measuring(*args: Any, **kwargs: Any) -> dict[str, Any]:
        report = real_measure(*args, **kwargs)
        os.kill(os.getpid(), signal.SIGINT)
        return report

    monkeypatch.setattr("subsmith.pipeline.run.measure_qa", interrupt_after_measuring)
    built: dict[str, FakeTranslator] = {}

    def translator_for(target: LanguageProfile) -> FakeTranslator:
        translator = FakeTranslator()
        built[str(target.tag)] = translator
        return translator

    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, _, err = run_cli(
        home,
        [str(video), "--source", "ko", "--target", "en", "--target", "de"],
        capsys,
        registry=three_languages(),
        translator_for=translator_for,
        onscreen=None,
    )

    assert code == 130
    assert "interrupted" in err
    assert "en" in built and built["en"].requests
    assert "de" not in built
    assert not (video.parent / "input.de.srt").exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal delivery")
def test_a_sigint_during_write_keeps_qa_and_emits_wrote_events(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_write = subsmith.pipeline.run.write_srt
    writes = {"count": 0}

    def interrupt_after_writing(*args: Any, **kwargs: Any) -> Path:
        path = real_write(*args, **kwargs)
        writes["count"] += 1
        if writes["count"] == 1:
            os.kill(os.getpid(), signal.SIGINT)
        return path

    monkeypatch.setattr("subsmith.pipeline.run.write_srt", interrupt_after_writing)
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    chosen = tmp_path / "out"

    code, out, err = run_cli(
        home,
        [str(video), "--source", "ko", "--json", "--job-dir", str(chosen)],
        capsys,
        onscreen=None,
    )

    assert code == 130
    assert "interrupted" in err
    assert "Traceback" not in err
    events = [json.loads(line) for line in out.splitlines()]
    wrote = [event["path"] for event in events if event["event"] == "wrote"]
    assert wrote == [
        str(video.parent / "input.en.srt"),
        str(video.parent / "input.en.ass"),
    ]
    assert (chosen / "qa.json").is_file()
    assert (video.parent / "input.en.srt").is_file()
    assert (video.parent / "input.en.ass").is_file()
    second_code, second_out, second_err = run_cli(
        home,
        [str(video), "--source", "ko", "--job-dir", str(chosen), "--overwrite"],
        capsys,
        onscreen=None,
    )
    assert second_code == 0, second_err
    assert stages_of(second_out) == ["write"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal delivery")
def test_a_sigint_before_the_next_target_emits_the_finished_targets_wrote_events(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_measure = subsmith.pipeline.run.measure_qa
    measured = {"count": 0}

    def interrupt_after_first_target(*args: Any, **kwargs: Any) -> dict[str, Any]:
        report = real_measure(*args, **kwargs)
        measured["count"] += 1
        if measured["count"] == 1:
            os.kill(os.getpid(), signal.SIGINT)
        return report

    monkeypatch.setattr("subsmith.pipeline.run.measure_qa", interrupt_after_first_target)
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    chosen = tmp_path / "out"

    code, out, err = run_cli(
        home,
        [
            str(video),
            "--source",
            "ko",
            "--target",
            "en",
            "--target",
            "de",
            "--json",
            "--job-dir",
            str(chosen),
        ],
        capsys,
        registry=three_languages(),
        onscreen=None,
    )

    assert code == 130
    assert "interrupted" in err
    assert "Traceback" not in err
    events = [json.loads(line) for line in out.splitlines()]
    wrote = [event["path"] for event in events if event["event"] == "wrote"]
    assert wrote == [
        str(video.parent / "input.en.srt"),
        str(video.parent / "input.en.ass"),
    ]
    assert [event["stage"] for event in events if event["event"] == "stage"].count("write") == 1
    assert (video.parent / "input.en.srt").is_file()
    assert not (video.parent / "input.de.srt").exists()


# --- CLI12.16: a held job directory is refused with exit 2 ------------------------------


def test_a_second_run_on_a_held_job_directory_exits_two_naming_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    chosen = tmp_path / "job"
    chosen.mkdir()
    first_artifacts = {
        "job.json": '{"source_lang": "ko"}',
        "segments.json": '{"segments": []}',
    }
    for name, text in first_artifacts.items():
        (chosen / name).write_text(text, encoding="utf-8")
    held = JobLock(chosen)
    held.acquire()
    try:
        code, _, err = run_cli(
            home, [str(video), "--source", "ko", "--job-dir", str(chosen)], capsys
        )
        names = sorted(path.name for path in chosen.iterdir())
    finally:
        held.release()

    assert code == 2
    assert str(chosen) in err
    assert "another run holds" in err
    assert "Traceback" not in err
    assert names == [".lock", "job.json", "segments.json"]
    for name, text in first_artifacts.items():
        assert (chosen / name).read_text(encoding="utf-8") == text
    assert not (tmp_path / "input.en.srt").exists()


# --- The wiring the command itself performs --------------------------------------------


def test_the_command_wires_the_nominator_into_the_glossary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    path, job = write_job(tmp_path)
    nominator = FakeNominator((NominatedTerm("일찍", "early", "term"),))

    code, _, err = run_cli(home, ["--job", str(path)], capsys, nominator=nominator)

    assert code == 0, err
    glossary = (job.job_dir / "glossary.tsv").read_text(encoding="utf-8-sig")
    assert "일찍\tearly\tterm" in glossary


def test_the_report_carries_the_provider_the_onscreen_engine_ran_on(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    path, job = write_job(tmp_path)
    stage = OnscreenStage(
        engine=EngineName.LOCAL,
        ocr=FakeEngine({2000: (fragment("구독과 좋아요"),)}, provider="cuda"),
        frames=FakeFrameSource(),
    )

    code, _, err = run_cli(home, ["--job", str(path)], capsys, onscreen=stage)

    assert code == 0, err
    report = json.loads((job.job_dir / "qa.json").read_text(encoding="utf-8"))
    assert report["onscreen"]["provider"] == "cuda"
    assert report["onscreen"]["cards"] == 1


def model_install(tmp_path: Path) -> ModelInstall:
    """A pinned model set for the pair, with the recogniser reported as written this run."""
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
    files = ModelFiles(directory=tmp_path / "models", det=det, rec=rec, config=config)
    return ModelInstall(files, (rec,))


def test_the_command_states_what_it_installed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install = model_install(tmp_path)
    monkeypatch.setattr(subsmith.cli.run, "resolve_for_pair", lambda pair, **kw: install)
    monkeypatch.setattr(
        subsmith.cli.run.OnnxOcrEngine,
        "for_language",
        staticmethod(lambda *args, **kwargs: FakeEngine()),
    )
    _, job = write_job(tmp_path)

    stage = build_onscreen(load_pair("ko", "en"), job)

    out = capsys.readouterr().out
    assert "already installed det.onnx" in out
    assert "installed rec.onnx" in out
    assert "already installed rec.yml" in out
    assert stage.engine == EngineName.LOCAL


@pytest.mark.parametrize("engine", ["off", "local"])
def test_the_onscreen_engine_setting_decides_whether_the_stage_runs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    engine: str,
) -> None:
    """With no stage injected, the settings value alone decides the on-screen stage."""
    home = write_home(tmp_path, engine=engine)
    video = write_video(tmp_path)
    install = model_install(tmp_path)
    resolved: list[object] = []

    def recording(pair: object, **kwargs: object) -> ModelInstall:
        resolved.append(pair)
        return install

    monkeypatch.setattr(subsmith.cli.run, "resolve_for_pair", recording)
    monkeypatch.setattr(
        subsmith.cli.run.OnnxOcrEngine,
        "for_language",
        staticmethod(lambda *args, **kwargs: FakeEngine()),
    )
    monkeypatch.setattr(subsmith.cli.run, "FfmpegFrameSource", lambda path: FakeFrameSource())

    code, out, err = run_cli(home, [str(video), "--source", "ko"], capsys, onscreen=None)

    assert code == 0, err
    job_dir = next(path for path in (tmp_path / "jobs").iterdir() if path.is_dir())
    if engine == "off":
        assert resolved == []
        assert "onscreen" not in stages_of(out)
        assert not (job_dir / "onscreen.json").exists()
    else:
        assert len(resolved) == 1
        assert "onscreen" in stages_of(out)
        report = json.loads((job_dir / "qa.json").read_text(encoding="utf-8"))
        assert report["onscreen"]["engine"] == "local"


def test_the_job_snapshot_records_the_resolved_job(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    path, job = write_job(tmp_path)

    code, _, err = run_cli(home, ["--job", str(path), "--overwrite"], capsys)

    assert code == 0, err
    snapshot = json.loads((job.job_dir / "job.json").read_text(encoding="utf-8"))
    assert snapshot["source_lang"] == "ko"
    assert snapshot["target_lang"] == "en"
    assert "overwrite" not in snapshot


def test_a_job_file_inside_its_job_directory_is_not_rewritten(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    source = write_video(tmp_path)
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

    code, _, err = run_cli(home, ["--job", str(path)], capsys)

    assert code == 0, err
    assert path.read_text(encoding="utf-8") == original
    assert (source.parent / "input.en.srt").is_file()


# --- A requested target the video already carries as an embedded track -----------------


@pytest.mark.parametrize("answer", ["", "n"])
def test_a_terminal_run_asks_before_extraction_and_declining_exits_zero(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    answer: str,
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    prompts = pretend_terminal(monkeypatch, answer)
    runner = EmbeddedTrackRunner()

    code, out, err = run_cli(home, [str(video), "--source", "ko"], capsys, runner=runner)

    assert code == 0
    assert out.splitlines() == [f'skip {video} en: embedded stream 2: language="eng" -> en']
    assert err == ""
    assert prompts and "embedded stream 2" in prompts[0]
    assert [call[0] for call in runner.calls] == ["ffprobe"]
    assert not (tmp_path / "jobs").exists()
    assert not (tmp_path / "input.en.srt").exists()
    assert not (tmp_path / "input.en.ass").exists()


def test_a_terminal_run_answering_yes_generates_despite_the_embedded_track(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    prompts = pretend_terminal(monkeypatch, "y")
    runner = EmbeddedTrackRunner()

    code, out, err = run_cli(home, [str(video), "--source", "ko"], capsys, runner=runner)

    assert code == 0, err
    assert prompts and "embedded stream 2" in prompts[0]
    assert (tmp_path / "input.en.srt").is_file()
    assert "probe: ok" in out
    assert not any(line.startswith("skip ") for line in out.splitlines())


def interrupt_at_prompt(monkeypatch: pytest.MonkeyPatch, answer: str) -> list[str]:
    """Run as if on a terminal where SIGINT arrives while the prompt waits for `answer`."""
    prompts: list[str] = []

    def reply(prompt: str = "") -> str:
        prompts.append(prompt)
        os.kill(os.getpid(), signal.SIGINT)
        return answer

    monkeypatch.setattr(subsmith.cli.run, "_is_terminal", lambda: True)
    monkeypatch.setattr("builtins.input", reply)
    return prompts


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal delivery")
def test_a_sigint_while_declining_the_generate_prompt_exits_130(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    prompts = interrupt_at_prompt(monkeypatch, "n")
    runner = EmbeddedTrackRunner()

    code, out, err = run_cli(home, [str(video), "--source", "ko"], capsys, runner=runner)

    assert code == 130
    assert "subsmith-cli: interrupted" in err
    assert "Traceback" not in err
    assert out == ""
    assert prompts and "embedded stream 2" in prompts[0]
    assert [call[0] for call in runner.calls] == ["ffprobe"]
    assert not (tmp_path / "jobs").exists()
    assert not (tmp_path / "input.en.srt").exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal delivery")
def test_a_sigint_while_accepting_the_generate_prompt_exits_130(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    prompts = interrupt_at_prompt(monkeypatch, "y")
    runner = EmbeddedTrackRunner()

    code, out, err = run_cli(home, [str(video), "--source", "ko"], capsys, runner=runner)

    assert code == 130
    assert "subsmith-cli: interrupted" in err
    assert "Traceback" not in err
    assert out == ""
    assert prompts and "embedded stream 2" in prompts[0]
    assert [call[0] for call in runner.calls] == ["ffprobe"]
    assert not (tmp_path / "jobs").exists()
    assert not (tmp_path / "input.en.srt").exists()


def test_json_run_streams_stage_and_wrote_events_on_stdout_with_human_lines_on_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, out, err = run_cli(home, [str(video), "--source", "ko", "--json"], capsys)

    assert code == 0, err
    events = [json.loads(line) for line in out.splitlines()]
    assert [event["stage"] for event in events if event["event"] == "stage"] == [
        "probe",
        "extract",
        "transcribe",
        "glossary",
        "onscreen",
        "translate",
        "fit",
        "write",
    ]
    assert [event["path"] for event in events if event["event"] == "wrote"] == [
        str(tmp_path / "input.en.srt"),
        str(tmp_path / "input.en.ass"),
    ]
    assert "probe: ok" in err
    assert "probe: ok" not in out


def test_without_a_terminal_a_run_does_not_generate_and_names_regenerate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    monkeypatch.setattr(subsmith.cli.run, "_is_terminal", lambda: False)
    refuse_a_prompt(monkeypatch)
    runner = EmbeddedTrackRunner()

    code, out, err = run_cli(home, [str(video), "--source", "ko"], capsys, runner=runner)

    assert code == 0
    lines = out.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith(f'skip {video} en: embedded stream 2: language="eng" -> en')
    assert "--regenerate" in lines[0]
    assert err == ""
    assert [call[0] for call in runner.calls] == ["ffprobe"]
    assert not (tmp_path / "jobs").exists()
    assert not (tmp_path / "input.en.srt").exists()


def test_json_run_never_generates_by_default_and_emits_one_json_skip_event(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    monkeypatch.setattr(subsmith.cli.run, "_is_terminal", lambda: True)
    refuse_a_prompt(monkeypatch)
    runner = EmbeddedTrackRunner()

    code, out, err = run_cli(home, [str(video), "--source", "ko", "--json"], capsys, runner=runner)

    assert code == 0
    payload = json.loads(out)
    assert payload["event"] == "skip"
    assert payload["video"] == str(video)
    assert payload["targets"] == [
        {"tag": "en", "evidence": 'embedded stream 2: language="eng" -> en'}
    ]
    assert "--regenerate" in payload["hint"]
    assert err == ""
    assert [call[0] for call in runner.calls] == ["ffprobe"]
    assert not (tmp_path / "jobs").exists()
    assert not (tmp_path / "input.en.srt").exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal delivery")
def test_a_sigint_during_the_preflight_probe_of_a_skipped_video_exits_130(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    class InterruptingEmbedded(EmbeddedTrackRunner):
        def run(self, argv: Sequence[str]) -> Any:
            if argv[0] == "ffprobe":
                os.kill(os.getpid(), signal.SIGINT)
            return super().run(argv)

    home = write_home(tmp_path)
    video = write_video(tmp_path)
    monkeypatch.setattr(subsmith.cli.run, "_is_terminal", lambda: False)
    refuse_a_prompt(monkeypatch)

    code, out, err = run_cli(
        home, [str(video), "--source", "ko", "--json"], capsys, runner=InterruptingEmbedded()
    )

    assert code == 130
    assert "interrupted" in err
    assert out == ""
    assert "Traceback" not in err
    assert not (tmp_path / "jobs").exists()


@pytest.mark.parametrize("terminal", [True, False])
def test_regenerate_runs_the_usual_workflow_without_asking(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    terminal: bool,
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    monkeypatch.setattr(subsmith.cli.run, "_is_terminal", lambda: terminal)
    refuse_a_prompt(monkeypatch)
    runner = EmbeddedTrackRunner()

    code, out, err = run_cli(
        home, [str(video), "--source", "ko", "--regenerate"], capsys, runner=runner
    )

    assert code == 0, err
    assert (tmp_path / "input.en.srt").is_file()
    assert (tmp_path / "input.en.ass").is_file()
    assert stages_of(out) == [
        "probe",
        "extract",
        "transcribe",
        "glossary",
        "onscreen",
        "translate",
        "fit",
        "write",
    ]
    assert any(call[0] == "ffmpeg" for call in runner.calls)


def test_the_run_question_and_the_watch_skip_return_the_same_verdict_and_evidence(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    runner = EmbeddedTrackRunner()
    watch_verdict = decide(video, [REGISTRY.profile("en")], probe=probe_media(video, runner))
    assert watch_verdict.skip
    assert watch_verdict.lines() == (f'skip {video} en: embedded stream 2: language="eng" -> en',)
    prompts = pretend_terminal(monkeypatch, "n")

    code, out, err = run_cli(home, [str(video), "--source", "ko"], capsys, runner=runner)

    assert code == 0
    assert out.splitlines() == list(watch_verdict.lines())
    assert watch_verdict.lines()[0] in prompts[0]
    assert err == ""


def test_a_run_with_no_embedded_track_never_asks_and_proceeds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    monkeypatch.setattr(subsmith.cli.run, "_is_terminal", lambda: True)
    refuse_a_prompt(monkeypatch)

    code, out, err = run_cli(home, [str(video), "--source", "ko"], capsys)

    assert code == 0, err
    assert (tmp_path / "input.en.srt").is_file()
    assert (tmp_path / "input.en.ass").is_file()
    assert stages_of(out) == [
        "probe",
        "extract",
        "transcribe",
        "glossary",
        "onscreen",
        "translate",
        "fit",
        "write",
    ]
    assert err == ""


def test_skipping_one_video_does_not_drop_the_rest_of_the_invocation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    home = write_home(tmp_path)
    first = write_video(tmp_path, "first.mkv")
    second = write_video(tmp_path, "second.mkv")
    monkeypatch.setattr(subsmith.cli.run, "_is_terminal", lambda: False)
    refuse_a_prompt(monkeypatch)
    runner = OneEmbeddedTrackRunner("first.mkv")

    code, out, err = run_cli(
        home, [str(first), str(second), "--source", "ko"], capsys, runner=runner
    )

    assert code == 0
    skip_lines = [line for line in out.splitlines() if line.startswith("skip ")]
    assert skip_lines == [
        f'skip {first} en: embedded stream 2: language="eng" -> en;'
        " pass --regenerate to generate anyway"
    ]
    assert out.splitlines()[0] == skip_lines[0]
    assert not (tmp_path / "first.en.srt").exists()
    assert (tmp_path / "second.en.srt").is_file()
    assert (tmp_path / "second.en.ass").is_file()
    assert err == ""
    assert len([path for path in (tmp_path / "jobs").iterdir() if path.is_dir()]) == 1


def test_several_targets_with_one_embedded_target_declines_the_whole_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An embedded match on one target declines all requested targets, per the design note.

    The approved design (2026-12-14-existing-target-track-ask.md) states for several
    requested targets with one or more already present: one question names each existing
    target, yes generates all requested targets as usual, and no stops the whole run rather
    than only the targets that exist. Without a terminal, no is the default.
    """
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    monkeypatch.setattr(subsmith.cli.run, "_is_terminal", lambda: False)
    refuse_a_prompt(monkeypatch)
    runner = EmbeddedTrackRunner()

    code, out, err = run_cli(
        home,
        [str(video), "--source", "ko", "--target", "en", "--target", "de"],
        capsys,
        runner=runner,
        registry=three_languages(),
    )

    assert code == 0
    assert out.splitlines() == [
        f'skip {video} en: embedded stream 2: language="eng" -> en;'
        " pass --regenerate to generate anyway"
    ]
    assert err == ""
    assert not (tmp_path / "input.en.srt").exists()
    assert not (tmp_path / "input.de.srt").exists()
    assert not (tmp_path / "jobs").exists()


def test_a_run_probes_the_input_once(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    runner = EmbeddedTrackRunner()

    code, _, err = run_cli(
        home, [str(video), "--source", "ko", "--regenerate"], capsys, runner=runner
    )

    assert code == 0, err
    probes = [Path(call[-1]).name for call in runner.calls if call[0] == "ffprobe"]
    assert probes == ["input.mkv", "audio.wav.part"]
    job_dir = next(path for path in (tmp_path / "jobs").iterdir() if path.is_dir())
    stored = json.loads((job_dir / "probe.json").read_text(encoding="utf-8"))
    assert stored["device"] == "cpu"
    assert stored["model"] == "fake-whisper"


# --- default wiring of the translation client ------------------------------------------


def blank_api_key(home: Path) -> None:
    settings = home / "config" / "settings.toml"
    text = settings.read_text(encoding="utf-8")
    assert 'api_key = "sk-test"' in text
    settings.write_text(text.replace('api_key = "sk-test"', 'api_key = ""'), encoding="utf-8")


def test_a_same_language_run_needs_no_translation_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    blank_api_key(home)
    video = write_video(tmp_path)

    code, out, err = run_cli(
        home,
        [str(video), "--source", "ko", "--target", "ko"],
        capsys,
        translator_for=None,
    )

    assert code == 0, err
    korean = video.parent / "input.ko.srt"
    assert korean.is_file()
    assert (video.parent / "input.ko.ass").is_file()
    assert f"wrote {korean}" in out
    assert not (video.parent / "input.en.srt").exists()


def test_a_cross_language_run_still_refuses_a_blank_translation_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    blank_api_key(home)
    video = write_video(tmp_path)

    code, _, err = run_cli(
        home,
        [str(video), "--source", "ko", "--target", "en"],
        capsys,
        translator_for=None,
    )

    assert code == 2
    assert "api_key must not be blank" in err
    assert not (video.parent / "input.en.srt").exists()


# --- interpretation: dropped spans and the interpreter-only refusal ---------------------

# An interpreter speaking Japanese after a Korean speaker; the fake transcriber returns
# both languages' segments unless the job restricts decoding to the speaker's run.
INTERPRETER_SEGMENT = Segment(
    id=99,
    start_ms=10_000,
    end_ms=11_000,
    text="通訳の文です",
    words=(
        Word(text="通訳の", start_ms=10_000, end_ms=10_500),
        Word(text="文です", start_ms=10_500, end_ms=11_000),
    ),
)

INTERPRETED_RUNS = (
    RunDetection(SpeechRun(0, 9_000), "ko"),
    RunDetection(SpeechRun(10_000, 19_000), "ja"),
)

# Every segment the fake recognizer can return for the interpreted clip.
INTERPRETED_SEGMENTS = (*GOLDEN_SEGMENTS, INTERPRETER_SEGMENT)


def test_a_run_that_drops_interpreter_spans_prints_one_line_naming_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    transcriber = FakeTranscriber(INTERPRETED_SEGMENTS)
    detector = FakeLanguageDetector(INTERPRETED_RUNS)

    code, out, err = run_cli(
        home,
        [str(video), "--source", "ko"],
        capsys,
        transcriber=transcriber,
        detector=detector,
    )

    assert code == 0, err
    dropped_lines = [line for line in out.splitlines() if "dropped" in line]
    assert dropped_lines == ["dropped 1 span: 10000-19000 ms ja (not the declared source language)"]
    srt = (tmp_path / "input.en.srt").read_text(encoding="utf-8")
    assert "通訳の文です" not in srt
    job_dir = next(path for path in (tmp_path / "jobs").iterdir() if path.is_dir())
    qa = json.loads((job_dir / "qa.json").read_text(encoding="utf-8"))
    assert qa["dropped"] == [
        {
            "start_ms": 10_000,
            "end_ms": 19_000,
            "language": "ja",
            "reason": "not the declared source language",
        }
    ]


def test_a_json_run_emits_one_dropped_event_and_keeps_the_human_line_on_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, out, err = run_cli(
        home,
        [str(video), "--source", "ko", "--json"],
        capsys,
        transcriber=FakeTranscriber(INTERPRETED_SEGMENTS),
        detector=FakeLanguageDetector(INTERPRETED_RUNS),
    )

    assert code == 0, err
    events = [json.loads(line) for line in out.splitlines()]
    dropped = [event for event in events if event.get("event") == "dropped"]
    assert dropped == [
        {
            "event": "dropped",
            "spans": [
                {
                    "start_ms": 10_000,
                    "end_ms": 19_000,
                    "language": "ja",
                    "reason": "not the declared source language",
                }
            ],
        }
    ]
    assert "dropped 1 span: 10000-19000 ms ja" in err


def test_a_file_whose_only_speech_is_the_interpreters_exits_1_naming_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    transcriber = FakeTranscriber((INTERPRETER_SEGMENT,))
    detector = FakeLanguageDetector((RunDetection(SpeechRun(10_000, 19_000), "ja"),))

    code, out, err = run_cli(
        home,
        [str(video), "--source", "ko"],
        capsys,
        transcriber=transcriber,
        detector=detector,
    )

    assert code == 1
    assert "ja" in err
    assert "not the declared source" in err
    assert "Traceback" not in err
    assert "wrote" not in out
    assert transcriber.calls == []
    assert list(tmp_path.glob("*.srt")) == []
    assert list(tmp_path.glob("*.ass")) == []
    job_dir = next(path for path in (tmp_path / "jobs").iterdir() if path.is_dir())
    for name in ("segments.json", "cues.json", "qa.json", "translated.json"):
        assert not (job_dir / name).exists(), name


def test_the_cli_wires_the_speech_model_it_builds_as_its_language_detector(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    fake = DetectingFakeTranscriber(INTERPRETED_RUNS, INTERPRETED_SEGMENTS)
    built: list[tuple[str, str]] = []

    def build(model: str, *, device: str) -> DetectingFakeTranscriber:
        built.append((model, device))
        return fake

    monkeypatch.setattr(subsmith.cli.run, "FasterWhisperTranscriber", build)

    code = main(
        [
            "--home",
            str(home),
            "run",
            str(video),
            "--source",
            "ko",
            "--job-dir",
            str(tmp_path / "job"),
        ],
        runner=FakeMediaRunner(),
        translator_for=lambda target: FakeTranslator(),
        onscreen=OnscreenStage(engine=EngineName.OFF),
    )
    captured = capsys.readouterr()

    assert code == 0, captured.err
    assert built == [("tiny", "cpu")]
    assert fake.run_calls == [tmp_path / "job" / "audio.wav"]
    assert [run for _, run in fake.detect_calls] == [
        SpeechRun(0, 9_000),
        SpeechRun(10_000, 19_000),
    ]
    assert "dropped 1 span: 10000-19000 ms ja" in captured.out
    assert "通訳の文です" not in (tmp_path / "input.en.srt").read_text(encoding="utf-8")
