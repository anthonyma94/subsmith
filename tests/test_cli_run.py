"""`subsmith-cli run`: a video or a job file into the deliverables the settings select.

One verb, two inputs. `run <video>` builds the job from the loaded settings file and the
flags; `run --job <file>` reads the `job.json` contract and resolves its relative paths
against the file's directory. Both go through one runner, so a scripted run and a typed one
cannot drift.

The human stream prints one line per finished step in the `<step>/<total> <caption>:` shape,
and recognition runs twice inside the transcribe stage as two plan steps with their own
captions; under `--json` the stage events carry the same caption plus `stage_id` and `pass`.

Exit codes are asserted here directly: 0 finished, 1 the pipeline refused the input, 2 an
unusable job description or settings file, 4 a provider refusal on content policy, 130
interrupted. Every seam is injectable, so no test needs a model, a socket or a media file.
"""

import json
import os
import re
import signal
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from types import FrameType
from typing import Any

import pytest

import subsmith.cli.run
import subsmith.paths
import subsmith.pipeline.run
from subsmith.cli import main
from subsmith.languages import LanguageProfile
from subsmith.languages.profile import Codes, OnscreenOcr, PromptRules
from subsmith.languages.profiles import REGISTRY, LanguageRegistry
from subsmith.languages.profiles._defaults import CUE_DEFAULTS
from subsmith.languages.script import LATIN
from subsmith.languages.tags import Tag
from subsmith.models import ModelFiles, ModelInstall, ModelSpec
from subsmith.onscreen import OnscreenStage
from subsmith.onscreen.device import OcrDevicePlan
from subsmith.onscreen.onnx_engine import CPU_PROVIDER, CUDA_PROVIDER, OcrDeviceError
from subsmith.paths import JOB_ID, JobLock, app_paths
from subsmith.pipeline.glossary import NominatedTerm
from subsmith.pipeline.interpretation import SpeechRun
from subsmith.pipeline.protocols import ProgressCallback
from subsmith.pipeline.translate import ProviderRefusal
from subsmith.pipeline.types import PASS_ONE, PASS_TWO, EngineName, JobConfig, Segment, Word
from tests.fakes import (
    GOLDEN_SEGMENTS,
    FakeLabeller,
    FakeLanguageDetector,
    FakeLocalizer,
    FakeMediaRunner,
    FakeNominator,
    FakeRescueModel,
    FakeReviewer,
    FakeTranscriber,
    FakeTranslator,
    RunDetection,
)
from tests.onscreen.fakes import FakeEngine, FakeFrameSource

# A complete settings file: the translate table is what a run reads once at start, and the
# job directories land under the home's data tree. `engine = "off"` keeps a test that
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

[onscreen]
engine = "off"
"""


def write_home(
    tmp_path: Path,
    *,
    format: str | None = "both",
    engine: str = "off",
    name: str = "plex",
    location: str = "same_dir",
    onscreen_device: str = "auto",
) -> Path:
    """A `--home` layout with a complete settings file; job directories go under its data."""
    home = tmp_path / "home"
    text = SETTINGS
    if format is None:
        text = text.replace('format = "both"\n', "")
    elif format != "both":
        text = text.replace('format = "both"', f'format = "{format}"')
    if engine != "off":
        text = text.replace('engine = "off"', f'engine = "{engine}"')
    if onscreen_device != "auto":
        text = text.replace(
            "[onscreen]\nengine =", f'[onscreen]\ndevice = "{onscreen_device}"\nengine ='
        )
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


class FrozenClock:
    """A monotonic clock frozen at zero, so progress timing is the test's, not the runner's."""

    def __call__(self) -> float:
        return 0.0


@pytest.fixture(autouse=True)
def frozen_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    """Freeze the progress clock and stop the refresh ticker for every CLI run here.

    The 0.2 s ticker and the 2 s pipe throttle exist for a person watching a real run; a
    test must not gain or lose progress lines because the runner was slow. The ticker's
    own step is covered with a fake clock in tests/test_cli_progress.py.
    """
    clock = FrozenClock()
    real_prelude = subsmith.cli.run.Prelude
    real_progress = subsmith.cli.run.Progress
    real_view = subsmith.cli.run.ProgressView

    def prelude(*args: Any, **kwargs: Any) -> Any:
        kwargs["clock"] = clock
        kwargs["ticker"] = False
        return real_prelude(*args, **kwargs)

    def progress(*args: Any, **kwargs: Any) -> Any:
        kwargs["clock"] = clock
        return real_progress(*args, **kwargs)

    def view(*args: Any, **kwargs: Any) -> Any:
        kwargs["clock"] = clock
        kwargs["ticker"] = False
        return real_view(*args, **kwargs)

    monkeypatch.setattr(subsmith.cli.run, "Prelude", prelude)
    monkeypatch.setattr(subsmith.cli.run, "Progress", progress)
    monkeypatch.setattr(subsmith.cli.run, "ProgressView", view)


@pytest.fixture(autouse=True)
def no_card_device_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    """PR-009: a local-engine run here plans its on-screen device as a card-less host does.

    `build_onscreen` calls `plan_ocr_device` when the settings file says `engine = "local"`,
    and the real planner probes the host card and, where one is present, downloads the CUDA
    runtime and ONNX Runtime wheels into the test's fresh tmp home. The default suite must
    neither read the host's hardware nor reach the network, so every test in this module
    plans against a host with no card, and provisioning or the runtime probe refuse. The
    device-rule tests override this fixture through `patch_device_plan`.
    """

    def refuses() -> Any:
        raise AssertionError("the default suite must not provision or probe ONNX Runtime")

    patch_device_plan(
        monkeypatch,
        card_present=lambda: False,
        provision=refuses,
        runtime_providers=refuses,
    )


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
    kwargs.setdefault("labeller", FakeLabeller())
    kwargs.setdefault("localizer", FakeLocalizer())
    kwargs.setdefault("reviewer", FakeReviewer())
    kwargs.setdefault("rescue_model", FakeRescueModel())
    kwargs.setdefault("onscreen", OnscreenStage(engine=EngineName.OFF))
    code = main(["--home", str(home), "run", *arguments], **kwargs)  # type: ignore[arg-type]
    captured = capsys.readouterr()
    return code, captured.out, captured.err


class ElapsedClock:
    """A monotonic clock that answers the start of an invocation, then its finish."""

    def __init__(self, elapsed_s: float, *, start: float = 100.0) -> None:
        self._times = iter((start, start + elapsed_s))

    def __call__(self) -> float:
        return next(self._times)


def run_cli_clocked(
    home: Path,
    arguments: list[str],
    capsys: pytest.CaptureFixture[str],
    clock: Callable[[], float],
    **kwargs: object,
) -> tuple[int, str, str]:
    """Run the `run` verb with a scripted clock and every other seam faked."""
    kwargs.setdefault("transcriber", FakeTranscriber())
    kwargs.setdefault("runner", FakeMediaRunner())
    kwargs.setdefault("translator_for", lambda target: FakeTranslator())
    kwargs.setdefault("localizer", FakeLocalizer())
    kwargs.setdefault("reviewer", FakeReviewer())
    kwargs.setdefault("rescue_model", FakeRescueModel())
    kwargs.setdefault("onscreen", OnscreenStage(engine=EngineName.OFF))
    code = subsmith.cli.run.main(
        arguments,
        paths=app_paths(home=home),
        clock=clock,
        **kwargs,  # type: ignore[arg-type]
    )
    captured = capsys.readouterr()
    return code, captured.out, captured.err


FINISHED_STEP_RE = re.compile(
    r"^subsmith-cli: \d+/\d+ (?P<caption>[^:]+): 100%"
    r" (?:\d+h\d{2}m\d{2}s|\d+m\d{2}s|\d+s)$"
)


def stages_of(out: str) -> list[str]:
    """The step captions a piped run finished, in order.

    A finished step line is exactly `<step>/<total> <caption>: 100% <duration>`; a
    throttled running line carries a phase, `eta` or `estimating` after its percent, and
    the prelude line carries no step count, so neither is counted.
    """
    captions: list[str] = []
    for line in out.splitlines():
        match = FINISHED_STEP_RE.match(line)
        if match is not None:
            captions.append(match.group("caption"))
    return captions


def synthetic_profile(tag: str, name: str) -> LanguageProfile:
    """A third language for the multi-target test, built as a module would build one.

    The shipped set is Korean and English; the mechanism is not limited to it, so the
    three-target assertion runs with this profile in the same injected registry the other
    seams come through.
    """
    return LanguageProfile(
        tag=Tag(tag),
        name=name,
        prompt=PromptRules(
            source_rules=f"Keep {name} names as spoken.",
            target_rules=f"Write {name} subtitles plainly.",
        ),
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

    code, out, err = run_cli(home, [str(video), "--source", "ko"], capsys)

    assert code == 0, err
    written = sorted(path.name for path in video.parent.glob("input.en.*"))
    assert written == ["input.en.ass", "input.en.srt"]
    assert f"wrote {video.parent / 'input.en.srt'}" in out
    assert f"wrote {video.parent / 'input.en.ass'}" in out


@pytest.mark.parametrize(
    ("name", "location", "expected"),
    [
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


def test_run_keeps_the_working_files_in_a_job_directory_under_the_app_data_jobs_leaf(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, _, err = run_cli(home, [str(video), "--source", "ko"], capsys)

    assert code == 0, err
    jobs = home / "data" / "jobs"
    job_dirs = [path for path in jobs.iterdir() if path.is_dir()]
    assert len(job_dirs) == 1
    job_dir = job_dirs[0]
    assert job_dir.parent == jobs
    assert JOB_ID.fullmatch(job_dir.name)
    for name in ("job.json", "segments.json", "glossary.tsv", "translated.json", "cues.json"):
        assert (job_dir / name).is_file(), name
    assert (job_dir / "qa.json").is_file()


def test_a_run_without_home_puts_its_job_directory_under_the_platform_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "platform"
    root.mkdir()

    class RedirectedDirs:
        def __init__(self, appname: str = "", appauthor: str | bool = "") -> None:
            self._root = root

        @property
        def user_data_dir(self) -> str:
            return str(self._root / "data")

        @property
        def user_config_dir(self) -> str:
            return str(self._root / "config")

        @property
        def user_state_dir(self) -> str:
            return str(self._root / "state")

    monkeypatch.setattr(subsmith.paths, "PlatformDirs", RedirectedDirs)
    config = root / "config"
    config.mkdir(parents=True)
    (config / "settings.toml").write_text(SETTINGS, encoding="utf-8")
    video = write_video(tmp_path)

    code = main(
        ["run", str(video), "--source", "ko"],
        transcriber=FakeTranscriber(),
        runner=FakeMediaRunner(),
        translator_for=lambda target: FakeTranslator(),
        labeller=FakeLabeller(),
        onscreen=OnscreenStage(engine=EngineName.OFF),
    )
    captured = capsys.readouterr()

    assert code == 0, captured.err
    job_dirs = [path for path in (root / "data" / "jobs").iterdir() if path.is_dir()]
    assert len(job_dirs) == 1
    assert JOB_ID.fullmatch(job_dirs[0].name)
    assert (tmp_path / "input.en.srt").is_file()


def test_the_event_stream_names_each_stage_once_in_order(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, out, err = run_cli(home, [str(video), "--source", "ko"], capsys)

    assert code == 0, err
    stages = stages_of(out)
    assert stages[:5] == [
        "checking video streams",
        "extracting the audio",
        "transcribing the speech",
        "picking key terms",
        "rechecking with key terms",
    ]
    # The on-screen read reports when it finishes beside translation, so the two may
    # finish in either order.
    assert sorted(stages[5:7]) == ["reading on-screen text", "translating the subtitles"]
    assert stages[7:] == ["fitting subtitle timing", "writing subtitle files"]
    # The prelude line is printed before step 1 and carries no step count.
    assert out.splitlines()[0].startswith("subsmith-cli: preparing the run: checking the device")
    assert " 1/9 checking video streams:" in out


def test_stages_of_counts_a_finished_line_and_never_a_throttled_running_one() -> None:
    out = "\n".join(
        [
            "subsmith-cli: 2/8 extracting the audio: estimating 1s",
            "subsmith-cli: 3/8 transcribing the speech: recognizing 100% eta 0s",
            "subsmith-cli: 3/8 transcribing the speech: 100% 0s",
        ]
    )

    assert stages_of(out) == ["transcribing the speech"]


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
    assert stages[:5] == [
        "checking video streams",
        "extracting the audio",
        "transcribing the speech",
        "picking key terms",
        "rechecking with key terms",
    ]
    assert sorted(stages[5:7]) == ["reading on-screen text", "translating the subtitles"]
    assert len(stages) == 15
    for caption in (
        "translating the subtitles",
        "fitting subtitle timing",
        "writing subtitle files",
    ):
        assert stages.count(caption) == 3, caption
    for tag in ("en", "de", "fr"):
        assert (video.parent / f"input.{tag}.srt").is_file(), tag
        assert (video.parent / f"input.{tag}.ass").is_file(), tag
    job_dir = next(
        path
        for path in (home / "data" / "jobs").iterdir()
        if path.is_dir() and (path / "en").is_dir() and (path / "de").is_dir()
    )
    for tag in ("en", "de", "fr"):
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
    stage_events = [event for event in events if event["event"] == "stage"]
    finished_stage_events = [event for event in stage_events if event["status"] == "ok"]
    assert [
        (event["stage"], event["status"], event["step"], event["total"])
        for event in finished_stage_events
    ] == [
        (stage, "ok", index, 8)
        for index, stage in enumerate(
            (
                "probe",
                "extract",
                "transcribe 1/2",
                "glossary",
                "transcribe 2/2",
                "translate",
                "fit",
                "write",
            ),
            start=1,
        )
    ]
    assert all(event["fraction"] == 1.0 and event["eta_ms"] == 0 for event in finished_stage_events)
    assert all(
        event["target"] == "en" for event in finished_stage_events if event["stage"] == "translate"
    )
    assert [event["stage_id"] for event in finished_stage_events] == [
        "probe",
        "extract",
        "transcribe",
        "glossary",
        "transcribe",
        "translate",
        "fit",
        "write",
    ]
    assert [event["pass"] for event in finished_stage_events] == [
        None,
        None,
        1,
        None,
        2,
        None,
        None,
        None,
    ]
    assert [event["caption"] for event in finished_stage_events] == [
        "checking video streams",
        "extracting the audio",
        "transcribing the speech",
        "picking key terms",
        "rechecking with key terms",
        "translating the subtitles",
        "fitting subtitle timing",
        "writing subtitle files",
    ]
    assert all(event["phase"] is None for event in finished_stage_events)
    assert [event["path"] for event in events if event["event"] == "wrote"] == [
        str(video.parent / "input.en.srt"),
        str(video.parent / "input.en.ass"),
    ]
    assert sum(1 for event in events if event["event"] == "wrote") == 2
    # The human rendering still exists, on stderr only, prelude included.
    assert "subsmith-cli: preparing the run: checking the device" in err
    assert "subsmith-cli: 1/8 checking video streams: 100%" in err
    assert f"wrote {video.parent / 'input.en.srt'}" in err
    assert "subsmith-cli: 1/8 checking video streams: 100%" not in out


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
    assert "subsmith-cli: reading on-screen text: installed rec.onnx" in err
    assert "subsmith-cli: preparing the run: loading on-screen models" in err
    assert "installed rec.onnx" not in out


def test_a_terminal_run_ends_the_prelude_line_before_the_onscreen_notices(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a terminal a notice starts on its own line after the rewritten prelude line."""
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
    monkeypatch.setattr(subsmith.cli.run, "_is_stdout_terminal", lambda: True)

    code, out, err = run_cli(home, [str(video), "--source", "ko"], capsys, onscreen=None)

    assert code == 0, err
    assert "subsmith-cli: preparing the run: loading on-screen models" in out
    assert "\nsubsmith-cli: reading on-screen text: installed rec.onnx\n" in out
    assert "0ssubsmith-cli" not in out


def test_an_onscreen_notice_breaks_a_live_step_six_progress_line_before_printing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR-005: the model notices resolve during step 6 while its terminal line is open."""
    home = write_home(tmp_path, engine="local")
    video = write_video(tmp_path)
    install = model_install(tmp_path)
    views: list[Any] = []
    real_view = subsmith.cli.run.ProgressView

    def recording_view(*args: Any, **kwargs: Any) -> Any:
        kwargs["ticker"] = False
        kwargs["terminal_interval_s"] = 0.0
        view = real_view(*args, **kwargs)
        views.append(view)
        return view

    def resolve_after_a_running_step(pair: Any, **kwargs: Any) -> ModelInstall:
        # A tick or a progress sample has already opened the step-6 terminal line.
        views[-1].update("onscreen", 5, 10)
        return install

    monkeypatch.setattr(subsmith.cli.run, "ProgressView", recording_view)
    monkeypatch.setattr(subsmith.cli.run, "resolve_for_pair", resolve_after_a_running_step)
    monkeypatch.setattr(
        subsmith.cli.run.OnnxOcrEngine,
        "for_language",
        staticmethod(lambda *args, **kwargs: FakeEngine()),
    )
    monkeypatch.setattr(subsmith.cli.run, "FfmpegFrameSource", lambda path: FakeFrameSource())
    monkeypatch.setattr(subsmith.cli.run, "_is_stdout_terminal", lambda: True)

    code, out, err = run_cli(home, [str(video), "--source", "ko"], capsys, onscreen=None)

    assert code == 0, err
    lines = out.split("\n")
    assert "subsmith-cli: reading on-screen text: already installed det.onnx" in lines
    assert "subsmith-cli: reading on-screen text: installed rec.onnx" in lines
    assert "subsmith-cli: 6/9 reading on-screen text:" in out
    assert "0ssubsmith-cli" not in out


def test_the_prelude_shows_a_cuda_wheel_download_with_its_percent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from subsmith import cuda_runtime

    home = write_home(tmp_path)
    video = write_video(tmp_path)

    def preparing(device: str, paths: Any, *, progress: Any = None) -> Any:
        assert progress is not None
        progress("cublas-12.whl", 250, 1000)
        return cuda_runtime.CudaProvision(
            platform="linux-x86_64",
            directory=paths.data / "runtime" / "cuda12" / "linux-x86_64",
            provided=False,
            libraries=(),
        )

    monkeypatch.setattr(subsmith.cli.run, "prepare_cuda_runtime", preparing)
    monkeypatch.setattr(
        subsmith.cli.run,
        "FasterWhisperTranscriber",
        lambda model, device="auto": FakeTranscriber(device="cpu", model=model),
    )

    code, out, err = run_cli(
        home,
        [str(video), "--source", "ko"],
        capsys,
        transcriber=None,
        detector=FakeLanguageDetector(()),
    )

    assert code == 0, err
    lines = out.splitlines()
    assert lines[0] == "subsmith-cli: preparing the run: checking the device 0s"
    assert any(
        line.startswith(
            "subsmith-cli: preparing the run: checking the device: cublas-12.whl 25% estimating"
        )
        for line in lines
    )


def test_a_run_prints_the_transcribe_phase_lines_and_json_phase_events(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, out, err = run_cli(
        home,
        [str(video), "--source", "ko"],
        capsys,
        transcriber=FakeTranscriber(report_phases=True),
    )

    assert code == 0, err
    lines = out.splitlines()
    assert any(
        "3/9 transcribing the speech: downloading model estimating" in line for line in lines
    )
    assert any("3/9 transcribing the speech: loading model estimating" in line for line in lines)
    assert any("3/9 transcribing the speech: recognizing" in line for line in lines)
    # Pass two runs on the model pass one loaded: the shipped adapter reports only
    # recognizing there, so the recheck step draws no download or load line.
    assert any("5/9 rechecking with key terms: recognizing" in line for line in lines)
    assert not any("5/9 rechecking with key terms: downloading model" in line for line in lines)
    assert not any("5/9 rechecking with key terms: loading model" in line for line in lines)

    second = write_video(tmp_path, "second.mkv")
    code, out, err = run_cli(
        home,
        [str(second), "--source", "ko", "--json"],
        capsys,
        transcriber=FakeTranscriber(report_phases=True),
    )

    assert code == 0, err
    events = [json.loads(line) for line in out.splitlines()]
    phases = [event for event in events if event["event"] == "stage" and event["phase"] is not None]
    announced = [(event["pass"], event["phase"]) for event in phases]
    assert announced[:3] == [
        (1, "downloading model"),
        (1, "loading model"),
        (1, "recognizing"),
    ]
    # On a loaded model the recheck pass reports recognizing and nothing before it.
    assert [phase for pass_index, phase in announced if pass_index == 2] == ["recognizing"]
    assert all(event["stage"] == f"transcribe {event['pass']}/2" for event in phases)
    assert all(
        event["caption"]
        == ("transcribing the speech" if event["pass"] == 1 else "rechecking with key terms")
        for event in phases
    )
    assert "subsmith-cli: 3/9 transcribing the speech: downloading model estimating" in err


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
    del payload["target_lang"]
    path.write_text(json.dumps(payload), encoding="utf-8")

    code, _, err = run_cli(home, ["--job", str(path)], capsys)

    assert code == 2
    assert "target_lang" in err


def test_exit_two_when_the_job_file_is_not_json_or_not_utf8(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    path = tmp_path / "job.json"
    path.write_text("{not json", encoding="utf-8")

    code, _, err = run_cli(home, ["--job", str(path)], capsys)
    assert code == 2
    assert "job.json" in err

    path.write_bytes("{not json}".encode("utf-16"))
    code, out, err = run_cli(home, ["--job", str(path)], capsys)
    assert code == 2
    assert "job.json" in err
    assert "cannot read the job description" in err
    assert "Traceback" not in err
    assert out == ""


def test_exit_two_when_a_target_has_no_shipped_profile(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, _, err = run_cli(home, [str(video), "--source", "ko", "--target", "fr"], capsys)

    assert code == 2
    assert "fr" in err


def test_a_run_needs_no_source_language_and_writes_the_target_deliverable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, _, err = run_cli(home, [str(video)], capsys)
    job = next(path for path in (home / "data" / "jobs").iterdir() if path.is_dir())

    assert code == 0, err
    assert (video.parent / "input.en.srt").is_file()
    snapshot = json.loads((job / "job.json").read_text(encoding="utf-8"))
    assert "source_lang" not in snapshot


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
    job_dirs = [path for path in (home / "data" / "jobs").iterdir() if path.is_dir()]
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
        "checking video streams",
        "extracting the audio",
        "transcribing the speech",
        "picking key terms",
        "rechecking with key terms",
        "translating the subtitles",
        "fitting subtitle timing",
        "writing subtitle files",
    ]
    assert second_code == 0, second_err
    assert stages_of(second_out) == ["writing subtitle files"]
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


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal delivery")
def test_one_sigint_finishes_the_stage_and_exits_130_with_a_resumable_job_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class Interrupting(FakeTranscriber):
        def transcribe(
            self,
            audio_path: Path,
            *,
            hotwords: Sequence[str] = (),
            window_hotwords: Any = None,
            pass_index: int = PASS_ONE,
            on_progress: ProgressCallback | None = None,
            on_phase: Any = None,
        ) -> list[Segment]:
            if pass_index == PASS_ONE:
                os.kill(os.getpid(), signal.SIGINT)
            return super().transcribe(
                audio_path,
                hotwords=hotwords,
                window_hotwords=window_hotwords,
                pass_index=pass_index,
                on_progress=on_progress,
                on_phase=on_phase,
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
def test_one_sigint_during_translation_stops_before_the_output_audit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """PR-001: translation's stage boundary frames the interrupt, not the on-screen join."""

    class Interrupting(FakeTranslator):
        def translate(self, request: Any) -> Any:
            os.kill(os.getpid(), signal.SIGINT)
            return super().translate(request)

    home = write_home(tmp_path)
    video = write_video(tmp_path)
    reviewer = FakeReviewer()

    code, _, err = run_cli(
        home,
        [str(video), "--source", "ko"],
        capsys,
        translator_for=lambda target: Interrupting(),
        reviewer=reviewer,
    )

    assert code == 130
    assert "interrupted" in err
    assert reviewer.calls == []


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal delivery")
def test_a_second_sigint_exits_without_waiting_for_the_stage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    handled: list[int] = []
    reached_after_signals: list[bool] = []

    class TrackingGuard(subsmith.cli.run.InterruptGuard):
        def _handle(self, signum: int, frame: FrameType | None) -> None:
            handled.append(signum)
            super()._handle(signum, frame)

    monkeypatch.setattr(subsmith.cli.run, "InterruptGuard", TrackingGuard)

    class Interrupting(FakeTranscriber):
        def transcribe(
            self,
            audio_path: Path,
            *,
            hotwords: Sequence[str] = (),
            window_hotwords: Any = None,
            pass_index: int = PASS_ONE,
            on_progress: ProgressCallback | None = None,
            on_phase: Any = None,
        ) -> list[Segment]:
            os.kill(os.getpid(), signal.SIGINT)
            # The first signal only requests a stop; the syscall has been delivered and its
            # handler has run before the next statement, so the second raises in the handler.
            assert handled == [signal.SIGINT]
            os.kill(os.getpid(), signal.SIGINT)
            reached_after_signals.append(True)
            return super().transcribe(
                audio_path,
                hotwords=hotwords,
                window_hotwords=window_hotwords,
                pass_index=pass_index,
                on_progress=on_progress,
                on_phase=on_phase,
            )

    home = write_home(tmp_path)
    video = write_video(tmp_path)
    code, _, err = run_cli(home, [str(video), "--source", "ko"], capsys, transcriber=Interrupting())

    assert code == 130
    assert "interrupted" in err
    assert "Traceback" not in err
    assert reached_after_signals == []
    assert handled[0] == signal.SIGINT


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

    code, out, err = run_cli(
        home,
        [str(video), "--source", "ko", "--target", "en", "--target", "de", "--json"],
        capsys,
        registry=three_languages(),
        translator_for=translator_for,
        onscreen=None,
    )

    assert code == 130
    assert "interrupted" in err
    assert "Traceback" not in err
    assert "en" in built and built["en"].requests
    assert "de" not in built
    events = [json.loads(line) for line in out.splitlines()]
    assert [event["path"] for event in events if event["event"] == "wrote"] == [
        str(video.parent / "input.en.srt"),
        str(video.parent / "input.en.ass"),
    ]
    assert (video.parent / "input.en.srt").is_file()
    assert (video.parent / "input.en.ass").is_file()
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
    job_dir = next(path for path in (home / "data" / "jobs").iterdir() if path.is_dir())
    if engine == "off":
        assert resolved == []
        assert "reading on-screen text" not in stages_of(out)
        assert not (job_dir / "onscreen.json").exists()
    else:
        assert len(resolved) == 1
        assert "reading on-screen text" in stages_of(out)
        report = json.loads((job_dir / "qa.json").read_text(encoding="utf-8"))
        assert report["onscreen"]["engine"] == "local"


def test_run_ocr_off_flag_skips_the_onscreen_stage_and_writes_no_onscreen_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ROC34.1 / ROC34.3: --run-ocr off over a local settings file reads nothing."""
    home = write_home(tmp_path, engine="local")
    video = write_video(tmp_path)
    calls: list[str] = []

    def forbidden_resolve(pair: object, **kwargs: object) -> ModelInstall:
        calls.append("resolve")
        raise AssertionError("--run-ocr off must not resolve an OCR model")

    def forbidden_engine(*args: object, **kwargs: object) -> FakeEngine:
        calls.append("engine")
        raise AssertionError("--run-ocr off must not build an OCR engine")

    def forbidden_frames(path: Path) -> FakeFrameSource:
        calls.append("frames")
        raise AssertionError("--run-ocr off must not decode a frame")

    monkeypatch.setattr(subsmith.cli.run, "resolve_for_pair", forbidden_resolve)
    monkeypatch.setattr(
        subsmith.cli.run.OnnxOcrEngine, "for_language", staticmethod(forbidden_engine)
    )
    monkeypatch.setattr(subsmith.cli.run, "FfmpegFrameSource", forbidden_frames)

    code, out, err = run_cli(
        home,
        [str(video), "--source", "ko", "--run-ocr", "off"],
        capsys,
        onscreen=None,
    )

    assert code == 0, err
    assert calls == []
    assert "reading on-screen text" not in stages_of(out)
    assert " 1/8 checking video streams:" in out
    assert (tmp_path / "input.en.srt").is_file()
    assert (tmp_path / "input.en.ass").is_file()
    job_dir = next(path for path in (home / "data" / "jobs").iterdir() if path.is_dir())
    assert not (job_dir / "onscreen.json").exists()
    report = json.loads((job_dir / "qa.json").read_text(encoding="utf-8"))
    assert "onscreen" not in report


def test_run_ocr_local_flag_overrides_a_settings_file_that_turns_ocr_off(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ROC34.2 / ROC34.3: --run-ocr local reads the picture despite engine = off."""
    home = write_home(tmp_path, engine="off")
    settings_path = home / "config" / "settings.toml"
    before = settings_path.read_text(encoding="utf-8")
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

    code, out, err = run_cli(
        home,
        [str(video), "--source", "ko", "--run-ocr", "local"],
        capsys,
        onscreen=None,
    )

    assert code == 0, err
    assert len(resolved) == 1
    assert "reading on-screen text" in stages_of(out)
    job_dir = next(path for path in (home / "data" / "jobs").iterdir() if path.is_dir())
    assert (job_dir / "onscreen.json").is_file()
    report = json.loads((job_dir / "qa.json").read_text(encoding="utf-8"))
    assert report["onscreen"]["engine"] == "local"
    assert settings_path.read_text(encoding="utf-8") == before


def test_run_ocr_flag_overrides_the_settings_engine_for_one_run_only(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ROC34.2: the flag applies to --job and every video, and is never written back."""
    home = write_home(tmp_path, engine="off")
    settings_path = home / "config" / "settings.toml"
    before = settings_path.read_text(encoding="utf-8")
    install = model_install(tmp_path)
    resolved: list[object] = []
    frames: list[Path] = []

    def recording(pair: object, **kwargs: object) -> ModelInstall:
        resolved.append(pair)
        return install

    def frame_source(path: Path) -> FakeFrameSource:
        frames.append(path)
        return FakeFrameSource()

    monkeypatch.setattr(subsmith.cli.run, "resolve_for_pair", recording)
    monkeypatch.setattr(
        subsmith.cli.run.OnnxOcrEngine,
        "for_language",
        staticmethod(lambda *args, **kwargs: FakeEngine()),
    )
    monkeypatch.setattr(subsmith.cli.run, "FfmpegFrameSource", frame_source)

    first = write_video(tmp_path, "first.mkv")
    second = write_video(tmp_path, "second.mkv")
    code, out, err = run_cli(
        home,
        [str(first), str(second), "--source", "ko", "--run-ocr", "local"],
        capsys,
        onscreen=None,
    )

    assert code == 0, err
    assert len(resolved) == 2
    assert sorted(frames) == sorted([first, second])
    assert (tmp_path / "first.en.srt").is_file()
    assert (tmp_path / "second.en.srt").is_file()
    job_dirs = [path for path in (home / "data" / "jobs").iterdir() if path.is_dir()]
    assert len(job_dirs) == 2
    for job_dir in job_dirs:
        assert (job_dir / "onscreen.json").is_file()
        report = json.loads((job_dir / "qa.json").read_text(encoding="utf-8"))
        assert report["onscreen"]["engine"] == "local"

    job_path, job = write_job(tmp_path, job_dir=tmp_path / "from_job")
    code, out, err = run_cli(
        home,
        ["--job", str(job_path), "--run-ocr", "local"],
        capsys,
        onscreen=None,
    )
    assert code == 0, err
    assert len(resolved) == 3
    assert (job.job_dir / "onscreen.json").is_file()

    third = write_video(tmp_path, "third.mkv")
    third_dir = tmp_path / "third_job"
    code, out, err = run_cli(
        home,
        [str(third), "--source", "ko", "--job-dir", str(third_dir)],
        capsys,
        onscreen=None,
    )
    assert code == 0, err
    assert len(resolved) == 3
    assert "reading on-screen text" not in stages_of(out)
    assert not (third_dir / "onscreen.json").exists()
    third_report = json.loads((third_dir / "qa.json").read_text(encoding="utf-8"))
    assert "onscreen" not in third_report
    assert settings_path.read_text(encoding="utf-8") == before


def test_engine_setting_still_skips_onscreen_without_the_flag(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ROC34.2: without the flag, [onscreen] engine = off still skips the stage."""
    home = write_home(tmp_path, engine="off")
    video = write_video(tmp_path)
    resolved: list[object] = []

    def refusing(pair: object, **kwargs: object) -> ModelInstall:
        resolved.append(pair)
        raise AssertionError("engine = off must not resolve an OCR model")

    monkeypatch.setattr(subsmith.cli.run, "resolve_for_pair", refusing)

    code, out, err = run_cli(home, [str(video), "--source", "ko"], capsys, onscreen=None)

    assert code == 0, err
    assert resolved == []
    assert "reading on-screen text" not in stages_of(out)
    assert " 1/8 checking video streams:" in out
    job_dir = next(path for path in (home / "data" / "jobs").iterdir() if path.is_dir())
    assert not (job_dir / "onscreen.json").exists()
    report = json.loads((job_dir / "qa.json").read_text(encoding="utf-8"))
    assert "onscreen" not in report


def test_run_ocr_flag_rejects_a_missing_or_unknown_value_with_exit_two(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """ROC34.1: usage errors name --run-ocr and refuse llm before settings load."""
    home = tmp_path / "home"
    video = write_video(tmp_path)
    transcriber = FakeTranscriber()

    code, _out, err = run_cli(home, [str(video), "--run-ocr"], capsys, transcriber=transcriber)
    assert code == 2
    assert "--run-ocr" in err
    assert transcriber.calls == []

    code, _out, err = run_cli(
        home,
        [str(video), "--run-ocr", "blurry"],
        capsys,
        transcriber=transcriber,
    )
    assert code == 2
    assert "--run-ocr" in err
    assert "blurry" in err
    assert "llm" not in err
    assert transcriber.calls == []

    code, _out, err = run_cli(
        home,
        [str(video), "--run-ocr", "llm"],
        capsys,
        transcriber=transcriber,
    )
    assert code == 2
    assert 'onscreen engine "llm" is not in this build' in err
    assert transcriber.calls == []


def test_the_onscreen_stage_reads_the_detected_source_language_not_the_target(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR-001: a Korean video aimed at English reads its picture with the Korean profile."""
    home = write_home(tmp_path, engine="local")
    video = write_video(tmp_path)
    install = model_install(tmp_path)
    pairs: list[tuple[str, str]] = []
    languages: list[str] = []

    def resolving(pair: object, **kwargs: object) -> ModelInstall:
        pairs.append((str(pair.source.tag), str(pair.target.tag)))  # type: ignore[attr-defined]
        return install

    def building(language: str, **kwargs: object) -> FakeEngine:
        languages.append(language)
        return FakeEngine()

    monkeypatch.setattr(subsmith.cli.run, "resolve_for_pair", resolving)
    monkeypatch.setattr(subsmith.cli.run.OnnxOcrEngine, "for_language", staticmethod(building))
    monkeypatch.setattr(subsmith.cli.run, "FfmpegFrameSource", lambda path: FakeFrameSource())

    code, out, err = run_cli(
        home, [str(video), "--source", "ko", "--target", "en"], capsys, onscreen=None
    )

    assert code == 0, err
    assert pairs == [("ko", "ko")]
    assert languages == ["ko"]
    assert "reading on-screen text" in stages_of(out)


# --- OGC29: the on-screen device rule through the CLI ---------------------------------


def patch_device_plan(
    monkeypatch: pytest.MonkeyPatch,
    *,
    card_present: Callable[[], Any],
    provision: Callable[[], Any],
    runtime_providers: Callable[[], Any],
) -> None:
    """Run the real device planner with the card, provisioning and runtime seams replaced."""
    from subsmith.onscreen import device as device_module

    real = device_module.plan_ocr_device

    def planning(requested: str, paths: Any, **kwargs: Any) -> OcrDevicePlan:
        return real(
            requested,
            paths,
            card_present=card_present,
            provision=provision,
            runtime_providers=runtime_providers,
            **kwargs,
        )

    monkeypatch.setattr(subsmith.cli.run, "plan_ocr_device", planning)


def test_an_auto_onscreen_run_with_a_gpu_provisions_first_records_cuda_and_does_not_warn(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """OGC29.2 / OGC29.5: provisioning and preload precede the OCR session; qa says cuda."""
    home = write_home(tmp_path, engine="local")
    video = write_video(tmp_path)
    install = model_install(tmp_path)
    events: list[str] = []
    requested_server: list[object] = []
    requested_device: list[object] = []
    patch_device_plan(
        monkeypatch,
        card_present=lambda: True,
        provision=lambda: events.append("provision"),
        runtime_providers=lambda: (CPU_PROVIDER, CUDA_PROVIDER),
    )

    def resolving(pair: object, **kwargs: object) -> ModelInstall:
        requested_server.append(kwargs.get("server"))
        return install

    def building(language: str, **kwargs: object) -> FakeEngine:
        events.append("session")
        requested_device.append(kwargs.get("device"))
        return FakeEngine(provider="cuda")

    monkeypatch.setattr(subsmith.cli.run, "resolve_for_pair", resolving)
    monkeypatch.setattr(subsmith.cli.run.OnnxOcrEngine, "for_language", staticmethod(building))
    monkeypatch.setattr(subsmith.cli.run, "FfmpegFrameSource", lambda path: FakeFrameSource())

    code, out, err = run_cli(home, [str(video), "--source", "ko"], capsys, onscreen=None)

    assert code == 0, err
    assert events == ["provision", "session"]
    assert requested_device == ["auto"]
    assert requested_server == [True]
    job_dir = next(path for path in (home / "data" / "jobs").iterdir() if path.is_dir())
    report = json.loads((job_dir / "qa.json").read_text(encoding="utf-8"))
    assert report["onscreen"]["provider"] == "cuda"
    assert "on-screen text on the CPU" not in out + err


def test_an_auto_onscreen_run_without_a_card_warns_once_and_reads_on_the_cpu(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """OGC29.2: no card falls back to the CPU with one warning naming the cause."""
    home = write_home(tmp_path, engine="local")
    video = write_video(tmp_path)
    install = model_install(tmp_path)
    requested_server: list[object] = []
    requested_device: list[object] = []

    def refuses() -> Any:
        raise AssertionError("no card must not provision or probe ONNX Runtime")

    patch_device_plan(
        monkeypatch,
        card_present=lambda: False,
        provision=refuses,
        runtime_providers=refuses,
    )

    def resolving(pair: object, **kwargs: object) -> ModelInstall:
        requested_server.append(kwargs.get("server"))
        return install

    def building(language: str, **kwargs: object) -> FakeEngine:
        requested_device.append(kwargs.get("device"))
        return FakeEngine(provider="cpu")

    monkeypatch.setattr(subsmith.cli.run, "resolve_for_pair", resolving)
    monkeypatch.setattr(subsmith.cli.run.OnnxOcrEngine, "for_language", staticmethod(building))
    monkeypatch.setattr(subsmith.cli.run, "FfmpegFrameSource", lambda path: FakeFrameSource())

    code, out, err = run_cli(home, [str(video), "--source", "ko"], capsys, onscreen=None)

    assert code == 0, err
    warnings = [line for line in (out + err).splitlines() if "on-screen text on the CPU" in line]
    assert warnings == [
        "subsmith-cli: warning: no usable CUDA runtime (no NVIDIA card was found); "
        "reading on-screen text on the CPU"
    ]
    assert requested_server == [False]
    assert requested_device == ["cpu"]
    job_dir = next(path for path in (home / "data" / "jobs").iterdir() if path.is_dir())
    report = json.loads((job_dir / "qa.json").read_text(encoding="utf-8"))
    assert report["onscreen"]["provider"] == "cpu"
    assert not (home / "data" / "runtime").exists()


def test_an_auto_onscreen_run_whose_cuda_session_raises_warns_with_the_cause_and_runs_cpu(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """OGC29.2 / OGC29.6: a CUDA session that raises continues on the CPU with one warned
    cause and rebuilds the engine over the mobile recogniser, never the server files."""
    home = write_home(tmp_path, engine="local")
    video = write_video(tmp_path)
    mobile = model_install(tmp_path)
    server = ModelInstall(
        replace(mobile.files, rec=replace(mobile.files.rec, variant="server")),
    )
    patch_device_plan(
        monkeypatch,
        card_present=lambda: True,
        provision=lambda: None,
        runtime_providers=lambda: (CPU_PROVIDER, CUDA_PROVIDER),
    )
    requests: list[tuple[object, str]] = []
    devices: list[object] = []
    variants: list[str] = []

    def resolving(pair: object, **kwargs: object) -> ModelInstall:
        requests.append((kwargs.get("server"), "server" if kwargs.get("server") else "mobile"))
        return server if kwargs.get("server") else mobile

    cause = "a CUDA session could not be opened: CUDA execution provider is not loadable"

    class FallbackEngine:
        def __init__(self, provider: str, fallback_reason: str | None) -> None:
            self.provider = provider
            self.fallback_reason = fallback_reason

        def read(self, frame: object) -> tuple[()]:
            return ()

    def building(language: str, **kwargs: object) -> FallbackEngine:
        devices.append(kwargs.get("device"))
        files = kwargs.get("files")
        variants.append(files.rec.variant)  # type: ignore[attr-defined]
        first = len(devices) == 1
        return FallbackEngine("cpu", cause if first else None)

    monkeypatch.setattr(subsmith.cli.run, "resolve_for_pair", resolving)
    monkeypatch.setattr(subsmith.cli.run.OnnxOcrEngine, "for_language", staticmethod(building))
    monkeypatch.setattr(subsmith.cli.run, "FfmpegFrameSource", lambda path: FakeFrameSource())

    code, out, err = run_cli(home, [str(video), "--source", "ko"], capsys, onscreen=None)

    assert code == 0, err
    warnings = [line for line in (out + err).splitlines() if "on-screen text on the CPU" in line]
    assert warnings == [
        "subsmith-cli: warning: no usable CUDA runtime "
        f"({cause}); reading on-screen text on the CPU"
    ]
    assert requests == [(True, "server"), (False, "mobile")]
    assert devices == ["auto", "cpu"]
    assert variants == ["server", "mobile"]
    job_dir = next(path for path in (home / "data" / "jobs").iterdir() if path.is_dir())
    report = json.loads((job_dir / "qa.json").read_text(encoding="utf-8"))
    assert report["onscreen"]["provider"] == "cpu"


def test_a_multi_video_auto_run_warns_once_when_the_onscreen_engine_falls_back(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR-003 / OGC29.2: two videos in one no-card auto invocation print the warning once."""
    home = write_home(tmp_path, engine="local")
    first = write_video(tmp_path, "first.mkv")
    second = write_video(tmp_path, "second.mkv")
    install = model_install(tmp_path)

    def refuses() -> Any:
        raise AssertionError("no card must not provision or probe ONNX Runtime")

    patch_device_plan(
        monkeypatch,
        card_present=lambda: False,
        provision=refuses,
        runtime_providers=refuses,
    )
    monkeypatch.setattr(subsmith.cli.run, "resolve_for_pair", lambda pair, **kw: install)
    monkeypatch.setattr(
        subsmith.cli.run.OnnxOcrEngine,
        "for_language",
        staticmethod(lambda *args, **kwargs: FakeEngine(provider="cpu")),
    )
    monkeypatch.setattr(subsmith.cli.run, "FfmpegFrameSource", lambda path: FakeFrameSource())

    code, out, err = run_cli(
        home, [str(first), str(second), "--source", "ko"], capsys, onscreen=None
    )

    assert code == 0, err
    warnings = [line for line in (out + err).splitlines() if "on-screen text on the CPU" in line]
    assert warnings == [
        "subsmith-cli: warning: no usable CUDA runtime (no NVIDIA card was found); "
        "reading on-screen text on the CPU"
    ]
    assert (first.parent / "first.en.srt").is_file()
    assert (first.parent / "second.en.srt").is_file()


def test_the_onscreen_cpu_device_fetches_nothing_and_builds_the_mobile_recogniser(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """OGC29.3 / OGC29.6: cpu on a GPU machine probes nothing, warns nothing, uses mobile."""
    home = write_home(tmp_path, engine="local", onscreen_device="cpu")
    video = write_video(tmp_path)
    install = model_install(tmp_path)
    requested_server: list[object] = []
    requested_device: list[object] = []

    def refuses() -> Any:
        raise AssertionError("cpu must not probe the card, provision or ask the runtime")

    patch_device_plan(
        monkeypatch,
        card_present=refuses,
        provision=refuses,
        runtime_providers=refuses,
    )

    def resolving(pair: object, **kwargs: object) -> ModelInstall:
        requested_server.append(kwargs.get("server"))
        return install

    def building(language: str, **kwargs: object) -> FakeEngine:
        requested_device.append(kwargs.get("device"))
        return FakeEngine(provider="cpu")

    monkeypatch.setattr(subsmith.cli.run, "resolve_for_pair", resolving)
    monkeypatch.setattr(subsmith.cli.run.OnnxOcrEngine, "for_language", staticmethod(building))
    monkeypatch.setattr(subsmith.cli.run, "FfmpegFrameSource", lambda path: FakeFrameSource())

    code, out, err = run_cli(home, [str(video), "--source", "ko"], capsys, onscreen=None)

    assert code == 0, err
    assert requested_server == [False]
    assert requested_device == ["cpu"]
    assert "on-screen text on the CPU" not in out + err
    assert not (home / "data" / "runtime").exists()
    job_dir = next(path for path in (home / "data" / "jobs").iterdir() if path.is_dir())
    report = json.loads((job_dir / "qa.json").read_text(encoding="utf-8"))
    assert report["onscreen"]["provider"] == "cpu"


def test_explicit_cuda_without_cuda_refuses_before_a_frame_and_writes_no_deliverable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """OGC29.4: explicit cuda with no usable CUDA refuses before reading a frame."""
    home = write_home(tmp_path, engine="local", onscreen_device="cuda")
    video = write_video(tmp_path)

    def refuses_provision() -> Any:
        raise AssertionError("a machine with no card must refuse before provisioning")

    patch_device_plan(
        monkeypatch,
        card_present=lambda: False,
        provision=refuses_provision,
        runtime_providers=lambda: (CUDA_PROVIDER,),
    )

    def no_frame_source(path: object) -> Any:
        raise AssertionError("no frame source may be built before the refusal")

    monkeypatch.setattr(subsmith.cli.run, "FfmpegFrameSource", no_frame_source)

    code, _out, err = run_cli(home, [str(video), "--source", "ko"], capsys, onscreen=None)

    assert code == 2
    assert "no NVIDIA card or CUDA driver was found" in err
    assert not (video.parent / "input.en.srt").exists()
    assert not (video.parent / "input.en.ass").exists()
    assert list((home / "data").rglob("qa.json")) == []


def test_an_explicit_cuda_onscreen_session_refusal_names_the_driver_and_writes_no_deliverable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """OGC29.4: a CUDA session that cannot open refuses with no deliverable written."""
    home = write_home(tmp_path, engine="local", onscreen_device="cuda")
    video = write_video(tmp_path)
    install = model_install(tmp_path)
    patch_device_plan(
        monkeypatch,
        card_present=lambda: True,
        provision=lambda: None,
        runtime_providers=lambda: (CPU_PROVIDER, CUDA_PROVIDER),
    )
    monkeypatch.setattr(subsmith.cli.run, "resolve_for_pair", lambda pair, **kw: install)

    def refusing(language: str, **kwargs: object) -> Any:
        raise OcrDeviceError(
            "cannot use the CUDA on-screen device: the NVIDIA driver reports no usable device"
        )

    monkeypatch.setattr(subsmith.cli.run.OnnxOcrEngine, "for_language", staticmethod(refusing))
    monkeypatch.setattr(subsmith.cli.run, "FfmpegFrameSource", lambda path: FakeFrameSource())

    code, _out, err = run_cli(home, [str(video), "--source", "ko"], capsys, onscreen=None)

    assert code == 2
    assert "NVIDIA driver" in err
    assert not (video.parent / "input.en.srt").exists()
    assert not (video.parent / "input.en.ass").exists()
    assert list((home / "data").rglob("qa.json")) == []


@pytest.mark.parametrize(
    ("plan", "expected_server", "expected_device"),
    [
        pytest.param(OcrDevicePlan("auto", "cuda", provisioned=True), True, "auto", id="gpu"),
        pytest.param(
            OcrDevicePlan("cuda", "cuda", provisioned=True), True, "cuda", id="explicit-cuda"
        ),
        pytest.param(
            OcrDevicePlan("auto", "cpu", fallback_reason="no NVIDIA card was found"),
            False,
            "cpu",
            id="auto-fallback",
        ),
        pytest.param(OcrDevicePlan("cpu", "cpu"), False, "cpu", id="cpu"),
    ],
)
def test_the_onscreen_recogniser_build_and_engine_device_follow_the_resolved_device(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    plan: OcrDevicePlan,
    expected_server: bool,
    expected_device: str,
) -> None:
    """OGC29.6: server build and auto engine only for a GPU run; mobile and cpu otherwise."""
    import io

    install = model_install(tmp_path)
    monkeypatch.setattr(subsmith.cli.run, "plan_ocr_device", lambda requested, paths, **kw: plan)
    servers: list[object] = []
    devices: list[object] = []

    def resolving(pair: object, **kwargs: object) -> ModelInstall:
        servers.append(kwargs.get("server"))
        return install

    def building(language: str, **kwargs: object) -> FakeEngine:
        devices.append(kwargs.get("device"))
        return FakeEngine(provider="cuda" if expected_server else "cpu")

    monkeypatch.setattr(subsmith.cli.run, "resolve_for_pair", resolving)
    monkeypatch.setattr(subsmith.cli.run.OnnxOcrEngine, "for_language", staticmethod(building))
    monkeypatch.setattr(subsmith.cli.run, "FfmpegFrameSource", lambda path: FakeFrameSource())
    job = JobConfig(
        input_path=tmp_path / "clip.mkv",
        job_dir=tmp_path / "job",
        target_lang="en",
        onscreen_device=plan.requested,
    )
    stage = subsmith.cli.run.build_onscreen(
        job, app_paths(home=str(tmp_path / "home")), stream=io.StringIO()
    )
    assert stage.ocr_for is not None
    stage.ocr_for(REGISTRY.profile("en"))

    assert servers == [expected_server]
    assert devices == [expected_device]


def test_the_job_snapshot_records_the_onscreen_device_beside_the_transcribe_device(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """OGC29.1: job.json carries onscreen.device beside the transcription device."""
    home = write_home(tmp_path, engine="off", onscreen_device="cpu")
    video = write_video(tmp_path)

    code, _out, err = run_cli(home, [str(video), "--source", "ko"], capsys)

    assert code == 0, err
    job_dir = next(path for path in (home / "data" / "jobs").iterdir() if path.is_dir())
    snapshot = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    assert snapshot["device"] == "cpu"
    assert snapshot["onscreen_device"] == "cpu"


def test_the_job_snapshot_records_the_resolved_job(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    path, job = write_job(tmp_path)

    code, _, err = run_cli(home, ["--job", str(path), "--overwrite"], capsys)

    assert code == 0, err
    snapshot = json.loads((job.job_dir / "job.json").read_text(encoding="utf-8"))
    assert "source_lang" not in snapshot
    assert snapshot["target_lang"] == "en"
    assert "overwrite" not in snapshot


def test_a_source_flag_left_the_output_unchanged(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--source` is still accepted for one release and changes nothing in the output."""
    outputs: list[str] = []
    for name, extra in (("without", []), ("with", ["--source", "ko"])):
        folder = tmp_path / name
        folder.mkdir()
        home = write_home(folder)
        video = write_video(folder)
        code, _, err = run_cli(home, [str(video), *extra], capsys)
        assert code == 0, err
        outputs.append((folder / "input.en.srt").read_text(encoding="utf-8"))
        job = next(path for path in (home / "data" / "jobs").iterdir() if path.is_dir())
        snapshot = json.loads((job / "job.json").read_text(encoding="utf-8"))
        assert "source_lang" not in snapshot
    assert outputs[0] == outputs[1]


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


@pytest.mark.parametrize("answer", ["n", ""])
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
    assert not (home / "data" / "jobs").exists()
    assert not (tmp_path / "input.en.srt").exists()
    assert not (tmp_path / "input.en.ass").exists()


def test_a_terminal_run_with_no_requested_track_proceeds_without_asking(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    monkeypatch.setattr(subsmith.cli.run, "_is_terminal", lambda: True)
    refuse_a_prompt(monkeypatch)

    code, _, err = run_cli(home, [str(video), "--source", "ko"], capsys)

    assert code == 0, err
    assert (tmp_path / "input.en.srt").is_file()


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
    assert "subsmith-cli: 1/9 checking video streams: 100%" in out
    assert not any(line.startswith("skip ") for line in out.splitlines())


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
    assert not (home / "data" / "jobs").exists()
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
    assert not (home / "data" / "jobs").exists()
    assert not (tmp_path / "input.en.srt").exists()


def test_regenerate_runs_the_usual_workflow_without_asking(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for terminal in (True, False):
        case = tmp_path / ("terminal" if terminal else "no-terminal")
        case.mkdir()
        home = write_home(case)
        video = write_video(case)
        monkeypatch.setattr(subsmith.cli.run, "_is_terminal", lambda _terminal=terminal: _terminal)
        refuse_a_prompt(monkeypatch)
        runner = EmbeddedTrackRunner()

        code, out, err = run_cli(
            home, [str(video), "--source", "ko", "--regenerate"], capsys, runner=runner
        )

        assert code == 0, err
        assert (case / "input.en.srt").is_file()
        assert (case / "input.en.ass").is_file()
        assert stages_of(out)[:5] == [
            "checking video streams",
            "extracting the audio",
            "transcribing the speech",
            "picking key terms",
            "rechecking with key terms",
        ]
        assert sorted(stages_of(out)[5:7]) == [
            "reading on-screen text",
            "translating the subtitles",
        ]
        assert stages_of(out)[7:] == ["fitting subtitle timing", "writing subtitle files"]
        assert any(call[0] == "ffmpeg" for call in runner.calls)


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
    assert len([path for path in (home / "data" / "jobs").iterdir() if path.is_dir()]) == 1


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
    job_dir = next(path for path in (home / "data" / "jobs").iterdir() if path.is_dir())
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
    """PR-003: the real default labeller meets the blank key and the SRT is still written."""
    home = write_home(tmp_path)
    blank_api_key(home)
    video = write_video(tmp_path)

    code, out, err = run_cli(
        home,
        [str(video), "--source", "ko", "--target", "ko"],
        capsys,
        translator_for=None,
        labeller=None,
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


# --- routing: dropped spans and the unsupported-only refusal ----------------------------

# A target-language line after the Korean speaker's segments: routing drops it with
# reason `target language`, and the run prints one line naming the span.
TARGET_LANGUAGE_SEGMENT = Segment(
    id=99,
    start_ms=10_000,
    end_ms=11_000,
    text="The interview starts now.",
    words=(
        Word(text="The", start_ms=10_000, end_ms=10_200),
        Word(text="interview", start_ms=10_200, end_ms=10_600),
        Word(text="now.", start_ms=10_700, end_ms=11_000),
    ),
    language="en",
)

MIXED_SEGMENTS = (*GOLDEN_SEGMENTS, TARGET_LANGUAGE_SEGMENT)


def test_a_run_that_keeps_target_language_lines_writes_them_and_reports_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    transcriber = FakeTranscriber(MIXED_SEGMENTS)

    code, out, err = run_cli(
        home,
        [str(video), "--source", "ko"],
        capsys,
        transcriber=transcriber,
        labeller=FakeLabeller(),
    )

    assert code == 0, err
    dropped_lines = [line for line in out.splitlines() if "dropped" in line]
    assert dropped_lines == ["dropped 1 span: 10000-11000 ms en (kept)"]
    srt = (tmp_path / "input.en.srt").read_text(encoding="utf-8")
    assert "The interview starts now." in srt
    job_dir = next(path for path in (home / "data" / "jobs").iterdir() if path.is_dir())
    qa = json.loads((job_dir / "qa.json").read_text(encoding="utf-8"))
    assert qa["dropped"] == [
        {
            "start_ms": 10_000,
            "end_ms": 11_000,
            "language": "en",
            "reason": "kept",
        }
    ]


def test_a_multi_target_run_reports_each_targets_own_dropped_spans(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """PR-002, PR-007: routing is per target, and each target's drop is named and tagged."""
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, out, err = run_cli(
        home,
        [str(video), "--source", "ko", "--target", "en", "--target", "ko"],
        capsys,
        transcriber=FakeTranscriber(MIXED_SEGMENTS),
        labeller=FakeLabeller(),
    )

    assert code == 0, err
    dropped_lines = [line for line in out.splitlines() if line.startswith("dropped ")]
    assert dropped_lines == [
        "dropped 1 span for en: 10000-11000 ms en (kept)",
        "dropped 1 span for ko: 1240-8660 ms ko (kept)",
    ]

    second = write_video(tmp_path, "second.mkv")
    code, out, err = run_cli(
        home,
        [str(second), "--source", "ko", "--target", "en", "--target", "ko", "--json"],
        capsys,
        transcriber=FakeTranscriber(MIXED_SEGMENTS),
        labeller=FakeLabeller(),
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
                    "end_ms": 11_000,
                    "language": "en",
                    "reason": "kept",
                }
            ],
            "target": "en",
        },
        {
            "event": "dropped",
            "spans": [
                {
                    "start_ms": 1_240,
                    "end_ms": 8_660,
                    "language": "ko",
                    "reason": "kept",
                }
            ],
            "target": "ko",
        },
    ]


# --- global verbosity flags on a run ----------------------------------------------------


def test_quiet_prints_only_the_written_paths(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code = main(
        ["--home", str(home), "--quiet", "run", str(video), "--source", "ko"],
        transcriber=FakeTranscriber(),
        runner=FakeMediaRunner(),
        translator_for=lambda target: FakeTranslator(),
        onscreen=OnscreenStage(engine=EngineName.OFF),
    )
    captured = capsys.readouterr()

    assert code == 0, captured.err
    assert captured.out.splitlines() == [
        f"wrote {video.parent / 'input.en.srt'}",
        f"wrote {video.parent / 'input.en.ass'}",
    ]
    assert captured.err == ""


def test_quiet_run_prints_nothing_when_the_video_carries_the_target_track(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    monkeypatch.setattr(subsmith.cli.run, "_is_terminal", lambda: False)
    refuse_a_prompt(monkeypatch)

    code = main(
        ["--home", str(home), "--quiet", "run", str(video), "--source", "ko"],
        transcriber=FakeTranscriber(),
        runner=EmbeddedTrackRunner(),
        translator_for=lambda target: FakeTranslator(),
        onscreen=OnscreenStage(engine=EngineName.OFF),
    )
    captured = capsys.readouterr()

    assert code == 0, captured.err
    assert captured.out == ""
    assert captured.err == ""
    assert not (tmp_path / "input.en.srt").exists()


def test_quiet_run_keeps_only_written_paths_for_dropped_spans_and_keeps_json_events(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    seams: dict[str, Any] = {
        "transcriber": FakeTranscriber(MIXED_SEGMENTS),
        "labeller": FakeLabeller(),
        "localizer": FakeLocalizer(),
        "reviewer": FakeReviewer(),
        "runner": FakeMediaRunner(),
        "onscreen": OnscreenStage(engine=EngineName.OFF),
        "translator_for": lambda target: FakeTranslator(),
    }

    code = main(["--home", str(home), "--quiet", "run", str(video), "--source", "ko"], **seams)
    captured = capsys.readouterr()

    assert code == 0, captured.err
    assert captured.out.splitlines() == [
        f"wrote {video.parent / 'input.en.srt'}",
        f"wrote {video.parent / 'input.en.ass'}",
    ]
    assert captured.err == ""

    second = write_video(tmp_path, "second.mkv")
    code = main(
        ["--home", str(home), "--quiet", "run", str(second), "--source", "ko", "--json"],
        **seams,
    )
    captured = capsys.readouterr()

    assert code == 0, captured.err
    events = [json.loads(line) for line in captured.out.splitlines()]
    assert [event["event"] for event in events if event["event"] != "stage"] == [
        "wrote",
        "wrote",
        "dropped",
        "finished",
    ]
    assert captured.err == ""


def test_verbose_adds_a_per_step_timing_line_for_each_finished_step(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def ignore(level: object = None) -> None:
        return None

    monkeypatch.setattr("subsmith.cli.log.configure_third_party", ignore)
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code = main(
        ["--home", str(home), "--verbose", "run", str(video), "--source", "ko"],
        transcriber=FakeTranscriber(),
        runner=FakeMediaRunner(),
        translator_for=lambda target: FakeTranslator(),
        onscreen=OnscreenStage(engine=EngineName.OFF),
    )
    captured = capsys.readouterr()

    assert code == 0, captured.err
    assert "subsmith-cli: step 1/9 checking video streams:" in captured.err
    assert "subsmith-cli: step 9/9 writing subtitle files:" in captured.err


def test_a_json_run_emits_one_dropped_event_and_keeps_the_human_line_on_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, out, err = run_cli(
        home,
        [str(video), "--source", "ko", "--json"],
        capsys,
        transcriber=FakeTranscriber(MIXED_SEGMENTS),
        labeller=FakeLabeller(),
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
                    "end_ms": 11_000,
                    "language": "en",
                    "reason": "kept",
                }
            ],
        }
    ]
    assert "dropped 1 span: 10000-11000 ms en (kept)" in err


def test_a_file_whose_only_speech_has_no_shipped_profile_exits_1_naming_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    unsupported = replace(TARGET_LANGUAGE_SEGMENT, language=None)
    transcriber = FakeTranscriber((unsupported,))
    detector = FakeLanguageDetector((RunDetection(SpeechRun(10_000, 11_000), "fr"),))

    code, out, err = run_cli(
        home,
        [str(video), "--source", "ko"],
        capsys,
        transcriber=transcriber,
        labeller=FakeLabeller(error="gateway unreachable"),
        detector=detector,
    )

    assert code == 1
    assert "fr" in err
    assert "no shipped language profile" in err
    assert "Traceback" not in err
    assert "wrote" not in out
    assert [call.pass_index for call in transcriber.calls] == [PASS_ONE]
    assert list(tmp_path.glob("*.srt")) == []
    assert list(tmp_path.glob("*.ass")) == []
    job_dir = next(path for path in (home / "data" / "jobs").iterdir() if path.is_dir())
    for name in ("segments.json", "cues.json", "qa.json", "translated.json"):
        assert not (job_dir / name).exists(), name


def test_the_cli_wires_the_localization_check_and_reports_its_flags_in_qa(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    localizer = FakeLocalizer({2: "mis-heard name"})

    code, _, err = run_cli(
        home,
        [str(video), "--source", "ko"],
        capsys,
        transcriber=FakeTranscriber(),
        labeller=FakeLabeller(),
        localizer=localizer,
    )

    assert code == 0, err
    assert len(localizer.calls) == 1
    job_dir = next(path for path in (home / "data" / "jobs").iterdir() if path.is_dir())
    qa = json.loads((job_dir / "qa.json").read_text(encoding="utf-8"))
    assert qa["flagged"] == [
        {"id": 2, "reason": "mis-heard name", "term": "", "rendering": "", "repair": ""}
    ]


def test_the_cli_wires_the_output_reviewer_and_reports_its_flags_in_qa(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    reviewer = FakeReviewer({2: "it says the wrong thing"})

    code, _, err = run_cli(
        home,
        [str(video), "--source", "ko"],
        capsys,
        transcriber=FakeTranscriber(),
        labeller=FakeLabeller(),
        reviewer=reviewer,
    )

    assert code == 0, err
    assert len(reviewer.calls) == 1
    first_call_lines = reviewer.calls[0]["lines"]
    assert isinstance(first_call_lines, tuple)
    assert len(first_call_lines) == 3
    job_dir = next(path for path in (home / "data" / "jobs").iterdir() if path.is_dir())
    qa = json.loads((job_dir / "qa.json").read_text(encoding="utf-8"))
    assert qa["audit"] == [
        {
            "id": 2,
            "kind": "meaning",
            "reason": "it says the wrong thing",
            "fix": "",
        }
    ]


# --- the total elapsed time at the end of a successful run ------------------------------


@pytest.mark.parametrize(
    ("elapsed_s", "expected"),
    [(9.4, "9s"), (65.0, "1m05s"), (3725.0, "1h02m05s")],
)
def test_a_successful_run_prints_its_elapsed_time_after_the_last_wrote_line(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    elapsed_s: float,
    expected: str,
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, out, err = run_cli_clocked(
        home, [str(video), "--source", "ko"], capsys, ElapsedClock(elapsed_s)
    )

    assert code == 0, err
    lines = out.splitlines()
    assert lines[-1] == f"subsmith-cli: finished in {expected}"
    assert sum(1 for line in lines if line.startswith("subsmith-cli: finished in ")) == 1
    wrote = [index for index, line in enumerate(lines) if line.startswith("wrote ")]
    assert wrote and wrote[-1] < len(lines) - 1


def test_a_json_run_emits_the_finished_event_on_stdout_and_the_human_line_on_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, out, err = run_cli_clocked(
        home, [str(video), "--source", "ko", "--json"], capsys, ElapsedClock(12.0)
    )

    assert code == 0, err
    events = [json.loads(line) for line in out.splitlines()]
    finished = [event for event in events if event["event"] == "finished"]
    assert finished == [{"event": "finished", "elapsed_ms": 12_000}]
    assert err.splitlines()[-1] == "subsmith-cli: finished in 12s"
    assert "finished in" not in out


def test_quiet_drops_the_finished_human_line_and_json_still_emits_the_event(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    seams: dict[str, Any] = {
        "transcriber": FakeTranscriber(),
        "runner": FakeMediaRunner(),
        "translator_for": lambda target: FakeTranslator(),
        "onscreen": OnscreenStage(engine=EngineName.OFF),
    }

    code = main(["--home", str(home), "--quiet", "run", str(video), "--source", "ko"], **seams)
    captured = capsys.readouterr()

    assert code == 0, captured.err
    assert captured.out.splitlines() == [
        f"wrote {video.parent / 'input.en.srt'}",
        f"wrote {video.parent / 'input.en.ass'}",
    ]
    assert "subsmith-cli: finished in" not in captured.err

    second = write_video(tmp_path, "second.mkv")
    code = main(
        ["--home", str(home), "--quiet", "run", str(second), "--source", "ko", "--json"],
        **seams,
    )
    captured = capsys.readouterr()

    assert code == 0, captured.err
    events = [json.loads(line) for line in captured.out.splitlines()]
    finished = [event for event in events if event["event"] == "finished"]
    assert len(finished) == 1
    assert isinstance(finished[0]["elapsed_ms"], int)
    assert captured.err == ""


def test_a_run_that_skipped_one_video_still_prints_the_finished_line(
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

    assert code == 0, err
    lines = out.splitlines()
    assert lines[0].startswith("skip ")
    assert lines[-1].startswith("subsmith-cli: finished in ")
    assert sum(1 for line in lines if line.startswith("subsmith-cli: finished in ")) == 1
    assert err == ""


def test_no_finished_line_when_the_run_exits_non_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, out, err = run_cli(
        home, [str(video), "--source", "ko"], capsys, transcriber=FakeTranscriber(segments=())
    )

    assert code == 1
    assert "subsmith-cli: finished in" not in out
    assert "subsmith-cli: finished in" not in err


def test_no_finished_line_when_the_run_is_interrupted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class Interrupting(FakeTranscriber):
        def transcribe(self, *args: Any, **kwargs: Any) -> list[Segment]:
            raise KeyboardInterrupt

    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, out, err = run_cli(
        home,
        [str(video), "--source", "ko", "--json"],
        capsys,
        transcriber=Interrupting(),
    )

    assert code == 130
    assert "subsmith-cli: interrupted" in err
    assert "subsmith-cli: finished in" not in err
    events = [json.loads(line) for line in out.splitlines()]
    assert [event for event in events if event["event"] == "finished"] == []


def test_no_finished_line_when_every_input_was_skipped(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    monkeypatch.setattr(subsmith.cli.run, "_is_terminal", lambda: False)
    refuse_a_prompt(monkeypatch)

    code, out, err = run_cli(
        home, [str(video), "--source", "ko"], capsys, runner=EmbeddedTrackRunner()
    )

    assert code == 0
    lines = out.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("skip ")
    assert "subsmith-cli: finished in" not in out
    assert err == ""
