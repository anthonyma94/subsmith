"""The read-only CLI verbs: `probe`, `inspect` and `languages`.

`probe` reports a video's streams and the skip verdict without creating a job; `inspect`
reports each artifact of a job directory and its QA fields without running a stage;
`languages` lists the pairs the shipped profiles can run and names an unusable target. The
last test makes Qt unimportable and imports every verb module, because nothing on the CLI
import path may pull in a UI toolkit.
"""

import json
import os
import subprocess
import sys
import threading
from collections.abc import Sequence
from pathlib import Path

import pytest

from subsmith.cli import main
from subsmith.languages import LanguageRegistry
from subsmith.languages.profile import Codes, LanguageProfile, OnscreenOcr, PromptRules
from subsmith.languages.profiles import REGISTRY
from subsmith.languages.profiles._defaults import CUE_DEFAULTS
from subsmith.languages.script import LATIN
from subsmith.languages.tags import Tag
from subsmith.onscreen import OnscreenStage
from subsmith.pipeline.ingest import CommandResult
from subsmith.pipeline.types import EngineName
from tests.fakes import (
    FakeLabeller,
    FakeMediaRunner,
    FakeReviewer,
    FakeTranscriber,
    FakeTranslator,
)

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


def write_home(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    path = home / "config" / "settings.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(SETTINGS, encoding="utf-8")
    return home


def write_video(tmp_path: Path, name: str = "input.mkv") -> Path:
    path = tmp_path / name
    path.write_bytes(b"not really media")
    return path


class VideoOnlyRunner:
    """A media runner whose ffprobe answer has a picture stream and no audio."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def run(self, argv: Sequence[str]) -> CommandResult:
        self.calls.append(list(argv))
        payload = {
            "streams": [
                {
                    "index": 0,
                    "codec_type": "video",
                    "codec_name": "h264",
                    "start_time": "0.000000",
                    "width": 320,
                    "height": 240,
                }
            ],
            "format": {
                "format_name": "matroska,webm",
                "start_time": "0.000000",
                "duration": "10.000000",
            },
        }
        return CommandResult(0, json.dumps(payload), "")


def german_profile() -> LanguageProfile:
    """A second runnable target, since the shipped build pairs Korean only with English."""
    return LanguageProfile(
        tag=Tag("de"),
        name="German",
        prompt=PromptRules(
            source_rules="Keep German names as spoken.", target_rules="Write German plainly."
        ),
        cue=CUE_DEFAULTS,
        codes=Codes(whisper="de"),
        script=LATIN,
        attribution=None,
        onscreen=OnscreenOcr(recognisers=()),
    )


def invoke(
    arguments: Sequence[str], capsys: pytest.CaptureFixture[str], **kwargs: object
) -> tuple[int, str, str]:
    code = main(list(arguments), **kwargs)  # type: ignore[arg-type]
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# --- probe: stream inventory and skip verdict without a job ------------------------------


def test_probe_prints_the_stream_inventory_and_reports_a_skip_when_a_sidecar_exists(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    runner = FakeMediaRunner()

    code, out, err = invoke(["--home", str(home), "probe", str(video)], capsys, runner=runner)

    assert code == 0, err
    assert "video h264" in out
    assert "audio aac" in out
    assert "target en: missing" in out
    assert "verdict: run" in out
    # A probe never extracts audio or writes a job directory.
    assert all(call[0] == "ffprobe" for call in runner.calls)
    assert not (home / "data" / "jobs").exists()

    (tmp_path / "input.en.srt").write_text(
        "1\n00:00:00,000 --> 00:00:01,000\nhello\n", encoding="utf-8"
    )
    code, out, err = invoke(
        ["--home", str(home), "probe", str(video)], capsys, runner=FakeMediaRunner()
    )
    assert code == 0, err
    assert "target en: present" in out
    assert "sidecar" in out
    assert "verdict: skip" in out


def test_probe_json_emits_one_machine_readable_object(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, out, err = invoke(
        ["--home", str(home), "probe", str(video), "--json"], capsys, runner=FakeMediaRunner()
    )

    assert code == 0, err
    lines = [line for line in out.splitlines() if line.strip()]
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert [stream["codec_type"] for stream in payload["probe"]["streams"]] == ["video", "audio"]
    assert payload["targets"] == [{"tag": "en", "present": False}]
    assert payload["verdict"] == "run"


def run_a_job(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> tuple[Path, Path, Path]:
    """A finished single-target job through the CLI, with every heavy seam faked."""
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    code = main(
        ["--home", str(home), "run", str(video), "--source", "ko"],
        transcriber=FakeTranscriber(),
        runner=FakeMediaRunner(),
        translator_for=lambda target: FakeTranslator(),
        labeller=FakeLabeller(),
        reviewer=FakeReviewer(),
        onscreen=OnscreenStage(engine=EngineName.OFF),
    )
    err = capsys.readouterr().err
    assert code == 0, err
    job_dir = next(path for path in (home / "data" / "jobs").iterdir() if path.is_dir())
    return home, video, job_dir


# --- inspect: artifact statuses and QA fields for a job directory ------------------------


def test_inspect_reports_artifact_status_and_qa_without_running_a_stage(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home, _, job_dir = run_a_job(tmp_path, capsys)
    qa = json.loads((job_dir / "qa.json").read_text(encoding="utf-8"))
    before = {
        path.relative_to(job_dir): path.stat().st_mtime_ns
        for path in job_dir.rglob("*")
        if path.is_file()
    }

    code, out, err = invoke(["--home", str(home), "inspect", str(job_dir)], capsys)

    assert code == 0, err
    for name in (
        "job.json",
        "probe.json",
        "audio.wav",
        "segments.json",
        "glossary.tsv",
        "translated.json",
        "cues.json",
        "qa.json",
    ):
        assert f"{name}: valid" in out, name
    assert f"qa.cue_count: {qa['cue_count']}" in out
    assert f"qa.untranslated_count: {qa['untranslated_count']}" in out
    after = {
        path.relative_to(job_dir): path.stat().st_mtime_ns
        for path in job_dir.rglob("*")
        if path.is_file()
    }
    assert after == before

    (job_dir / "probe.json").unlink()
    (job_dir / "segments.json").write_text('{"segments": [{"id": "bad"}]}', encoding="utf-8")
    code, out, err = invoke(["--home", str(home), "inspect", str(job_dir)], capsys)
    assert code == 0, err
    assert "probe.json: missing" in out
    assert "segments.json: invalid" in out
    assert "qa.json: valid" in out


def test_inspect_json_emits_one_object_with_artifact_statuses_and_qa(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home, _, job_dir = run_a_job(tmp_path, capsys)
    (job_dir / "probe.json").unlink()
    qa = json.loads((job_dir / "qa.json").read_text(encoding="utf-8"))

    code, out, err = invoke(["--home", str(home), "inspect", str(job_dir), "--json"], capsys)

    assert code == 0, err
    lines = [line for line in out.splitlines() if line.strip()]
    assert len(lines) == 1
    payload = json.loads(lines[0])
    artifacts = {item["name"]: item["status"] for item in payload["artifacts"]}
    assert artifacts["job.json"] == "valid"
    assert artifacts["probe.json"] == "missing"
    assert payload["targets"][0]["qa"]["cue_count"] == qa["cue_count"]


def test_inspect_refuses_missing_and_unreadable_directories(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)

    code, _, err = invoke(["--home", str(home), "inspect", str(tmp_path / "absent")], capsys)
    assert code == 2
    assert "absent" in err

    if os.name == "nt":
        return
    directory = tmp_path / "locked"
    directory.mkdir()
    directory.chmod(0o000)
    try:
        code, _, err = invoke(["--home", str(home), "inspect", str(directory)], capsys)
    finally:
        directory.chmod(0o755)
    assert code == 2
    assert "locked" in err
    assert len([line for line in err.splitlines() if line.strip()]) == 1


# --- languages: the shipped languages and tag refusals ----------------------------------


def test_languages_lists_the_shipped_languages_with_their_names(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out, err = invoke(["languages"], capsys)

    assert code == 0, err
    assert "en  English" in out
    assert "ja  Japanese" in out
    assert "ko  Korean" in out
    assert "->" not in out


def test_languages_filters_to_one_shipped_language(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = invoke(["languages", "en"], capsys)

    assert code == 0, err
    assert "en  English" in out
    assert "ko  Korean" not in out


def test_languages_refuses_an_unknown_target_naming_the_tag(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, _, err = invoke(["languages", "zz"], capsys)

    assert code == 2
    assert "zz" in err


def test_languages_json_emits_one_object_per_shipped_language(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out, err = invoke(["languages", "--json"], capsys)

    assert code == 0, err
    lines = [line for line in out.splitlines() if line.strip()]
    assert lines
    languages = [json.loads(line) for line in lines]
    assert {"tag": "en", "name": "English"} in languages
    assert {"tag": "ko", "name": "Korean"} in languages


# --- CLI import path: no Qt toolkit loaded -----------------------------------------------

QT_BLOCKER = """\
import importlib
import sys

BLOCKED = ("PySide6", "PyQt5", "PyQt6", "shiboken2", "shiboken6", "qtpy")


class _NoQt:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in BLOCKED:
            raise ImportError(f"Qt import blocked: {fullname}")
        return None


sys.meta_path.insert(0, _NoQt())

try:
    import PySide6  # noqa: F401
except ImportError as error:
    assert "blocked" in str(error), error
else:
    raise SystemExit("the Qt blocker did not fire")

for name in (
    "subsmith.cli",
    "subsmith.cli.run",
    "subsmith.cli.settings",
    "subsmith.cli.probe",
    "subsmith.cli.inspect",
    "subsmith.cli.languages",
    "subsmith.models_cli",
):
    importlib.import_module(name)
print("ok")
"""


@pytest.mark.integration
def test_no_qt_import_appears_on_the_cli_import_path(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    script = tmp_path / "import_without_qt.py"
    script.write_text(QT_BLOCKER, encoding="utf-8")
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(root / "src")
    completed = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        env=environment,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"


def test_probe_refuses_an_unknown_target_and_accepts_every_shipped_language(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, _, err = invoke(
        ["--home", str(home), "probe", str(video), "--target", "zz"],
        capsys,
        runner=FakeMediaRunner(),
    )
    assert code == 2
    assert "zz" in err

    for tag in REGISTRY.supported():
        code, _, err = invoke(
            ["--home", str(home), "probe", str(video), "--target", tag],
            capsys,
            runner=FakeMediaRunner(),
        )
        assert code == 0, f"{tag}: {err}"


def test_probe_exits_one_for_a_missing_file_or_input_with_no_audio(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, _, err = invoke(
        ["--home", str(home), "probe", str(tmp_path / "missing.mkv")],
        capsys,
        runner=FakeMediaRunner(),
    )
    assert code == 1
    assert "missing.mkv" in err
    assert len([line for line in err.splitlines() if line.strip()]) == 1

    code, _, err = invoke(
        ["--home", str(home), "probe", str(video)], capsys, runner=VideoOnlyRunner()
    )
    assert code == 1
    assert "no audio" in err
    assert len([line for line in err.splitlines() if line.strip()]) == 1


def run_two_target_job(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> tuple[Path, Path]:
    """Run one job with en and de targets; return the home and its job directory."""
    home = write_home(tmp_path)
    video = write_video(tmp_path)
    registry = LanguageRegistry.from_profiles(
        [REGISTRY.profile("ko"), REGISTRY.profile("en"), german_profile()]
    )
    code = main(
        [
            "--home",
            str(home),
            "run",
            str(video),
            "--source",
            "ko",
            "--target",
            "en",
            "--target",
            "de",
        ],
        transcriber=FakeTranscriber(),
        runner=FakeMediaRunner(),
        translator_for=lambda target: FakeTranslator(),
        labeller=FakeLabeller(),
        reviewer=FakeReviewer(),
        onscreen=OnscreenStage(engine=EngineName.OFF),
        registry=registry,
    )
    captured = capsys.readouterr()
    assert code == 0, captured.err
    job_dir = next(path for path in (home / "data" / "jobs").iterdir() if path.is_dir())
    return home, job_dir


def test_inspect_reports_each_target_of_a_multi_target_job(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home, job_dir = run_two_target_job(tmp_path, capsys)

    code, out, err = invoke(["--home", str(home), "inspect", str(job_dir)], capsys)

    assert code == 0, err
    assert "target de:" in out
    assert "de/translated.json: valid" in out
    assert "de/qa.json: valid" in out
    assert "de/qa.cue_count:" in out
    assert "en/qa.cue_count:" in out


def test_the_cli_startup_installs_tqdm_thread_lock_without_a_multiprocessing_lock(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """tqdm's default multiprocessing lock re-execs `sys.executable` to start a tracker.

    A frozen build reads that `-c ...` re-exec as an unknown verb and prints `name a verb`
    mid-run. The `run` startup path installs a thread lock before any library can create a
    bar, so no `TqdmDefaultWriteLock` and no `mp_lock` exists.
    """
    from tqdm import tqdm as tqdm_class
    from tqdm.std import TqdmDefaultWriteLock

    home = write_home(tmp_path)

    code = main(["--home", str(home), "run"])
    capsys.readouterr()

    assert code == 2
    assert isinstance(tqdm_class.get_lock(), type(threading.RLock()))
    assert not hasattr(TqdmDefaultWriteLock, "mp_lock")
