"""The read-only CLI verbs: `probe`, `inspect`, `status` and `languages`.

`probe` reports a video's streams and the skip verdict without creating a job; `inspect`
reports each artifact of a job directory and its QA fields without running a stage;
`status` reads the watch state files and exits 0 only while every root's last reconcile is
within two intervals; `languages` lists the pairs the shipped profiles can run and names an
unusable target. The last test makes Qt unimportable and imports every verb module, because
nothing on the CLI import path may pull in a UI toolkit.
"""

import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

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
from tests.fakes import FakeMediaRunner, FakeTranscriber, FakeTranslator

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

[watch]
reconcile_interval_s = {interval}
"""


def write_home(tmp_path: Path, *, interval: int = 900) -> Path:
    home = tmp_path / "home"
    text = SETTINGS.format(job_root=json.dumps(str(tmp_path / "jobs")), interval=interval)
    path = home / "config" / "settings.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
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
        prompt=PromptRules(target_rules="Write German subtitles plainly."),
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


def test_probe_prints_the_stream_inventory_and_the_skip_verdict_for_a_video(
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
    assert not (tmp_path / "jobs").exists()
    assert not (home / "data" / "jobs").exists()


def test_probe_reports_a_skip_when_a_target_sidecar_already_exists(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)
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
        onscreen=OnscreenStage(engine=EngineName.OFF),
    )
    err = capsys.readouterr().err
    assert code == 0, err
    job_dir = next(path for path in (tmp_path / "jobs").iterdir() if path.is_dir())
    return home, video, job_dir


# --- inspect: artifact statuses and QA fields for a job directory ------------------------


def test_inspect_reports_each_artifact_and_the_qa_fields_without_running_a_stage(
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


def test_inspect_reports_a_missing_and_an_invalid_artifact(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home, _, job_dir = run_a_job(tmp_path, capsys)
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


def test_inspect_refuses_a_path_that_is_not_a_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)

    code, _, err = invoke(["--home", str(home), "inspect", str(tmp_path / "absent")], capsys)

    assert code == 2
    assert "absent" in err


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_inspect_exits_two_with_one_line_when_the_job_directory_is_unreadable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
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


# --- status: watch-state freshness, queue depth and verdict counts -----------------------


def write_watch_state(
    home: Path,
    root: str,
    last_reconcile: datetime,
    files: Mapping[str, Mapping[str, Any]] | None = None,
) -> Path:
    directory = home / "state" / "watch"
    directory.mkdir(parents=True, exist_ok=True)
    name = hashlib.sha256(root.encode(encoding="utf-8")).hexdigest()[:16]
    path = directory / f"{name}.json"
    payload = {
        "version": 1,
        "root": root,
        "fingerprint": "test",
        "last_reconcile": last_reconcile.isoformat(),
        "files": dict(files or {}),
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_status_exits_zero_when_the_last_reconcile_is_within_two_intervals(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path, interval=10)
    now = datetime.now(UTC)
    write_watch_state(
        home,
        "/media/tv",
        now - timedelta(seconds=5),
        {
            "Show/a.mkv": {"verdict": "done"},
            "Show/b.mkv": {"verdict": "queued"},
            "Show/c.mkv": {"verdict": "skip"},
        },
    )

    code, out, err = invoke(["--home", str(home), "status"], capsys)

    assert code == 0, err
    assert "/media/tv" in out
    assert "queue depth: 1" in out
    assert "done=1" in out
    assert "queued=1" in out
    assert "skip=1" in out


def test_status_exits_one_with_the_age_when_the_last_reconcile_is_stale(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path, interval=10)
    now = datetime.now(UTC)
    write_watch_state(home, "/media/tv", now - timedelta(seconds=25))

    code, out, err = invoke(["--home", str(home), "status"], capsys)

    assert code == 1
    assert "stale" in out
    assert "25" in out + err


def test_status_exits_one_when_no_watch_state_exists(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)

    code, _, err = invoke(["--home", str(home), "status"], capsys)

    assert code == 1
    assert "never reconciled" in err


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_status_exits_one_naming_the_directory_when_watch_state_cannot_be_listed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path, interval=10)
    write_watch_state(home, "/media/tv", datetime.now(UTC) - timedelta(seconds=5))
    state_dir = home / "state" / "watch"
    state_dir.chmod(0o000)
    try:
        code, _, err = invoke(["--home", str(home), "status"], capsys)
    finally:
        state_dir.chmod(0o755)

    assert code == 1
    assert str(state_dir) in err
    assert "never reconciled" not in err
    assert len([line for line in err.splitlines() if line.strip()]) == 1


def test_status_treats_exactly_two_intervals_as_fresh_and_more_as_stale(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from subsmith.cli.status import main as status_main
    from subsmith.paths import app_paths

    home = write_home(tmp_path, interval=900)
    fixed = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    layout = app_paths(home=str(home))
    write_watch_state(home, "/media/tv", fixed - timedelta(seconds=1800))

    fresh = status_main([], paths=layout, environ={}, now=fixed)
    capsys.readouterr()
    write_watch_state(home, "/media/tv", fixed - timedelta(seconds=1801))
    stale = status_main([], paths=layout, environ={}, now=fixed)

    assert fresh == 0
    assert stale == 1


def test_status_json_emits_one_object_per_root(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path, interval=10)
    now = datetime.now(UTC)
    write_watch_state(home, "/media/tv", now - timedelta(seconds=5))
    write_watch_state(home, "/media/movies", now - timedelta(seconds=30))

    code, out, _err = invoke(["--home", str(home), "status", "--json"], capsys)

    assert code == 1
    lines = [line for line in out.splitlines() if line.strip()]
    assert len(lines) == 2
    roots = {payload["root"]: payload for payload in map(json.loads, lines)}
    assert roots["/media/tv"]["fresh"] is True
    assert roots["/media/movies"]["fresh"] is False
    assert roots["/media/movies"]["age_s"] >= 29


# --- languages: runnable pairs and target-role refusals ----------------------------------


def test_languages_lists_the_source_target_pairs_this_build_can_run(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out, err = invoke(["languages"], capsys)

    assert code == 0, err
    assert "ko -> en" in out
    assert "ko -> ko" in out
    assert "en -> en" in out
    assert "en -> ko" not in out


def test_languages_lists_japanese_as_a_source_beside_the_existing_pairs(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out, err = invoke(["languages"], capsys)

    assert code == 0, err
    assert "ja -> en" in out
    assert "ja -> ja" in out
    assert "ja -> ko" not in out
    assert "en -> ja" not in out


def test_languages_filters_to_one_usable_target(capsys: pytest.CaptureFixture[str]) -> None:
    registry = LanguageRegistry.from_profiles(
        [REGISTRY.profile("ko"), REGISTRY.profile("en"), german_profile()]
    )

    code, out, err = invoke(["languages", "en"], capsys, registry=registry)

    assert code == 0, err
    assert "ko -> en" in out
    assert "en -> en" in out
    assert "ko -> de" not in out


def test_languages_lists_a_source_only_profile_as_a_target_of_itself(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out, err = invoke(["languages", "ko"], capsys)

    assert code == 0, err
    assert "ko -> ko" in out
    assert "en -> ko" not in out


def test_languages_refuses_an_unknown_target_naming_the_tag(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, _, err = invoke(["languages", "zz"], capsys)

    assert code == 2
    assert "zz" in err


def test_languages_json_emits_one_object_per_pair(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = invoke(["languages", "--json"], capsys)

    assert code == 0, err
    lines = [line for line in out.splitlines() if line.strip()]
    assert lines
    pairs = [json.loads(line) for line in lines]
    assert {"source": "ko", "target": "en"} in pairs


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
    "subsmith.cli.status",
    "subsmith.cli.languages",
    "subsmith.cli.watch",
    "subsmith.models_cli",
):
    importlib.import_module(name)
print("ok")
"""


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


def test_probe_refuses_an_unknown_target_with_exit_two(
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


def test_probe_refuses_a_source_only_profile_as_target_with_exit_two(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)

    code, _, err = invoke(
        ["--home", str(home), "probe", str(video), "--target", "ko"],
        capsys,
        runner=FakeMediaRunner(),
    )

    assert code == 2
    assert "ko" in err
    assert "target_rules" in err


def test_probe_exits_one_when_the_input_file_is_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    missing = tmp_path / "missing.mkv"

    code, _, err = invoke(
        ["--home", str(home), "probe", str(missing)], capsys, runner=FakeMediaRunner()
    )

    assert code == 1
    assert "missing.mkv" in err
    assert len([line for line in err.splitlines() if line.strip()]) == 1


def test_probe_exits_one_when_the_input_has_no_audio_stream(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    video = write_video(tmp_path)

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
        onscreen=OnscreenStage(engine=EngineName.OFF),
        registry=registry,
    )
    captured = capsys.readouterr()
    assert code == 0, captured.err
    job_dir = next(path for path in (tmp_path / "jobs").iterdir() if path.is_dir())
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


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_inspect_exits_two_with_one_line_naming_an_unreadable_target_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home, job_dir = run_two_target_job(tmp_path, capsys)
    de_dir = job_dir / "de"
    de_dir.chmod(0o000)
    try:
        code, out, err = invoke(["--home", str(home), "inspect", str(job_dir)], capsys)
    finally:
        de_dir.chmod(0o755)

    assert code == 2
    assert str(de_dir) in err
    assert out == ""
    assert len([line for line in err.splitlines() if line.strip()]) == 1


def test_status_reports_a_corrupt_state_file_and_exits_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path, interval=10)
    write_watch_state(home, "/media/tv", datetime.now(UTC) - timedelta(seconds=5))
    bad = home / "state" / "watch" / "broken.json"
    bad.write_text("not json", encoding="utf-8")

    code, _, err = invoke(["--home", str(home), "status"], capsys)

    assert code == 1
    assert "broken.json" in err


def test_watch_refuses_a_profile_that_cannot_be_the_source_naming_the_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    media = tmp_path / "media"
    media.mkdir()
    path = home / "config" / "settings.toml"
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text.replace("[watch]\n", f'[watch]\ninclude = ["{media.as_posix()}"]\n').replace(
            'target_languages = ["en"]', 'target_languages = ["ko"]'
        ),
        encoding="utf-8",
    )

    code, _, err = invoke(["--home", str(home), "watch", "--once", "--source", "en"], capsys)

    assert code == 2
    assert "en" in err
    assert "source_rules" in err
