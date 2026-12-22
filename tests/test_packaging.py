"""Packaging: the desktop archive, the Nix package and the two container images.

The archive is a PyInstaller onedir tree carrying a decode-only ffmpeg; the Nix flake wraps
the same package; both images build from one base stage and differ only in the CUDA wheels.
The build files are asserted directly, and the CLI behaviour a packaged build promises
(`--version`, `settings init` then `settings check` under `--home`) is run for real.
"""

import ast
import importlib.util
import json
import os
import re
import runpy
import shutil
import signal
import subprocess
import sys
import time
import tomllib
import zipfile
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import subsmith.cli.run
from subsmith import __version__
from subsmith.cli import main
from subsmith.onscreen import OnscreenStage
from subsmith.pipeline import atomic as atomic_module
from subsmith.pipeline import transcribe as transcribe_module
from subsmith.pipeline.output import load_segments
from subsmith.pipeline.types import EngineName
from tests.fakes import FakeMediaRunner, FakeNominator, FakeTranscriber, FakeTranslator

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILES = ("Dockerfile.cpu", "Dockerfile.cuda")

SETTINGS = """\
[translate]
base_url = "https://example.test/v1"
model = "test-model"
api_key = "sk-test"

[transcribe]
model = "tiny"
device = "auto"

[output]
format = "srt"
name = "plex"
location = "same_dir"
target_languages = ["en"]

[paths]
job_root = {job_root}

[onscreen]
engine = "off"

[watch]
source_lang = "ko"
include = [{include}]
events = "{events}"
settle_s = 0
reconcile_interval_s = {interval}
"""


def invoke(arguments: Sequence[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(list(arguments))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def write_home(
    tmp_path: Path,
    *,
    include: Path | None = None,
    events: str = "scan",
    interval: int = 900,
) -> Path:
    home = tmp_path / "home"
    include_text = json.dumps(str(include)) if include is not None else ""
    text = SETTINGS.format(
        job_root=json.dumps(str(tmp_path / "jobs")),
        include=include_text,
        events=events,
        interval=interval,
    )
    path = home / "config" / "settings.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return home


def write_video(directory: Path, name: str = "input.mkv") -> Path:
    path = directory / name
    path.write_bytes(b"not really media")
    return path


def run_cli(
    home: Path,
    arguments: Sequence[str],
    capsys: pytest.CaptureFixture[str],
    **kwargs: Any,
) -> tuple[int, str, str]:
    kwargs.setdefault("runner", FakeMediaRunner())
    kwargs.setdefault("translator_for", lambda target: FakeTranslator())
    kwargs.setdefault("nominator", FakeNominator())
    kwargs.setdefault("onscreen", OnscreenStage(engine=EngineName.OFF))
    code = main(["--home", str(home), *arguments], **kwargs)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def watch_environment() -> dict[str, str]:
    environment = dict(os.environ)
    source = str(ROOT / "src")
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = f"{source}{os.pathsep}{existing}" if existing else source
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    return environment


def workflow_job(text: str, name: str) -> str:
    match = re.search(
        rf"^  {re.escape(name)}:\n(.*?)(?=^  [A-Za-z0-9_-]+:\n|\Z)",
        text,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert match is not None, f"no workflow job named {name}"
    return match.group(0)


def run_spec(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Execute the PyInstaller spec with a recording stub and return the recorded calls."""
    ffmpeg_dir = tmp_path / "ffmpeg-bin"
    ffmpeg_dir.mkdir()
    (ffmpeg_dir / "ffmpeg").write_bytes(b"binary")
    (ffmpeg_dir / "ffprobe").write_bytes(b"binary")
    monkeypatch.setenv("SUBSMITH_FFMPEG_DIR", str(ffmpeg_dir))
    calls: dict[str, list[tuple[tuple[Any, ...], dict[str, Any]]]] = {}

    def record(name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        calls.setdefault(name, []).append((args, kwargs))

    def analysis(*args: Any, **kwargs: Any) -> SimpleNamespace:
        record("Analysis", args, kwargs)
        scripts = args[0] if args else kwargs.get("scripts", [])
        return SimpleNamespace(
            pure=[],
            scripts=scripts,
            binaries=kwargs.get("binaries", []),
            datas=kwargs.get("datas", []),
        )

    def pyz(*args: Any, **kwargs: Any) -> SimpleNamespace:
        record("PYZ", args, kwargs)
        return SimpleNamespace()

    def exe(*args: Any, **kwargs: Any) -> SimpleNamespace:
        record("EXE", args, kwargs)
        return SimpleNamespace()

    def collect(*args: Any, **kwargs: Any) -> SimpleNamespace:
        record("COLLECT", args, kwargs)
        return SimpleNamespace()

    runpy.run_path(
        str(ROOT / "packaging" / "subsmith.spec"),
        init_globals={
            "SPECPATH": str(ROOT / "packaging"),
            "Analysis": analysis,
            "PYZ": pyz,
            "EXE": exe,
            "COLLECT": collect,
        },
    )
    return calls


def call_kwargs(calls: dict[str, Any], name: str) -> dict[str, Any]:
    _args, kwargs = calls[name][-1]
    return dict(kwargs)


def verify_module() -> dict[str, Any]:
    path = ROOT / "packaging" / "verify_ffmpeg.py"
    spec = importlib.util.spec_from_file_location("verify_ffmpeg_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {
        "verify_bundle": module.verify_bundle,
        "FfmpegViolation": module.FfmpegViolation,
    }


def stages(text: str) -> list[tuple[str, list[str]]]:
    """Every Dockerfile stage as (name, lines), header comments before the first FROM out."""
    found: list[tuple[str, list[str]]] = []
    name: str | None = None
    lines: list[str] = []
    for raw in text.splitlines():
        line = raw.rstrip()
        if line.startswith("FROM "):
            if name is not None:
                found.append((name, lines))
            match = re.search(r"\bAS\s+(\S+)", line)
            name = match.group(1) if match is not None else line
            lines = [line]
        elif name is not None:
            lines.append(line)
    if name is not None:
        found.append((name, lines))
    return found


def stage_lines(text: str, name: str) -> list[str]:
    for stage_name, lines in stages(text):
        if stage_name == name:
            return lines
    raise AssertionError(f"no stage named {name}")


def entrypoint(text: str) -> list[str]:
    matches = re.findall(r"^ENTRYPOINT\s+(\[.*\])$", text, flags=re.MULTILINE)
    assert len(matches) == 1, f"expected one ENTRYPOINT, found {matches}"
    parsed: Any = json.loads(matches[0])
    assert isinstance(parsed, list)
    return [str(item) for item in parsed]


def default_command(text: str) -> list[str]:
    matches = re.findall(r"^CMD\s+(\[.*\])$", text, flags=re.MULTILINE)
    assert len(matches) == 1, f"expected one CMD, found {matches}"
    parsed: Any = json.loads(matches[0])
    assert isinstance(parsed, list)
    return [str(item) for item in parsed]


def bundle_layout(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Load packaging/bundle_layout.py so the spec and builder can be checked against it."""
    monkeypatch.syspath_prepend(str(ROOT / "packaging"))
    path = ROOT / "packaging" / "bundle_layout.py"
    spec = importlib.util.spec_from_file_location("bundle_layout_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Load packaging/build.py with its sibling verify_ffmpeg import resolvable."""
    monkeypatch.syspath_prepend(str(ROOT / "packaging"))
    path = ROOT / "packaging" / "build.py"
    spec = importlib.util.spec_from_file_location("build_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def runtime_import_targets() -> dict[str, set[str]]:
    """Every literal runtime-import target under `src/subsmith`, with the files naming it."""
    targets: dict[str, set[str]] = {}
    for path in sorted((ROOT / "src" / "subsmith").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            function = node.func
            dynamic = (
                isinstance(function, ast.Name) and function.id in {"import_module", "__import__"}
            ) or (
                isinstance(function, ast.Attribute)
                and function.attr == "import_module"
                and isinstance(function.value, ast.Name)
            )
            if not dynamic:
                continue
            argument: ast.expr | None = node.args[0] if node.args else None
            if argument is None:
                argument = next(
                    (keyword.value for keyword in node.keywords if keyword.arg == "name"),
                    None,
                )
            if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                targets.setdefault(argument.value, set()).add(str(path.relative_to(ROOT)))
    return targets


def static_import_names() -> set[str]:
    """Every module name a static import statement in `src/subsmith` can load."""
    names: set[str] = set()
    for path in sorted((ROOT / "src" / "subsmith").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names.add(node.module)
                names.update(
                    f"{node.module}.{alias.name}" for alias in node.names if alias.name != "*"
                )
    return names


def test_every_runtime_import_is_static_or_listed_as_a_hidden_import(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """PyInstaller follows static imports only, so a literal runtime import needs both."""
    calls = run_spec(monkeypatch, tmp_path)
    hidden = set(call_kwargs(calls, "Analysis")["hiddenimports"])
    imported = static_import_names()

    missing: dict[str, list[str]] = {}
    for target, files in runtime_import_targets().items():
        if target in hidden:
            continue
        if any(name == target or name.startswith(f"{target}.") for name in imported):
            continue
        missing[target] = sorted(files)

    assert missing == {}, (
        "runtime imports PyInstaller cannot see: make the import static at its boundary "
        "or add the module to hiddenimports in packaging/subsmith.spec"
    )


def archive_smoke_module(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Load packaging/archive_smoke.py so its path scrubbing can be exercised directly."""
    monkeypatch.syspath_prepend(str(ROOT / "packaging"))
    path = ROOT / "packaging" / "archive_smoke.py"
    spec = importlib.util.spec_from_file_location("archive_smoke_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_archive_smoke_removes_every_python_from_the_artifact_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = archive_smoke_module(monkeypatch)
    python_bin = tmp_path / "python-bin"
    python_bin.mkdir()
    (python_bin / "python3.14").write_text("", encoding="utf-8")
    other_bin = tmp_path / "other-bin"
    other_bin.mkdir()
    (other_bin / "ffmpeg").write_text("", encoding="utf-8")

    scrubbed = module.python_free_path(os.pathsep.join([str(python_bin), str(other_bin)]))

    assert scrubbed == str(other_bin)


def installed_faster_whisper_assets() -> Path:
    """The assets directory inside the installed faster-whisper package."""
    spec = importlib.util.find_spec("faster_whisper")
    assert spec is not None and spec.origin is not None
    return Path(spec.origin).resolve().parent / "assets"


def test_archive_smoke_fixture_segments_are_accepted_by_the_loader(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The packaged smoke resumes from saved segments, so its fixture has to load."""
    module = archive_smoke_module(monkeypatch)
    module.write_fixture(tmp_path)

    loaded = load_segments(tmp_path / "job")

    assert loaded is not None
    segments, disagreements, warning, dropped = loaded
    assert [segment.text for segment in segments] == [module.SEGMENT_TEXT]
    assert (disagreements, warning, dropped) == ((), "", ())


def test_desktop_archive_bundles_the_faster_whisper_voice_activity_asset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A fresh packaged run loads Silero VAD from the bundle, so the asset ships."""
    calls = run_spec(monkeypatch, tmp_path)

    datas = call_kwargs(calls, "Analysis")["datas"]
    assets = installed_faster_whisper_assets()

    bundled = [entry for entry in datas if entry[1].startswith("faster_whisper")]
    assert bundled == [(str(assets), "faster_whisper/assets")]
    assert (assets / "silero_vad_v6.onnx").is_file()


@pytest.mark.slow
def test_desktop_archive_runs_the_extracted_binary_with_no_python_installed() -> None:
    """Build the host archive, extract it and run it with Python scrubbed from PATH."""
    if importlib.util.find_spec("PyInstaller") is None:
        pytest.skip("building the desktop archive needs PyInstaller")
    completed = subprocess.run(
        [sys.executable, str(ROOT / "packaging" / "archive_smoke.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, f"{completed.stdout}\n{completed.stderr}"
    assert "archive_smoke: pass" in completed.stdout


@pytest.mark.slow
def test_nix_build_produces_a_binary_that_starts_and_reports_its_version(
    tmp_path: Path,
) -> None:
    """Run `nix build` on the flake, then start its binary from outside the source tree."""
    nix = shutil.which("nix")
    if nix is None:
        pytest.skip("nix is not installed")
    assert nix is not None
    built = subprocess.run(
        [nix, "build", "--no-link", "--print-out-paths", ".#default"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert built.returncode == 0, f"{built.stdout}\n{built.stderr}"
    outputs = [line for line in built.stdout.splitlines() if line.strip()]
    assert outputs, built.stdout
    binary = Path(outputs[-1]) / "bin" / "subsmith-cli"
    assert binary.is_file()
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    version = subprocess.run(
        [str(binary), "--version"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert version.returncode == 0, version.stderr
    assert version.stdout.strip() == f"subsmith-cli {__version__}"


def test_ci_builds_and_smokes_the_desktop_archive_on_both_platforms() -> None:
    workflow = (ROOT / ".github" / "workflows" / "check.yml").read_text(encoding="utf-8")
    lines = workflow.splitlines()
    start = lines.index("  desktop-archive:")
    block: list[str] = []
    for line in lines[start + 1 :]:
        if line.strip() and not line.startswith("    "):
            break
        block.append(line)
    job = "\n".join(block)

    assert "ubuntu-latest" in job
    assert "windows-latest" in job
    assert "pyinstaller" in job.lower()
    assert "PYTEST_DISABLE_PLUGIN_AUTOLOAD" in job
    assert "test_desktop_archive_runs_the_extracted_binary_with_no_python_installed" in job
    assert (ROOT / "packaging" / "archive_smoke.py").is_file()


def test_desktop_archive_is_onedir_and_bundles_ffmpeg_without_qt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = run_spec(monkeypatch, tmp_path)

    analysis = call_kwargs(calls, "Analysis")
    args, analysis_args = calls["Analysis"][-1]
    assert Path(args[0][0]) == ROOT / "packaging" / "entry.py"
    assert str(ROOT / "src") in analysis["pathex"]
    assert analysis["datas"][0] == (str(ROOT / "models.lock"), "subsmith")
    binary_names = sorted(Path(source).name for source, _ in analysis["binaries"])
    assert binary_names == ["ffmpeg", "ffprobe"]
    excludes = set(analysis["excludes"])
    assert {"PySide6", "shiboken6", "PyQt5", "PyQt6", "tkinter"} <= excludes

    exe = call_kwargs(calls, "EXE")
    assert exe["exclude_binaries"] is True
    assert exe["name"] == "subsmith-cli"
    layout = bundle_layout(monkeypatch)
    assert layout.CONTENTS_DIRECTORY == "_internal"
    assert exe["contents_directory"] == layout.CONTENTS_DIRECTORY

    collect = call_kwargs(calls, "COLLECT")
    assert collect["name"] == "subsmith-cli"
    assert Path(analysis_args["pathex"][0]).is_dir()


def test_packaged_cli_answers_version_and_accepts_the_file_settings_init_writes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "app"

    code, out, err = invoke(["--version"], capsys)
    assert code == 0, err
    assert err == ""
    assert out.strip() == f"subsmith-cli {__version__}"

    code, out, err = invoke(["--home", str(home), "--version"], capsys)
    assert code == 0, err
    assert out.strip() == f"subsmith-cli {__version__}"

    code, _, err = invoke(["--home", str(home), "settings", "init"], capsys)
    assert code == 0, err
    assert (home / "config" / "settings.toml").is_file()
    code, out, err = invoke(["--home", str(home), "settings", "check"], capsys)
    assert code == 0, err
    assert out.strip() == f"{home / 'config' / 'settings.toml'}: ok"


def test_ffmpeg_build_flags_disable_gpl_and_x264_x265() -> None:
    text = (ROOT / "packaging" / "ffmpeg.sh").read_text(encoding="utf-8")
    flags = set(re.findall(r"--[a-z0-9-]+", text))
    required = {
        "--disable-gpl",
        "--disable-version3",
        "--disable-nonfree",
        "--disable-libx264",
        "--disable-libx265",
    }
    assert required <= flags
    forbidden = {"--enable-gpl", "--enable-nonfree", "--enable-libx264", "--enable-libx265"}
    assert flags.isdisjoint(forbidden)


@pytest.mark.parametrize(
    ("configuration", "library", "message"),
    [
        ("configuration: --disable-gpl --disable-libx264 --disable-libx265", None, ""),
        ("configuration: --disable-gpl --enable-libx264", None, "libx264"),
        ("configuration: --disable-gpl --enable-libx265", None, "libx265"),
        ("configuration: --enable-gpl --disable-libx264", None, "--enable-gpl"),
        ("configuration: --disable-gpl --disable-libx264", "libx264.so.164", "libx264"),
    ],
)
def test_ffmpeg_bundle_verifier_rejects_gpl_flags_and_gpl_only_libraries(
    tmp_path: Path,
    configuration: str,
    library: str | None,
    message: str,
) -> None:
    module = verify_module()
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    ffmpeg = bundle / "ffmpeg"
    ffmpeg.write_bytes(b"fake")
    if library is not None:
        (bundle / library).write_bytes(b"gpl")

    if message:
        with pytest.raises(module["FfmpegViolation"], match=re.escape(message)):
            module["verify_bundle"](bundle, ffmpeg, configuration=configuration)
    else:
        module["verify_bundle"](bundle, ffmpeg, configuration=configuration)


PYAV_WHEEL_CODECS = ("libx264-3d1f6fe9.so.165", "libx265-8033038c.so.217")
PYAV_WINDOWS_WHEEL_CODECS = (
    "libx264-165-fa4704cd96c1cfad651b35f85fcc2ee4.dll",
    "libx265-02d87303439643618a5478d59627aaf7.dll",
)
CLEAN_CONFIGURATION = (
    "configuration: --disable-gpl --disable-version3 --disable-nonfree"
    " --disable-libx264 --disable-libx265"
)


def test_ffmpeg_bundle_verifier_accepts_only_the_pyav_wheels_two_codec_files(
    tmp_path: Path,
) -> None:
    """PyAV's wheel bundles libx264 and libx265; those exact files and their links pass."""
    module = verify_module()
    bundle = tmp_path / "bundle"
    internal = bundle / "_internal"
    wheel_libs = internal / "av.libs"
    wheel_libs.mkdir(parents=True)
    ffmpeg = internal / "ffmpeg"
    ffmpeg.write_bytes(b"fake")
    (wheel_libs / PYAV_WHEEL_CODECS[0]).write_bytes(b"x264 wheel")
    (wheel_libs / PYAV_WHEEL_CODECS[1]).write_bytes(b"x265 wheel")
    # PyInstaller picks the wheel's av.libs directory and links the two codecs beside it.
    os.link(wheel_libs / PYAV_WHEEL_CODECS[0], internal / PYAV_WHEEL_CODECS[0])
    (internal / PYAV_WHEEL_CODECS[1]).write_bytes(b"x265 wheel")

    exempted = module["verify_bundle"](bundle, ffmpeg, configuration=CLEAN_CONFIGURATION)

    assert exempted == PYAV_WHEEL_CODECS


def test_ffmpeg_bundle_verifier_accepts_the_windows_pyav_wheels_two_codec_files(
    tmp_path: Path,
) -> None:
    """The Windows av wheel keeps its two GPL-only DLLs in av.libs under hashed names."""
    module = verify_module()
    bundle = tmp_path / "bundle"
    internal = bundle / "_internal"
    wheel_libs = internal / "av.libs"
    wheel_libs.mkdir(parents=True)
    ffmpeg = internal / "ffmpeg.exe"
    ffmpeg.write_bytes(b"fake")
    for name in PYAV_WINDOWS_WHEEL_CODECS:
        (wheel_libs / name).write_bytes(b"wheel codec")

    exempted = module["verify_bundle"](bundle, ffmpeg, configuration=CLEAN_CONFIGURATION)

    assert exempted == PYAV_WINDOWS_WHEEL_CODECS


@pytest.mark.parametrize(
    ("directory", "library"),
    [
        ("av.libs", "libx264-deadbeef.so.165"),
        ("av.libs", "libx265-01234567.so.217"),
        ("av.libs", "libxvid-12345678.so.1"),
        ("av.libs", "libx264.so.164"),
        ("av.libs", "libx264-165-deadbeef.dll"),
        ("", "libx264-3d1f6fe9.so.165"),
    ],
)
def test_ffmpeg_bundle_verifier_rejects_gpl_libraries_outside_the_pinned_pyav_files(
    tmp_path: Path, directory: str, library: str
) -> None:
    """Only the pinned PyAV files are exempt; other GPL-only names fail, hashed or not."""
    module = verify_module()
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    ffmpeg = bundle / "ffmpeg"
    ffmpeg.write_bytes(b"fake")
    target = bundle / directory / library if directory else bundle / library
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"gpl")

    with pytest.raises(module["FfmpegViolation"], match=re.escape(library)):
        module["verify_bundle"](bundle, ffmpeg, configuration=CLEAN_CONFIGURATION)


def test_ffmpeg_bundle_verifier_rejects_a_pinned_codec_name_that_is_not_the_wheels_file(
    tmp_path: Path,
) -> None:
    """A same-named file beside av.libs is exempt only when it matches the wheel's copy."""
    module = verify_module()
    bundle = tmp_path / "bundle"
    internal = bundle / "_internal"
    wheel_libs = internal / "av.libs"
    wheel_libs.mkdir(parents=True)
    ffmpeg = internal / "ffmpeg"
    ffmpeg.write_bytes(b"fake")
    (wheel_libs / PYAV_WHEEL_CODECS[0]).write_bytes(b"x264 wheel")
    (internal / PYAV_WHEEL_CODECS[0]).write_bytes(b"a GPL ffmpeg build")

    with pytest.raises(module["FfmpegViolation"], match=re.escape(PYAV_WHEEL_CODECS[0])):
        module["verify_bundle"](bundle, ffmpeg, configuration=CLEAN_CONFIGURATION)


def test_ffmpeg_bundle_verifier_reports_a_binary_that_cannot_report_its_build(
    tmp_path: Path,
) -> None:
    module = verify_module()
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    ffmpeg = bundle / "ffmpeg"
    ffmpeg.write_bytes(b"fake")

    def failing(argv: Sequence[str]) -> tuple[int, str, str]:
        assert Path(argv[0]) == ffmpeg
        return 1, "", "not an executable"

    with pytest.raises(module["FfmpegViolation"], match="exited 1"):
        module["verify_bundle"](bundle, ffmpeg, runner=failing)


def test_nix_flake_dependencies_match_pyproject_and_pin_av_below_19() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    flake = (ROOT / "flake.nix").read_text(encoding="utf-8")

    # The version is dynamic and hatchling reads the package literal; a static version key
    # in pyproject would make the wheel metadata disagree with `subsmith-cli --version`.
    assert "version" not in project
    assert project["dynamic"] == ["version"]
    assert pyproject["tool"]["hatch"]["version"]["path"] == "src/subsmith/__init__.py"

    assert "python.pkgs.buildPythonApplication" in flake
    assert "pyproject = true;" in flake
    assert "src = ./.;" in flake
    assert "build-system = [ python.pkgs.hatchling ];" in flake
    assert "wrapProgram $out/bin/subsmith-cli" in flake
    assert "pkgs.ffmpeg" in flake
    assert "default = subsmith;" in flake
    assert "packages = forAllSystems packageFor;" in flake
    assert "PyQt" not in flake

    # The derivation takes its version from the package file, not a literal restated here.
    assert "builtins.readFile ./src/subsmith/__init__.py" in flake
    assert 'builtins.match ".*__version__ = ' in flake
    derivation = flake.split("buildPythonApplication", 1)[1].split("postInstall", 1)[0]
    assert 'version = "' not in derivation
    assert "version = projectVersion;" in derivation

    declared = {
        re.split(r"[<>=!~ ]", dependency.strip())[0].lower()
        for dependency in pyproject["project"]["dependencies"]
    }
    block = re.search(r"dependencies = \[(.*?)\];", flake, re.DOTALL)
    assert block is not None
    flake_dependencies = {token.rsplit(".", 1)[-1] for token in block.group(1).split()}
    assert declared <= flake_dependencies, sorted(declared - flake_dependencies)

    av_override = re.search(
        r"av = python\.pkgs\.av\.overridePythonAttrs \(.*?version = \"(\d+)\.", flake, re.DOTALL
    )
    assert av_override is not None
    assert int(av_override.group(1)) < 19


def test_wheel_metadata_version_follows_the_package_literal(tmp_path: Path) -> None:
    """Build a wheel from a tree whose package literal differs; METADATA must match it."""
    tree = tmp_path / "tree"
    (tree / "src").mkdir(parents=True)
    shutil.copy2(ROOT / "pyproject.toml", tree / "pyproject.toml")
    shutil.copy2(ROOT / "README.md", tree / "README.md")
    shutil.copy2(ROOT / "models.lock", tree / "models.lock")
    shutil.copytree(ROOT / "src" / "subsmith", tree / "src" / "subsmith")
    init = tree / "src" / "subsmith" / "__init__.py"
    literal = f'__version__ = "{__version__}"'
    text = init.read_text(encoding="utf-8")
    assert literal in text, "the package literal must be an assignment the backend can read"
    probe = "9.9.9"
    init.write_text(text.replace(literal, f'__version__ = "{probe}"', 1), encoding="utf-8")

    dist = tmp_path / "dist"
    completed = subprocess.run(
        [sys.executable, "-m", "hatchling", "build", "-t", "wheel", "-d", str(dist)],
        cwd=tree,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, f"{completed.stdout}\n{completed.stderr}"
    wheels = list(dist.glob("*.whl"))
    assert len(wheels) == 1, completed.stdout

    with zipfile.ZipFile(wheels[0]) as wheel:
        names = [name for name in wheel.namelist() if name.endswith(".dist-info/METADATA")]
        assert len(names) == 1, names
        metadata = wheel.read(names[0]).decode("utf-8")
    versions = [line for line in metadata.splitlines() if line.startswith("Version: ")]
    assert versions == [f"Version: {probe}"], metadata


def test_nix_flake_exports_a_nixos_module_that_installs_the_package() -> None:
    flake = (ROOT / "flake.nix").read_text(encoding="utf-8")

    assert "nixosModules.default = { config, lib, pkgs, ... }:" in flake
    assert "options.programs.subsmith = {" in flake
    assert "lib.mkEnableOption" in flake
    assert "default = self.packages.${system}.default;" in flake
    assert "environment.systemPackages = [ config.programs.subsmith.package ];" in flake


def test_both_images_share_one_base_stage_and_differ_only_by_cuda_libraries() -> None:
    cpu_text = (ROOT / "Dockerfile.cpu").read_text(encoding="utf-8")
    cuda_text = (ROOT / "Dockerfile.cuda").read_text(encoding="utf-8")

    assert [name for name, _ in stages(cpu_text)] == ["base", "final"]
    assert [name for name, _ in stages(cuda_text)] == ["base", "final"]
    assert stage_lines(cpu_text, "base") == stage_lines(cuda_text, "base")
    assert "nvidia-cublas" not in cpu_text
    assert "nvidia-cudnn" not in cpu_text
    assert "nvidia-cublas-cu12" in cuda_text
    assert "nvidia-cudnn-cu12" in cuda_text

    def without_cuda(lines: list[str]) -> list[str]:
        return [
            line for line in lines if "nvidia-cublas" not in line and "nvidia-cudnn" not in line
        ]

    assert without_cuda(stage_lines(cpu_text, "final")) == without_cuda(
        stage_lines(cuda_text, "final")
    )


@pytest.mark.parametrize("dockerfile", DOCKERFILES)
def test_each_image_entrypoint_answers_version_and_accepts_settings_init_file(
    dockerfile: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = (ROOT / dockerfile).read_text(encoding="utf-8")
    entry = entrypoint(text)
    assert entry == ["subsmith-cli", "--home", "/app"]

    home = tmp_path / dockerfile.replace(".", "-")
    prefix = [str(home) if item == "/app" else item for item in entry[1:]]
    code, out, err = invoke([*prefix, "--version"], capsys)
    assert code == 0, err
    assert out.strip() == f"subsmith-cli {__version__}"

    code, _, err = invoke([*prefix, "settings", "init"], capsys)
    assert code == 0, err
    code, out, err = invoke([*prefix, "settings", "check"], capsys)
    assert code == 0, err
    assert out.strip() == f"{home / 'config' / 'settings.toml'}: ok"


@pytest.mark.parametrize("dockerfile", DOCKERFILES)
def test_each_image_default_command_is_a_verb_the_cli_implements(
    dockerfile: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = (ROOT / dockerfile).read_text(encoding="utf-8")
    entry = entrypoint(text)
    command = default_command(text)
    assert command == ["watch"]

    home = tmp_path / dockerfile.replace(".", "-")
    media = tmp_path / f"{home.name}-media"
    media.mkdir()
    prefix = [str(home) if item == "/app" else item for item in entry[1:]]
    init_code, _, init_err = invoke([*prefix, "settings", "init"], capsys)
    assert init_code == 0, init_err
    code, out, err = invoke([*prefix, *command, "--once", str(media)], capsys)

    assert code == 0, err
    assert out.strip()
    assert err == ""


def test_ci_builds_both_images_and_runs_the_image_smoke_script() -> None:
    workflow = (ROOT / ".github" / "workflows" / "check.yml").read_text(encoding="utf-8")

    assert "\n  images:\n" in workflow
    assert "packaging/image_smoke.sh" in workflow


@pytest.mark.parametrize("dockerfile", DOCKERFILES)
def test_image_sets_no_xdg_variable_and_writes_only_the_app_layout(
    dockerfile: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text = (ROOT / dockerfile).read_text(encoding="utf-8")

    assert "XDG_" not in text
    assert entrypoint(text) == ["subsmith-cli", "--home", "/app"]
    assert "RUN chmod -R a-w /opt/app" in text
    assert "PYTHONDONTWRITEBYTECODE=1" in text
    created: set[str] = set()
    for line in text.splitlines():
        if "install -d" in line or "mkdir" in line:
            created.update(re.findall(r"/app/\S*", line))
    assert created == {"/app/config", "/app/data", "/app/state"}

    home = tmp_path / dockerfile.replace(".", "-")
    code, _, err = invoke(["--home", str(home), "settings", "init"], capsys)
    assert code == 0, err
    written = {path.relative_to(home).parts[0] for path in home.rglob("*") if path.exists()}
    assert written == {"config", "data", "state"}


def test_archive_names_follow_the_release_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    module = build_module(monkeypatch)

    assert module.WINDOWS_ARCHIVE == "subsmith-windows-x64.zip"
    assert module.LINUX_ARCHIVE == "subsmith-linux-x64.tar.gz"
    assert module.archive_name("windows") == "subsmith-windows-x64.zip"
    assert module.archive_name("linux") == "subsmith-linux-x64.tar.gz"
    with pytest.raises(ValueError, match="unsupported platform"):
        module.archive_name("darwin")


def test_build_verifies_the_bundle_and_writes_the_linux_archive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = build_module(monkeypatch)
    dist = tmp_path / "dist"
    verified: list[tuple[Path, Path]] = []

    def fake_run(command: list[str], **kwargs: Any) -> None:
        assert "--distpath" in command
        bundle = dist / "subsmith-cli"
        contents = bundle / "_internal"
        contents.mkdir(parents=True)
        (contents / "ffmpeg").write_bytes(b"ffmpeg")
        (bundle / "subsmith-cli").write_bytes(b"exe")

    def record_verify(bundle: Path, ffmpeg: Path) -> None:
        verified.append((bundle, ffmpeg))

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    monkeypatch.setattr(module, "verify_bundle", record_verify)
    monkeypatch.setattr(module.sys, "platform", "linux")

    archive = module.build(dist)

    assert verified == [(dist / "subsmith-cli", dist / "subsmith-cli" / "_internal" / "ffmpeg")]
    assert archive == dist / "subsmith-linux-x64.tar.gz"
    assert archive.is_file()


def test_build_writes_the_windows_archive_when_running_on_windows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = build_module(monkeypatch)
    dist = tmp_path / "dist"
    verified: list[tuple[Path, Path]] = []

    def fake_run(command: list[str], **kwargs: Any) -> None:
        bundle = dist / "subsmith-cli"
        contents = bundle / "_internal"
        contents.mkdir(parents=True)
        (contents / "ffmpeg.exe").write_bytes(b"ffmpeg")
        (bundle / "subsmith-cli.exe").write_bytes(b"exe")

    def record_verify(bundle: Path, ffmpeg: Path) -> None:
        verified.append((bundle, ffmpeg))

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    monkeypatch.setattr(module, "verify_bundle", record_verify)
    monkeypatch.setattr(module.sys, "platform", "win32")

    archive = module.build(dist)

    assert verified == [(dist / "subsmith-cli", dist / "subsmith-cli" / "_internal" / "ffmpeg.exe")]
    assert archive == dist / "subsmith-windows-x64.zip"
    assert archive.is_file()


def test_build_leaves_no_archive_when_the_bundle_verifier_refuses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = build_module(monkeypatch)
    dist = tmp_path / "dist"

    def fake_run(command: list[str], **kwargs: Any) -> None:
        bundle = dist / "subsmith-cli"
        contents = bundle / "_internal"
        contents.mkdir(parents=True)
        (contents / "ffmpeg").write_bytes(b"ffmpeg")

    def refuse(bundle: Path, ffmpeg: Path) -> None:
        raise module.FfmpegViolation("bundled ffmpeg was built with --enable-gpl")

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    monkeypatch.setattr(module, "verify_bundle", refuse)
    monkeypatch.setattr(module.sys, "platform", "linux")

    with pytest.raises(module.FfmpegViolation, match="--enable-gpl"):
        module.build(dist)

    assert list(dist.glob("subsmith-linux-x64.*")) == []


def test_build_refuses_an_unsupported_platform_before_running_pyinstaller(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = build_module(monkeypatch)
    dist = tmp_path / "dist"

    def unexpected_run(command: list[str], **kwargs: Any) -> None:
        raise AssertionError("PyInstaller must not run on an unsupported platform")

    monkeypatch.setattr(module.subprocess, "run", unexpected_run)
    monkeypatch.setattr(module.sys, "platform", "darwin")

    with pytest.raises(ValueError, match="unsupported platform 'darwin'"):
        module.build(dist)

    assert list(dist.glob("subsmith-*")) == []


def test_main_returns_2_on_bad_usage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    module = build_module(monkeypatch)

    assert module.main(["--dist"]) == 2
    assert module.main(["build"]) == 2
    assert module.main(["--dist", str(tmp_path), "extra"]) == 2


def test_main_returns_1_when_the_build_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = build_module(monkeypatch)

    def refuse(dist: Path) -> Path:
        raise module.FfmpegViolation("bundled ffmpeg was built with --enable-gpl")

    monkeypatch.setattr(module, "build", refuse)

    assert module.main(["--dist", str(tmp_path / "dist")]) == 1


def test_main_returns_2_on_an_unsupported_platform(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = build_module(monkeypatch)

    def refuse_platform(dist: Path) -> Path:
        raise ValueError("unsupported platform 'darwin'; expected 'windows' or 'linux'")

    monkeypatch.setattr(module, "build", refuse_platform)

    code = module.main(["--dist", str(tmp_path / "dist")])
    err = capsys.readouterr().err
    assert code == 2
    assert "unsupported platform 'darwin'" in err
    assert "usage: build.py [--dist <dir>]" in err


def test_main_returns_1_when_the_bundled_binary_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = build_module(monkeypatch)

    def missing_binary(dist: Path) -> Path:
        raise FileNotFoundError(2, "No such file or directory", str(tmp_path / "ffmpeg"))

    monkeypatch.setattr(module, "build", missing_binary)

    code = module.main(["--dist", str(tmp_path / "dist")])
    err = capsys.readouterr().err
    assert code == 1
    lines = err.strip().splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("packaging.build: ")


# --- release CI, both runners, entrypoint, healthcheck and read-only media ---------------


def test_ci_builds_both_archives_from_a_tag_and_attaches_them_to_the_release() -> None:
    check_workflow = (ROOT / ".github" / "workflows" / "check.yml").read_text(encoding="utf-8")
    assert "\n  workflow_call:\n" in check_workflow

    assert (ROOT / ".github" / "workflows" / "release.yml").is_file()
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")

    assert "\n  push:\n    branches: [main]" in workflow
    assert "scripts/release.py --tag-release" in workflow
    assert "uses: ./.github/workflows/check.yml" in workflow
    assert "packaging/build.py" in workflow
    assert "ubuntu-latest" in workflow
    assert "windows-latest" in workflow
    assert "gh release create" in workflow
    assert "subsmith-windows-x64.zip" in workflow
    assert "subsmith-linux-x64.tar.gz" in workflow
    assert "contents: write" in workflow
    assert "packages: write" in workflow
    assert "secrets." not in workflow
    assert "environment:" not in workflow

    publish = workflow_job(workflow, "publish")
    assert (
        "uses: actions/checkout@v4" in publish or "GH_REPO: ${{ github.repository }}" in publish
    ), "the publish job needs a checkout or GH_REPO so gh can find the repository"


def test_release_archive_jobs_install_nasm_unless_x86asm_is_disabled() -> None:
    """FFmpeg configure dies without an assembler, so both archive jobs must install one."""
    script = (ROOT / "packaging" / "ffmpeg.sh").read_text(encoding="utf-8")
    if "--disable-x86asm" in script:
        return
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    steps = re.split(r"(?m)^      - ", workflow_job(workflow, "archives"))[1:]
    linux_build = next(
        index
        for index, step in enumerate(steps)
        if "packaging/ffmpeg.sh" in step and "runner.os == 'Linux'" in step
    )
    assert any(
        "runner.os == 'Linux'" in step and re.search(r"apt-get install\b.*\bnasm\b", step)
        for step in steps[:linux_build]
    ), "the Linux archive job must install nasm before building ffmpeg"
    windows_build = next(
        index
        for index, step in enumerate(steps)
        if "packaging/ffmpeg.sh" in step and "runner.os == 'Windows'" in step
    )
    msys = next(index for index, step in enumerate(steps) if "msys2/setup-msys2" in step)
    assert msys < windows_build
    assert re.search(r"^\s+install:.*\bmingw-w64-x86_64-nasm\b", steps[msys], flags=re.MULTILINE), (
        "the Windows archive job's MSYS2 packages must include nasm"
    )


def test_ci_runs_make_check_on_both_runners_and_gates_the_build_jobs() -> None:
    workflow = (ROOT / ".github" / "workflows" / "check.yml").read_text(encoding="utf-8")

    check = workflow_job(workflow, "check")
    assert "os: [ubuntu-latest, windows-latest]" in check
    assert "runs-on: ${{ matrix.os }}" in check
    assert "make check" in check
    assert "shell: bash" in check

    assert "needs: check" in workflow_job(workflow, "images")
    assert "needs: check" in workflow_job(workflow, "desktop-archive")


def _stub_whisper_model() -> Any:
    class GreenModel:
        def transcribe(self, audio: str, **options: Any) -> tuple[Any, Any]:
            raw = SimpleNamespace(
                start=0.0,
                end=1.0,
                text=" hello",
                words=[SimpleNamespace(word=" hello", start=0.0, end=1.0)],
            )
            return iter([raw]), SimpleNamespace(duration=1.0, language="en")

    return GreenModel()


def test_a_machine_without_cuda_runtime_warns_once_runs_on_cpu_and_records_it_in_qa(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    real = subsmith.cli.run.FasterWhisperTranscriber

    def build(model: str, *, device: str = "auto") -> Any:
        return real(
            model,
            device=device,
            model_factory=lambda *args, **kwargs: _stub_whisper_model(),
        )

    monkeypatch.setattr(subsmith.cli.run, "FasterWhisperTranscriber", build)
    monkeypatch.setattr(transcribe_module, "cuda_device_count", lambda: 0)
    video = write_video(tmp_path)
    home = write_home(tmp_path)

    code, _out, err = run_cli(home, ["run", str(video), "--source", "ko"], capsys)

    assert code == 0, err
    assert err.strip() == "subsmith-cli: warning: no usable CUDA runtime; transcribing on the CPU"
    assert err.count("no usable CUDA runtime") == 1
    reports = sorted((tmp_path / "jobs").rglob("qa.json"))
    assert len(reports) == 1
    qa = json.loads(reports[0].read_text(encoding="utf-8"))
    assert qa["device"] == "cpu"


def test_a_multi_video_run_on_cpu_fallback_warns_once_and_records_cpu_for_each(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    real = subsmith.cli.run.FasterWhisperTranscriber

    def build(model: str, *, device: str = "auto") -> Any:
        return real(
            model,
            device=device,
            model_factory=lambda *args, **kwargs: _stub_whisper_model(),
        )

    monkeypatch.setattr(subsmith.cli.run, "FasterWhisperTranscriber", build)
    monkeypatch.setattr(transcribe_module, "cuda_device_count", lambda: 0)
    first = write_video(tmp_path, "first.mkv")
    second = write_video(tmp_path, "second.mkv")
    home = write_home(tmp_path)

    code, _out, err = run_cli(home, ["run", str(first), str(second), "--source", "ko"], capsys)

    assert code == 0, err
    assert err.splitlines() == [
        "subsmith-cli: warning: no usable CUDA runtime; transcribing on the CPU"
    ]
    reports = sorted((tmp_path / "jobs").rglob("qa.json"))
    assert len(reports) == 2
    devices = [json.loads(path.read_text(encoding="utf-8"))["device"] for path in reports]
    assert devices == ["cpu", "cpu"]


def test_the_container_entrypoint_is_the_watch_loop_which_exits_zero_on_sigterm_when_idle(
    tmp_path: Path,
) -> None:
    if os.name == "nt":
        pytest.skip("POSIX signal delivery")

    for dockerfile in DOCKERFILES:
        text = (ROOT / dockerfile).read_text(encoding="utf-8")
        assert entrypoint(text) == ["subsmith-cli", "--home", "/app"]
        assert default_command(text) == ["watch"]

    media = tmp_path / "media"
    media.mkdir()
    home = write_home(tmp_path, include=media, events="auto")
    process = subprocess.Popen(
        [sys.executable, "-m", "subsmith.cli", "--home", str(home), "watch"],
        env=watch_environment(),
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        state_dir = home / "state" / "watch"
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if state_dir.is_dir() and list(state_dir.glob("*.json")):
                break
            if process.poll() is not None:
                break
            time.sleep(0.05)
        else:
            pytest.fail("watch did not reconcile before the deadline")
        if process.poll() is not None:
            out, err = process.communicate(timeout=2)
            pytest.fail(f"watch exited before SIGTERM with {process.returncode}: {err}")

        sent = time.monotonic()
        process.send_signal(signal.SIGTERM)
        try:
            code = process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            pytest.fail("watch did not exit within two seconds of SIGTERM")
        elapsed = time.monotonic() - sent
        out, err = process.communicate(timeout=2)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()

    assert code == 0, err
    assert elapsed < 2.0
    assert out.splitlines()[0].startswith("start ")
    assert list(media.iterdir()) == []


def test_the_container_healthcheck_is_status_which_is_zero_fresh_and_one_with_the_age_when_stale(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    commands: list[list[str]] = []
    for dockerfile in DOCKERFILES:
        text = (ROOT / dockerfile).read_text(encoding="utf-8")
        match = re.search(r"^HEALTHCHECK .* CMD (\[.*\])$", text, flags=re.MULTILINE)
        assert match is not None, f"{dockerfile} declares no exec-form HEALTHCHECK"
        parsed: Any = json.loads(match.group(1))
        assert isinstance(parsed, list)
        commands.append([str(item) for item in parsed])
    assert commands == [["subsmith-cli", "--home", "/app", "status"]] * len(DOCKERFILES)

    home = write_home(tmp_path)
    state_dir = home / "state" / "watch"
    state_dir.mkdir(parents=True)
    state_file = state_dir / "root.json"

    def write_state(last: datetime) -> None:
        state_file.write_text(
            json.dumps(
                {
                    "root": str(tmp_path / "media"),
                    "last_reconcile": last.isoformat(),
                    "files": {},
                }
            ),
            encoding="utf-8",
        )

    arguments = [str(home) if item == "/app" else item for item in commands[0][1:]]

    write_state(datetime.now(UTC))
    fresh = main(arguments)
    captured = capsys.readouterr()
    assert fresh == 0, captured.err

    write_state(datetime.now(UTC) - timedelta(seconds=1801))
    stale = main(arguments)
    captured = capsys.readouterr()
    assert stale == 1
    assert re.search(r"stale \(age \d+s exceeds 1800s\)", captured.out)
    assert re.search(r"last reconcile \d+s ago", captured.err)


def test_same_dir_output_lands_beside_the_video_and_read_only_media_fails_with_one_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = write_home(tmp_path)
    media = tmp_path / "media"
    media.mkdir()
    video = write_video(media)

    code, _, err = run_cli(
        home,
        ["run", str(video), "--source", "ko"],
        capsys,
        transcriber=FakeTranscriber(),
    )

    assert code == 0, err
    deliverable = media / "input.en.srt"
    assert deliverable.is_file()
    assert not (media / "Subs").exists()

    locked = tmp_path / "locked-media"
    locked.mkdir()
    locked_video = write_video(locked, "locked.mkv")
    real_mkstemp = atomic_module.tempfile.mkstemp

    def deny_read_only(*args: Any, **kwargs: Any) -> Any:
        directory = Path(kwargs.get("dir", "."))
        if directory.resolve() == locked.resolve():
            raise PermissionError(13, "Read-only file system", str(locked))
        return real_mkstemp(*args, **kwargs)

    if os.name == "nt":
        monkeypatch.setattr(atomic_module.tempfile, "mkstemp", deny_read_only)
    else:
        locked.chmod(0o555)
    try:
        code, _, err = run_cli(
            home,
            ["run", str(locked_video), "--source", "ko"],
            capsys,
            transcriber=FakeTranscriber(),
        )
    finally:
        if os.name != "nt":
            locked.chmod(0o755)

    assert code == 1
    lines = [line for line in err.splitlines() if line.strip()]
    assert len(lines) == 1
    assert str(locked / "locked.en.srt") in err
    assert "Traceback" not in err
    assert not (locked / "locked.en.srt").exists()


def test_the_image_code_is_not_writable_and_only_home_and_media_are_written(
    tmp_path: Path,
) -> None:
    for dockerfile in DOCKERFILES:
        text = (ROOT / dockerfile).read_text(encoding="utf-8")
        final = stage_lines(text, "final")
        assert "RUN chmod -R a-w /opt/app" in final
        marker = final.index("RUN chmod -R a-w /opt/app")
        assert "/opt/app" not in "\n".join(final[marker + 1 :])
        assert "WORKDIR /app" in final
        assert 'VOLUME ["/app"]' in final

    media = tmp_path / "media"
    media.mkdir()
    home = write_home(tmp_path, include=media)
    working = tmp_path / "read-only-cwd"
    working.mkdir()
    outside_home = tmp_path / "outside-home"
    environment = watch_environment()
    environment["HOME"] = str(outside_home)
    if os.name != "nt":
        working.chmod(0o555)
    completed = subprocess.run(
        [sys.executable, "-m", "subsmith.cli", "--home", str(home), "watch", "--once"],
        env=environment,
        cwd=working,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    try:
        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.splitlines()[0].startswith("start ")
        written = {path.relative_to(home).parts[0] for path in home.rglob("*") if path.is_file()}
        assert "state" in written
        assert written <= {"config", "data", "state"}
        assert list(media.iterdir()) == []
        assert list(working.iterdir()) == []
        assert not outside_home.exists()
    finally:
        if os.name != "nt":
            working.chmod(0o755)
