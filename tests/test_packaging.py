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
import subprocess
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from subsmith import __version__
from subsmith.cli import main

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILES = ("Dockerfile.cpu", "Dockerfile.cuda")


def invoke(arguments: Sequence[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(list(arguments))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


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
    assert analysis["datas"] == [(str(ROOT / "models.lock"), "subsmith")]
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
    project_version = pyproject["project"]["version"]
    flake = (ROOT / "flake.nix").read_text(encoding="utf-8")

    assert __version__ == project_version
    assert "python.pkgs.buildPythonApplication" in flake
    assert "pyproject = true;" in flake
    assert f'version = "{project_version}";' in flake
    assert "src = ./.;" in flake
    assert "build-system = [ python.pkgs.hatchling ];" in flake
    assert "wrapProgram $out/bin/subsmith-cli" in flake
    assert "pkgs.ffmpeg" in flake
    assert "default = subsmith;" in flake
    assert "packages = forAllSystems packageFor;" in flake
    assert "PyQt" not in flake

    declared = {
        re.split(r"[<>=!~ ]", dependency.strip())[0].lower()
        for dependency in pyproject["project"]["dependencies"]
    }
    block = re.search(r"dependencies = \[(.*?)\];", flake, re.DOTALL)
    assert block is not None
    flake_dependencies = {token.rsplit(".", 1)[-1] for token in block.group(1).split()}
    assert declared <= flake_dependencies, sorted(declared - flake_dependencies)

    av_override = re.search(
        r"av = python\.pkgs\.av\.overridePythonAttrs \(.*?version = \"(\d+)\.",
        flake,
        re.DOTALL,
    )
    assert av_override is not None
    assert int(av_override.group(1)) < 19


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

    home = tmp_path / dockerfile.replace(".", "-")
    prefix = [str(home) if item == "/app" else item for item in entry[1:]]
    code, out, err = invoke([*prefix, *command], capsys)

    assert code == 0, err
    assert out.strip()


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
