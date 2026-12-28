"""Packaging: the desktop archive, the Nix package and the two container images.

The archive is a PyInstaller onedir tree carrying a decode-only ffmpeg and both lock
files; the Nix flake installs the pinned release archive; both images build from one
base stage and carry no CUDA runtime, which a GPU run fetches on demand.
The CLI behaviour a packaged build promises (`--version`, `settings init` then `settings
check` under `--home`) is run for real; container runtime contracts are checked by the CI
image smoke script rather than by asserting Dockerfile text here.
"""

import importlib.util
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import time
import zipfile
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import subsmith.cli.run
import subsmith.cuda_runtime
from subsmith import __version__
from subsmith.cli import main
from subsmith.onscreen import OnscreenStage
from subsmith.pipeline import atomic as atomic_module
from subsmith.pipeline import transcribe as transcribe_module
from subsmith.pipeline.types import EngineName
from tests.fakes import (
    FakeLabeller,
    FakeMediaRunner,
    FakeNominator,
    FakeReviewer,
    FakeTranscriber,
    FakeTranslator,
)

ROOT = Path(__file__).resolve().parents[1]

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

[onscreen]
engine = "off"

[watch]
source_lang = "ko"
include = [{include}]
events = "{events}"
settle_s = 0
reconcile_interval_s = {interval}
"""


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
    kwargs.setdefault("labeller", FakeLabeller())
    kwargs.setdefault("reviewer", FakeReviewer())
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


def release_archive_module() -> Any:
    """Load scripts/update_release_archive.py without launching a subprocess."""
    path = ROOT / "scripts" / "update_release_archive.py"
    spec = importlib.util.spec_from_file_location("update_release_archive_under_test", path)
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


@pytest.mark.integration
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


def is_elf(path: Path) -> bool:
    """Whether the file starts with the ELF magic bytes."""
    with path.open("rb") as handle:
        return handle.read(4) == b"\x7fELF"


def elf_runpath(path: Path) -> list[str]:
    """The DT_RPATH and DT_RUNPATH entries of a little-endian 64-bit ELF file, in order."""
    data = path.read_bytes()
    if data[:6] != b"\x7fELF\x02\x01":
        raise ValueError(f"{path} is not a little-endian 64-bit ELF")
    (section_offset,) = struct.unpack_from("<Q", data, 0x28)
    entry_size, section_count, _strings_index = struct.unpack_from("<HHH", data, 0x3A)
    sections = [
        struct.unpack_from("<IIQQQQIIQQ", data, section_offset + index * entry_size)
        for index in range(section_count)
    ]
    runpaths: list[str] = []
    for _name, kind, _flags, _addr, offset, size, link, _info, _align, entsize in sections:
        if kind != 6:  # SHT_DYNAMIC
            continue
        string_offset, string_size = sections[link][4], sections[link][5]
        strings = data[string_offset : string_offset + string_size]
        for position in range(offset, offset + size, entsize or 16):
            tag, value = struct.unpack_from("<QQ", data, position)
            if tag in (15, 29):  # DT_RPATH, DT_RUNPATH
                end = strings.index(b"\0", value)
                runpaths.extend(strings[value:end].decode().split(":"))
    return runpaths


@pytest.mark.integration
def test_nix_build_produces_a_binary_that_starts_and_reports_its_version(
    tmp_path: Path,
) -> None:
    """Run `nix build` on the flake and start its binary from outside the source tree.

    The package is the locked release archive, not the working tree, so the printed
    version is a released semver rather than necessarily this tree's literal. The
    package's executables and shared libraries lead their RUNPATH with the NixOS driver
    directory, which is where the libcuda.so.1 CTranslate2 dlopen()s to detect a GPU lives.
    Every RUNPATH entry is non-empty, so the loader never searches the working directory.
    """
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
    env.pop("LD_LIBRARY_PATH", None)
    version = subprocess.run(
        [str(binary), "--version"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert version.returncode == 0, version.stderr
    assert re.fullmatch(r"subsmith-cli \d+\.\d+\.\d+", version.stdout.strip()), version.stdout
    libexec = Path(outputs[-1]) / "libexec" / "subsmith"
    internal = libexec / "_internal"
    libraries = list(internal.glob("libctranslate2*.so*"))
    assert libraries, "the archive bundles CTranslate2"
    pythons = list(internal.glob("libpython*.so*"))
    assert pythons, "the archive bundles the Python runtime"
    for elf in [libexec / "subsmith-cli", *libraries, *pythons]:
        runpath = elf_runpath(elf)
        assert runpath[0] == "/run/opengl-driver/lib", (elf.name, runpath)
        assert all(runpath), (elf.name, runpath)
    damaged: list[tuple[str, list[str]]] = []
    for elf in sorted(libexec.rglob("*")):
        if elf.is_symlink() or not elf.is_file() or not is_elf(elf):
            continue
        runpath = elf_runpath(elf)
        if not runpath or "" in runpath:
            damaged.append((str(elf.relative_to(libexec)), runpath))
    assert damaged == []
    # The dlopen()ed libpython NEEDs libm.so.6; a same-named file in the working
    # directory must not be searched, so a junk copy there changes nothing.
    poisoned = tmp_path / "poisoned-cwd"
    poisoned.mkdir()
    (poisoned / "libm.so.6").write_text("not a shared library", encoding="utf-8")
    poisoned_version = subprocess.run(
        [str(binary), "--version"],
        cwd=poisoned,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert poisoned_version.returncode == 0, poisoned_version.stderr
    assert poisoned_version.stdout == version.stdout


@pytest.mark.parametrize(
    ("configuration", "library", "message"),
    [
        (
            "configuration: --disable-gpl --disable-libx264 --disable-libx265 --enable-libdav1d",
            None,
            "",
        ),
        (
            "configuration: --disable-gpl --enable-libx264 --enable-libdav1d",
            None,
            "libx264",
        ),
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


def test_ffmpeg_bundle_verifier_refuses_a_build_without_the_software_av1_decoder(
    tmp_path: Path,
) -> None:
    """FFmpeg's in-tree av1 decoder is hardware-only; without dav1d no still decodes."""
    module = verify_module()
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    ffmpeg = bundle / "ffmpeg"
    ffmpeg.write_bytes(b"fake")

    with pytest.raises(module["FfmpegViolation"], match=re.escape("--enable-libdav1d")):
        module["verify_bundle"](
            bundle,
            ffmpeg,
            configuration=(
                "configuration: --disable-gpl --disable-version3 --disable-nonfree"
                " --disable-libx264 --disable-libx265"
            ),
        )


PYAV_WHEEL_CODECS = ("libx264-3d1f6fe9.so.165", "libx265-8033038c.so.217")
PYAV_WINDOWS_WHEEL_CODECS = (
    "libx264-165-fa4704cd96c1cfad651b35f85fcc2ee4.dll",
    "libx265-02d87303439643618a5478d59627aaf7.dll",
)
CLEAN_CONFIGURATION = (
    "configuration: --disable-gpl --disable-version3 --disable-nonfree"
    " --disable-libx264 --disable-libx265 --enable-libdav1d"
)


def test_ffmpeg_bundle_verifier_accepts_only_the_pyav_wheels_two_codec_files(
    tmp_path: Path,
) -> None:
    """PyAV's wheel bundles libx264 and libx265; only those exact files and links pass."""
    module = verify_module()

    linux = tmp_path / "linux"
    internal = linux / "_internal"
    wheel_libs = internal / "av.libs"
    wheel_libs.mkdir(parents=True)
    ffmpeg = internal / "ffmpeg"
    ffmpeg.write_bytes(b"fake")
    (wheel_libs / PYAV_WHEEL_CODECS[0]).write_bytes(b"x264 wheel")
    (wheel_libs / PYAV_WHEEL_CODECS[1]).write_bytes(b"x265 wheel")
    # PyInstaller picks the wheel's av.libs directory and links the two codecs beside it.
    os.link(wheel_libs / PYAV_WHEEL_CODECS[0], internal / PYAV_WHEEL_CODECS[0])
    (internal / PYAV_WHEEL_CODECS[1]).write_bytes(b"x265 wheel")
    exempted = module["verify_bundle"](linux, ffmpeg, configuration=CLEAN_CONFIGURATION)
    assert exempted == PYAV_WHEEL_CODECS

    windows = tmp_path / "windows"
    internal = windows / "_internal"
    wheel_libs = internal / "av.libs"
    wheel_libs.mkdir(parents=True)
    ffmpeg = internal / "ffmpeg.exe"
    ffmpeg.write_bytes(b"fake")
    for name in PYAV_WINDOWS_WHEEL_CODECS:
        (wheel_libs / name).write_bytes(b"wheel codec")
    exempted = module["verify_bundle"](windows, ffmpeg, configuration=CLEAN_CONFIGURATION)
    assert exempted == PYAV_WINDOWS_WHEEL_CODECS


@pytest.mark.parametrize(
    ("directory", "library"),
    [
        ("av.libs", "libx264-deadbeef.so.165"),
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


@pytest.mark.integration
def test_wheel_metadata_version_follows_the_package_literal(tmp_path: Path) -> None:
    """Build a wheel from a tree whose package literal differs; METADATA must match it."""
    tree = tmp_path / "tree"
    (tree / "src").mkdir(parents=True)
    shutil.copy2(ROOT / "pyproject.toml", tree / "pyproject.toml")
    shutil.copy2(ROOT / "README.md", tree / "README.md")
    shutil.copy2(ROOT / "models.lock", tree / "models.lock")
    shutil.copy2(ROOT / "cuda.lock", tree / "cuda.lock")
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
    requirements = [line for line in metadata.splitlines() if line.startswith("Requires-Dist: ")]
    assert not any("onnxruntime-gpu" in line for line in requirements), metadata


def test_release_archive_pin_writes_version_tag_url_and_sri_hash(tmp_path: Path) -> None:
    """The release pin keeps the archive version, its tag URL and hash in one record."""
    module = release_archive_module()
    path = tmp_path / "release-archive.json"
    pin = module.pin_archive("v0.3.0", "ab" * 32, path)

    assert pin == {
        "version": "0.3.0",
        "url": "https://github.com/anthonyma94/subsmith/releases/download/v0.3.0/subsmith-linux-x64.tar.gz",
        "sha256": "sha256-q6urq6urq6urq6urq6urq6urq6urq6urq6urq6urq6s=",
    }
    assert json.loads(path.read_text(encoding="utf-8")) == pin
    assert module.pin_archive("0.3.0", pin["sha256"], path) == pin


def test_release_archive_pin_leaves_the_previous_pin_when_the_hash_is_invalid(
    tmp_path: Path,
) -> None:
    """A rejected hash writes nothing, so a re-run cannot corrupt the checked-in pin."""
    module = release_archive_module()
    path = tmp_path / "release-archive.json"
    original = '{\n  "version": "0.2.0"\n}\n'
    path.write_text(original, encoding="utf-8")

    with pytest.raises(ValueError, match="sha256"):
        module.pin_archive("0.3.0", "not-a-sha256", path)

    assert path.read_text(encoding="utf-8") == original


def test_build_writes_each_platform_archive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = build_module(monkeypatch)
    cases = (
        ("linux", "ffmpeg", "ffmpeg.exe", "subsmith-linux-x64.tar.gz"),
        ("win32", "ffmpeg.exe", "ffmpeg", "subsmith-windows-x64.zip"),
    )
    for platform, ffmpeg_name, exe_name, archive_name in cases:
        dist = tmp_path / platform / "dist"

        def fake_run(
            command: list[str],
            *,
            _dist: Path = dist,
            _ffmpeg: str = ffmpeg_name,
            _exe: str = exe_name,
            **kwargs: Any,
        ) -> None:
            assert "--distpath" in command
            bundle = _dist / "subsmith-cli"
            contents = bundle / "_internal"
            contents.mkdir(parents=True)
            (contents / _ffmpeg).write_bytes(b"ffmpeg")
            (bundle / _exe).write_bytes(b"exe")

        monkeypatch.setattr(module.subprocess, "run", fake_run)
        monkeypatch.setattr(module, "verify_bundle", lambda bundle, ffmpeg: None)
        monkeypatch.setattr(module.sys, "platform", platform)

        archive = module.build(dist)

        assert archive == dist / archive_name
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


def test_main_returns_1_on_build_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    module = build_module(monkeypatch)

    def refuse(dist: Path) -> Path:
        raise module.FfmpegViolation("bundled ffmpeg was built with --enable-gpl")

    monkeypatch.setattr(module, "build", refuse)
    assert module.main(["--dist", str(tmp_path / "dist")]) == 1
    assert "packaging.build: bundled ffmpeg was built with --enable-gpl" in capsys.readouterr().err

    def missing_binary(dist: Path) -> Path:
        raise FileNotFoundError(2, "No such file or directory", str(tmp_path / "ffmpeg"))

    monkeypatch.setattr(module, "build", missing_binary)
    code = module.main(["--dist", str(tmp_path / "dist")])
    err = capsys.readouterr().err
    assert code == 1
    lines = err.strip().splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("packaging.build: ")


# --- both runners, entrypoint, healthcheck and read-only media ---------------------------


def _stub_whisper_model() -> Any:
    class GreenModel:
        def detect_language(self, *, audio: Any) -> tuple[str, float, list[tuple[str, float]]]:
            return "en", 0.95, [("en", 0.95)]

        def transcribe(self, audio: Any, **options: Any) -> tuple[Any, Any]:
            raw = SimpleNamespace(
                start=0.0,
                end=1.0,
                text=" hello",
                words=[SimpleNamespace(word=" hello", start=0.0, end=1.0)],
            )
            return iter([raw]), SimpleNamespace(duration=1.0, language="en")

    return GreenModel()


def test_a_cpu_fallback_warns_once_per_invocation_and_records_cpu_for_each_video(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    real = subsmith.cli.run.FasterWhisperTranscriber

    def build(model: str, *, device: str = "auto") -> Any:
        return real(
            model,
            device=device,
            model_factory=lambda *args, **kwargs: _stub_whisper_model(),
            audio_loader=lambda _path: [0.0] * 16_000,
            speech_segmenter=lambda samples: [{"start": 0, "end": len(samples)}],
        )

    monkeypatch.setattr(subsmith.cli.run, "FasterWhisperTranscriber", build)
    monkeypatch.setattr(transcribe_module, "cuda_device_count", lambda: 0)
    # No card on the runner: auto must not try to download the CUDA runtime during the suite.
    monkeypatch.setattr(subsmith.cuda_runtime, "nvidia_card_present", lambda: False)
    first = write_video(tmp_path, "first.mkv")
    second = write_video(tmp_path, "second.mkv")
    home = write_home(tmp_path)

    code, _out, err = run_cli(
        home,
        ["run", str(first), str(second), "--source", "ko"],
        capsys,
        labeller=FakeLabeller({1: "ko"}),
    )

    assert code == 0, err
    assert err.splitlines() == [
        "subsmith-cli: warning: no usable CUDA runtime; transcribing on the CPU"
    ]
    reports = sorted((home / "data" / "jobs").rglob("qa.json"))
    assert len(reports) == 2
    devices = [json.loads(path.read_text(encoding="utf-8"))["device"] for path in reports]
    assert devices == ["cpu", "cpu"]


@pytest.mark.integration
def test_cli_watch_exits_zero_on_sigterm_when_idle(tmp_path: Path) -> None:
    if os.name == "nt":
        pytest.skip("POSIX signal delivery")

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


@pytest.mark.integration
def test_cli_watch_writes_only_under_home_when_the_working_directory_is_read_only(
    tmp_path: Path,
) -> None:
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
