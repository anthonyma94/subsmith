#!/usr/bin/env python3
"""Build the desktop archive with stub ffmpeg binaries and smoke what it promises.

PyInstaller import analysis follows static imports only, so a module imported through
`importlib.import_module` is left out of the archive while the in-process test suite stays
green. This script builds the onedir archive the release ships, checks the bundle carries
the Silero VAD asset, the package version file and both lock files beside the frozen
module, extracts it, and runs the shipped executable for `--version`, `settings
init`/`check`, and one `run --job` whose job directory resumes after recognition and
translates one segment through a local OpenAI-compatible stub endpoint. That path imports
the OpenAI SDK from inside the bundle and fails if the SDK was not collected.

The extracted executable runs with every Python interpreter removed from PATH and with the
platform user directories pointed at a scratch tree, so the smoke covers the desktop
promise that the archive carries its own interpreter and writes its settings under the
platform root. On Windows the ffmpeg and ffprobe stubs are compiled into real executables
with PyInstaller, because the POSIX shell stubs cannot run there. Requires PyInstaller and
the project's dependencies in the Python that runs it; CI installs both before calling.
"""

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import wave
import zipfile
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar

from bundle_layout import CONTENTS_DIRECTORY

ROOT = Path(__file__).resolve().parents[1]
LINUX_ARCHIVE = "subsmith-linux-x64.tar.gz"
WINDOWS_ARCHIVE = "subsmith-windows-x64.zip"
SAMPLE_RATE_HZ = 16_000
SEGMENT_TEXT = "안녕하세요"
TRANSLATION = "Hello from the archive smoke"
REPLY = json.dumps({"1": TRANSLATION}, ensure_ascii=False)
CLEAN_FLAGS = json.dumps({"flagged": []})
NO_TERMS = json.dumps({"terms": []})
GIVE_UP = json.dumps({"action": "give_up"})
# The stage each chat call belongs to, recognised by its system prompt. The packaged run
# of the fixture resumes after recognition, so it makes the localization check, the
# translation, and the final-output review, and nothing else talks to the gateway.
CALL_KINDS: tuple[tuple[str, str, str], ...] = (
    ("localize", "You check recognised subtitle lines", CLEAN_FLAGS),
    ("review", "You check the final subtitle text", CLEAN_FLAGS),
    ("nominate", "You build the glossary and the speech-recogniser hotword list", NO_TERMS),
    ("rescue", "You are repairing one subtitle line", GIVE_UP),
)
EXPECTED_CALL_KINDS = ["localize", "translate", "review"]
BUILDCONF = (
    "configuration: --disable-gpl --disable-version3 --disable-nonfree"
    " --disable-libx264 --disable-libx265 --enable-libdav1d"
)

PROBE_PAYLOAD: dict[str, Any] = {
    "format": {
        "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
        "duration": "1.000000",
        "start_time": "0.000000",
    },
    "streams": [
        {
            "index": 0,
            "codec_type": "audio",
            "codec_name": "aac",
            "start_time": "0.000000",
            "duration": "1.000000",
            "tags": {"language": "kor"},
        }
    ],
}

WINDOWS_STUB_SOURCE = '''"""Stand-in ffmpeg and ffprobe executables for the archive smoke."""
import json
import sys
from pathlib import Path

BUILDCONF = {buildconf!r}
PROBE = {probe!r}

if Path(sys.argv[0]).stem.lower().startswith("ffprobe"):
    print(json.dumps(PROBE))
    raise SystemExit(0)
if sys.argv[1:] == ["-buildconf"]:
    print(BUILDCONF)
    raise SystemExit(0)
print("archive_smoke: the ffmpeg stub only answers -buildconf", file=sys.stderr)
raise SystemExit(1)
'''


def run(command: Sequence[str], *, env: dict[str, str], cwd: Path | None = None) -> None:
    completed = subprocess.run(
        list(command), cwd=cwd, env=env, capture_output=True, text=True, check=False
    )
    if completed.returncode != 0:
        raise AssertionError(
            f"{' '.join(command)} exited {completed.returncode}\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )


def archive_name() -> str:
    """The release archive name for the platform this script runs on."""
    return WINDOWS_ARCHIVE if sys.platform == "win32" else LINUX_ARCHIVE


def executable_name() -> str:
    """The shipped executable's file name on this platform."""
    return "subsmith-cli.exe" if sys.platform == "win32" else "subsmith-cli"


def python_free_path(path: str) -> str:
    """Drop every PATH entry that provides a Python interpreter."""
    kept: list[str] = []
    for entry in path.split(os.pathsep):
        if not entry:
            continue
        directory = Path(entry)
        try:
            children = list(directory.iterdir()) if directory.is_dir() else []
        except OSError:
            children = []
        provides_python = any(
            child.is_file() and child.name.lower().startswith(("python", "pythonw"))
            for child in children
        )
        if provides_python:
            continue
        kept.append(entry)
    return os.pathsep.join(kept)


def write_stub_ffmpeg(directory: Path, work: Path) -> None:
    """Stand-ins for ffmpeg and ffprobe: buildconf on demand and one probe payload."""
    directory.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        write_windows_stub_ffmpeg(directory, work)
        return
    ffmpeg = directory / "ffmpeg"
    ffmpeg.write_text(
        "#!/bin/sh\n"
        'if [ "${1:-}" = "-buildconf" ]; then\n'
        "  printf 'configuration: --disable-gpl --disable-version3"
        " --disable-nonfree --disable-libx264 --disable-libx265 --enable-libdav1d\\n'\n"
        "  exit 0\n"
        "fi\n"
        'echo "archive_smoke: the ffmpeg stub only answers -buildconf" >&2\n'
        "exit 1\n",
        encoding="utf-8",
    )
    ffprobe = directory / "ffprobe"
    payload = json.dumps(PROBE_PAYLOAD)
    ffprobe.write_text(
        f"#!/bin/sh\nprintf '%s\\n' '{payload}'\n",
        encoding="utf-8",
    )
    for script in (ffmpeg, ffprobe):
        script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def write_windows_stub_ffmpeg(directory: Path, work: Path) -> None:
    """Build one native stub executable and copy it under the ffprobe name."""
    script = work / "stub_ffmpeg.py"
    script.write_text(
        WINDOWS_STUB_SOURCE.format(buildconf=BUILDCONF, probe=PROBE_PAYLOAD),
        encoding="utf-8",
    )
    build = work / "stub-build"
    build.mkdir()
    run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--log-level",
            "WARN",
            "--onefile",
            "--clean",
            "--distpath",
            str(directory),
            "--workpath",
            str(build / "work"),
            "--specpath",
            str(build),
            "--name",
            "ffmpeg",
            str(script),
        ],
        env=dict(os.environ),
        cwd=work,
    )
    ffmpeg = directory / "ffmpeg.exe"
    if not ffmpeg.is_file():
        raise AssertionError(f"PyInstaller did not build the ffmpeg stub at {ffmpeg}")
    shutil.copy2(ffmpeg, directory / "ffprobe.exe")


def write_fixture(work: Path) -> tuple[Path, Path]:
    """A job directory whose probe, audio, glossary and segments let `run` resume."""
    library = work / "library"
    library.mkdir()
    video = library / "clip.mp4"
    video.write_bytes(b"subsmith archive smoke video\n")
    job_dir = work / "job"
    job_dir.mkdir()

    with wave.open(str(job_dir / "audio.wav"), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(SAMPLE_RATE_HZ)
        stream.writeframes(b"\0\0" * SAMPLE_RATE_HZ)
    info = video.stat()
    probe = {
        "container": "mov,mp4,m4a,3gp,3g2,mj2",
        "duration_ms": 1000,
        "format_start_time_ms": 0,
        "audio_start_time_ms": 0,
        "streams": [
            {
                "index": 0,
                "codec_type": "audio",
                "codec_name": "aac",
                "language": "kor",
                "language_ietf": None,
                "title": None,
                "start_time_ms": 0,
                "usable": True,
                "forced": False,
                "commentary": False,
                "attached_pic": False,
            }
        ],
        "device": "cpu",
        "model": "tiny",
        "audio_duration_ms": 1000,
        "source_size_bytes": info.st_size,
        "source_mtime_ns": info.st_mtime_ns,
        "source_sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
    }
    (job_dir / "probe.json").write_text(json.dumps(probe), encoding="utf-8")
    segments = {
        "segments": [
            {
                "id": 1,
                "start_ms": 0,
                "end_ms": 1000,
                "text": SEGMENT_TEXT,
                "words": [{"text": SEGMENT_TEXT, "start_ms": 0, "end_ms": 1000}],
                "language": "ko",
                "pass_index": 1,
                "speaker": None,
            }
        ],
        "disagreements": [],
        "glossary_warning": "",
        "dropped": [],
    }
    (job_dir / "segments.json").write_text(json.dumps(segments), encoding="utf-8")
    (job_dir / "glossary.tsv").write_text("source_term\ttarget_term\tnote\n", encoding="utf-8-sig")
    job = {
        "input_path": str(video),
        "job_dir": str(job_dir),
        "target_lang": "en",
        "context": "",
        "model": "tiny",
        "device": "cpu",
        "overwrite": False,
    }
    job_file = job_dir / "job.json"
    job_file.write_text(json.dumps(job), encoding="utf-8")
    return video, job_file


class TranslationStub(BaseHTTPRequestHandler):
    """One OpenAI-compatible chat-completions answer, recording each call's path and kind."""

    paths: ClassVar[list[str]] = []
    kinds: ClassVar[list[str]] = []

    def do_POST(self) -> None:
        """Answer one chat-completions request and record what the packaged run asked."""
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        type(self).paths.append(self.path)
        kind, content = _answer_for(raw)
        type(self).kinds.append(kind)
        body = {
            "id": "chatcmpl-smoke",
            "object": "chat.completion",
            "created": 0,
            "model": "smoke-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
        }
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: Any) -> None:
        return


def _answer_for(raw: bytes) -> tuple[str, str]:
    """The call kind and the reply for one request body, by the prompt it carries."""
    try:
        body = json.loads(raw.decode("utf-8"))
        messages = body.get("messages", [])
        system = str(messages[0].get("content", "")) if messages else ""
    except (UnicodeDecodeError, ValueError, AttributeError, IndexError):
        system = ""
    for kind, marker, content in CALL_KINDS:
        if marker in system:
            return kind, content
    return "translate", REPLY


def point_settings_at_stub(settings: Path, base_url: str) -> None:
    """Rewrite the default file so translation and the disabled on-screen stage run."""
    text = settings.read_text(encoding="utf-8")
    replacements = {
        'base_url = "https://gateway.example.com/v1"': f'base_url = "{base_url}/v1"',
        'model = "your-model-name"': 'model = "smoke-model"',
        'api_key = ""': 'api_key = "smoke-key"',
        'engine = "local"': 'engine = "off"',
    }
    for old, new in replacements.items():
        if old not in text:
            raise AssertionError(f"the default settings file no longer carries {old}")
        text = text.replace(old, new, 1)
    settings.write_text(text, encoding="utf-8")


def artifact_environment(work: Path, stubs: Path) -> tuple[dict[str, str], Path]:
    """An environment with no Python installed, and the config root the platform picks.

    The platform user directories point at a scratch tree, so `settings init` writes under
    `work` and the smoke never touches the machine's own profile. The stubs directory stays
    on PATH for the probe call; it holds no Python.
    """
    user = work / "user"
    env = dict(os.environ)
    for name in (
        "PYTHONPATH",
        "PYTHONHOME",
        "PYTHONSTARTUP",
        "PYTHONEXECUTABLE",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "__PYVENV_LAUNCHER__",
    ):
        env.pop(name, None)
    env["PATH"] = os.pathsep.join((str(stubs), python_free_path(env.get("PATH", ""))))
    if sys.platform == "win32":
        local = user / "LocalAppData"
        roaming = user / "AppData"
        env["WIN_PD_OVERRIDE_LOCAL_APPDATA"] = str(local)
        env["WIN_PD_OVERRIDE_APPDATA"] = str(roaming)
        env["LOCALAPPDATA"] = str(local)
        env["APPDATA"] = str(roaming)
        env["USERPROFILE"] = str(user)
        config_root = local / "subsmith"
    else:
        env["HOME"] = str(user)
        env["XDG_CONFIG_HOME"] = str(user / "config")
        env["XDG_DATA_HOME"] = str(user / "data")
        env["XDG_STATE_HOME"] = str(user / "state")
        config_root = user / "config" / "subsmith"
    for name in ("python", "python3", "python.exe", "python3.exe"):
        found = shutil.which(name, path=env["PATH"])
        if found is not None:
            raise AssertionError(
                f"{name} is still on PATH at {found}; the artifact must run on a machine "
                "with no Python installed"
            )
    return env, config_root


def verify_bundled_vad_asset(binary: Path) -> None:
    """The packaged CLI loads Silero VAD from the bundle, so the archive must carry it."""
    asset = (
        binary.parent / CONTENTS_DIRECTORY / "faster_whisper" / "assets" / "silero_vad_v6.onnx"
    )
    if not asset.is_file():
        raise AssertionError(f"the archive does not carry the Silero VAD asset at {asset}")


def verify_bundled_version_file(binary: Path) -> str:
    """The Nix package reads the release's version from the bundled package file."""
    version_file = binary.parent / CONTENTS_DIRECTORY / "subsmith" / "__init__.py"
    if not version_file.is_file():
        raise AssertionError(f"the archive does not carry the version file at {version_file}")
    for line in version_file.read_text(encoding="utf-8").splitlines():
        if line.startswith("__version__"):
            return line.split('"')[1]
    raise AssertionError(f"{version_file} names no __version__")


def verify_bundled_cuda_lock(binary: Path) -> None:
    """The packaged CLI reads the CUDA pin beside its module, so the archive carries it."""
    lock = binary.parent / CONTENTS_DIRECTORY / "subsmith" / "cuda.lock"
    if not lock.is_file():
        raise AssertionError(f"the archive does not carry the CUDA lock at {lock}")
    expected = ROOT / "cuda.lock"
    if lock.read_bytes() != expected.read_bytes():
        raise AssertionError(f"the archive's CUDA lock at {lock} does not match {expected}")


def smoke(binary: Path, work: Path) -> None:
    verify_bundled_vad_asset(binary)
    bundled_version = verify_bundled_version_file(binary)
    verify_bundled_cuda_lock(binary)
    stubs = work / "ffmpeg-bin"
    env, config_root = artifact_environment(work, stubs)
    video, job_file = write_fixture(work)

    version = subprocess.run(
        [str(binary), "--version"], env=env, capture_output=True, text=True, check=False
    )
    if version.returncode != 0 or version.stdout.strip() != f"subsmith-cli {bundled_version}":
        raise AssertionError(f"--version failed: {version.stdout!r} {version.stderr!r}")

    run([str(binary), "settings", "init"], env=env, cwd=work)
    settings = config_root / "settings.toml"
    if not settings.is_file():
        raise AssertionError(f"settings init did not write {settings}")

    server = ThreadingHTTPServer(("127.0.0.1", 0), TranslationStub)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address[:2]
        point_settings_at_stub(settings, f"http://{host}:{port}")
        run([str(binary), "settings", "check"], env=env, cwd=work)
        run([str(binary), "run", "--job", str(job_file)], env=env, cwd=work)
    finally:
        server.shutdown()
        server.server_close()

    subtitle = video.parent / "clip.en.srt"
    if not subtitle.is_file():
        raise AssertionError(f"the packaged run wrote no subtitle at {subtitle}")
    body = subtitle.read_text(encoding="utf-8")
    if TRANSLATION not in body:
        raise AssertionError(f"the packaged run did not translate the segment:\n{body}")
    if TranslationStub.kinds != EXPECTED_CALL_KINDS:
        raise AssertionError(
            f"expected the packaged run to call {EXPECTED_CALL_KINDS}, saw {TranslationStub.kinds}"
        )
    if TranslationStub.paths != ["/v1/chat/completions"] * len(EXPECTED_CALL_KINDS):
        raise AssertionError(
            f"expected {len(EXPECTED_CALL_KINDS)} chat-completions calls from the packaged SDK,"
            f" saw {TranslationStub.paths}"
        )


def extract_archive(archive: Path, work: Path) -> Path:
    """Extract the release archive and return the shipped executable's path."""
    extracted = work / "extracted"
    extracted.mkdir()
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(extracted)
    else:
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(extracted, filter="fully_trusted")
    binary = extracted / "subsmith-cli" / executable_name()
    if not binary.is_file():
        raise AssertionError(f"the archive does not carry {binary.relative_to(extracted)}")
    return binary


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="subsmith-archive-smoke-") as temporary:
        work = Path(temporary)
        stubs = work / "ffmpeg-bin"
        write_stub_ffmpeg(stubs, work)
        dist = work / "dist"
        build_env = dict(os.environ)
        build_env["SUBSMITH_FFMPEG_DIR"] = str(stubs)
        print("archive_smoke: building the desktop archive")
        run(
            [sys.executable, str(ROOT / "packaging" / "build.py"), "--dist", str(dist)],
            env=build_env,
            cwd=ROOT,
        )
        archive = dist / archive_name()
        if not archive.is_file():
            raise AssertionError(f"build.py did not write {archive}")
        binary = extract_archive(archive, work)
        print("archive_smoke: smoking the extracted archive")
        smoke(binary, work)
    print("archive_smoke: pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
