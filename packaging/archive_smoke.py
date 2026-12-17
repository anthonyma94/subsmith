#!/usr/bin/env python3
"""Build the desktop archive with stub ffmpeg binaries and smoke what it promises.

PyInstaller import analysis follows static imports only, so a module imported through
`importlib.import_module` is left out of the archive while the in-process test suite stays
green. This script builds the onedir archive the release ships, extracts it, and runs the
shipped executable for `--version`, `settings init`/`check`, and one `run --job` whose job
directory resumes after recognition and translates one segment through a local
OpenAI-compatible stub endpoint. That path imports the OpenAI SDK from inside the bundle
and fails if the SDK was not collected.

The bundled ffmpeg is replaced with a stub that answers `-buildconf` and ffprobe, so the
build needs neither a real ffmpeg build nor a model weight. Requires PyInstaller and the
project's dependencies in the Python that runs it; CI installs both before calling.
"""

import hashlib
import json
import os
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import wave
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar

ROOT = Path(__file__).resolve().parents[1]
LINUX_ARCHIVE = "subsmith-linux-x64.tar.gz"
SAMPLE_RATE_HZ = 16_000
SEGMENT_TEXT = "안녕하세요"
TRANSLATION = "Hello from the archive smoke"
REPLY = json.dumps({"1": TRANSLATION}, ensure_ascii=False)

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


def write_stub_ffmpeg(directory: Path) -> None:
    """Two executable POSIX scripts: ffmpeg answers -buildconf, ffprobe prints one probe."""
    directory.mkdir(parents=True, exist_ok=True)
    ffmpeg = directory / "ffmpeg"
    ffmpeg.write_text(
        "#!/usr/bin/env sh\n"
        'if [ "${1:-}" = "-buildconf" ]; then\n'
        "  printf 'configuration: --disable-gpl --disable-version3"
        " --disable-nonfree --disable-libx264 --disable-libx265\\n'\n"
        "  exit 0\n"
        "fi\n"
        'echo "archive_smoke: the ffmpeg stub only answers -buildconf" >&2\n'
        "exit 1\n",
        encoding="utf-8",
    )
    ffprobe = directory / "ffprobe"
    payload = json.dumps(PROBE_PAYLOAD)
    ffprobe.write_text(
        f"#!/usr/bin/env sh\ncat <<'ARCHIVE_SMOKE_PROBE'\n{payload}\nARCHIVE_SMOKE_PROBE\n",
        encoding="utf-8",
    )
    for script in (ffmpeg, ffprobe):
        script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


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
                "pass_index": 1,
                "speaker": None,
            }
        ],
        "disagreements": [],
        "glossary_warning": "",
    }
    (job_dir / "segments.json").write_text(json.dumps(segments), encoding="utf-8")
    (job_dir / "glossary.tsv").write_text("source_term\ttarget_term\tnote\n", encoding="utf-8-sig")
    job = {
        "input_path": str(video),
        "job_dir": str(job_dir),
        "source_lang": "ko",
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
    """One OpenAI-compatible chat-completions answer, recording each request path."""

    paths: ClassVar[list[str]] = []

    def do_POST(self) -> None:
        """The stdlib verb name; answer one chat-completions request and record its path."""
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        type(self).paths.append(self.path)
        body = {
            "id": "chatcmpl-smoke",
            "object": "chat.completion",
            "created": 0,
            "model": "smoke-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": REPLY},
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


def run(command: Sequence[str], *, env: dict[str, str], cwd: Path | None = None) -> None:
    completed = subprocess.run(
        list(command), cwd=cwd, env=env, capture_output=True, text=True, check=False
    )
    if completed.returncode != 0:
        raise AssertionError(
            f"{' '.join(command)} exited {completed.returncode}\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )


def smoke(binary: Path, work: Path) -> None:
    home = work / "home"
    video, job_file = write_fixture(work)
    stubs = work / "ffmpeg-bin"
    env = dict(os.environ)
    env["PATH"] = f"{stubs}{os.pathsep}{env.get('PATH', '')}"
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)

    version = subprocess.run(
        [str(binary), "--home", str(home), "--version"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if version.returncode != 0 or not version.stdout.startswith("subsmith-cli "):
        raise AssertionError(f"--version failed: {version.stdout!r} {version.stderr!r}")

    run([str(binary), "--home", str(home), "settings", "init"], env=env)
    settings = home / "config" / "settings.toml"
    if not settings.is_file():
        raise AssertionError("settings init did not write config/settings.toml")

    server = ThreadingHTTPServer(("127.0.0.1", 0), TranslationStub)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address[:2]
        point_settings_at_stub(settings, f"http://{host}:{port}")
        run([str(binary), "--home", str(home), "settings", "check"], env=env)
        run([str(binary), "--home", str(home), "run", "--job", str(job_file)], env=env)
    finally:
        server.shutdown()
        server.server_close()

    subtitle = video.parent / "clip.en.srt"
    if not subtitle.is_file():
        raise AssertionError(f"the packaged run wrote no subtitle at {subtitle}")
    body = subtitle.read_text(encoding="utf-8")
    if TRANSLATION not in body:
        raise AssertionError(f"the packaged run did not translate the segment:\n{body}")
    if TranslationStub.paths != ["/v1/chat/completions"]:
        raise AssertionError(
            f"expected one chat-completions call from the packaged SDK, saw {TranslationStub.paths}"
        )


def main() -> int:
    if sys.platform == "win32":
        print(
            "archive_smoke: the stub ffmpeg scripts are POSIX shell; run on Linux", file=sys.stderr
        )
        return 3
    with tempfile.TemporaryDirectory(prefix="subsmith-archive-smoke-") as temporary:
        work = Path(temporary)
        stubs = work / "ffmpeg-bin"
        write_stub_ffmpeg(stubs)
        dist = work / "dist"
        build_env = dict(os.environ)
        build_env["SUBSMITH_FFMPEG_DIR"] = str(stubs)
        print("archive_smoke: building the desktop archive")
        run(
            [sys.executable, str(ROOT / "packaging" / "build.py"), "--dist", str(dist)],
            env=build_env,
            cwd=ROOT,
        )
        archive = dist / LINUX_ARCHIVE
        if not archive.is_file():
            raise AssertionError(f"build.py did not write {archive}")
        extracted = work / "extracted"
        extracted.mkdir()
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(extracted, filter="fully_trusted")
        binary = extracted / "subsmith-cli" / "subsmith-cli"
        if not binary.is_file():
            raise AssertionError(f"the archive does not carry {binary.relative_to(extracted)}")
        print("archive_smoke: smoking the extracted archive")
        smoke(binary, work)
    print("archive_smoke: pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
