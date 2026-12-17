"""`scripts/fetch_models.sh`: a checkout wrapper over the same install the app runs.

The script keeps its contract: it installs the pinned files, refuses a sha256 mismatch,
serves a verified file from cache without downloading it again, and prints the directory an
install would use. The implementation behind it is `subsmith.models`, so these tests are the
proof that the wrapper and the installed app cannot drift apart.
"""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FETCH_SCRIPT = REPO / "scripts" / "fetch_models.sh"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def trio(tmp_path: Path) -> tuple[Path, Path, Path]:
    det = tmp_path / "det.onnx"
    rec = tmp_path / "rec.onnx"
    config = tmp_path / "rec.yml"
    det.write_bytes(b"the pinned detector")
    rec.write_bytes(b"the pinned recogniser")
    config.write_text("PostProcess:\n  character_dict:\n  - a\n", encoding="utf-8")
    return det, rec, config


def lock_for(
    tmp_path: Path, det: Path, rec: Path, config: Path, *, det_sha256: str | None = None
) -> Path:
    def table(payload: Path, name: str, model: str, role: str, sha: str) -> str:
        return (
            "[[file]]\n"
            f'model = "{model}"\n'
            'variant = "mobile"\n'
            f'role = "{role}"\n'
            f'filename = "{name}"\n'
            f'sha256 = "{sha}"\n'
            f"size = {payload.stat().st_size}\n"
            f'url = "{payload.as_uri()}"\n'
        )

    path = tmp_path / "test.lock"
    path.write_text(
        "# a test lock\n"
        + table(det, "det.onnx", "ppocrv5_mobile_det", "det", det_sha256 or sha256_of(det))
        + table(rec, "rec.onnx", "korean_mobile", "rec", sha256_of(rec))
        + table(config, "rec.yml", "korean_mobile", "rec-config", sha256_of(config)),
        encoding="utf-8",
    )
    return path


def fetch_environment(tmp_path: Path) -> dict[str, str]:
    python_dir = str(Path(sys.executable).parent)
    path = os.environ.get("PATH", "/usr/bin:/bin")
    return {
        "PATH": f"{python_dir}{os.pathsep}{path}",
        "HOME": str(tmp_path / "home"),
        "XDG_DATA_HOME": str(tmp_path / "xdg"),
        "LOCALAPPDATA": str(tmp_path / "localappdata"),
        "APPDATA": str(tmp_path / "appdata"),
        "PYTHONPATH": str(REPO / "src"),
        "PYTHONIOENCODING": "utf-8",
        "PYTHON": "python" if os.name == "nt" else sys.executable,
    }


def bash_executable() -> str:
    if os.name == "nt":
        candidate = Path(os.environ.get("PROGRAMFILES", "C:/Program Files")) / "Git/bin/bash.exe"
        if candidate.is_file():
            return str(candidate)
    return "bash"


def run_install(tmp_path: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    command = [bash_executable(), FETCH_SCRIPT.as_posix(), *arguments]
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=fetch_environment(tmp_path),
        timeout=180,
    )


def install_language(
    tmp_path: Path, lock: Path, models: Path | None = None, *extra: str
) -> subprocess.CompletedProcess[str]:
    return run_install(
        tmp_path,
        "--lock",
        str(lock),
        "--models-dir",
        str(models or tmp_path / "models"),
        "--lang",
        "ko",
        *extra,
    )


def test_the_fetch_script_prints_the_same_default_directory_as_python(tmp_path: Path) -> None:
    result = run_install(tmp_path, "--print-models-dir")

    expected = subprocess.run(
        [sys.executable, "-m", "subsmith.models_cli", "dir"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=fetch_environment(tmp_path),
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    assert expected.returncode == 0, expected.stderr
    assert result.stdout.strip() == expected.stdout.strip()


def test_the_fetch_script_installs_a_verified_file_and_serves_it_from_cache(
    tmp_path: Path,
) -> None:
    det, rec, config = trio(tmp_path)
    lock = lock_for(tmp_path, det, rec, config)

    first = install_language(tmp_path, lock)
    assert first.returncode == 0, (first.returncode, first.stdout, first.stderr)
    installed = tmp_path / "models" / "rec.onnx"
    assert installed.read_bytes() == rec.read_bytes()

    det.unlink()
    rec.unlink()
    config.unlink()
    second = install_language(tmp_path, lock)

    assert second.returncode == 0, (second.returncode, second.stdout, second.stderr)
    assert "cached" in (second.stdout + second.stderr).lower()
    assert installed.read_bytes() == b"the pinned recogniser"


def test_the_fetch_script_refuses_a_checksum_mismatch(tmp_path: Path) -> None:
    det, rec, config = trio(tmp_path)
    lock = lock_for(tmp_path, det, rec, config, det_sha256="0" * 64)

    result = install_language(tmp_path, lock)

    assert result.returncode == 1, (result.returncode, result.stdout, result.stderr)
    output = result.stdout + result.stderr
    assert "is not the pinned det.onnx" in output
    assert not (tmp_path / "models" / "det.onnx").exists()
    assert list((tmp_path / "models").glob(".*")) == [], "a refused download leaves a partial file"


def test_the_fetch_script_refuses_a_right_size_file_that_does_not_match(
    tmp_path: Path,
) -> None:
    det, rec, config = trio(tmp_path)
    lock = lock_for(tmp_path, det, rec, config)
    installed = tmp_path / "models" / "det.onnx"
    installed.parent.mkdir(parents=True)
    stale = b"x" * det.stat().st_size
    installed.write_bytes(stale)

    result = install_language(tmp_path, lock)

    assert result.returncode == 1, (result.returncode, result.stdout, result.stderr)
    assert "does not match the pinned det.onnx" in result.stdout + result.stderr
    assert installed.read_bytes() == stale


def test_the_fetch_script_replaces_a_wrong_size_file_without_a_flag(tmp_path: Path) -> None:
    det, rec, config = trio(tmp_path)
    lock = lock_for(tmp_path, det, rec, config)
    installed = tmp_path / "models" / "det.onnx"
    installed.parent.mkdir(parents=True)
    installed.write_bytes(b"short")

    result = install_language(tmp_path, lock)

    assert result.returncode == 0, (result.returncode, result.stdout, result.stderr)
    assert installed.read_bytes() == b"the pinned detector"


def test_the_fetch_script_replaces_a_mismatch_with_force(tmp_path: Path) -> None:
    det, rec, config = trio(tmp_path)
    lock = lock_for(tmp_path, det, rec, config)
    installed = tmp_path / "models" / "det.onnx"
    installed.parent.mkdir(parents=True)
    installed.write_bytes(b"x" * det.stat().st_size)

    result = install_language(tmp_path, lock, None, "--force")

    assert result.returncode == 0, (result.returncode, result.stdout, result.stderr)
    assert installed.read_bytes() == b"the pinned detector"
