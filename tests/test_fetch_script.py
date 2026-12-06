"""`scripts/fetch_models.sh`: a checkout wrapper over the same fetch the app runs (OS10.7).

The script keeps its contract: it installs the pinned files, refuses a sha256 mismatch,
serves a verified file from cache without downloading it again, and prints the directory a
fetch would use. The implementation behind it is `subsmith.models`, so these tests are the
proof that the wrapper and the installed app cannot drift apart.
"""

import hashlib
import os
import subprocess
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


def manifest_for(
    tmp_path: Path, det: Path, rec: Path, config: Path, *, det_sha256: str | None = None
) -> Path:
    def line(payload: Path, name: str, tag: str, variant: str, role: str, sha: str) -> str:
        return f"{sha} {payload.stat().st_size} {name} {payload.as_uri()} {tag} {variant} {role}\n"

    path = tmp_path / "test.manifest"
    path.write_text(
        "# sha256 size filename url tag variant role\n"
        + line(det, "det.onnx", "*", "mobile", "det", det_sha256 or sha256_of(det))
        + line(rec, "rec.onnx", "ko", "mobile", "rec", sha256_of(rec))
        + line(config, "rec.yml", "ko", "mobile", "rec-config", sha256_of(config)),
        encoding="utf-8",
    )
    return path


def run_fetch(tmp_path: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    environment = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(tmp_path / "home"),
        "XDG_DATA_HOME": str(tmp_path / "xdg"),
    }
    command = ["bash", str(FETCH_SCRIPT), *arguments]
    return subprocess.run(command, capture_output=True, text=True, env=environment, timeout=180)


def fetch_language(
    tmp_path: Path, manifest: Path, models: Path | None = None
) -> subprocess.CompletedProcess[str]:
    return run_fetch(
        tmp_path,
        "--manifest",
        str(manifest),
        "--models-dir",
        str(models or tmp_path / "models"),
        "--lang",
        "ko",
    )


def test_the_fetch_script_prints_the_same_default_directory_as_python(tmp_path: Path) -> None:
    result = run_fetch(tmp_path, "--print-models-dir")

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(tmp_path / "xdg" / "subsmith" / "models")


def test_the_fetch_script_installs_a_verified_file_and_serves_it_from_cache(
    tmp_path: Path,
) -> None:
    det, rec, config = trio(tmp_path)
    manifest = manifest_for(tmp_path, det, rec, config)

    first = fetch_language(tmp_path, manifest)
    assert first.returncode == 0, (first.returncode, first.stdout, first.stderr)
    installed = tmp_path / "models" / "rec.onnx"
    assert installed.read_bytes() == rec.read_bytes()

    det.unlink()
    rec.unlink()
    config.unlink()
    second = fetch_language(tmp_path, manifest)

    assert second.returncode == 0, (second.returncode, second.stdout, second.stderr)
    assert "cached" in (second.stdout + second.stderr).lower()
    assert installed.read_bytes() == b"the pinned recogniser"


def test_the_fetch_script_refuses_a_checksum_mismatch(tmp_path: Path) -> None:
    det, rec, config = trio(tmp_path)
    manifest = manifest_for(tmp_path, det, rec, config, det_sha256="0" * 64)

    result = fetch_language(tmp_path, manifest)

    assert result.returncode == 1, (result.returncode, result.stdout, result.stderr)
    output = result.stdout + result.stderr
    assert "is not the pinned det.onnx" in output
    assert not (tmp_path / "models" / "det.onnx").exists()
    assert list((tmp_path / "models").glob(".*")) == [], "a refused download leaves a partial file"


def test_the_fetch_script_refuses_an_installed_file_that_does_not_match(
    tmp_path: Path,
) -> None:
    det, rec, config = trio(tmp_path)
    manifest = manifest_for(tmp_path, det, rec, config)
    installed = tmp_path / "models" / "det.onnx"
    installed.parent.mkdir(parents=True)
    installed.write_bytes(b"a stale or corrupt copy")

    result = fetch_language(tmp_path, manifest)

    assert result.returncode == 1, (result.returncode, result.stdout, result.stderr)
    assert "does not match the pinned det.onnx" in result.stdout + result.stderr
    assert installed.read_bytes() == b"a stale or corrupt copy"


def test_the_fetch_script_replaces_a_mismatch_only_with_force(tmp_path: Path) -> None:
    det, rec, config = trio(tmp_path)
    manifest = manifest_for(tmp_path, det, rec, config)
    installed = tmp_path / "models" / "det.onnx"
    installed.parent.mkdir(parents=True)
    installed.write_bytes(b"a stale or corrupt copy")

    result = run_fetch(
        tmp_path,
        "--manifest",
        str(manifest),
        "--models-dir",
        str(tmp_path / "models"),
        "--lang",
        "ko",
        "--force",
    )

    assert result.returncode == 0, (result.returncode, result.stdout, result.stderr)
    assert installed.read_bytes() == b"the pinned detector"
