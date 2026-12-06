"""`subsmith-cli models`: the one command a machine needs before a local run.

The app fetches lazily when a user chooses an engine that needs weights, so this command is
for a headless run and for CI. It prints what is installed, installs what is missing, and
says which directory both use, all through `subsmith.models` (OS10.7).
"""

import hashlib
from pathlib import Path

import pytest

from subsmith.cli import main
from subsmith.paths import app_paths


def trio(tmp_path: Path) -> tuple[Path, Path, Path]:
    det = tmp_path / "det.onnx"
    rec = tmp_path / "rec.onnx"
    config = tmp_path / "rec.yml"
    det.write_bytes(b"the detector")
    rec.write_bytes(b"the recogniser")
    config.write_text("PostProcess:\n  character_dict:\n  - a\n", encoding="utf-8")
    return det, rec, config


def manifest_for(tmp_path: Path, det: Path, rec: Path, config: Path) -> Path:
    def line(payload: Path, name: str, model: str, role: str) -> str:
        sha = hashlib.sha256(payload.read_bytes()).hexdigest()
        return f"{sha} {payload.stat().st_size} {name} {payload.as_uri()} {model} mobile {role}\n"

    path = tmp_path / "test.manifest"
    path.write_text(
        line(det, "det.onnx", "ppocrv5_mobile_det", "det")
        + line(rec, "rec.onnx", "korean_mobile", "rec")
        + line(config, "rec.yml", "korean_mobile", "rec-config"),
        encoding="utf-8",
    )
    return path


def test_models_dir_prints_the_directory_the_app_reads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))

    assert main(["models", "dir"]) == 0
    assert capsys.readouterr().out.strip() == str(app_paths().models)


def test_models_status_names_every_file_that_is_absent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["models", "status", "--lang", "ko", "--models-dir", str(tmp_path / "models")]) == 0
    output = capsys.readouterr().out

    assert output.count("missing") == 3


def test_models_fetch_installs_the_language_from_a_pinned_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    det, rec, config = trio(tmp_path)
    manifest = manifest_for(tmp_path, det, rec, config)
    models = tmp_path / "models"

    assert (
        main(
            [
                "models",
                "fetch",
                "--lang",
                "ko",
                "--manifest",
                str(manifest),
                "--models-dir",
                str(models),
            ]
        )
        == 0
    )

    output = capsys.readouterr().out
    assert "installed det.onnx" in output
    assert (models / "rec.onnx").read_bytes() == rec.read_bytes()


def test_models_status_verifies_the_bytes_against_the_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    det, rec, config = trio(tmp_path)
    manifest = manifest_for(tmp_path, det, rec, config)
    models = tmp_path / "models"
    assert (
        main(
            [
                "models",
                "fetch",
                "--lang",
                "ko",
                "--manifest",
                str(manifest),
                "--models-dir",
                str(models),
            ]
        )
        == 0
    )
    capsys.readouterr()
    (models / "rec.onnx").write_bytes(b"an edited copy")

    assert (
        main(
            [
                "models",
                "status",
                "--lang",
                "ko",
                "--verify",
                "--manifest",
                str(manifest),
                "--models-dir",
                str(models),
            ]
        )
        == 0
    )
    output = capsys.readouterr().out

    assert output.count("verified") == 2
    assert output.count("corrupt") == 1


def test_models_fetch_refuses_a_language_the_catalogue_does_not_cover(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    det, rec, config = trio(tmp_path)
    manifest = manifest_for(tmp_path, det, rec, config)

    assert (
        main(
            [
                "models",
                "fetch",
                "--lang",
                "ja",
                "--manifest",
                str(manifest),
                "--models-dir",
                str(tmp_path / "models"),
            ]
        )
        == 1
    )
    assert "no language profile for 'ja'" in capsys.readouterr().err
