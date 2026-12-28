"""`subsmith-cli models`: install the weights, generating the lock in a checkout.

`install` is the user-facing path. In a checkout it resolves `models.toml` into
`models.lock` first, then downloads what the selected language names; an explicit `--lock`
is installed as-is, which is what a test and an installed app do. Nothing here touches the
network: the resolver gets a fake fetcher and the download finds matching files on disk.
"""

import hashlib
import io
from pathlib import Path
from typing import Any, BinaryIO
from urllib.error import URLError

import pytest

from subsmith import cuda_runtime, models_cli
from subsmith.cli import main
from subsmith.models import ModelError
from subsmith.paths import app_paths

REPO = Path(__file__).resolve().parents[1]
COMMIT = "b" * 40
KOREAN_REPO = "PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx"
DETECTOR_REPO = "PaddlePaddle/PP-OCRv5_mobile_det_onnx"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def payload(repo: str, path: str) -> bytes:
    """Deterministic bytes per artifact, so a test can pre-place a matching file."""
    return f"{repo}:{path}".encode()


class FakeHub:
    """Answers the revision, tree and file reads for any repo the source names."""

    def json(self, url: str) -> Any:
        if "/revision/" in url:
            revision = url.rsplit("/revision/", 1)[1]
            return {"sha": revision.ljust(40, "0")}
        repo = url.split("/api/models/", 1)[1].split("/tree/", 1)[0]
        paths = ("inference.onnx",) if "_det_" in repo else ("inference.onnx", "inference.yml")
        return [
            {
                "path": path,
                "size": len(payload(repo, path)),
                "lfs": {"oid": sha(payload(repo, path)), "size": len(payload(repo, path))},
            }
            for path in paths
        ]

    def read(self, url: str) -> BinaryIO:
        repo = url.split("huggingface.co/", 1)[1].split("/resolve/", 1)[0]
        path = url.rsplit("/", 1)[1]
        return io.BytesIO(payload(repo, path))


def place(directory: Path, name: str, data: bytes) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_bytes(data)


@pytest.fixture(autouse=True)
def cardless_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every models CLI test plans for a card-less machine unless it pins the card itself.

    The fixtures in this module place the mobile files, so the host card must not pick the
    server variant (PR-010); `tests/conftest.py` refuses the un-stubbed host probe.
    """
    monkeypatch.setattr(cuda_runtime, "nvidia_card_present", lambda: False)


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


def test_models_install_generates_the_lock_and_installs_from_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lock = tmp_path / "models.lock"
    models = tmp_path / "models"
    place(models, "ppocrv5_mobile_det.onnx", payload(DETECTOR_REPO, "inference.onnx"))
    place(models, "korean_mobile.onnx", payload(KOREAN_REPO, "inference.onnx"))
    place(models, "korean_mobile.yml", payload(KOREAN_REPO, "inference.yml"))

    code = main(
        [
            "models",
            "install",
            "--source",
            str(REPO / "models.toml"),
            "--lock",
            str(lock),
            "--models-dir",
            str(models),
            "--lang",
            "ko",
        ],
        fetcher=FakeHub(),
    )

    assert code == 0
    assert lock.is_file()
    assert lock.read_text(encoding="utf-8").count("[[file]]") == 10
    output = capsys.readouterr().out
    assert "lock" in output and "10 files" in output
    assert output.count("cached") == 3


def test_models_install_refuses_a_language_the_registry_does_not_carry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lock = tmp_path / "models.lock"
    lock.write_text("# empty\n", encoding="utf-8")

    code = main(
        ["models", "install", "--lock", str(lock), "--lang", "fr"],
        fetcher=FakeHub(),
    )

    assert code == 1
    assert "no language profile for 'fr'" in capsys.readouterr().err


def staged_lock(tmp_path: Path) -> Path:
    """A lock whose files sit beside it, addressed by file:// so no network is needed."""
    det = ("ppocrv5_mobile_det", "det", "det.onnx")
    rec = ("korean_mobile", "rec", "rec.onnx")
    config = ("korean_mobile", "rec-config", "rec.yml")
    rows = []
    for model, role, name in (det, rec, config):
        data = payload(model, name)
        path = tmp_path / "payload" / name
        place(path.parent, name, data)
        rows.append(
            "[[file]]\n"
            f'model = "{model}"\n'
            'variant = "mobile"\n'
            f'role = "{role}"\n'
            f'filename = "{name}"\n'
            f'sha256 = "{sha(data)}"\n'
            f"size = {len(data)}\n"
            f'url = "{path.as_uri()}"\n'
        )
    lock = tmp_path / "models.lock"
    lock.write_text("# a staged lock\n" + "".join(rows), encoding="utf-8")
    return lock


def test_models_install_without_a_source_installs_from_the_packaged_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lock = staged_lock(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "models.toml").write_text("[models]\n[detectors]\n", encoding="utf-8")
    monkeypatch.chdir(elsewhere)
    monkeypatch.setattr(models_cli, "lock_path", lambda: lock)
    monkeypatch.setattr(models_cli, "source_path", lambda: None)

    code = main(["models", "install", "--lang", "ko", "--models-dir", str(tmp_path / "models")])

    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert "cannot read the model source" not in captured.err
    assert not (elsewhere / "models.lock").exists(), "the working directory was regenerated"
    assert f"lock {lock}" in captured.out
    assert captured.out.count("installed") == 3


def test_models_install_regenerates_from_the_checkout_source_from_any_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The checkout is found from the module, so a run from a subdirectory still sees the pins."""
    source = tmp_path / "models.toml"
    source.write_bytes((REPO / "models.toml").read_bytes())
    models = tmp_path / "models"
    place(models, "ppocrv5_mobile_det.onnx", payload(DETECTOR_REPO, "inference.onnx"))
    place(models, "korean_mobile.onnx", payload(KOREAN_REPO, "inference.onnx"))
    place(models, "korean_mobile.yml", payload(KOREAN_REPO, "inference.yml"))
    elsewhere = tmp_path / "tests"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setattr(models_cli, "source_path", lambda: source)

    code = main(
        ["models", "install", "--lang", "ko", "--models-dir", str(models)],
        fetcher=FakeHub(),
    )

    assert code == 0, capsys.readouterr().err
    written = source.with_name("models.lock")
    assert written.is_file()
    assert written.read_text(encoding="utf-8").count("[[file]]") == 10
    assert "10 files" in capsys.readouterr().out


def test_models_install_refuses_cleanly_for_missing_lock_unreachable_resolver_or_unwritable_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    empty = tmp_path / "cwd"
    empty.mkdir()
    monkeypatch.chdir(empty)

    def missing() -> Path:
        raise ModelError("no model lock is installed; reinstall subsmith")

    monkeypatch.setattr(models_cli, "lock_path", missing)
    monkeypatch.setattr(models_cli, "source_path", lambda: None)
    code = main(["models", "install", "--lang", "ko", "--models-dir", str(tmp_path / "models")])
    assert code == 1
    assert "no model lock is installed" in capsys.readouterr().err

    class Offline:
        def json(self, url: str) -> Any:
            raise URLError("connection refused")

        def read(self, url: str) -> BinaryIO:
            raise URLError("connection refused")

    source = tmp_path / "offline" / "models.toml"
    source.parent.mkdir()
    source.write_bytes((REPO / "models.toml").read_bytes())
    monkeypatch.setattr(models_cli, "source_path", lambda: source)
    code = main(
        ["models", "install", "--lang", "ko", "--models-dir", str(tmp_path / "models")],
        fetcher=Offline(),
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "cannot resolve the pins in" in captured.err
    assert "Traceback" not in captured.err
    assert not source.with_name("models.lock").exists()

    readonly_source = tmp_path / "readonly" / "models.toml"
    readonly_source.parent.mkdir()
    readonly_source.write_bytes((REPO / "models.toml").read_bytes())
    monkeypatch.setattr(models_cli, "source_path", lambda: readonly_source)

    def refused(path: Path, rows: Any) -> None:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(models_cli, "write_lock", refused)
    code = main(
        ["models", "install", "--lang", "ko", "--models-dir", str(tmp_path / "models")],
        fetcher=FakeHub(),
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "cannot write" in captured.err
    assert "Traceback" not in captured.err


def test_models_install_default_picks_the_server_build_on_an_nvidia_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """PR-007: the default install serves the server build a GPU auto run asks for."""
    rows = (
        ("ppocrv5_mobile_det", "mobile", "det", "det_mobile.onnx"),
        ("ppocrv5_server_det", "server", "det", "det_server.onnx"),
        ("english_mobile", "mobile", "rec", "english_mobile.onnx"),
        ("english_mobile", "mobile", "rec-config", "english_mobile.yml"),
        ("multilingual_server", "server", "rec", "multilingual_server.onnx"),
        ("multilingual_server", "server", "rec-config", "multilingual_server.yml"),
    )
    parts = ["# a staged lock"]
    for model, variant, role, name in rows:
        data = payload(model, role)
        path = tmp_path / "payload" / name
        place(path.parent, name, data)
        parts.append(
            "\n[[file]]\n"
            f'model = "{model}"\n'
            f'variant = "{variant}"\n'
            f'role = "{role}"\n'
            f'filename = "{name}"\n'
            f'sha256 = "{sha(data)}"\n'
            f"size = {len(data)}\n"
            f'url = "{path.as_uri()}"'
        )
    lock = tmp_path / "models.lock"
    lock.write_text("\n".join(parts) + "\n", encoding="utf-8")
    # The default CPU onnxruntime package lists no accelerator; the card is what decides.
    monkeypatch.setattr(models_cli, "prefer_server", lambda: False)
    monkeypatch.setattr(cuda_runtime, "nvidia_card_present", lambda: True)

    models = tmp_path / "models"
    code = main(
        [
            "models",
            "install",
            "--lock",
            str(lock),
            "--lang",
            "en",
            "--models-dir",
            str(models),
        ]
    )

    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert f"en: {models} (server)" in captured.out
    assert sorted(path.name for path in models.iterdir()) == [
        "det_server.onnx",
        "multilingual_server.onnx",
        "multilingual_server.yml",
    ]

    mobile_models = tmp_path / "mobile-models"
    code = main(
        [
            "models",
            "install",
            "--lock",
            str(lock),
            "--lang",
            "en",
            "--mobile",
            "--models-dir",
            str(mobile_models),
        ]
    )
    captured = capsys.readouterr()
    assert code == 0, captured.err
    assert f"en: {mobile_models} (mobile)" in captured.out
    assert sorted(path.name for path in mobile_models.iterdir()) == [
        "det_mobile.onnx",
        "english_mobile.onnx",
        "english_mobile.yml",
    ]


def test_models_install_and_status_default_choice_reaches_the_guarded_card_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR-010: the default suite's guard intercepts the card probe the default path consults."""

    def refuse() -> bool:
        raise AssertionError("the default suite must not probe the host for an NVIDIA card")

    monkeypatch.setattr(cuda_runtime, "nvidia_card_present", refuse)
    models = tmp_path / "models"
    for argv in (
        ["models", "status", "--lang", "ko", "--models-dir", str(models)],
        [
            "models",
            "install",
            "--lang",
            "ko",
            "--lock",
            str(tmp_path / "models.lock"),
            "--models-dir",
            str(models),
        ],
    ):
        with pytest.raises(AssertionError, match="must not probe the host"):
            main(argv)
    assert not models.exists()


def test_models_status_verifies_the_bytes_against_the_lock(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lock = tmp_path / "models.lock"
    models = tmp_path / "models"
    place(models, "ppocrv5_mobile_det.onnx", payload(DETECTOR_REPO, "inference.onnx"))
    place(models, "korean_mobile.onnx", payload(KOREAN_REPO, "inference.onnx"))
    place(models, "korean_mobile.yml", payload(KOREAN_REPO, "inference.yml"))
    assert (
        main(
            [
                "models",
                "install",
                "--source",
                str(REPO / "models.toml"),
                "--lock",
                str(lock),
                "--models-dir",
                str(models),
                "--lang",
                "ko",
            ],
            fetcher=FakeHub(),
        )
        == 0
    )
    capsys.readouterr()
    size = len(payload(KOREAN_REPO, "inference.onnx"))
    (models / "korean_mobile.onnx").write_bytes(b"x" * size)

    assert (
        main(
            [
                "models",
                "status",
                "--lang",
                "ko",
                "--verify",
                "--lock",
                str(lock),
                "--models-dir",
                str(models),
            ]
        )
        == 0
    )
    output = capsys.readouterr().out

    assert output.count("verified") == 2
    assert output.count("corrupt") == 1
