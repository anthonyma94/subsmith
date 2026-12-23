"""The model source and the generator: pins in, lock out, no network in the test.

`models.toml` names an artifact by `owner/repo@revision`; the generator resolves the full
commit, the size and the sha256 against the Hub and writes `models.lock`. A fake fetcher
answers the two API reads, so the metadata path and the small-file hash path are exercised
without a request.
"""

import hashlib
import io
from pathlib import Path
from typing import Any, BinaryIO

import pytest

from subsmith.cli import main
from subsmith.model_lock import (
    SourceModel,
    build_lock,
    check_lock,
    load_source,
    lock_text,
    resolve,
    write_lock,
)
from subsmith.models import ModelError

REPO = Path(__file__).resolve().parents[1]
COMMIT = "a" * 40


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeHub:
    """Two API reads and a file read, answered from memory."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files
        self.reads: list[str] = []
        self.calls: list[str] = []

    def json(self, url: str) -> Any:
        self.calls.append(url)
        if "/revision/" in url:
            revision = url.rsplit("/revision/", 1)[1]
            return {"sha": revision.ljust(40, "0")}
        rows = []
        for name, data in self.files.items():
            entry: dict[str, Any] = {"path": name, "size": len(data)}
            if name.endswith(".onnx"):
                entry["lfs"] = {"oid": sha(data), "size": len(data)}
            rows.append(entry)
        return rows

    def read(self, url: str) -> BinaryIO:
        self.reads.append(url)
        for name, data in self.files.items():
            if url.endswith("/" + name):
                return io.BytesIO(data)
        raise AssertionError(f"unexpected read {url}")


def source_file(tmp_path: Path, body: str) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / "models.toml"
    path.write_text(body, encoding="utf-8")
    return path


def rec_source(**overrides: Any) -> SourceModel:
    values: dict[str, Any] = {
        "model": "korean_mobile",
        "repo": "PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx",
        "revision": "5c6f574",
        "role": "rec",
        "variant": "mobile",
        "paths": ("inference.onnx", "inference.yml"),
    }
    values.update(overrides)
    return SourceModel(**values)


# --- the shipped source and lock ---------------------------------------------------------


# --- what the source refuses --------------------------------------------------------------


def test_a_source_pin_refuses_a_malformed_repo_role_or_variant(tmp_path: Path) -> None:
    cases = [
        (
            '[models.a]\nrepo = "PaddlePaddle/a"\nrole = "det"\n[detectors]\nmobile = "a"\n',
            "is not 'owner/repo@revision'",
        ),
        (
            '[models.a]\nrepo = "o/a_mobile_rec@abcdef1"\nrole = "weights"\n'
            '[detectors]\nmobile = "a"\n',
            "role must be one of",
        ),
        (
            '[models.a]\nrepo = "o/a_mobile_rec@abcdef1"\nrole = "rec"\nvariant = "server"\n'
            '[detectors]\nmobile = "a"\n',
            "contradicts its repo name",
        ),
        (
            '[models.a]\nrepo = "acme/weights@abcdef1"\nrole = "rec"\n[detectors]\nmobile = "a"\n',
            "has no variant in its repo name",
        ),
    ]
    for index, (body, match) in enumerate(cases):
        path = source_file(tmp_path / str(index), body)
        with pytest.raises(ModelError, match=match):
            load_source(path)


def test_source_detectors_paths_and_unknown_keys_or_tables_are_refused(tmp_path: Path) -> None:
    cases = [
        (
            '[models.a]\nrepo = "o/a_mobile_rec@abcdef1"\nrole = "rec"\n'
            '[detectors]\nmobile = "a"\n',
            "has role 'rec'",
        ),
        (
            '[models.a]\nrepo = "o/a_mobile_det@abcdef1"\nrole = "det"\n'
            '[detectors]\nserver = "a"\n',
            "is a mobile build, not server",
        ),
        (
            '[models.a]\nrepo = "o/a_mobile_rec@abcdef1"\nrole = "rec"\n'
            'paths = ["inference.onnx", "inference.onnx"]\n[detectors]\nmobile = "a"\n',
            "repeats a file",
        ),
        (
            '[models.a]\nrepo = "o/a_mobile_rec@abcdef1"\nrole = "rec"\nvariantt = "server"\n'
            '[detectors]\nmobile = "a"\n',
            "has unknown key variantt",
        ),
        (
            '[models.a]\nrepo = "o/a_mobile_rec@abcdef1"\nrole = "rec"\n'
            '[detectors]\nmobile = "a"\n[mirrors]\nx = "y"\n',
            "unknown table mirrors",
        ),
    ]
    for index, (body, match) in enumerate(cases):
        path = source_file(tmp_path / str(index), body)
        with pytest.raises(ModelError, match=match):
            load_source(path)


# --- resolving one pin --------------------------------------------------------------------


def test_the_lfs_metadata_supplies_the_hash_without_a_download() -> None:
    hub = FakeHub(
        {
            "inference.onnx": b"the onnx bytes",
            "inference.yml": b"character_dict:\n- a\n",
        }
    )

    rows = resolve(rec_source(), hub)

    onnx, _config = rows
    assert (onnx.sha256, onnx.size) == (
        sha(b"the onnx bytes"),
        len(b"the onnx bytes"),
    )
    assert [row.role for row in rows] == ["rec", "rec-config"]
    resolved = "5c6f574".ljust(40, "0")
    assert hub.reads == [
        "https://huggingface.co/PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx/resolve/"
        f"{resolved}/inference.yml"
    ], "only the non-LFS file is fetched"


def test_resolve_handles_detectors_path_overrides_and_missing_paths(tmp_path: Path) -> None:
    hub = FakeHub({"inference.onnx": b"x", "inference.yml": b"y"})
    detector = rec_source(model="ppocrv5_mobile_det", role="det", paths=("inference.onnx",))
    assert [(row.filename, row.role) for row in resolve(detector, hub)] == [
        ("ppocrv5_mobile_det.onnx", "det")
    ]

    override = FakeHub({"model.onnx": b"x"})
    assert [row.filename for row in resolve(rec_source(paths=("model.onnx",)), override)] == [
        "korean_mobile.onnx"
    ]

    with pytest.raises(ModelError, match=r"has no 'inference\.yml'"):
        resolve(rec_source(), FakeHub({"inference.onnx": b"x"}))


# --- the lock file -------------------------------------------------------------------------


def test_the_lock_is_rendered_in_a_stable_order() -> None:
    hub = FakeHub({"inference.onnx": b"x", "inference.yml": b"y"})
    models = [
        rec_source(model="zeta"),
        rec_source(model="alpha"),
    ]

    first = lock_text(build_lock(models, fetcher=hub))
    second = lock_text(build_lock(models, fetcher=hub))

    assert first == second
    assert first.index('model = "alpha"') < first.index('model = "zeta"')


def test_a_resolved_commit_the_pin_is_not_a_prefix_of_is_refused() -> None:
    class WrongCommit(FakeHub):
        def json(self, url: Any) -> Any:
            if "/revision/" in url:
                return {"sha": COMMIT}
            return super().json(url)

    hub = WrongCommit({"inference.onnx": b"x", "inference.yml": b"y"})

    with pytest.raises(ModelError, match="which it is not a prefix of"):
        resolve(rec_source(revision="bbbbbbb"), hub)


def test_writing_checking_and_a_stale_lock_names_a_cli_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lock = tmp_path / "models.lock"
    rows = [
        row
        for row in resolve(rec_source(), FakeHub({"inference.onnx": b"x", "inference.yml": b"y"}))
    ]

    write_lock(lock, rows)
    check_lock(lock, rows)
    lock.write_text(lock.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ModelError, match="is stale") as raised:
        check_lock(lock, rows)

    assert "subsmith-cli models install" in str(raised.value)
    with pytest.raises(SystemExit) as exited:
        main(["models", "install", "--help"])
    assert exited.value.code == 0
    assert "subsmith-cli models install" in capsys.readouterr().out
