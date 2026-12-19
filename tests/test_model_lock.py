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
from subsmith.languages.profiles import LanguageRegistry
from subsmith.model_lock import (
    SourceModel,
    build_lock,
    check_lock,
    detector_ids,
    load_source,
    lock_text,
    referenced_models,
    resolve,
    write_lock,
)
from subsmith.models import ModelError, load_lock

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


def test_the_shipped_source_names_every_model() -> None:
    models = load_source(REPO / "models.toml")

    assert {model.model for model in models} == {
        "korean_mobile",
        "english_mobile",
        "multilingual_mobile",
        "multilingual_server",
        "ppocrv5_mobile_det",
        "ppocrv5_server_det",
    }
    assert set(detector_ids(REPO / "models.toml")) == {
        "ppocrv5_mobile_det",
        "ppocrv5_server_det",
    }


def test_every_source_model_is_named_by_a_profile_or_a_detector() -> None:
    models = {model.model for model in load_source(REPO / "models.toml")}
    profiles = {
        str(profile.tag): profile.onscreen.recognisers
        for profile in LanguageRegistry.load().profiles.values()
        if profile.onscreen.recognisers
    }

    named = referenced_models(profiles, detector_ids(REPO / "models.toml"))

    assert named == models, "a pin nothing names, or a name with no pin"


def test_every_lock_row_matches_its_pin() -> None:
    models = load_source(REPO / "models.toml")
    rows = load_lock(REPO / "models.lock")

    for model in models:
        mine = [row for row in rows if row.model == model.model]
        assert mine, f"{model.model} is pinned but absent from the lock"
        expected = {f"{model.model}{Path(path).suffix}" for path in model.paths}
        assert {row.filename for row in mine} == expected
        for row in mine:
            assert f"/{model.repo}/resolve/{row.revision}/" in row.url
            assert row.revision.startswith(model.revision), "a pin moved without a new lock"
            assert row.variant == model.variant


# --- what the source refuses --------------------------------------------------------------


def test_a_pin_that_is_not_repo_at_revision_is_refused(tmp_path: Path) -> None:
    path = source_file(
        tmp_path,
        '[models.a]\nrepo = "PaddlePaddle/a"\nrole = "det"\n[detectors]\nmobile = "a"\n',
    )

    with pytest.raises(ModelError, match="is not 'owner/repo@revision'"):
        load_source(path)


def test_an_unknown_role_is_refused(tmp_path: Path) -> None:
    path = source_file(
        tmp_path,
        '[models.a]\nrepo = "o/a_mobile_rec@abcdef1"\nrole = "weights"\n'
        '[detectors]\nmobile = "a"\n',
    )

    with pytest.raises(ModelError, match="role must be one of"):
        load_source(path)


def test_a_variant_that_contradicts_the_repo_is_refused(tmp_path: Path) -> None:
    path = source_file(
        tmp_path,
        '[models.a]\nrepo = "o/a_mobile_rec@abcdef1"\nrole = "rec"\nvariant = "server"\n'
        '[detectors]\nmobile = "a"\n',
    )

    with pytest.raises(ModelError, match="contradicts its repo name"):
        load_source(path)


def test_a_repo_without_a_variant_marker_needs_one(tmp_path: Path) -> None:
    path = source_file(
        tmp_path,
        '[models.a]\nrepo = "acme/weights@abcdef1"\nrole = "rec"\n[detectors]\nmobile = "a"\n',
    )

    with pytest.raises(ModelError, match="has no variant in its repo name"):
        load_source(path)


def test_a_detector_that_is_not_a_detector_model_is_refused(tmp_path: Path) -> None:
    path = source_file(
        tmp_path,
        '[models.a]\nrepo = "o/a_mobile_rec@abcdef1"\nrole = "rec"\n[detectors]\nmobile = "a"\n',
    )

    with pytest.raises(ModelError, match="has role 'rec'"):
        load_source(path)


def test_a_detector_whose_variant_disagrees_is_refused(tmp_path: Path) -> None:
    path = source_file(
        tmp_path,
        '[models.a]\nrepo = "o/a_mobile_det@abcdef1"\nrole = "det"\n[detectors]\nserver = "a"\n',
    )

    with pytest.raises(ModelError, match="is a mobile build, not server"):
        load_source(path)


def test_a_paths_list_that_repeats_a_file_is_refused(tmp_path: Path) -> None:
    path = source_file(
        tmp_path,
        '[models.a]\nrepo = "o/a_mobile_rec@abcdef1"\nrole = "rec"\n'
        'paths = ["inference.onnx", "inference.onnx"]\n[detectors]\nmobile = "a"\n',
    )

    with pytest.raises(ModelError, match="repeats a file"):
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


def test_a_path_the_repo_does_not_have_is_refused() -> None:
    hub = FakeHub({"inference.onnx": b"x"})

    with pytest.raises(ModelError, match=r"has no 'inference\.yml'"):
        resolve(rec_source(), hub)


def test_a_detector_gets_one_file_and_a_recogniser_gets_its_config() -> None:
    hub = FakeHub({"inference.onnx": b"x", "inference.yml": b"y"})
    detector = rec_source(model="ppocrv5_mobile_det", role="det", paths=("inference.onnx",))

    rows = resolve(detector, hub)

    assert [(row.filename, row.role) for row in rows] == [("ppocrv5_mobile_det.onnx", "det")]


def test_a_paths_override_is_honoured() -> None:
    hub = FakeHub({"model.onnx": b"x"})
    source = rec_source(paths=("model.onnx",))

    rows = resolve(source, hub)

    assert [row.filename for row in rows] == ["korean_mobile.onnx"]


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


def test_an_unknown_key_in_a_pin_is_refused(tmp_path: Path) -> None:
    path = source_file(
        tmp_path,
        '[models.a]\nrepo = "o/a_mobile_rec@abcdef1"\nrole = "rec"\nvariantt = "server"\n'
        '[detectors]\nmobile = "a"\n',
    )

    with pytest.raises(ModelError, match="has unknown key variantt"):
        load_source(path)


def test_an_unknown_table_is_refused(tmp_path: Path) -> None:
    path = source_file(
        tmp_path,
        '[models.a]\nrepo = "o/a_mobile_rec@abcdef1"\nrole = "rec"\n'
        '[detectors]\nmobile = "a"\n[mirrors]\nx = "y"\n',
    )

    with pytest.raises(ModelError, match="unknown table mirrors"):
        load_source(path)


def test_a_resolved_commit_the_pin_is_not_a_prefix_of_is_refused() -> None:
    class WrongCommit(FakeHub):
        def json(self, url: Any) -> Any:
            if "/revision/" in url:
                return {"sha": COMMIT}
            return super().json(url)

    hub = WrongCommit({"inference.onnx": b"x", "inference.yml": b"y"})

    with pytest.raises(ModelError, match="which it is not a prefix of"):
        resolve(rec_source(revision="bbbbbbb"), hub)


def test_writing_and_checking_the_lock(tmp_path: Path) -> None:
    lock = tmp_path / "models.lock"
    rows = [
        row
        for row in resolve(rec_source(), FakeHub({"inference.onnx": b"x", "inference.yml": b"y"}))
    ]

    write_lock(lock, rows)

    check_lock(lock, rows)
    lock.write_text(lock.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ModelError, match="is stale"):
        check_lock(lock, rows)


def test_a_stale_lock_names_a_command_the_cli_has(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lock = tmp_path / "models.lock"
    rows = [
        row
        for row in resolve(rec_source(), FakeHub({"inference.onnx": b"x", "inference.yml": b"y"}))
    ]
    write_lock(lock, rows)
    lock.write_text(lock.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(ModelError) as raised:
        check_lock(lock, rows)

    assert "subsmith-cli models install" in str(raised.value)

    # Advice is only worth giving if the command it names exists: `install` regenerates the
    # lock in a checkout, so its own help path has to answer for that name.
    with pytest.raises(SystemExit) as exited:
        main(["models", "install", "--help"])
    assert exited.value.code == 0
    assert "subsmith-cli models install" in capsys.readouterr().out
