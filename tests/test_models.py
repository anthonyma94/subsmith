"""The model catalogue: what is pinned, which files a language gets, and the download.

OS10.7 is the fetch: every byte is verified against the manifest, nothing unverified is
installed, a second run downloads nothing, and the repository holds no model file. The
catalogue names no language in code; a language is a tag in the data, so a new pair is a
data change and an unknown language is refused by name instead of served another's weights.

Nothing here touches the network: a download is a `file://` URL or an injected opener.
"""

import importlib
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import BinaryIO

import pytest

import subsmith.models
from subsmith.languages.profiles import LanguageRegistry
from subsmith.models import (
    MANIFEST_PATH,
    ModelError,
    ModelSpec,
    ensure_ocr,
    install,
    load_manifest,
    ocr_files,
    ocr_languages,
    ocr_status,
    prefer_server,
)
from subsmith.paths import app_paths

REPO = Path(__file__).resolve().parents[1]


# --- helpers ---------------------------------------------------------------------------


Pinned = tuple[str, int, str, str, str, str, str]


def write_manifest(tmp_path: Path, *specs: Pinned) -> Path:
    """A manifest built from pinned field tuples, one line each."""
    path = tmp_path / "test.manifest"
    text = "".join(" ".join(str(field) for field in spec) + "\n" for spec in specs)
    path.write_text(text, encoding="utf-8")
    return path


def write_raw(tmp_path: Path, text: str) -> Path:
    """A manifest written by hand, for the lines the loader must refuse."""
    path = tmp_path / "bad.manifest"
    path.write_text(text, encoding="utf-8")
    return path


def sha256_of(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def pinned(
    payload: Path, name: str, *, tag: str = "ko", role: str = "rec", variant: str = "mobile"
) -> Pinned:
    return (sha256_of(payload), payload.stat().st_size, name, payload.as_uri(), tag, variant, role)


def language_payloads(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Files shaped like a detector and a recogniser pair, as real payloads on disk."""
    det = tmp_path / "det.onnx"
    rec = tmp_path / "rec.onnx"
    config = tmp_path / "rec.yml"
    det.write_bytes(b"det bytes")
    rec.write_bytes(b"rec bytes")
    config.write_text("PostProcess:\n  character_dict:\n  - a\n", encoding="utf-8")
    return det, rec, config


def catalogue(tmp_path: Path, *, tag: str = "ko", variants: Sequence[str] = ("mobile",)) -> Path:
    det, rec, config = language_payloads(tmp_path)
    detectors = [
        pinned(
            det,
            "det.onnx" if len(variants) == 1 else f"det_{variant}.onnx",
            tag="*",
            role="det",
            variant=variant,
        )
        for variant in variants
    ]
    lines = [
        *detectors,
        pinned(rec, "rec.onnx", tag=tag),
        pinned(config, "rec.yml", tag=tag, role="rec-config"),
    ]
    return write_manifest(tmp_path, *lines)


# --- the shipped catalogue ---------------------------------------------------------------


def test_the_manifest_ships_inside_the_package_so_an_installed_app_reads_it() -> None:
    module_file = importlib.import_module("subsmith.models").__file__
    assert module_file is not None
    package = Path(module_file).parent

    assert package / "models.manifest" == MANIFEST_PATH
    assert MANIFEST_PATH.is_file()


def test_the_shipped_catalogue_pins_a_mobile_and_a_server_detector() -> None:
    specs = load_manifest()

    detectors = {spec.variant for spec in specs if spec.role == "det"}
    assert detectors == {"mobile", "server"}
    assert all(spec.tag == "*" for spec in specs if spec.role == "det")


def test_every_pinned_url_names_a_revision_not_a_branch() -> None:
    specs = load_manifest()

    assert all(spec.url.startswith("https://huggingface.co/") for spec in specs)
    assert all("/resolve/" in spec.url for spec in specs)
    assert not any("/resolve/main/" in spec.url for spec in specs)


def test_every_shipped_language_has_a_recogniser_and_one_config() -> None:
    shipped = LanguageRegistry.load().supported()

    assert set(shipped) <= set(ocr_languages())
    for language in shipped:
        files = ocr_files(language)
        assert files.rec.role == "rec"
        assert files.config.stem == files.rec.stem
        assert files.config.tag == files.rec.tag


# --- what the manifest refuses -----------------------------------------------------------


def test_a_line_with_the_wrong_field_count_is_refused(tmp_path: Path) -> None:
    path = write_raw(tmp_path, f"{'0' * 64} 1 det.onnx https://example.test/det.onnx\n")

    with pytest.raises(
        ModelError, match=r"has 4 fields.*sha256 size filename url tag variant role"
    ):
        load_manifest(path)


def test_an_unknown_role_is_refused(tmp_path: Path) -> None:
    path = write_raw(tmp_path, f"{'0' * 64} 1 a.onnx https://example.test/a * mobile weights\n")

    with pytest.raises(ModelError, match="role 'weights'"):
        load_manifest(path)


def test_an_unknown_variant_is_refused(tmp_path: Path) -> None:
    path = write_raw(tmp_path, f"{'0' * 64} 1 a.onnx https://example.test/a * large det\n")

    with pytest.raises(ModelError, match="variant 'large'"):
        load_manifest(path)


def test_a_recogniser_without_a_config_is_refused(tmp_path: Path) -> None:
    det, rec, _ = language_payloads(tmp_path)
    path = write_manifest(
        tmp_path,
        pinned(det, "det.onnx", tag="*", role="det"),
        pinned(rec, "rec.onnx"),
    )

    with pytest.raises(ModelError, match="exactly one rec-config"):
        load_manifest(path)


def test_a_config_without_a_recogniser_is_refused(tmp_path: Path) -> None:
    det, _, config = language_payloads(tmp_path)
    path = write_manifest(
        tmp_path,
        pinned(det, "det.onnx", tag="*", role="det"),
        pinned(config, "rec.yml", role="rec-config"),
    )

    with pytest.raises(ModelError, match="no recogniser beside it"):
        load_manifest(path)


def test_a_duplicate_filename_is_refused(tmp_path: Path) -> None:
    det, rec, config = language_payloads(tmp_path)
    path = write_manifest(
        tmp_path,
        pinned(det, "a.onnx", tag="*", role="det"),
        pinned(det, "a.onnx", tag="*", role="det"),
        pinned(rec, "rec.onnx"),
        pinned(config, "rec.yml", role="rec-config"),
    )

    with pytest.raises(ModelError, match="already pinned"):
        load_manifest(path)


def test_a_url_that_is_not_https_or_file_is_refused(tmp_path: Path) -> None:
    path = write_raw(tmp_path, f"{'0' * 64} 1 a.onnx http://example.test/a * mobile det\n")

    with pytest.raises(ModelError, match="not https or file"):
        load_manifest(path)


def test_a_detector_tagged_with_a_language_is_refused(tmp_path: Path) -> None:
    det, _, _ = language_payloads(tmp_path)
    path = write_manifest(tmp_path, pinned(det, "det.onnx", tag="ko", role="det"))

    with pytest.raises(ModelError, match="a det model is shared"):
        load_manifest(path)


# --- which files a language gets ---------------------------------------------------------


def test_a_language_takes_the_mobile_detector_and_its_own_recogniser() -> None:
    files = ocr_files("ko")

    assert files.det.variant == "mobile"
    assert files.rec.tag == "ko"
    assert files.rec.variant == "mobile"


def test_a_language_takes_the_server_detector_when_asked_and_keeps_its_recogniser() -> None:
    files = ocr_files("ko", server=True)

    assert files.det.variant == "server"
    assert files.rec.tag == "ko", "a server detector never swaps the language's recogniser"


def test_the_recogniser_falls_back_to_the_pinned_variant_when_no_server_one_exists() -> None:
    assert ocr_files("ko", server=True).rec.variant == "mobile"


def test_a_language_the_catalogue_does_not_cover_is_refused_by_name() -> None:
    with pytest.raises(ModelError, match=r"no on-screen recogniser is pinned for 'ja'"):
        ocr_files("ja")


def test_the_default_directory_is_the_app_data_models_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))

    assert ocr_files("ko").directory == app_paths().models
    assert app_paths().models == tmp_path / "xdg" / "subsmith" / "models"


def test_prefer_server_reads_what_the_runtime_lists() -> None:
    assert prefer_server(("CPUExecutionProvider", "CUDAExecutionProvider"))
    assert not prefer_server(("AzureExecutionProvider", "CPUExecutionProvider"))


# --- the download ------------------------------------------------------------------------


def test_install_verifies_and_installs_a_file(tmp_path: Path) -> None:
    _, rec, _ = language_payloads(tmp_path)
    specs = load_manifest(catalogue(tmp_path))
    target = tmp_path / "models"

    written = install(specs, target)

    assert {path.name for path in written} == {"det.onnx", "rec.onnx", "rec.yml"}
    assert (target / "rec.onnx").read_bytes() == rec.read_bytes()


def test_install_refuses_a_checksum_mismatch_and_leaves_nothing(tmp_path: Path) -> None:
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"the pinned bytes")
    spec = ModelSpec(
        sha256="0" * 64,
        size=payload.stat().st_size,
        filename="model.onnx",
        url=payload.as_uri(),
        tag="ko",
        variant="mobile",
        role="rec",
    )
    target = tmp_path / "models"

    with pytest.raises(ModelError, match=r"is not the pinned model\.onnx"):
        install((spec,), target)

    assert not (target / "model.onnx").exists()
    assert list(target.glob(".*")) == [], "a refused download leaves no partial file"


def test_install_serves_a_verified_file_from_the_cache(tmp_path: Path) -> None:
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"the pinned bytes")
    spec = ModelSpec(
        sha256=sha256_of(payload),
        size=payload.stat().st_size,
        filename="model.onnx",
        url=payload.as_uri(),
        tag="ko",
        variant="mobile",
        role="rec",
    )
    target = tmp_path / "models"
    install((spec,), target)
    payload.unlink()

    def forbidden(url: str) -> BinaryIO:
        raise AssertionError(f"a cached file was downloaded again from {url}")

    assert install((spec,), target, opener=forbidden) == ()


def test_install_refuses_to_replace_an_installed_file_that_does_not_match(tmp_path: Path) -> None:
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"the pinned bytes")
    spec = ModelSpec(
        sha256=sha256_of(payload),
        size=payload.stat().st_size,
        filename="model.onnx",
        url=payload.as_uri(),
        tag="ko",
        variant="mobile",
        role="rec",
    )
    target = tmp_path / "models"
    target.mkdir()
    (target / "model.onnx").write_bytes(b"a stale copy")

    with pytest.raises(ModelError, match="delete it or pass --force"):
        install((spec,), target)

    assert (target / "model.onnx").read_bytes() == b"a stale copy"


def test_install_replaces_a_mismatched_file_only_with_force(tmp_path: Path) -> None:
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"the pinned bytes")
    spec = ModelSpec(
        sha256=sha256_of(payload),
        size=payload.stat().st_size,
        filename="model.onnx",
        url=payload.as_uri(),
        tag="ko",
        variant="mobile",
        role="rec",
    )
    target = tmp_path / "models"
    target.mkdir()
    (target / "model.onnx").write_bytes(b"a stale copy")

    install((spec,), target, force=True)

    assert (target / "model.onnx").read_bytes() == b"the pinned bytes"


# --- the lazy fetch a run performs -------------------------------------------------------


def test_ensure_ocr_downloads_only_what_is_missing_and_then_serves_it(
    tmp_path: Path,
) -> None:
    det, rec, config = language_payloads(tmp_path)
    path = catalogue(tmp_path)
    target = tmp_path / "models"
    target.mkdir()
    (target / "det.onnx").write_bytes(det.read_bytes())

    files = ensure_ocr("ko", directory=target, server=False, manifest=path)

    assert files.missing() == ()
    assert (target / "rec.onnx").read_bytes() == rec.read_bytes()
    assert (target / "rec.yml").read_text(encoding="utf-8") == config.read_text(encoding="utf-8")


def test_the_server_detector_is_chosen_when_the_machine_asks_for_it(tmp_path: Path) -> None:
    manifest = catalogue(tmp_path, variants=("mobile", "server"))

    server = ocr_files("ko", tmp_path, server=True, manifest=manifest)
    mobile = ocr_files("ko", tmp_path, server=False, manifest=manifest)

    assert (server.det.filename, server.det.variant) == ("det_server.onnx", "server")
    assert (mobile.det.filename, mobile.det.variant) == ("det_mobile.onnx", "mobile")
    assert server.rec.variant == "mobile", "a detector variant never swaps the recogniser"


def test_ensure_ocr_names_the_fetch_command_when_downloads_are_off(tmp_path: Path) -> None:
    with pytest.raises(ModelError, match=r"subsmith-cli models fetch --lang ko"):
        ensure_ocr("ko", directory=tmp_path, server=False, allow_download=False)


# --- status ------------------------------------------------------------------------------


def test_status_reports_missing_files_without_downloading(tmp_path: Path) -> None:
    statuses = ocr_status("ko", directory=tmp_path, server=False)
    pinned_names = [spec.filename for spec in ocr_files("ko").specs]

    assert [status.present for status in statuses] == [False, False, False]
    assert [status.filename for status in statuses] == pinned_names


def test_status_verifies_the_bytes_only_when_asked(tmp_path: Path) -> None:
    files = ocr_files("ko", tmp_path, server=False)
    files.det_path.write_bytes(b"not the pinned bytes")

    unverified = ocr_status("ko", directory=tmp_path, server=False)
    verified = ocr_status("ko", directory=tmp_path, server=False, verify=True)

    assert unverified[0].verified is False
    assert verified[0].verified is False
    assert verified[0].present is True


# --- whisper -----------------------------------------------------------------------------


def test_whisper_status_is_none_when_the_model_is_not_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def absent(*args: object, **kwargs: object) -> str:
        raise OSError("not in the cache")

    monkeypatch.setattr("faster_whisper.utils.download_model", absent)

    assert subsmith.models.whisper_status("small") is None


def test_fetch_whisper_returns_the_path_the_library_downloaded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[str] = []

    def present(model: str, **kwargs: object) -> str:
        seen.append(model)
        return str(tmp_path / "whisper-small")

    monkeypatch.setattr("faster_whisper.utils.download_model", present)

    assert subsmith.models.fetch_whisper("small") == tmp_path / "whisper-small"
    assert seen == ["small"]


# --- the invariant the refactor exists for ------------------------------------------------


def test_the_onscreen_package_names_no_model_file_and_no_shipped_language() -> None:
    names = [profile.name.lower() for profile in LanguageRegistry.load().profiles.values()]
    filenames = [spec.filename for spec in load_manifest()]
    sources = sorted((REPO / "src" / "subsmith" / "onscreen").glob("*.py"))

    assert sources
    for source in sources:
        text = source.read_text(encoding="utf-8").lower()
        for filename in filenames:
            assert filename.lower() not in text, f"{source.name} names the model {filename}"
        for name in names:
            assert name not in text, f"{source.name} names the language {name}"


def test_no_model_file_is_committed() -> None:
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.split()
    model_suffixes = {".onnx", ".pdmodel", ".pdiparams", ".pth", ".pt", ".ckpt", ".safetensors"}

    assert [name for name in tracked if Path(name).suffix in model_suffixes] == []
