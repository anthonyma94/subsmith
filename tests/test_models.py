"""The model catalogue: what is pinned, which files a language gets, and the download.

OS10.7 is the fetch: every byte is verified against the manifest, nothing unverified is
installed, a second run downloads nothing, and the repository holds no model file. The
catalogue names models, not languages; a language profile lists the recognisers it may use,
and the machine takes the best build it can run. An unknown model is refused by name
instead of served another language's weights.

Nothing here touches the network: a download is a `file://` URL or an injected opener.
"""

import hashlib
import importlib
import subprocess
from collections.abc import Sequence
from http.client import IncompleteRead
from pathlib import Path
from typing import BinaryIO, cast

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
    ocr_models,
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
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pinned(
    payload: Path,
    name: str,
    *,
    model: str = "korean_mobile",
    role: str = "rec",
    variant: str = "mobile",
) -> Pinned:
    return (
        sha256_of(payload),
        payload.stat().st_size,
        name,
        payload.as_uri(),
        model,
        variant,
        role,
    )


def spec_for(payload: Path, *, name: str = "model.onnx", model: str = "korean_mobile") -> ModelSpec:
    return ModelSpec(
        sha256=sha256_of(payload),
        size=payload.stat().st_size,
        filename=name,
        url=payload.as_uri(),
        model=model,
        variant="mobile",
        role="rec",
    )


def language_payloads(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Files shaped like a detector and a recogniser pair, as real payloads on disk."""
    det = tmp_path / "det.onnx"
    rec = tmp_path / "rec.onnx"
    config = tmp_path / "rec.yml"
    det.write_bytes(b"det bytes")
    rec.write_bytes(b"rec bytes")
    config.write_text("PostProcess:\n  character_dict:\n  - a\n", encoding="utf-8")
    return det, rec, config


def catalogue(
    tmp_path: Path,
    *,
    recognisers: Sequence[tuple[str, str]] = (("korean_mobile", "mobile"),),
    detectors: Sequence[str] = ("mobile",),
) -> Path:
    """A manifest over the stub payloads: one detector per variant, one pair per recogniser."""
    det, rec, config = language_payloads(tmp_path)
    lines = [
        pinned(
            det,
            "det.onnx" if len(detectors) == 1 else f"det_{variant}.onnx",
            model=f"ppocrv5_{variant}_det",
            role="det",
            variant=variant,
        )
        for variant in detectors
    ]
    for index, (model, variant) in enumerate(recognisers):
        suffix = "" if len(recognisers) == 1 else f"_{index}"
        lines.append(pinned(rec, f"rec{suffix}.onnx", model=model, variant=variant))
        lines.append(
            pinned(config, f"rec{suffix}.yml", model=model, variant=variant, role="rec-config")
        )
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
    assert {spec.model for spec in specs if spec.role == "det"} == {
        "ppocrv5_mobile_det",
        "ppocrv5_server_det",
    }


def test_every_pinned_url_names_a_revision_not_a_branch() -> None:
    specs = load_manifest()

    assert all(spec.url.startswith("https://huggingface.co/") for spec in specs)
    assert all("/resolve/" in spec.url for spec in specs)
    assert not any("/resolve/main/" in spec.url for spec in specs)


def test_every_shipped_language_names_a_pinned_recogniser() -> None:
    catalogue_models = set(ocr_models())

    for profile in LanguageRegistry.load().profiles.values():
        assert profile.onscreen.recognisers, f"{profile.tag} names no recogniser"
        assert set(profile.onscreen.recognisers) <= catalogue_models


def test_every_pinned_recogniser_is_named_by_a_shipped_language() -> None:
    named = {
        model
        for profile in LanguageRegistry.load().profiles.values()
        for model in profile.onscreen.recognisers
    }

    assert set(ocr_models()) == named, "a pinned recogniser no language can use is dead weight"


def test_a_shipped_language_gets_a_recogniser_and_its_config() -> None:
    profile = LanguageRegistry.load().profile("ko")

    files = ocr_files(profile.onscreen.recognisers)

    assert files.rec.role == "rec"
    assert files.config.stem == files.rec.stem
    assert files.config.model == files.rec.model


# --- what the manifest refuses -----------------------------------------------------------


def test_a_line_with_the_wrong_field_count_is_refused(tmp_path: Path) -> None:
    path = write_raw(tmp_path, f"{'0' * 64} 1 det.onnx https://example.test/det.onnx\n")

    with pytest.raises(
        ModelError, match=r"has 4 fields.*sha256 size filename url model variant role"
    ):
        load_manifest(path)


def test_an_unknown_role_is_refused(tmp_path: Path) -> None:
    path = write_raw(tmp_path, f"{'0' * 64} 1 a.onnx https://example.test/a m mobile weights\n")

    with pytest.raises(ModelError, match="role 'weights'"):
        load_manifest(path)


def test_an_unknown_variant_is_refused(tmp_path: Path) -> None:
    path = write_raw(tmp_path, f"{'0' * 64} 1 a.onnx https://example.test/a m large det\n")

    with pytest.raises(ModelError, match="variant 'large'"):
        load_manifest(path)


def test_a_model_id_that_is_not_lowercase_is_refused(tmp_path: Path) -> None:
    path = write_raw(tmp_path, f"{'0' * 64} 1 a.onnx https://example.test/a Korean mobile rec\n")

    with pytest.raises(ModelError, match="is not a lowercase id"):
        load_manifest(path)


def test_a_recogniser_without_a_config_is_refused(tmp_path: Path) -> None:
    det, rec, _ = language_payloads(tmp_path)
    path = write_manifest(
        tmp_path,
        pinned(det, "det.onnx", model="ppocrv5_mobile_det", role="det"),
        pinned(rec, "rec.onnx"),
    )

    with pytest.raises(ModelError, match="exactly one rec-config"):
        load_manifest(path)


def test_a_config_without_a_recogniser_is_refused(tmp_path: Path) -> None:
    det, _, config = language_payloads(tmp_path)
    path = write_manifest(
        tmp_path,
        pinned(det, "det.onnx", model="ppocrv5_mobile_det", role="det"),
        pinned(config, "rec.yml", role="rec-config"),
    )

    with pytest.raises(ModelError, match="no recogniser beside it"):
        load_manifest(path)


def test_a_duplicate_filename_is_refused(tmp_path: Path) -> None:
    det, rec, config = language_payloads(tmp_path)
    path = write_manifest(
        tmp_path,
        pinned(det, "a.onnx", model="ppocrv5_mobile_det", role="det"),
        pinned(det, "a.onnx", model="ppocrv5_mobile_det", role="det", variant="server"),
        pinned(rec, "rec.onnx"),
        pinned(config, "rec.yml", role="rec-config"),
    )

    with pytest.raises(ModelError, match="already pinned"):
        load_manifest(path)


def test_a_url_that_is_not_https_or_file_is_refused(tmp_path: Path) -> None:
    path = write_raw(tmp_path, f"{'0' * 64} 1 a.onnx http://example.test/a m mobile det\n")

    with pytest.raises(ModelError, match="not https or file"):
        load_manifest(path)


def test_a_detector_pinned_as_two_files_is_refused(tmp_path: Path) -> None:
    det, rec, config = language_payloads(tmp_path)
    path = write_manifest(
        tmp_path,
        pinned(det, "det_a.onnx", model="ppocrv5_mobile_det", role="det"),
        pinned(det, "det_b.onnx", model="ppocrv5_mobile_det", role="det"),
        pinned(rec, "rec.onnx"),
        pinned(config, "rec.yml", role="rec-config"),
    )

    with pytest.raises(ModelError, match="a detector is one file"):
        load_manifest(path)


def test_a_model_that_is_both_a_detector_and_a_recogniser_is_refused(tmp_path: Path) -> None:
    det, rec, config = language_payloads(tmp_path)
    path = write_manifest(
        tmp_path,
        pinned(det, "det.onnx", model="ppocrv5_mobile_det", role="det"),
        pinned(rec, "rec.onnx", model="ppocrv5_mobile_det"),
        pinned(config, "rec.yml", model="ppocrv5_mobile_det", role="rec-config"),
    )

    with pytest.raises(ModelError, match="as a detector and as something else"):
        load_manifest(path)


# --- which files a language gets ---------------------------------------------------------


def test_a_mobile_machine_takes_the_mobile_detector_and_recogniser() -> None:
    profile = LanguageRegistry.load().profile("en")

    files = ocr_files(profile.onscreen.recognisers, server=False)

    assert files.det.variant == "mobile"
    assert files.rec.model == "english_mobile"


def test_an_accelerated_machine_takes_the_server_recogniser_when_the_language_has_one() -> None:
    profile = LanguageRegistry.load().profile("en")

    files = ocr_files(profile.onscreen.recognisers, server=True)

    assert files.det.variant == "server"
    assert files.rec.model == "multilingual_server"
    assert files.rec.variant == "server"


def test_korean_stays_mobile_on_an_accelerated_machine() -> None:
    profile = LanguageRegistry.load().profile("ko")

    files = ocr_files(profile.onscreen.recognisers, server=True)

    assert files.det.variant == "server", "the accelerator still buys the larger detector"
    assert (files.rec.model, files.rec.variant) == ("korean_mobile", "mobile")


def test_a_model_the_catalogue_does_not_pin_is_refused_by_name() -> None:
    with pytest.raises(ModelError, match=r"pins no recogniser named 'japanese_mobile'"):
        ocr_files(("japanese_mobile",))


def test_a_language_with_no_recognisers_is_refused_by_name() -> None:
    with pytest.raises(ModelError, match="no on-screen recogniser is pinned for this language"):
        ocr_files(())


def test_the_default_directory_is_the_app_data_models_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))

    assert ocr_files(("korean_mobile",)).directory == app_paths().models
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
        model="korean_mobile",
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
    spec = spec_for(payload)
    target = tmp_path / "models"
    install((spec,), target)
    payload.unlink()

    def forbidden(url: str) -> BinaryIO:
        raise AssertionError(f"a cached file was downloaded again from {url}")

    assert install((spec,), target, opener=forbidden) == ()


def test_install_refuses_to_replace_a_right_size_file_that_does_not_match(
    tmp_path: Path,
) -> None:
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"the pinned bytes")
    spec = spec_for(payload)
    target = tmp_path / "models"
    target.mkdir()
    stale = b"x" * payload.stat().st_size
    (target / "model.onnx").write_bytes(stale)

    with pytest.raises(ModelError, match="delete it or pass --force"):
        install((spec,), target)

    assert (target / "model.onnx").read_bytes() == stale


def test_install_replaces_a_wrong_size_file_without_a_flag(tmp_path: Path) -> None:
    """A file with the wrong size can never be the pin, so it is not a reason to stop."""
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"the pinned bytes")
    spec = spec_for(payload)
    target = tmp_path / "models"
    target.mkdir()
    (target / "model.onnx").write_bytes(b"short")

    written = install((spec,), target)

    assert written == (target / "model.onnx",)
    assert (target / "model.onnx").read_bytes() == b"the pinned bytes"


def test_install_replaces_a_mismatched_file_only_with_force(tmp_path: Path) -> None:
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"the pinned bytes")
    spec = spec_for(payload)
    target = tmp_path / "models"
    target.mkdir()
    (target / "model.onnx").write_bytes(b"x" * payload.stat().st_size)

    install((spec,), target, force=True)

    assert (target / "model.onnx").read_bytes() == b"the pinned bytes"


def test_a_response_cut_mid_body_is_refused_not_raised(tmp_path: Path) -> None:
    """An interrupted HTTP response is an HTTPException, not an OSError (PR-004)."""
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"the pinned bytes")
    spec = spec_for(payload)

    class CutResponse:
        def read(self, size: int) -> bytes:
            raise IncompleteRead(b"partial", 12)

        def __enter__(self) -> CutResponse:
            return self

        def __exit__(self, *exc_info: object) -> None:
            return None

    def cut_opener(url: str) -> BinaryIO:
        return cast(BinaryIO, CutResponse())

    with pytest.raises(ModelError, match="cannot download"):
        install((spec,), tmp_path / "models", opener=cut_opener)

    assert list((tmp_path / "models").glob(".*")) == []


def test_an_unwritable_model_directory_is_refused_not_raised(tmp_path: Path) -> None:
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"the pinned bytes")
    blocker = tmp_path / "a-file"
    blocker.write_bytes(b"not a directory")

    with pytest.raises(ModelError, match="cannot create the model directory"):
        install((spec_for(payload),), blocker / "models")


# --- the lazy fetch a run performs -------------------------------------------------------


def test_ensure_ocr_downloads_only_what_is_missing_and_then_serves_it(tmp_path: Path) -> None:
    det, rec, config = language_payloads(tmp_path)
    path = catalogue(tmp_path)
    target = tmp_path / "models"
    target.mkdir()
    (target / "det.onnx").write_bytes(det.read_bytes())

    files = ensure_ocr(
        ("korean_mobile",), language="ko", directory=target, server=False, manifest=path
    )

    assert files.missing() == ()
    assert (target / "rec.onnx").read_bytes() == rec.read_bytes()
    assert (target / "rec.yml").read_text(encoding="utf-8") == config.read_text(encoding="utf-8")


def test_ensure_ocr_asks_the_machine_for_the_bigger_build(tmp_path: Path) -> None:
    path = catalogue(
        tmp_path,
        detectors=("mobile", "server"),
        recognisers=(("english_mobile", "mobile"), ("multilingual_server", "server")),
    )
    target = tmp_path / "models"

    files = ensure_ocr(
        ("english_mobile", "multilingual_server"),
        language="en",
        directory=target,
        server=True,
        manifest=path,
    )

    assert files.det.variant == "server"
    assert files.rec.model == "multilingual_server"
    assert files.missing() == ()


def test_ensure_ocr_names_the_fetch_command_when_downloads_are_off(tmp_path: Path) -> None:
    with pytest.raises(ModelError, match=r"subsmith-cli models fetch --lang ko"):
        ensure_ocr(
            ("korean_mobile",),
            language="ko",
            directory=tmp_path,
            server=False,
            allow_download=False,
        )


# --- status ------------------------------------------------------------------------------


def test_status_reports_missing_files_without_downloading(tmp_path: Path) -> None:
    statuses = ocr_status(("korean_mobile",), directory=tmp_path, server=False)
    pinned_names = [spec.filename for spec in ocr_files(("korean_mobile",)).specs]

    assert [status.present for status in statuses] == [False, False, False]
    assert [status.filename for status in statuses] == pinned_names


def test_status_notices_a_file_of_the_wrong_size(tmp_path: Path) -> None:
    files = ocr_files(("korean_mobile",), tmp_path, server=False)
    files.det_path.write_bytes(b"short")

    (status,) = ocr_status(("korean_mobile",), directory=tmp_path, server=False)[:1]

    assert status.present is True
    assert status.size_matches is False


def test_status_verifies_the_bytes_only_when_asked(tmp_path: Path) -> None:
    files = ocr_files(("korean_mobile",), tmp_path, server=False)
    files.det_path.write_bytes(b"not the pinned bytes, right size or not")

    unverified = ocr_status(("korean_mobile",), directory=tmp_path, server=False)
    verified = ocr_status(("korean_mobile",), directory=tmp_path, server=False, verify=True)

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
