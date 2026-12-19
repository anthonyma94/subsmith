"""The model lock: what is pinned, which files a language gets, and the download.

The fetch is the subject: every byte is verified against the lock, nothing unverified is
installed, a second run downloads nothing, and the repository holds no model file. The lock
is generated from `models.toml`, names models rather than languages, and a language profile
lists the recognisers it may use. An unknown model is refused by name instead of served
another language's weights.

Nothing here touches the network: a download is a `file://` URL or an injected opener.
"""

import hashlib
import os
import subprocess
from collections.abc import Sequence
from http.client import IncompleteRead
from pathlib import Path
from typing import BinaryIO, cast

import pytest

import subsmith.models
from subsmith import paths as paths_module
from subsmith.languages import REGISTRY, LanguagePair, load_pair
from subsmith.languages.profiles import LanguageRegistry
from subsmith.model_lock import load_source
from subsmith.models import (
    ModelError,
    ModelSpec,
    ensure_ocr,
    install,
    load_lock,
    lock_path,
    ocr_files,
    ocr_models,
    ocr_status,
    plan_for_pair,
    prefer_server,
    resolve_for_pair,
    source_path,
)
from subsmith.paths import app_paths

REPO = Path(__file__).resolve().parents[1]

# --- helpers --------------------------------------------------------------------------


# model, variant, role, filename, size, sha256, url
Pinned = tuple[str, str, str, str, int, str, str]


def lock_text(*rows: Pinned) -> str:
    parts = ["# a test lock"]
    for model, variant, role, filename, size, sha256, url in rows:
        parts.extend(
            [
                "",
                "[[file]]",
                f'model = "{model}"',
                f'variant = "{variant}"',
                f'role = "{role}"',
                f'filename = "{filename}"',
                f'sha256 = "{sha256}"',
                f"size = {size}",
                f'url = "{url}"',
            ]
        )
    return "\n".join(parts) + "\n"


def write_lock(tmp_path: Path, *rows: Pinned) -> Path:
    path = tmp_path / "models.lock"
    path.write_text(lock_text(*rows), encoding="utf-8")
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
        model,
        variant,
        role,
        name,
        payload.stat().st_size,
        sha256_of(payload),
        payload.as_uri(),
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


def payloads(tmp_path: Path) -> tuple[Path, Path, Path]:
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
    """A lock over the stub payloads: one detector per variant, one pair per recogniser."""
    det, rec, config = payloads(tmp_path)
    rows: list[Pinned] = [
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
        rows.append(pinned(rec, f"rec{suffix}.onnx", model=model, variant=variant))
        rows.append(
            pinned(config, f"rec{suffix}.yml", model=model, variant=variant, role="rec-config")
        )
    return write_lock(tmp_path, *rows)


# --- the shipped lock -----------------------------------------------------------------


def test_the_repository_root_lock_is_what_a_checkout_reads() -> None:
    assert lock_path() == REPO / "models.lock"
    assert lock_path().is_file()


def test_the_packaged_copy_wins_when_it_exists(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    packaged = tmp_path / "site-packages" / "subsmith" / "models.lock"
    packaged.parent.mkdir(parents=True)
    packaged.write_text("[[file]]\n", encoding="utf-8")
    monkeypatch.setattr(subsmith.models, "__file__", str(packaged.parent / "models.py"))

    assert lock_path() == packaged


def test_the_shipped_lock_pins_a_mobile_and_a_server_detector() -> None:
    specs = load_lock()

    assert {spec.model for spec in specs if spec.role == "det"} == {
        "ppocrv5_mobile_det",
        "ppocrv5_server_det",
    }
    assert {spec.variant for spec in specs if spec.role == "det"} == {"mobile", "server"}


def test_every_pinned_url_names_a_revision_not_a_branch() -> None:
    specs = load_lock()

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
    assert files.config.model == files.rec.model
    assert files.config.filename == "korean_mobile.yml"


# --- what the lock refuses ------------------------------------------------------------


def test_a_table_with_an_unknown_field_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "models.lock"
    path.write_text(
        '[[file]]\nmodel = "a"\nvariant = "mobile"\nrole = "det"\nfilename = "a.onnx"\n'
        f'sha256 = "{"0" * 64}"\nsize = 1\nurl = "https://e.test/a"\ncolour = "blue"\n',
        encoding="utf-8",
    )

    with pytest.raises(ModelError, match=r"unknown field.*colour"):
        load_lock(path)


def test_a_table_missing_a_field_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "models.lock"
    path.write_text(
        '[[file]]\nmodel = "a"\nvariant = "mobile"\nrole = "det"\nfilename = "a.onnx"\n'
        'size = 1\nurl = "https://e.test/a"\n',
        encoding="utf-8",
    )

    with pytest.raises(ModelError, match="missing 'sha256'"):
        load_lock(path)


def test_a_sha_that_is_not_sha256_is_refused(tmp_path: Path) -> None:
    path = write_lock(tmp_path, ("a", "mobile", "det", "a.onnx", 1, "abc", "https://e.test/a"))

    with pytest.raises(ModelError, match="not 64 lowercase hex"):
        load_lock(path)


def test_a_size_that_is_not_an_integer_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "models.lock"
    path.write_text(
        '[[file]]\nmodel = "a"\nvariant = "mobile"\nrole = "det"\nfilename = "a.onnx"\n'
        f'sha256 = "{"0" * 64}"\nsize = "big"\nurl = "https://e.test/a"\n',
        encoding="utf-8",
    )

    with pytest.raises(ModelError, match="size must be an integer"):
        load_lock(path)


def test_a_recogniser_without_a_config_is_refused(tmp_path: Path) -> None:
    det, rec, _ = payloads(tmp_path)
    path = write_lock(
        tmp_path,
        pinned(det, "det.onnx", model="ppocrv5_mobile_det", role="det"),
        pinned(rec, "rec.onnx"),
    )

    with pytest.raises(ModelError, match="exactly one rec-config"):
        load_lock(path)


def test_a_config_without_a_recogniser_is_refused(tmp_path: Path) -> None:
    det, _, config = payloads(tmp_path)
    path = write_lock(
        tmp_path,
        pinned(det, "det.onnx", model="ppocrv5_mobile_det", role="det"),
        pinned(config, "rec.yml", role="rec-config"),
    )

    with pytest.raises(ModelError, match="no recogniser beside it"):
        load_lock(path)


def test_a_duplicate_filename_is_refused(tmp_path: Path) -> None:
    det, rec, config = payloads(tmp_path)
    path = write_lock(
        tmp_path,
        pinned(det, "a.onnx", model="ppocrv5_mobile_det", role="det"),
        pinned(det, "a.onnx", model="ppocrv5_server_det", role="det", variant="server"),
        pinned(rec, "rec.onnx"),
        pinned(config, "rec.yml", role="rec-config"),
    )

    with pytest.raises(ModelError, match="already pinned"):
        load_lock(path)


def test_a_url_that_is_not_https_or_file_is_refused(tmp_path: Path) -> None:
    path = write_lock(tmp_path, ("a", "mobile", "det", "a.onnx", 1, "0" * 64, "http://e.test/a"))

    with pytest.raises(ModelError, match="not https or file"):
        load_lock(path)


def test_a_detector_pinned_as_two_files_is_refused(tmp_path: Path) -> None:
    det, _, _ = payloads(tmp_path)
    path = write_lock(
        tmp_path,
        pinned(det, "det_a.onnx", model="ppocrv5_mobile_det", role="det"),
        pinned(det, "det_b.onnx", model="ppocrv5_mobile_det", role="det"),
    )

    with pytest.raises(ModelError, match="a detector is one file"):
        load_lock(path)


# --- which files a language gets ------------------------------------------------------


def test_a_mobile_machine_takes_the_mobile_detector_and_recogniser() -> None:
    profile = LanguageRegistry.load().profile("en")

    files = ocr_files(profile.onscreen.recognisers, server=False)

    assert files.det.variant == "mobile"
    assert files.rec.model == "english_mobile"


def test_an_accelerated_machine_takes_the_server_recogniser_when_the_language_has_one() -> None:
    profile = LanguageRegistry.load().profile("en")

    files = ocr_files(profile.onscreen.recognisers, server=True)

    assert files.det.variant == "server"
    assert (files.rec.model, files.rec.variant) == ("multilingual_server", "server")


def test_korean_stays_mobile_on_an_accelerated_machine() -> None:
    profile = LanguageRegistry.load().profile("ko")

    files = ocr_files(profile.onscreen.recognisers, server=True)

    assert files.det.variant == "server", "the accelerator still buys the larger detector"
    assert (files.rec.model, files.rec.variant) == ("korean_mobile", "mobile")


def test_a_model_pinned_in_both_variants_selects_the_one_asked_for(tmp_path: Path) -> None:
    """PR-005: a hand-written lock can pin one model twice; the machine choice must win."""
    path = catalogue(
        tmp_path,
        detectors=("mobile", "server"),
        recognisers=(("bilingual", "mobile"), ("bilingual", "server")),
    )

    mobile = ocr_files(("bilingual",), tmp_path, server=False, lock=path)
    server = ocr_files(("bilingual",), tmp_path, server=True, lock=path)

    assert mobile.rec.filename == "rec_0.onnx"
    assert server.rec.filename == "rec_1.onnx"


def test_a_japanese_source_takes_multilingual_mobile_or_server_by_machine() -> None:
    japanese = load_pair("ja", "en").source

    assert japanese.onscreen.recognisers == ("multilingual_mobile", "multilingual_server")
    mobile = plan_for_pair(load_pair("ja", "en"), server=False)
    server = plan_for_pair(load_pair("ja", "en"), server=True)
    assert (mobile.rec.model, mobile.rec.variant) == ("multilingual_mobile", "mobile")
    assert (server.rec.model, server.rec.variant) == ("multilingual_server", "server")
    source_pins = {model.model for model in load_source(REPO / "models.toml")}
    lock_pins = {spec.model for spec in load_lock()}
    assert {"multilingual_mobile", "multilingual_server"} <= source_pins
    assert {"multilingual_mobile", "multilingual_server"} <= lock_pins


def test_a_model_the_lock_does_not_pin_is_refused_by_name() -> None:
    with pytest.raises(ModelError, match=r"pins no recogniser named 'japanese_mobile'"):
        ocr_files(("japanese_mobile",))


def test_a_language_with_no_recognisers_is_refused_by_name() -> None:
    with pytest.raises(ModelError, match="no on-screen recogniser is pinned for this language"):
        ocr_files(())


def test_the_default_directory_is_the_app_data_models_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    if os.name == "nt":
        expected = (
            Path(paths_module.PlatformDirs(appname="subsmith", appauthor=False).user_data_dir)
            / "models"
        )
    else:
        monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
        expected = tmp_path / "xdg" / "subsmith" / "models"

    assert ocr_files(("korean_mobile",)).directory == app_paths().models
    assert app_paths().models == expected


def test_prefer_server_reads_what_the_runtime_lists() -> None:
    assert prefer_server(("CPUExecutionProvider", "CUDAExecutionProvider"))
    assert not prefer_server(("AzureExecutionProvider", "CPUExecutionProvider"))


# --- the download ---------------------------------------------------------------------


def test_install_verifies_and_installs_a_file(tmp_path: Path) -> None:
    _, rec, _ = payloads(tmp_path)
    specs = load_lock(catalogue(tmp_path))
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


# --- the lazy fetch a run performs ----------------------------------------------------


def test_ensure_ocr_downloads_only_what_is_missing_and_then_serves_it(tmp_path: Path) -> None:
    det, rec, config = payloads(tmp_path)
    lock = catalogue(tmp_path)
    target = tmp_path / "models"
    target.mkdir()
    (target / "det.onnx").write_bytes(det.read_bytes())

    files = ensure_ocr(("korean_mobile",), language="ko", directory=target, server=False, lock=lock)

    assert files.missing() == ()
    assert (target / "rec.onnx").read_bytes() == rec.read_bytes()
    assert (target / "rec.yml").read_text(encoding="utf-8") == config.read_text(encoding="utf-8")


def test_ensure_ocr_replaces_a_damaged_file_with_the_pinned_bytes(tmp_path: Path) -> None:
    """PR-003: a right-size file with wrong bytes is repaired, not opened."""
    _, rec, _ = payloads(tmp_path)
    lock = catalogue(tmp_path)
    target = tmp_path / "models"
    target.mkdir()
    (target / "det.onnx").write_bytes(b"det bytes")
    (target / "rec.onnx").write_bytes(b"x" * rec.stat().st_size)
    (target / "rec.yml").write_bytes(b"x" * 60)

    files = ensure_ocr(("korean_mobile",), language="ko", directory=target, server=False, lock=lock)

    assert files.missing() == ()
    assert (target / "rec.onnx").read_bytes() == rec.read_bytes()


def test_ensure_ocr_names_the_install_command_when_downloads_are_off(tmp_path: Path) -> None:
    with pytest.raises(ModelError, match=r"subsmith-cli models install --lang ko"):
        ensure_ocr(
            ("korean_mobile",),
            language="ko",
            directory=tmp_path,
            server=False,
            allow_download=False,
        )


def test_ensure_ocr_asks_the_machine_for_the_bigger_build(tmp_path: Path) -> None:
    lock = catalogue(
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
        lock=lock,
    )

    assert files.det.variant == "server"
    assert files.rec.model == "multilingual_server"
    assert files.missing() == ()


# --- the pair-level resolution a job performs -----------------------------------------


def test_a_pair_resolves_the_recognisers_its_source_language_names(tmp_path: Path) -> None:
    lock = catalogue(
        tmp_path,
        recognisers=(
            ("korean_mobile", "mobile"),
            ("english_mobile", "mobile"),
            ("multilingual_server", "server"),
        ),
    )
    korean = load_pair("ko", "en")
    english = LanguagePair(source=REGISTRY.profile("en"), target=REGISTRY.profile("ko"))

    korean_files = plan_for_pair(korean, directory=tmp_path / "models", server=False, lock=lock)
    english_files = plan_for_pair(english, directory=tmp_path / "models", server=False, lock=lock)

    assert korean_files.rec.model == "korean_mobile"
    assert english_files.rec.model == "english_mobile"


def test_the_machine_picks_the_variant_a_pair_resolves_to(tmp_path: Path) -> None:
    lock = catalogue(
        tmp_path,
        detectors=("mobile", "server"),
        recognisers=(("english_mobile", "mobile"), ("multilingual_server", "server")),
    )
    english = REGISTRY.profile("en")
    pair = LanguagePair(source=english, target=english)

    cpu = plan_for_pair(pair, directory=tmp_path / "models", server=False, lock=lock)
    gpu = plan_for_pair(pair, directory=tmp_path / "models", server=True, lock=lock)

    assert (cpu.rec.model, cpu.rec.variant) == ("english_mobile", "mobile")
    assert (gpu.rec.model, gpu.rec.variant) == ("multilingual_server", "server")


def test_resolving_a_pair_states_each_file_it_installed(tmp_path: Path) -> None:
    lock = catalogue(tmp_path)
    target = tmp_path / "models"

    report = resolve_for_pair(load_pair("ko", "en"), directory=target, server=False, lock=lock)

    assert report.files.missing() == ()
    assert {spec.filename for spec in report.installed} == {"det.onnx", "rec.onnx", "rec.yml"}
    assert report.variant == "mobile"
    assert report.lines() == (
        "installed det.onnx",
        "installed rec.onnx",
        "installed rec.yml",
    )


def test_a_second_resolution_installs_nothing_and_says_so(tmp_path: Path) -> None:
    lock = catalogue(tmp_path)
    target = tmp_path / "models"
    resolve_for_pair(load_pair("ko", "en"), directory=target, server=False, lock=lock)

    report = resolve_for_pair(load_pair("ko", "en"), directory=target, server=False, lock=lock)

    assert report.installed == ()
    assert report.lines() == (
        "already installed det.onnx",
        "already installed rec.onnx",
        "already installed rec.yml",
    )


def test_resolving_a_pair_with_downloads_off_names_the_install_command(tmp_path: Path) -> None:
    target = tmp_path / "models"

    with pytest.raises(ModelError, match=r"subsmith-cli models install --lang ko"):
        resolve_for_pair(
            load_pair("ko", "en"), directory=target, server=False, allow_download=False
        )

    assert not target.exists()


# --- status ---------------------------------------------------------------------------


def test_source_path_finds_the_checkout_from_any_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = source_path()
    monkeypatch.chdir(tmp_path)

    assert before == REPO / "models.toml"
    assert source_path() == before, "the answer must not depend on the working directory"


def test_status_reports_missing_files_without_downloading(tmp_path: Path) -> None:
    lock = catalogue(tmp_path)
    empty = tmp_path / "models"
    statuses = ocr_status(("korean_mobile",), directory=empty, server=False, lock=lock)
    pinned_names = [spec.filename for spec in ocr_files(("korean_mobile",), lock=lock).specs]

    assert [status.present for status in statuses] == [False, False, False]
    assert [status.filename for status in statuses] == pinned_names


def test_status_notices_a_file_of_the_wrong_size(tmp_path: Path) -> None:
    lock = catalogue(tmp_path)
    files = ocr_files(("korean_mobile",), tmp_path, server=False, lock=lock)
    files.det_path.write_bytes(b"short")

    (status,) = ocr_status(("korean_mobile",), directory=tmp_path, server=False, lock=lock)[:1]

    assert status.present is True
    assert status.size_matches is False


def test_status_verifies_the_bytes_only_when_asked(tmp_path: Path) -> None:
    lock = catalogue(tmp_path)
    files = ocr_files(("korean_mobile",), tmp_path, server=False, lock=lock)
    files.det_path.write_bytes(b"not the pinned bytes, right size or not")

    unverified = ocr_status(("korean_mobile",), directory=tmp_path, server=False, lock=lock)
    verified = ocr_status(
        ("korean_mobile",), directory=tmp_path, server=False, lock=lock, verify=True
    )

    assert unverified[0].verified is False
    assert verified[0].verified is False
    assert verified[0].present is True


# --- whisper --------------------------------------------------------------------------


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


# --- the invariant the refactor exists for --------------------------------------------


def test_the_onscreen_package_names_no_model_file_and_no_shipped_language() -> None:
    names = [profile.name.lower() for profile in LanguageRegistry.load().profiles.values()]
    filenames = [spec.filename for spec in load_lock()]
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
