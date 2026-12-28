"""The model lock: what is pinned, which files a language gets, and the download.

The fetch is the subject: every byte is verified against the lock, nothing unverified is
installed, a second run downloads nothing, and the repository holds no model file. The lock
is generated from `models.toml`, names models rather than languages, and a language profile
lists the recognisers it may use. An unknown model is refused by name instead of served
another language's weights.

Nothing here touches the network: a download is a `file://` URL or an injected opener.
"""

import hashlib
import logging
import os
from collections.abc import Sequence
from http.client import IncompleteRead
from pathlib import Path
from types import SimpleNamespace
from typing import Any, BinaryIO, cast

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


def test_the_repository_root_lock_is_what_a_checkout_reads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert lock_path() == REPO / "models.lock"
    assert lock_path().is_file()

    packaged = tmp_path / "site-packages" / "subsmith" / "models.lock"
    packaged.parent.mkdir(parents=True)
    packaged.write_text("[[file]]\n", encoding="utf-8")
    monkeypatch.setattr(subsmith.models, "__file__", str(packaged.parent / "models.py"))

    assert lock_path() == packaged


def test_the_shipped_lock_pins_revisioned_detectors_and_names_every_recogniser() -> None:
    specs = load_lock()
    detectors = [spec for spec in specs if spec.role == "det"]

    assert {spec.model for spec in detectors} == {
        "ppocrv5_mobile_det",
        "ppocrv5_server_det",
    }
    assert {spec.variant for spec in detectors} == {"mobile", "server"}
    assert all(spec.url.startswith("https://huggingface.co/") for spec in specs)
    assert all("/resolve/" in spec.url for spec in specs)
    assert not any("/resolve/main/" in spec.url for spec in specs)

    profiles = LanguageRegistry.load().profiles.values()
    named = {model for profile in profiles for model in profile.onscreen.recognisers}
    assert set(ocr_models()) == named, "a pinned recogniser no language can use is dead weight"
    for profile in profiles:
        assert profile.onscreen.recognisers, f"{profile.tag} names no recogniser"
        assert set(profile.onscreen.recognisers) <= set(ocr_models())

    files = ocr_files(LanguageRegistry.load().profile("ko").onscreen.recognisers)
    assert (files.rec.role, files.config.model, files.config.filename) == (
        "rec",
        files.rec.model,
        "korean_mobile.yml",
    )


# --- what the lock refuses ------------------------------------------------------------


def test_a_lock_table_must_have_known_typed_fields_and_a_revision_url(tmp_path: Path) -> None:
    path = tmp_path / "models.lock"
    header = '[[file]]\nmodel = "a"\nvariant = "mobile"\nrole = "det"\nfilename = "a.onnx"\n'
    cases = [
        (
            header
            + f'sha256 = "{"0" * 64}"\nsize = 1\nurl = "https://e.test/a"\ncolour = "blue"\n',
            r"unknown field.*colour",
        ),
        (header + 'size = 1\nurl = "https://e.test/a"\n', "missing 'sha256'"),
        (header + 'sha256 = "abc"\nsize = 1\nurl = "https://e.test/a"\n', "not 64 lowercase hex"),
        (
            header + f'sha256 = "{"0" * 64}"\nsize = "big"\nurl = "https://e.test/a"\n',
            "size must be an integer",
        ),
        (
            header + f'sha256 = "{"0" * 64}"\nsize = 1\nurl = "http://e.test/a"\n',
            "not https or file",
        ),
    ]
    for text, match in cases:
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ModelError, match=match):
            load_lock(path)


def test_a_lock_refuses_a_recogniser_and_config_that_do_not_pair(tmp_path: Path) -> None:
    det, rec, config = payloads(tmp_path)
    without_config = write_lock(
        tmp_path,
        pinned(det, "det.onnx", model="ppocrv5_mobile_det", role="det"),
        pinned(rec, "rec.onnx"),
    )
    with pytest.raises(ModelError, match="exactly one rec-config"):
        load_lock(without_config)

    without_recogniser = write_lock(
        tmp_path,
        pinned(det, "det.onnx", model="ppocrv5_mobile_det", role="det"),
        pinned(config, "rec.yml", role="rec-config"),
    )
    with pytest.raises(ModelError, match="no recogniser beside it"):
        load_lock(without_recogniser)


def test_a_lock_refuses_duplicate_filenames_and_two_files_for_a_detector(tmp_path: Path) -> None:
    det, rec, config = payloads(tmp_path)
    duplicate = write_lock(
        tmp_path,
        pinned(det, "a.onnx", model="ppocrv5_mobile_det", role="det"),
        pinned(det, "a.onnx", model="ppocrv5_server_det", role="det", variant="server"),
        pinned(rec, "rec.onnx"),
        pinned(config, "rec.yml", role="rec-config"),
    )
    with pytest.raises(ModelError, match="already pinned"):
        load_lock(duplicate)

    two_detectors = write_lock(
        tmp_path,
        pinned(det, "det_a.onnx", model="ppocrv5_mobile_det", role="det"),
        pinned(det, "det_b.onnx", model="ppocrv5_mobile_det", role="det"),
    )
    with pytest.raises(ModelError, match="a detector is one file"):
        load_lock(two_detectors)


# --- which files a language gets ------------------------------------------------------


def test_ocr_files_chooses_the_detector_and_recogniser_variant_per_machine() -> None:
    english = LanguageRegistry.load().profile("en")
    mobile = ocr_files(english.onscreen.recognisers, server=False)
    accelerated = ocr_files(english.onscreen.recognisers, server=True)

    assert (mobile.det.variant, mobile.rec.model) == ("mobile", "english_mobile")
    assert accelerated.det.variant == "server"
    assert (accelerated.rec.model, accelerated.rec.variant) == ("multilingual_server", "server")

    korean = LanguageRegistry.load().profile("ko")
    files = ocr_files(korean.onscreen.recognisers, server=True)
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


def test_an_unknown_model_or_no_recognisers_is_refused_by_name() -> None:
    with pytest.raises(ModelError, match=r"pins no recogniser named 'japanese_mobile'"):
        ocr_files(("japanese_mobile",))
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


# --- the download ---------------------------------------------------------------------


def test_install_verifies_installs_and_then_serves_a_cached_file(tmp_path: Path) -> None:
    det, rec, config = payloads(tmp_path)
    specs = load_lock(catalogue(tmp_path))
    target = tmp_path / "models"

    written = install(specs, target)

    assert {path.name for path in written} == {"det.onnx", "rec.onnx", "rec.yml"}
    assert (target / "rec.onnx").read_bytes() == rec.read_bytes()
    det.unlink()
    rec.unlink()
    config.unlink()

    def forbidden(url: str) -> BinaryIO:
        raise AssertionError(f"a cached file was downloaded again from {url}")

    assert install(specs, target, opener=forbidden) == ()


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
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"the pinned bytes")
    spec = spec_for(payload)
    target = tmp_path / "models"
    target.mkdir()
    (target / "model.onnx").write_bytes(b"short")

    written = install((spec,), target)

    assert written == (target / "model.onnx",)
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


def test_ensure_ocr_downloads_only_missing_files_and_repairs_damaged_bytes(
    tmp_path: Path,
) -> None:
    det, rec, config = payloads(tmp_path)
    lock = catalogue(tmp_path)
    target = tmp_path / "models"
    target.mkdir()
    (target / "det.onnx").write_bytes(det.read_bytes())

    files = ensure_ocr(("korean_mobile",), language="ko", directory=target, server=False, lock=lock)

    assert files.missing() == ()
    assert (target / "rec.onnx").read_bytes() == rec.read_bytes()
    assert (target / "rec.yml").read_text(encoding="utf-8") == config.read_text(encoding="utf-8")

    (target / "rec.onnx").write_bytes(b"x" * rec.stat().st_size)
    (target / "rec.yml").write_bytes(b"x" * 60)
    repaired = ensure_ocr(
        ("korean_mobile",), language="ko", directory=target, server=False, lock=lock
    )

    assert repaired.missing() == ()
    assert (target / "rec.onnx").read_bytes() == rec.read_bytes()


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


def test_plan_for_pair_resolves_source_recognisers_and_machine_variant(tmp_path: Path) -> None:
    lock = catalogue(
        tmp_path,
        detectors=("mobile", "server"),
        recognisers=(
            ("korean_mobile", "mobile"),
            ("english_mobile", "mobile"),
            ("multilingual_server", "server"),
        ),
    )
    korean = load_pair("ko", "en")
    english = LanguagePair(source=REGISTRY.profile("en"), target=REGISTRY.profile("en"))

    korean_files = plan_for_pair(korean, directory=tmp_path / "models", server=False, lock=lock)
    cpu = plan_for_pair(english, directory=tmp_path / "models", server=False, lock=lock)
    gpu = plan_for_pair(english, directory=tmp_path / "models", server=True, lock=lock)

    assert korean_files.rec.model == "korean_mobile"
    assert (cpu.rec.model, cpu.rec.variant) == ("english_mobile", "mobile")
    assert (gpu.rec.model, gpu.rec.variant) == ("multilingual_server", "server")


def test_resolving_a_pair_states_each_file_it_installed_and_then_none_on_a_second_run(
    tmp_path: Path,
) -> None:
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

    again = resolve_for_pair(load_pair("ko", "en"), directory=target, server=False, lock=lock)

    assert again.installed == ()
    assert again.lines() == (
        "already installed det.onnx",
        "already installed rec.onnx",
        "already installed rec.yml",
    )


def test_resolving_a_pair_with_downloads_off_names_the_install_command(tmp_path: Path) -> None:
    target = tmp_path / "models"

    with pytest.raises(ModelError, match=r"subsmith-cli models install --lang ko`"):
        resolve_for_pair(
            load_pair("ko", "en"), directory=target, server=False, allow_download=False
        )

    assert not target.exists()


def test_a_missing_server_recogniser_names_the_server_install_command(tmp_path: Path) -> None:
    """PR-007: a CPU-only install default cannot satisfy a GPU-requested server build."""
    lock = catalogue(
        tmp_path,
        detectors=("mobile", "server"),
        recognisers=(("english_mobile", "mobile"), ("multilingual_server", "server")),
    )
    pair = LanguagePair(source=REGISTRY.profile("en"), target=REGISTRY.profile("en"))

    with pytest.raises(
        ModelError, match=r"subsmith-cli models install --lang en --server` or allow"
    ):
        resolve_for_pair(
            pair,
            directory=tmp_path / "models",
            server=True,
            allow_download=False,
            lock=lock,
        )


# --- status ---------------------------------------------------------------------------


def test_source_path_finds_the_checkout_from_any_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = source_path()
    monkeypatch.chdir(tmp_path)

    assert before == REPO / "models.toml"
    assert source_path() == before, "the answer must not depend on the working directory"


def test_status_reports_missing_files_and_a_file_of_the_wrong_size(tmp_path: Path) -> None:
    lock = catalogue(tmp_path)
    empty = tmp_path / "models"
    statuses = ocr_status(("korean_mobile",), directory=empty, server=False, lock=lock)
    pinned_names = [spec.filename for spec in ocr_files(("korean_mobile",), lock=lock).specs]

    assert [status.present for status in statuses] == [False, False, False]
    assert [status.filename for status in statuses] == pinned_names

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


def test_fetch_whisper_meter_aggregates_all_files_bytes_against_their_combined_total(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[tuple[str, int, int]] = []

    def snapshot(repo_id: str, *, allow_patterns: list[str], tqdm_class: Any) -> str:
        assert repo_id == "Systran/faster-whisper-tiny"
        assert "model.bin" in allow_patterns
        weights = tqdm_class(desc="model.bin", total=400, initial=0, unit="B", unit_scale=True)
        tokenizer = tqdm_class(
            desc="tokenizer.json", total=600, initial=0, unit="B", unit_scale=True
        )
        # The outer file counter is counted in files, not bytes, and is ignored.
        outer = tqdm_class(desc="Fetching 5 files", total=5, initial=0, unit="it")
        outer.update(1)
        weights.update(100)
        tokenizer.update(300)
        weights.update(300)
        tokenizer.update(300)
        weights.close()
        tokenizer.close()
        return str(tmp_path / "snapshot")

    monkeypatch.setattr(subsmith.models, "configure_model_cache", lambda paths: paths.model_cache)

    location = subsmith.models.fetch_whisper(
        "Systran/faster-whisper-tiny",
        progress=lambda name, done, total: seen.append((name, done, total)),
        snapshot=snapshot,
    )

    assert location == tmp_path / "snapshot"
    # Every update covers both files against their combined size; the percent never
    # restarts when the next file opens and only rises.
    assert [(done, total) for _name, done, total in seen] == [
        (100, 1000),
        (400, 1000),
        (700, 1000),
        (1000, 1000),
    ]
    assert {name for name, _done, _total in seen} == {subsmith.models.WHISPER_PROGRESS_NAME}


def test_the_download_meter_survives_the_hub_xet_rate_postfix_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The hub's Xet reporter reads `format_dict` and sets a postfix on every update.

    The bars and the reporter are the hub's real classes around the meter, not a fake
    snapshot: `_set_aggregate_rate_postfix` is the call that raised AttributeError, and the
    reporter's byte counts still have to reach the meter's progress callback.
    """
    from huggingface_hub.utils import _xet_progress_reporting as reporting
    from huggingface_hub.utils.tqdm import _create_progress_bar

    seen: list[tuple[str, int, int]] = []

    def snapshot(repo_id: str, *, allow_patterns: list[str], tqdm_class: Any) -> str:
        del repo_id, allow_patterns
        reconstruct = _create_progress_bar(
            cls=tqdm_class,
            log_level=logging.ERROR,
            name="huggingface_hub.snapshot_download",
            desc="Reconstructing (incomplete total...)",
            total=0,
            initial=0,
            unit="B",
            unit_scale=True,
            bar_format=reporting.XET_BYTES_BAR_FORMAT,
        )
        transfer = _create_progress_bar(
            cls=tqdm_class,
            log_level=logging.ERROR,
            name="huggingface_hub.snapshot_download.transfer",
            desc="Downloading bytes",
            total=0,
            initial=0,
            unit="B",
            unit_scale=True,
            bar_format=reporting.XET_TRANSFER_BAR_FORMAT,
        )
        # The snapshot aggregator grows each parent bar, then the Xet reporter reports bytes
        # and sets the summed rate postfix on the shared bars.
        reconstruct.total = 1000
        transfer.total = 1000
        assert set(reconstruct.format_dict) >= {"n", "total", "elapsed", "rate", "unit", "desc"}
        reporter = reporting.XetDownloadProgressReporter(
            reconstruction_desc="model.bin: reconstructing file",
            transfer_desc="model.bin: downloading bytes",
            total=1000,
            log_level=logging.ERROR,
            name="huggingface_hub.xet_get",
            tqdm_class=tqdm_class,
            external_reconstruction_bar=reconstruct,
        )
        report = SimpleNamespace(
            total_bytes_completed=400,
            total_transfer_bytes_completed=500,
            total_bytes_completion_rate=400.0,
            total_transfer_bytes_completion_rate=500.0,
            total_bytes=1000,
        )
        reporter.update_progress(report, None)
        reporting._set_aggregate_rate_postfix(reconstruct)
        reporting._set_aggregate_rate_postfix(transfer)
        reporter.close()
        return str(tmp_path / "snapshot")

    monkeypatch.setattr(subsmith.models, "configure_model_cache", lambda paths: paths.model_cache)

    location = subsmith.models.fetch_whisper(
        "Systran/faster-whisper-tiny",
        progress=lambda name, done, total: seen.append((name, done, total)),
        snapshot=snapshot,
    )

    assert location == tmp_path / "snapshot"
    # Both Hub byte bars cover the same 1000-byte file, and the Xet reporter routes the
    # 500 transfer bytes through the reconstruction bar. The meter counts the written
    # bytes once against the file size: no doubled total, and the transfer bytes are not
    # added on top of them.
    assert seen == [(subsmith.models.WHISPER_PROGRESS_NAME, 400, 1000)]


def test_the_download_meter_reports_the_combined_size_when_the_hub_opens_two_byte_bars(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """snapshot_download opens a transfer bar and a reconstruction bar over the same files.

    Each bar adds every file's size to its own total, and the network bar runs ahead of the
    bytes written to disk. The meter follows the bytes written: the total is the combined
    file size once, not twice it, and the progress never exceeds the reconstruction count.
    """
    seen: list[tuple[str, int, int]] = []

    def snapshot(repo_id: str, *, allow_patterns: list[str], tqdm_class: Any) -> str:
        del repo_id, allow_patterns
        transfer = tqdm_class(
            desc="Downloading bytes", total=2000, initial=0, unit="B", unit_scale=True
        )
        reconstruct = tqdm_class(
            desc="Reconstructing (incomplete total...)",
            total=2000,
            initial=0,
            unit="B",
            unit_scale=True,
        )
        # The network bar runs ahead: 900 bytes received while 400 were written to disk.
        transfer.update(900)
        reconstruct.update(400)
        transfer.update(400)
        reconstruct.update(400)
        return str(tmp_path / "snapshot")

    monkeypatch.setattr(subsmith.models, "configure_model_cache", lambda paths: paths.model_cache)

    location = subsmith.models.fetch_whisper(
        "Systran/faster-whisper-tiny",
        progress=lambda name, done, total: seen.append((name, done, total)),
        snapshot=snapshot,
    )

    assert location == tmp_path / "snapshot"
    assert seen == [
        (subsmith.models.WHISPER_PROGRESS_NAME, 400, 2000),
        (subsmith.models.WHISPER_PROGRESS_NAME, 800, 2000),
    ]
    assert all(total == 2000 for _name, _done, total in seen)


# --- the invariant the refactor exists for --------------------------------------------
