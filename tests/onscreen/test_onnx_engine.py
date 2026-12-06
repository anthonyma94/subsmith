"""The local engine: the manifest, the fetch script, the provider, the pixels.

OS10.6 is the provider: the engine reports the execution provider it actually used and the
QA block carries it. OS10.7 is the model fetch: `scripts/fetch_models.sh` installs pinned
files into the app data directory, refuses a sha256 mismatch, is idempotent, and no model
file exists anywhere in the repository.

Everything except the two `slow` tests runs without a model, a GPU or a network. The model
files are represented by a manifest and by fake sessions; the slow pair reads the committed
Korean fixture frame only when `scripts/fetch_models.sh` has installed the models.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import platformdirs.windows as platformdirs_windows
import pytest
from numpy.typing import NDArray

import subsmith.paths
from subsmith.onscreen import models
from subsmith.onscreen.models import (
    DET_FILENAME,
    REC_CONFIG_FILENAME,
    REC_FILENAME,
    ModelError,
    ModelFiles,
    load_manifest,
    models_dir,
    parse_character_dict,
)
from subsmith.onscreen.ocr_image import (
    DetBox,
    ctc_decode,
    det_input,
    detect_boxes,
    frame_boxes,
    merge_line_boxes,
    rec_input,
)
from subsmith.onscreen.onnx_engine import (
    CPU_PROVIDER,
    CUDA_PROVIDER,
    InferenceSession,
    OnnxOcrEngine,
    plan_provider,
)
from subsmith.onscreen.run import run_onscreen
from subsmith.onscreen.types import Box, Frame
from subsmith.paths import app_paths
from subsmith.pipeline.types import Probe
from tests.onscreen.fakes import FakeEngine, FakeFrameSource, fragment
from tests.onscreen.fixtures import FIXTURES, load_ppm

REPO = Path(__file__).resolve().parents[2]
FETCH_SCRIPT = REPO / "scripts" / "fetch_models.sh"
MANIFEST = REPO / "scripts" / "models.manifest"

EXPECTED_MANIFEST = [
    (DET_FILENAME, 4_826_518, "a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d"),
    (
        REC_FILENAME,
        13_418_787,
        "92f0b7785e64fc9090106a241cf4c1eb97472824558272751b88a2a4476d3a08",
    ),
    (
        REC_CONFIG_FILENAME,
        96_039,
        "f757fa1c40e99edcf27e9cce879b93eb2a51fa46f5ef39095689b8c37dd75998",
    ),
]


# --- helpers ---------------------------------------------------------------------------


def probe(duration_ms: int = 3000) -> Probe:
    return Probe(container="matroska,webm", duration_ms=duration_ms)


def rgb_frame(
    width: int = 640,
    height: int = 120,
    *,
    fills: Mapping[tuple[int, int, int, int], tuple[int, int, int]] | None = None,
) -> Frame:
    """A packed RGB frame, white unless a rectangle is painted another colour."""
    pixels = np.full((height, width, 3), 255, dtype=np.uint8)
    for (x0, y0, x1, y1), colour in (fills or {}).items():
        pixels[y0:y1, x0:x1] = colour
    return Frame(time_ms=0, width=width, height=height, pixels=pixels.tobytes())


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def run_fetch(
    tmp_path: Path, manifest: Path, *, models_path: Path | None = None
) -> subprocess.CompletedProcess[str]:
    environment = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(tmp_path / "home"),
        "XDG_DATA_HOME": str(tmp_path / "xdg"),
    }
    command = [
        "bash",
        str(FETCH_SCRIPT),
        "--manifest",
        str(manifest),
        "--models-dir",
        str(models_path or tmp_path / "models"),
    ]
    return subprocess.run(command, capture_output=True, text=True, env=environment, timeout=120)


def manifest_for(tmp_path: Path, payload: Path, *, sha256: str, name: str = "model.onnx") -> Path:
    path = tmp_path / "test.manifest"
    line = f"{sha256} {payload.stat().st_size} {name} {payload.as_uri()}\n"
    path.write_text("# sha256 size filename url\n" + line, encoding="utf-8")
    return path


class ZeroDetSession:
    """A session with an empty probability map that reports what it registered."""

    def __init__(self, providers: Sequence[str]) -> None:
        self._providers = tuple(providers)

    def get_providers(self) -> Sequence[str]:
        return self._providers

    def run(
        self, output_names: Sequence[str] | None, feed: Mapping[str, NDArray[np.float32]]
    ) -> list[NDArray[np.float32]]:
        x = feed["x"]
        return [np.zeros((1, 1, x.shape[2], x.shape[3]), dtype=np.float32)]


def engine_with(
    tmp_path: Path,
    *,
    available_providers: Sequence[str] = (CPU_PROVIDER,),
    fail_cuda: bool = False,
    registered: Mapping[str, Sequence[str]] | None = None,
) -> OnnxOcrEngine:
    """An engine whose sessions are fakes; only the provider decision is under test.

    `registered` names the providers a session reports after loading, keyed by file name;
    a session not named there registered exactly what it was asked for, as ONNX Runtime
    does when the requested provider loads.
    """
    det = tmp_path / "det.onnx"
    rec = tmp_path / "rec.onnx"
    config = tmp_path / "rec.yml"
    det.write_bytes(b"stub det model")
    rec.write_bytes(b"stub rec model")
    config.write_text(
        "PostProcess:\n  name: CTCLabelDecode\n  character_dict:\n  - 구\n  - 독\n",
        encoding="utf-8",
    )
    registry = dict(registered or {})

    def factory(path: Path, providers: Sequence[str]) -> InferenceSession:
        if fail_cuda and CUDA_PROVIDER in providers:
            raise RuntimeError("CUDA execution provider is not loadable")
        return ZeroDetSession(registry.get(path.name, providers))

    return OnnxOcrEngine(
        det,
        rec,
        config,
        available_providers=available_providers,
        session_factory=factory,
    )


# --- OS10.7: the manifest and the fetch script -----------------------------------------


def test_the_manifest_pins_the_detection_and_korean_recognition_models() -> None:
    specs = load_manifest(MANIFEST)

    assert [(spec.filename, spec.size, spec.sha256) for spec in specs] == EXPECTED_MANIFEST
    assert all(spec.url.startswith("https://huggingface.co/") for spec in specs)
    assert all("/resolve/" in spec.url for spec in specs), "a branch URL is not pinned"
    assert not any("/resolve/main/" in spec.url for spec in specs), "pin a revision, not main"


def test_no_model_file_exists_anywhere_in_the_repository() -> None:
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.split()
    model_suffixes = {".onnx", ".pdmodel", ".pdiparams", ".pth", ".pt", ".ckpt", ".safetensors"}

    committed = [name for name in tracked if Path(name).suffix in model_suffixes]

    assert committed == []


def test_the_model_directory_honours_the_environment_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(models.MODELS_DIR_ENV, str(tmp_path / "models"))

    assert models_dir() == tmp_path / "models"


def test_the_default_model_directory_is_the_app_data_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(models.MODELS_DIR_ENV, raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))

    assert models_dir() == tmp_path / "xdg" / "subsmith" / "models"


def test_the_engine_reads_the_models_directory_the_app_resolves(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One expression, so the fetch script and the engine cannot drift apart (OS10.7)."""
    monkeypatch.delenv(models.MODELS_DIR_ENV, raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))

    assert models_dir() == app_paths().models


def test_the_model_directory_has_one_app_segment_on_windows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Without `appauthor=False` Windows repeats the name and the engine misses every model."""
    monkeypatch.delenv(models.MODELS_DIR_ENV, raising=False)
    local = tmp_path / "LocalAppData"
    monkeypatch.setattr(platformdirs_windows, "get_win_folder", lambda _name: str(local))
    monkeypatch.setattr(
        subsmith.paths,
        "PlatformDirs",
        lambda **kwargs: platformdirs_windows.Windows(**kwargs),
    )

    assert models_dir() == local / "subsmith" / "models"


def test_the_fetch_script_prints_the_same_default_directory_as_python(tmp_path: Path) -> None:
    environment = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(tmp_path / "home"),
        "XDG_DATA_HOME": str(tmp_path / "xdg"),
    }

    result = subprocess.run(
        ["bash", str(FETCH_SCRIPT), "--print-models-dir"],
        capture_output=True,
        text=True,
        env=environment,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(tmp_path / "xdg" / "subsmith" / "models")


def test_the_fetch_script_refuses_a_checksum_mismatch(tmp_path: Path) -> None:
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"a model that is not the pinned model")
    manifest = manifest_for(tmp_path, payload, sha256="0" * 64)

    result = run_fetch(tmp_path, manifest)

    assert result.returncode == 1, (result.returncode, result.stdout, result.stderr)
    output = result.stdout + result.stderr
    assert "mismatch" in output.lower()
    assert "model.onnx" in output
    assert not (tmp_path / "models" / "model.onnx").exists()


def test_the_fetch_script_installs_a_verified_file_and_serves_it_from_cache(
    tmp_path: Path,
) -> None:
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"the pinned bytes")
    manifest = manifest_for(tmp_path, payload, sha256=sha256_of(payload))

    first = run_fetch(tmp_path, manifest)
    assert first.returncode == 0, (first.returncode, first.stdout, first.stderr)
    installed = tmp_path / "models" / "model.onnx"
    assert installed.read_bytes() == payload.read_bytes()

    payload.unlink()
    second = run_fetch(tmp_path, manifest)

    assert second.returncode == 0, (second.returncode, second.stdout, second.stderr)
    assert "cached" in (second.stdout + second.stderr).lower()
    assert installed.read_bytes() == b"the pinned bytes"


def test_the_fetch_script_refuses_an_installed_file_that_does_not_match(
    tmp_path: Path,
) -> None:
    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"the pinned bytes")
    manifest = manifest_for(tmp_path, payload, sha256=sha256_of(payload))
    installed = tmp_path / "models" / "model.onnx"
    installed.parent.mkdir(parents=True)
    installed.write_bytes(b"a stale or corrupt copy")

    result = run_fetch(tmp_path, manifest)

    assert result.returncode == 1, (result.returncode, result.stdout, result.stderr)
    assert "mismatch" in (result.stdout + result.stderr).lower()
    assert installed.read_bytes() == b"a stale or corrupt copy"


def test_models_files_reports_every_missing_file(tmp_path: Path) -> None:
    files = ModelFiles.resolve(tmp_path)

    assert files.missing() == (DET_FILENAME, REC_FILENAME, REC_CONFIG_FILENAME)


# --- the recognition character dictionary ----------------------------------------------


def test_the_korean_character_dictionary_is_read_from_the_recognition_config() -> None:
    text = (
        "PostProcess:\n"
        "  name: CTCLabelDecode\n"
        "  character_dict:\n"
        "  - 구\n"
        "  - '!'\n"
        "  - '''\n"
        "  - 좋\n"
        "Global:\n"
        "  model_name: something_else\n"
    )

    assert parse_character_dict(text) == ("구", "!", "'", "좋")


def test_a_config_without_a_character_dictionary_is_refused() -> None:
    with pytest.raises(ModelError, match="character_dict"):
        parse_character_dict("PostProcess:\n  name: CTCLabelDecode\n")


# --- detection pixels: resize, threshold, boxes, merge, unclip --------------------------


def test_detection_input_is_bgr_chw_and_a_multiple_of_32() -> None:
    frame = rgb_frame(640, 120, fills={(0, 0, 320, 120): (255, 0, 0)})
    rgb = np.frombuffer(frame.pixels, dtype=np.uint8).reshape(frame.height, frame.width, 3)
    image = np.ascontiguousarray(rgb[:, :, ::-1])  # the engine hands the detector BGR

    batch, geometry = det_input(image)

    assert batch.shape == (1, 3, 128, 640)
    assert batch.dtype == np.float32
    assert geometry.resized == (640, 128)
    assert geometry.source == (640, 120)
    red_pixel = batch[0, :, 10, 10]
    assert red_pixel[0] == pytest.approx((0.0 - 0.485) / 0.229, abs=1e-4)  # B
    assert red_pixel[2] == pytest.approx((1.0 - 0.406) / 0.225, abs=1e-4)  # R


def test_detection_input_caps_the_long_side_at_960() -> None:
    image = np.zeros((1080, 1920, 3), dtype=np.uint8)

    batch, geometry = det_input(image)

    assert geometry.resized == (960, 544)
    assert batch.shape == (1, 3, 544, 960)


def test_boxes_are_found_and_scored_from_the_probability_map() -> None:
    probability = np.zeros((160, 320), dtype=np.float32)
    probability[40:60, 30:110] = 0.9
    probability[100:118, 150:240] = 0.8

    boxes = detect_boxes(probability)

    assert [round(box.score, 2) for box in boxes] == [0.9, 0.8]
    assert (boxes[0].y0, boxes[1].y0) == (40.0, 100.0)


def test_a_probability_map_below_the_threshold_produces_no_boxes() -> None:
    probability = np.full((64, 128), 0.1, dtype=np.float32)

    assert detect_boxes(probability) == []


def test_boxes_on_one_line_are_merged_into_one_box() -> None:
    boxes = [
        DetBox(10, 10, 40, 40, 0.9),
        DetBox(50, 12, 90, 38, 0.7),
        DetBox(10, 60, 40, 90, 0.8),
    ]

    merged = merge_line_boxes(boxes)

    assert [(box.x0, box.y0, box.x1, box.y1) for box in merged] == [
        (10.0, 10.0, 90.0, 40.0),
        (10.0, 60.0, 40.0, 90.0),
    ]


def test_boxes_are_scaled_back_to_source_pixels() -> None:
    boxes = [DetBox(96, 54, 192, 108, 0.9)]

    scaled = frame_boxes(boxes, geometry=det_input(np.zeros((1088, 1920, 3), np.uint8))[1])

    assert tuple(box.to_box() for box in scaled) == (Box(x=192, y=108, width=192, height=108),)


# --- recognition pixels: the crop, its input tensor and the CTC decode ------------------


def test_recognition_input_is_48_pixels_tall_and_between_minus_one_and_one() -> None:
    crop = np.zeros((30, 120, 3), dtype=np.uint8)
    crop[:15] = 255

    tensor = rec_input(crop)

    assert tensor.shape == (1, 3, 48, 192)
    assert tensor.dtype == np.float32
    assert tensor.min() == pytest.approx(-1.0)
    assert tensor.max() == pytest.approx(1.0)


def test_a_very_wide_crop_is_capped_at_the_model_width() -> None:
    tensor = rec_input(np.full((20, 1000, 3), 200, dtype=np.uint8))

    assert tensor.shape == (1, 3, 48, 320)


def test_ctc_decode_collapses_repeats_drops_blank_and_keeps_the_space_class() -> None:
    probabilities = np.zeros((6, 4), dtype=np.float32)
    probabilities[0, 1] = 0.9
    probabilities[1, 1] = 0.8
    probabilities[2, 0] = 0.95
    probabilities[3, 2] = 0.7
    probabilities[4, 3] = 0.6
    probabilities[5, 2] = 0.5

    text, confidence = ctc_decode(probabilities, ("구", "독"))

    assert text == "구독 독"
    assert confidence == pytest.approx(0.675)


def test_ctc_decode_of_blanks_alone_is_empty_text() -> None:
    probabilities = np.zeros((4, 4), dtype=np.float32)
    probabilities[:, 0] = 1.0

    assert ctc_decode(probabilities, ("구", "독")) == ("", 0.0)


def test_the_provider_is_cuda_when_the_runtime_lists_it() -> None:
    assert plan_provider(("CPUExecutionProvider", "CUDAExecutionProvider")) == (
        "cuda",
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )


def test_the_provider_is_cpu_without_a_cuda_runtime() -> None:
    assert plan_provider(("AzureExecutionProvider", "CPUExecutionProvider")) == (
        "cpu",
        ["CPUExecutionProvider"],
    )


def test_the_engine_reports_cuda_when_a_cuda_session_loads(tmp_path: Path) -> None:
    engine = engine_with(
        tmp_path, available_providers=("CPUExecutionProvider", "CUDAExecutionProvider")
    )

    assert engine.provider == "cuda"


def test_the_engine_falls_back_to_cpu_when_the_cuda_session_fails(tmp_path: Path) -> None:
    engine = engine_with(
        tmp_path,
        available_providers=("CPUExecutionProvider", "CUDAExecutionProvider"),
        fail_cuda=True,
    )

    assert engine.provider == "cpu"


def test_the_engine_reports_cpu_when_a_cuda_request_registers_cpu_only(tmp_path: Path) -> None:
    """ONNX Runtime falls back silently, so QA must name what ran, not what was asked."""
    engine = engine_with(
        tmp_path,
        available_providers=(CPU_PROVIDER, CUDA_PROVIDER),
        registered={"det.onnx": (CPU_PROVIDER,), "rec.onnx": (CPU_PROVIDER,)},
    )

    assert engine.provider == "cpu"


def test_the_engine_reports_cpu_when_only_one_session_registered_cuda(tmp_path: Path) -> None:
    engine = engine_with(
        tmp_path,
        available_providers=(CPU_PROVIDER, CUDA_PROVIDER),
        registered={"rec.onnx": (CPU_PROVIDER,)},
    )

    assert engine.provider == "cpu"


def test_a_missing_model_file_is_named_with_the_fetch_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(models.MODELS_DIR_ENV, str(tmp_path / "empty"))

    with pytest.raises(ModelError, match=r"fetch_models\.sh") as raised:
        OnnxOcrEngine.from_models()

    assert DET_FILENAME in str(raised.value)


def test_a_frame_with_no_text_returns_no_fragments_through_the_engine(tmp_path: Path) -> None:
    engine = engine_with(tmp_path)

    assert engine.read(rgb_frame()) == ()


def test_run_onscreen_records_the_provider_in_qa(tmp_path: Path) -> None:
    engine = FakeEngine({0: (fragment("구독과 좋아요"),)}, provider="cuda")

    result = run_onscreen(
        probe(), (), tmp_path, engine="local", ocr=engine, frames=FakeFrameSource()
    )

    assert result.qa.provider == "cuda"
    assert result.qa.to_dict()["provider"] == "cuda"
    assert not any("cpu" in note.lower() for note in result.qa.notes)


def test_run_onscreen_says_once_that_it_ran_on_the_cpu(tmp_path: Path) -> None:
    engine = FakeEngine({0: (fragment("구독과 좋아요"),)}, provider="cpu")

    result = run_onscreen(
        probe(), (), tmp_path, engine="local", ocr=engine, frames=FakeFrameSource()
    )

    assert result.qa.provider == "cpu"
    assert len(result.qa.notes) == 1
    assert "cpu" in result.qa.notes[0].lower()


# --- the committed fixture --------------------------------------------------------------


@pytest.mark.slow
def test_the_local_engine_reads_korean_from_the_committed_fixture() -> None:
    files = ModelFiles.resolve()
    missing = files.missing()
    if missing:
        pytest.skip(
            "local models are not installed; run scripts/fetch_models.sh (missing: "
            + ", ".join(missing)
            + ")"
        )
    engine = OnnxOcrEngine.from_models()
    frame = load_ppm(FIXTURES / "notice.ppm")

    fragments = engine.read(frame)

    read = "".join(item.text for item in fragments)
    assert read, f"the fixture was read as no text at all ({engine.provider})"
    expected = (FIXTURES / "notice.txt").read_text(encoding="utf-8").strip()
    assert expected.replace(" ", "") in read.replace(" ", ""), (expected, read)
    assert all(item.confidence > 0.5 for item in fragments)


@pytest.mark.slow
def test_the_local_engine_finds_no_text_in_a_blank_frame() -> None:
    files = ModelFiles.resolve()
    if files.missing():
        pytest.skip("local models are not installed; run scripts/fetch_models.sh")
    engine = OnnxOcrEngine.from_models()

    assert engine.read(rgb_frame()) == ()
