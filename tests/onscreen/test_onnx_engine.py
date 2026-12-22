"""The local engine: the provider decision, the dictionary, and the pixels.

The provider is the subject: the engine reports the execution provider it actually used.
The model catalogue and the download live in `tests/test_models.py`; this file never
touches the network and needs no model on disk. The two `slow` tests read the committed
fixture frame only when the Korean pair is installed.
"""

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from subsmith.models import ModelError, ModelFiles, ensure_ocr
from subsmith.onscreen.models import parse_character_dict
from subsmith.onscreen.ocr_image import (
    REC_MAX_WIDTH,
    SERVER_REC_MAX_WIDTH,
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
from subsmith.onscreen.types import Box, Frame
from subsmith.pipeline.types import Probe, Stream
from tests.onscreen.fixtures import FIXTURES, load_ppm

# --- helpers --------------------------------------------------------------------------


def probe(duration_ms: int = 3000) -> Probe:
    """The ingest record of a short file with a picture, which is what this file reads."""
    streams = (Stream(index=0, codec_type="video", codec_name="h264"),)
    return Probe(container="matroska,webm", duration_ms=duration_ms, streams=streams)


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


CONFIG = "PostProcess:\n  name: CTCLabelDecode\n  character_dict:\n  - 구\n  - 독\n"


def stub_manifest(directory: Path, *, variant: str = "mobile") -> Path:
    """A one language catalogue over the stub files, with their real sizes and hashes."""

    def table(name: str, model: str, role: str) -> str:
        payload = directory / name
        digest = hashlib.sha256(payload.read_bytes()).hexdigest()
        return (
            "[[file]]\n"
            f'model = "{model}"\n'
            f'variant = "{variant}"\n'
            f'role = "{role}"\n'
            f'filename = "{name}"\n'
            f'sha256 = "{digest}"\n'
            f"size = {payload.stat().st_size}\n"
            f'url = "{payload.as_uri()}"\n'
        )

    path = directory / "test.lock"
    path.write_text(
        "# a test lock\n"
        + table("det.onnx", "ppocrv5_mobile_det", "det")
        + table("rec.onnx", "korean_mobile", "rec")
        + table("rec.yml", "korean_mobile", "rec-config"),
        encoding="utf-8",
    )
    return path


def model_files(directory: Path, *, variant: str = "mobile") -> ModelFiles:
    """The three stub files as a `ModelFiles`, so no test downloads or knows a filename."""
    (directory / "det.onnx").write_bytes(b"stub det model")
    (directory / "rec.onnx").write_bytes(b"stub rec model")
    (directory / "rec.yml").write_text(CONFIG, encoding="utf-8")
    manifest = stub_manifest(directory, variant=variant)
    return ensure_ocr(
        ("korean_mobile",),
        language="ko",
        directory=directory,
        server=variant == "server",
        lock=manifest,
    )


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
    config.write_text(CONFIG, encoding="utf-8")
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


# --- the recognition character dictionary ---------------------------------------------


def test_the_character_dictionary_is_read_from_the_recognition_config() -> None:
    """Entries are read verbatim, including a U+3000 space that anchors the multilingual dict."""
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

    spaced = (
        "PostProcess:\n"
        "  character_dict:\n"
        "  - \u3000\n"
        "  - 一\n"
        "  - 二\n"
        "Global:\n"
        "  model_name: whatever\n"
    )
    assert parse_character_dict(spaced) == ("\u3000", "一", "二")


def test_a_config_without_a_character_dictionary_is_refused() -> None:
    with pytest.raises(ModelError, match="character_dict"):
        parse_character_dict("PostProcess:\n  name: CTCLabelDecode\n")


# --- detection pixels: resize, threshold, boxes, merge, unclip ------------------------


def test_detection_input_is_bgr_chw_a_multiple_of_32_and_capped_at_960() -> None:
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

    capped, capped_geometry = det_input(np.zeros((1080, 1920, 3), dtype=np.uint8))
    assert capped_geometry.resized == (960, 544)
    assert capped.shape == (1, 3, 544, 960)


def test_boxes_are_found_and_scored_from_the_probability_map_above_the_threshold() -> None:
    probability = np.zeros((160, 320), dtype=np.float32)
    probability[40:60, 30:110] = 0.9
    probability[100:118, 150:240] = 0.8

    boxes = detect_boxes(probability)

    assert [round(box.score, 2) for box in boxes] == [0.9, 0.8]
    assert (boxes[0].y0, boxes[1].y0) == (40.0, 100.0)
    assert detect_boxes(np.full((64, 128), 0.1, dtype=np.float32)) == []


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


# --- recognition pixels: the crop, its input tensor and the CTC decode ----------------


def test_recognition_input_is_48_pixels_tall_normalised_and_width_capped() -> None:
    crop = np.zeros((30, 120, 3), dtype=np.uint8)
    crop[:15] = 255

    tensor = rec_input(crop)

    assert tensor.shape == (1, 3, 48, 192)
    assert tensor.dtype == np.float32
    assert tensor.min() == pytest.approx(-1.0)
    assert tensor.max() == pytest.approx(1.0)

    wide = np.full((20, 1000, 3), 200, dtype=np.uint8)
    assert rec_input(wide).shape == (1, 3, 48, 320)
    assert rec_input(wide, max_width=SERVER_REC_MAX_WIDTH).shape == (1, 3, 48, 960)


def test_ctc_decode_collapses_repeats_drops_blanks_and_keeps_the_space_class() -> None:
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

    blanks = np.zeros((4, 4), dtype=np.float32)
    blanks[:, 0] = 1.0
    assert ctc_decode(blanks, ("구", "독")) == ("", 0.0)


# --- which provider ran, and what QA says about it ------------------------------------


def test_plan_provider_prefers_cuda_when_listed_and_falls_back_to_cpu() -> None:
    assert plan_provider((CPU_PROVIDER, CUDA_PROVIDER)) == (
        "cuda",
        [CUDA_PROVIDER, CPU_PROVIDER],
    )
    assert plan_provider(("AzureExecutionProvider", CPU_PROVIDER)) == (
        "cpu",
        [CPU_PROVIDER],
    )


def test_the_engine_reports_cuda_when_a_cuda_session_loads(tmp_path: Path) -> None:
    engine = engine_with(tmp_path, available_providers=(CPU_PROVIDER, CUDA_PROVIDER))

    assert engine.provider == "cuda"


def test_the_engine_reports_cpu_when_cuda_did_not_load_on_both_sessions(
    tmp_path: Path,
) -> None:
    """A failure, silent CPU registration or partial registration all mean CPU ran."""
    failed = engine_with(
        tmp_path,
        available_providers=(CPU_PROVIDER, CUDA_PROVIDER),
        fail_cuda=True,
    )
    assert failed.provider == "cpu"

    silent = engine_with(
        tmp_path,
        available_providers=(CPU_PROVIDER, CUDA_PROVIDER),
        registered={"det.onnx": (CPU_PROVIDER,), "rec.onnx": (CPU_PROVIDER,)},
    )
    assert silent.provider == "cpu"

    partial = engine_with(
        tmp_path,
        available_providers=(CPU_PROVIDER, CUDA_PROVIDER),
        registered={"rec.onnx": (CPU_PROVIDER,)},
    )
    assert partial.provider == "cpu"


def test_a_frame_with_no_text_returns_no_fragments_through_the_engine(tmp_path: Path) -> None:
    engine = engine_with(tmp_path)

    assert engine.read(rgb_frame()) == ()


# --- the language the engine is built for ---------------------------------------------


def test_for_language_opens_the_files_the_catalogue_selected(tmp_path: Path) -> None:
    files = model_files(tmp_path)
    seen: list[Path] = []

    def factory(path: Path, providers: Sequence[str]) -> InferenceSession:
        seen.append(path)
        return ZeroDetSession(providers)

    engine = OnnxOcrEngine.for_language(
        "ko",
        files=files,
        available_providers=(CPU_PROVIDER,),
        session_factory=factory,
    )

    assert engine.provider == "cpu"
    assert seen == [files.det_path, files.rec_path]


def test_the_engine_takes_the_crop_width_from_the_recogniser_variant(tmp_path: Path) -> None:
    """The server recogniser reads a long line at its natural ratio, so the 320 cap is wrong."""
    mobile = OnnxOcrEngine.for_language(
        "ko",
        files=model_files(tmp_path),
        session_factory=lambda p, s: ZeroDetSession(s),
    )
    server = OnnxOcrEngine.for_language(
        "ko",
        files=model_files(tmp_path, variant="server"),
        session_factory=lambda p, s: ZeroDetSession(s),
    )

    assert mobile.rec_max_width == REC_MAX_WIDTH
    assert server.rec_max_width == SERVER_REC_MAX_WIDTH


def test_for_language_asks_the_catalogue_for_the_language_it_was_given(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    files = model_files(tmp_path)
    asked: list[tuple[tuple[str, ...], object]] = []

    def fake_ensure(models: tuple[str, ...], **kwargs: object) -> ModelFiles:
        asked.append((models, kwargs.get("server")))
        return files

    monkeypatch.setattr("subsmith.onscreen.onnx_engine.ensure_ocr", fake_ensure)

    OnnxOcrEngine.for_language("ko", server=True, session_factory=lambda p, s: ZeroDetSession(s))
    OnnxOcrEngine.for_language("ja", server=False, session_factory=lambda p, s: ZeroDetSession(s))

    assert asked == [
        (("korean_mobile",), True),
        (("multilingual_mobile", "multilingual_server"), False),
    ]


def test_for_language_names_the_fetch_command_when_downloads_are_off(tmp_path: Path) -> None:
    with pytest.raises(ModelError, match=r"subsmith-cli models install --lang ko"):
        OnnxOcrEngine.for_language("ko", directory=tmp_path, allow_download=False)


def test_for_language_refuses_a_language_the_registry_does_not_carry(tmp_path: Path) -> None:
    with pytest.raises(ModelError, match=r"no language profile for 'fr'"):
        OnnxOcrEngine.for_language("fr", directory=tmp_path, allow_download=False)


# --- the committed fixture ------------------------------------------------------------


def installed_files() -> ModelFiles:
    """The Korean pair on this machine, or a skip naming what is absent."""
    try:
        return ensure_ocr(("korean_mobile",), language="ko", server=False, allow_download=False)
    except ModelError as error:
        pytest.skip(str(error))


@pytest.mark.slow
def test_the_local_engine_reads_the_committed_fixture() -> None:
    engine = OnnxOcrEngine.for_language("ko", files=installed_files())
    frame = load_ppm(FIXTURES / "notice.ppm")

    fragments = engine.read(frame)

    read = "".join(item.text for item in fragments)
    assert read, f"the fixture was read as no text at all ({engine.provider})"
    expected = (FIXTURES / "notice.txt").read_text(encoding="utf-8").strip()
    assert expected.replace(" ", "") in read.replace(" ", ""), (expected, read)
    assert all(item.confidence > 0.5 for item in fragments)


@pytest.mark.slow
def test_the_local_engine_finds_no_text_in_a_blank_frame() -> None:
    engine = OnnxOcrEngine.for_language("ko", files=installed_files())

    assert engine.read(rgb_frame()) == ()
