"""The local OCR engine: PP-OCRv5 detection plus Korean recognition on ONNX Runtime.

The provider rule (OS10.6) is one decision made once, at construction: when the runtime
lists the CUDA provider and both sessions register it, the engine reports `cuda`; otherwise,
or when a CUDA session raises, it reports `cpu` and the job records that in QA. The same
code path serves both, and no test needs either.

Model files are never in the repository (OS10.7). `scripts/fetch_models.sh` installs the
pinned detection model, the Korean recognition model and its config into the app data
directory, verifying each checksum; `from_models` reads only from there.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from subsmith.onscreen.models import ModelError, ModelFiles, read_dictionary
from subsmith.onscreen.ocr_image import (
    DB_UNCLIP_RATIO,
    REC_DROP_SCORE,
    DetBox,
    crop_box,
    ctc_decode,
    det_input,
    detect_boxes,
    frame_boxes,
    rec_input,
    unclip_box,
)
from subsmith.onscreen.types import Box, Fragment, Frame

CPU_PROVIDER = "CPUExecutionProvider"
CUDA_PROVIDER = "CUDAExecutionProvider"
PROVIDER_NAMES = {"cpu": "cpu", "cuda": "cuda"}


class InferenceSession(Protocol):
    """The slice of `onnxruntime.InferenceSession` this engine uses."""

    def run(
        self,
        output_names: Sequence[str] | None,
        input_feed: Mapping[str, NDArray[np.float32]],
    ) -> Sequence[NDArray[np.float32]]: ...

    def get_providers(self) -> Sequence[str]:
        """The providers this session registered, which may not be the ones requested."""
        ...


SessionFactory = Callable[[Path, Sequence[str]], InferenceSession]


def plan_provider(available: Sequence[str]) -> tuple[str, list[str]]:
    """The provider to try and the ordered list to hand the runtime (OS10.6).

    CUDA first with CPU behind it, so a CUDA session that cannot allocate still runs; CPU
    alone when the runtime never listed CUDA, because attempting a provider that is not
    installed only produces a warning nobody reads.
    """
    if CUDA_PROVIDER in available:
        return "cuda", [CUDA_PROVIDER, CPU_PROVIDER]
    return "cpu", [CPU_PROVIDER]


def registered_provider(det: InferenceSession, rec: InferenceSession) -> str:
    """The provider both sessions actually registered, never the one that was requested.

    A CUDA request is a preference: ONNX Runtime falls back to CPU without raising, so the
    sessions are read back after they load. Only when both registered CUDA is the run a GPU
    run (OS10.6).
    """
    if CUDA_PROVIDER in det.get_providers() and CUDA_PROVIDER in rec.get_providers():
        return "cuda"
    return "cpu"


class OnnxOcrEngine:
    """An `OcrEngine` over ONNX Runtime, reading Korean from one frame at a time."""

    def __init__(
        self,
        det_model: str | Path,
        rec_model: str | Path,
        rec_config: str | Path,
        *,
        available_providers: Sequence[str] | None = None,
        session_factory: SessionFactory | None = None,
    ) -> None:
        self._det_path = Path(det_model)
        self._rec_path = Path(rec_model)
        for path in (self._det_path, self._rec_path, Path(rec_config)):
            if not path.is_file() or path.stat().st_size == 0:
                raise ModelError(
                    f"the on-screen model {path} is not installed; run scripts/fetch_models.sh"
                )
        self._dictionary = read_dictionary(Path(rec_config))

        factory = session_factory or _open_session
        available = (
            tuple(available_providers) if available_providers is not None else _runtime_providers()
        )
        provider, providers = plan_provider(available)
        try:
            self._det = factory(self._det_path, providers)
            self._rec = factory(self._rec_path, providers)
        except Exception:
            if provider != "cuda":
                raise
            providers = [CPU_PROVIDER]
            self._det = factory(self._det_path, providers)
            self._rec = factory(self._rec_path, providers)
        self._provider = registered_provider(self._det, self._rec)

    @classmethod
    def from_models(cls, directory: Path | None = None) -> OnnxOcrEngine:
        """The engine over the installed models, or a `ModelError` naming what is missing."""
        files = ModelFiles.resolve(directory)
        missing = files.missing()
        if missing:
            raise ModelError(
                f"on-screen models are not installed in {files.directory}: missing "
                f"{', '.join(missing)}; run scripts/fetch_models.sh to fetch and verify them"
            )
        return cls(files.det, files.rec, files.config)

    @property
    def provider(self) -> str:
        return self._provider

    def read(self, frame: Frame) -> tuple[Fragment, ...]:
        """Every text fragment in `frame`; a frame with no text returns an empty tuple."""
        if not frame.pixels:
            return ()
        rgb = np.frombuffer(frame.pixels, dtype=np.uint8).reshape(frame.height, frame.width, 3)
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])

        batch, geometry = det_input(bgr)
        detected = self._det.run(None, {"x": batch})
        probability = np.squeeze(np.asarray(detected[0], dtype=np.float32))
        boxes = detect_boxes(probability)
        if not boxes:
            return ()

        map_height, map_width = probability.shape
        expanded: list[DetBox] = [
            unclip_box(box, ratio=DB_UNCLIP_RATIO, width=map_width, height=map_height)
            for box in boxes
        ]

        fragments: list[Fragment] = []
        for box in frame_boxes(expanded, geometry):
            crop = crop_box(bgr, DetBox(box.x, box.y, box.x + box.width, box.y + box.height, 0.0))
            if crop is None:
                continue
            output = self._rec.run(None, {"x": rec_input(crop)})
            text, confidence = ctc_decode(
                np.asarray(output[0], dtype=np.float32)[0], self._dictionary
            )
            if not text or confidence < REC_DROP_SCORE:
                continue
            fragments.append(Fragment(text=text, confidence=min(1.0, confidence), box=box.to_box()))
        return tuple(fragments)


def _runtime_providers() -> tuple[str, ...]:
    try:
        import onnxruntime as ort
    except ImportError as exc:  # pragma: no cover - the dependency is declared
        raise ModelError(
            "onnxruntime is not installed; install the project dependencies to run the local engine"
        ) from exc
    return tuple(ort.get_available_providers())


def _open_session(path: Path, providers: Sequence[str]) -> InferenceSession:
    import onnxruntime as ort

    session: InferenceSession = ort.InferenceSession(str(path), providers=list(providers))
    return session


__all__ = [
    "CPU_PROVIDER",
    "CUDA_PROVIDER",
    "Box",
    "InferenceSession",
    "OnnxOcrEngine",
    "SessionFactory",
    "plan_provider",
]
