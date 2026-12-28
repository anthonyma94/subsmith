"""The local OCR engine: PP-OCRv5 detection plus a recognition model on ONNX Runtime.

The provider rule follows the resolved on-screen device: `cpu` opens the CPU provider only,
`cuda` requires both sessions to register the CUDA provider and refuses with a named cause
otherwise, and `auto` falls back to the CPU (recording why on the engine) when a CUDA
session raises or registers no CUDA provider. `provider` is what was read back from both
sessions, never what was requested, and the job records it in QA.

Model files are never in the repository. The catalogue in `subsmith.models` names
which detection and recognition pair a language reads, downloads whatever this machine is
missing when a run asks for it, and verifies every byte; this module opens the files and
reads one frame at a time. Which language it is reading comes from the caller, never from a
constant here.
"""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from subsmith.languages import REGISTRY, LanguageProfile, ProfileError
from subsmith.models import ModelError, ModelFiles, Opener, Progress, ensure_ocr
from subsmith.onscreen.device import CUDA_PROVIDER, OcrDeviceError
from subsmith.onscreen.models import read_dictionary
from subsmith.onscreen.ocr_image import (
    DB_UNCLIP_RATIO,
    REC_DROP_SCORE,
    REC_MAX_WIDTH,
    SERVER_REC_MAX_WIDTH,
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
DEVICE_VALUES = ("auto", "cpu", "cuda")
PROVIDER_NAMES = {"cpu": "cpu", "cuda": "cuda"}

# onnxruntime's logger severity 3 is error: initializer warnings are silent at the default
# verbosity, and `--verbose` passes 2 (warnings) so they are visible before sessions open.
DEFAULT_LOGGER_SEVERITY = 3


def set_logger_severity(severity: int) -> None:
    """Set onnxruntime's logger severity before any inference session opens."""
    import onnxruntime as ort

    ort.set_default_logger_severity(severity)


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


def plan_provider(available: Sequence[str], *, device: str = "auto") -> tuple[str, list[str]]:
    """The provider to try and the ordered list to hand the runtime.

    `cpu` asks for the CPU provider only and ignores an accelerator the runtime lists.
    Otherwise CUDA comes first with CPU behind it, so a CUDA session that cannot allocate
    still runs; CPU alone when the runtime never listed CUDA, because attempting a
    provider that is not installed only produces a warning nobody reads.
    """
    if device == "cpu":
        return "cpu", [CPU_PROVIDER]
    if CUDA_PROVIDER in available:
        return "cuda", [CUDA_PROVIDER, CPU_PROVIDER]
    return "cpu", [CPU_PROVIDER]


def registered_provider(det: InferenceSession, rec: InferenceSession) -> str:
    """The provider both sessions actually registered, never the one that was requested.

    A CUDA request is a preference: ONNX Runtime falls back to CPU without raising, so the
    sessions are read back after they load. Only when both registered CUDA is the run a GPU
    run.
    """
    if CUDA_PROVIDER in det.get_providers() and CUDA_PROVIDER in rec.get_providers():
        return "cuda"
    return "cpu"


def _open_cpu_pair(
    factory: SessionFactory, det_path: Path, rec_path: Path
) -> tuple[InferenceSession, InferenceSession]:
    """Open both sessions with the CPU provider only."""
    return factory(det_path, [CPU_PROVIDER]), factory(rec_path, [CPU_PROVIDER])


class OnnxOcrEngine:
    """An `OcrEngine` over ONNX Runtime, reading one language's script from a frame."""

    def __init__(
        self,
        det_model: str | Path,
        rec_model: str | Path,
        rec_config: str | Path,
        *,
        rec_max_width: int = REC_MAX_WIDTH,
        device: str = "auto",
        available_providers: Sequence[str] | None = None,
        session_factory: SessionFactory | None = None,
        logger_severity: int = DEFAULT_LOGGER_SEVERITY,
    ) -> None:
        if device not in DEVICE_VALUES:
            raise OcrDeviceError(
                f"onscreen device must be one of {', '.join(DEVICE_VALUES)}, got {device!r}"
            )
        self._rec_max_width = rec_max_width
        self._det_path = Path(det_model)
        self._rec_path = Path(rec_model)
        config_path = Path(rec_config)
        for path in (self._det_path, self._rec_path, config_path):
            if not path.is_file() or path.stat().st_size == 0:
                raise ModelError(
                    f"the on-screen model {path} is not installed; "
                    "run `subsmith-cli models install` to download it"
                )
        self._dictionary = read_dictionary(config_path)

        factory = session_factory or _open_session
        available = (
            tuple(available_providers) if available_providers is not None else _runtime_providers()
        )
        provider, providers = plan_provider(available, device=device)
        if device == "cuda" and provider != "cuda":
            raise OcrDeviceError(
                "cannot use the CUDA on-screen device: ONNX Runtime lists no CUDA provider; "
                "the GPU onnxruntime package or CUDA runtime libraries are missing"
            )
        if session_factory is None:
            # Silence onnxruntime's initializer warnings before either real session exists;
            # the runtime emits them when the session parses the model.
            set_logger_severity(logger_severity)
        self._fallback_reason: str | None = None
        if provider == "cuda":
            try:
                self._det = factory(self._det_path, providers)
                self._rec = factory(self._rec_path, providers)
            except Exception as error:
                if device == "cuda":
                    raise OcrDeviceError(
                        "cannot use the CUDA on-screen device: a CUDA session could not be "
                        f"opened; the NVIDIA driver or CUDA libraries are unusable: {error}"
                    ) from error
                self._fallback_reason = f"a CUDA session could not be opened: {error}"
                self._det, self._rec = _open_cpu_pair(factory, self._det_path, self._rec_path)
            else:
                self._provider = registered_provider(self._det, self._rec)
                if self._provider == "cpu":
                    if device == "cuda":
                        raise OcrDeviceError(
                            "cannot use the CUDA on-screen device: the NVIDIA driver reports "
                            "no usable device; the CUDA provider did not register on both "
                            "on-screen sessions"
                        )
                    self._fallback_reason = (
                        "the CUDA provider did not register on both on-screen sessions"
                    )
                return
        else:
            if device == "auto":
                self._fallback_reason = "ONNX Runtime lists no CUDA provider"
            self._det, self._rec = _open_cpu_pair(factory, self._det_path, self._rec_path)
        self._provider = registered_provider(self._det, self._rec)

    @classmethod
    def for_language(
        cls,
        language: str,
        *,
        profile: LanguageProfile | None = None,
        files: ModelFiles | None = None,
        directory: Path | None = None,
        server: bool | None = None,
        device: str = "auto",
        allow_download: bool = True,
        opener: Opener | None = None,
        progress: Progress | None = None,
        available_providers: Sequence[str] | None = None,
        session_factory: SessionFactory | None = None,
        logger_severity: int = DEFAULT_LOGGER_SEVERITY,
    ) -> OnnxOcrEngine:
        """The engine over one source language's models, fetching what is missing.

        The recognisers come from the language profile, and `server=None` asks the machine:
        an accelerator takes the server sized build where the language lists one, a CPU only
        machine takes the mobile one; a job run passes `server` from its resolved on-screen
        device instead. `files` is the seam tests use to name three fakes without a
        download; a caller that skips it gets the installed models, downloaded on first use
        when `allow_download` is true. `device` is the provider rule: `cpu` asks for the CPU
        provider only, `auto` falls back to it and records why, and an explicit `cuda`
        refuses when the CUDA provider cannot be opened.
        """
        selected = profile if profile is not None else _profile(language)
        resolved = (
            files
            if files is not None
            else ensure_ocr(
                selected.onscreen.recognisers,
                language=str(selected.tag),
                directory=directory,
                server=server,
                allow_download=allow_download,
                opener=opener,
                progress=progress,
            )
        )
        width = SERVER_REC_MAX_WIDTH if resolved.rec.variant == "server" else REC_MAX_WIDTH
        return cls(
            resolved.det_path,
            resolved.rec_path,
            resolved.config_path,
            rec_max_width=width,
            device=device,
            available_providers=available_providers,
            session_factory=session_factory,
            logger_severity=logger_severity,
        )

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def fallback_reason(self) -> str | None:
        """Why an `auto` engine ran on the CPU, or None when no fallback happened."""
        return self._fallback_reason

    @property
    def rec_max_width(self) -> int:
        """The widest recogniser input this engine builds, set from the model it loaded."""
        return self._rec_max_width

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
            output = self._rec.run(None, {"x": rec_input(crop, max_width=self._rec_max_width)})
            text, confidence = ctc_decode(
                np.asarray(output[0], dtype=np.float32)[0], self._dictionary
            )
            if not text or confidence < REC_DROP_SCORE:
                continue
            fragments.append(Fragment(text=text, confidence=min(1.0, confidence), box=box.to_box()))
        return tuple(fragments)


def _profile(language: str) -> LanguageProfile:
    """The shipped profile for a tag, or the registry's own refusal naming it."""
    try:
        return REGISTRY.profile(language)
    except ProfileError as error:
        raise ModelError(str(error)) from error


def _runtime_providers() -> tuple[str, ...]:
    try:
        import onnxruntime as ort
    except (ImportError, OSError) as exc:  # pragma: no cover - the dependency is declared
        raise ModelError(
            f"onnxruntime could not be loaded ({exc}); install the project dependencies "
            "to run the local engine"
        ) from exc
    return tuple(ort.get_available_providers())


def _open_session(path: Path, providers: Sequence[str]) -> InferenceSession:
    import onnxruntime as ort

    session: InferenceSession = ort.InferenceSession(str(path), providers=list(providers))
    return session


__all__ = [
    "CPU_PROVIDER",
    "CUDA_PROVIDER",
    "DEFAULT_LOGGER_SEVERITY",
    "DEVICE_VALUES",
    "Box",
    "InferenceSession",
    "OcrDeviceError",
    "OnnxOcrEngine",
    "SessionFactory",
    "plan_provider",
    "registered_provider",
    "set_logger_severity",
]
