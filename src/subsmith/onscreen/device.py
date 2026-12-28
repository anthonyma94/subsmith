"""The on-screen reader's device rule: which execution provider, and the CPU fallback.

`[onscreen] device` takes the three values `transcribe.device` takes: `auto`, `cpu` or
`cuda`. `cpu` opens the CPU provider only and never probes the card or fetches a CUDA
library. `auto` uses the GPU when an NVIDIA card is present, the shared CUDA 12 runtime
and the pinned GPU ONNX Runtime wheel provision, and ONNX Runtime lists the CUDA provider;
otherwise it continues on the CPU and warns once with the cause it knows. An explicit
`cuda` refuses with a named missing library or driver instead of falling back.

This module owns the plan and its message; `OnnxOcrEngine` opens the sessions and reads
back what they actually registered, because a CUDA request is a preference to ONNX Runtime.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from subsmith import cuda_runtime
from subsmith.models import ModelError
from subsmith.paths import AppPaths
from subsmith.pipeline.types import DEVICES

CUDA_PROVIDER = "CUDAExecutionProvider"

Provisioner = Callable[[], object]
ProviderProbe = Callable[[], Sequence[str]]


class OcrDeviceError(ModelError):
    """An explicit CUDA on-screen request that cannot be served; the message names why."""


@dataclass(frozen=True, slots=True)
class OcrDevicePlan:
    """Which device the on-screen engine resolved to, and why an auto run fell back."""

    requested: str
    resolved: str
    fallback_reason: str | None = None
    provisioned: bool = False


def ocr_fallback_warning(cause: str | None) -> str:
    """The one line an `auto` fallback prints, naming the cause it knows."""
    detail = f" ({cause})" if cause else ""
    return (
        f"subsmith-cli: warning: no usable CUDA runtime{detail}; reading on-screen text on the CPU"
    )


def _rollback_onnx_site(provisioned: object) -> None:
    """Take an activated GPU onnxruntime site off the import path for a CPU fallback."""
    site = getattr(provisioned, "site", None)
    if isinstance(site, Path):
        cuda_runtime.deactivate_onnx_gpu(site)


def _runtime_providers() -> tuple[str, ...]:
    try:
        import onnxruntime as ort
    except ImportError, OSError:  # pragma: no cover - the CPU package is a declared dependency
        return ()
    return tuple(ort.get_available_providers())


def plan_ocr_device(
    requested: str,
    paths: AppPaths,
    *,
    progress: Callable[[str, int, int], None] | None = None,
    card_present: Callable[[], bool] | None = None,
    provision: Provisioner | None = None,
    runtime_providers: ProviderProbe | None = None,
) -> OcrDevicePlan:
    """Resolve one `[onscreen] device` value into the provider the stage asks for."""
    if requested not in DEVICES:
        raise OcrDeviceError(
            f"onscreen device must be one of {', '.join(DEVICES)}, got {requested!r}"
        )
    if requested == "cpu":
        return OcrDevicePlan(requested=requested, resolved="cpu")

    probe_card = cuda_runtime.nvidia_card_present if card_present is None else card_present
    providers_of: ProviderProbe = (
        _runtime_providers if runtime_providers is None else runtime_providers
    )
    provisioner: Provisioner = _provisioning(paths, progress) if provision is None else provision

    if requested == "auto":
        if not probe_card():
            return OcrDevicePlan(
                requested=requested, resolved="cpu", fallback_reason="no NVIDIA card was found"
            )
        try:
            provisioned = provisioner()
        except cuda_runtime.CudaError as error:
            return OcrDevicePlan(requested=requested, resolved="cpu", fallback_reason=str(error))
        if CUDA_PROVIDER not in providers_of():
            _rollback_onnx_site(provisioned)
            return OcrDevicePlan(
                requested=requested,
                resolved="cpu",
                fallback_reason="ONNX Runtime lists no CUDA provider after provisioning",
            )
        return OcrDevicePlan(requested=requested, resolved="cuda", provisioned=True)

    if not probe_card():
        raise OcrDeviceError(
            "cannot use on-screen device cuda: no NVIDIA card or CUDA driver was found"
        )
    try:
        provisioner()
    except cuda_runtime.CudaError as error:
        raise OcrDeviceError(f"cannot use on-screen device cuda: {error}") from error
    if CUDA_PROVIDER not in providers_of():
        raise OcrDeviceError(
            "cannot use on-screen device cuda: ONNX Runtime lists no CUDA provider; "
            "the GPU onnxruntime package or CUDA runtime libraries are missing"
        )
    return OcrDevicePlan(requested=requested, resolved="cuda", provisioned=True)


def _provisioning(paths: AppPaths, progress: Callable[[str, int, int], None] | None) -> Provisioner:
    def provision() -> object:
        return cuda_runtime.provision_ocr_runtime(paths, progress=progress)

    return provision


__all__ = [
    "CUDA_PROVIDER",
    "OcrDeviceError",
    "OcrDevicePlan",
    "ocr_fallback_warning",
    "plan_ocr_device",
]
