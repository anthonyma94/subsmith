"""The local engine: the provider decision and the language file setup.

The provider is the subject: the engine reports the execution provider it actually used.
The model catalogue and the download live in `tests/test_models.py`; this file never
touches the network and needs no model on disk. The two `slow` tests read the committed
fixture frame only when the Korean pair is installed.
"""

import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from subsmith import cuda_runtime
from subsmith.cuda_runtime import CudaError
from subsmith.languages import REGISTRY
from subsmith.models import ModelError, ModelFiles, ensure_ocr, ocr_files
from subsmith.onscreen import onnx_engine
from subsmith.onscreen.device import (
    OcrDeviceError,
    ocr_fallback_warning,
    plan_ocr_device,
)
from subsmith.onscreen.onnx_engine import (
    CPU_PROVIDER,
    CUDA_PROVIDER,
    InferenceSession,
    OnnxOcrEngine,
    set_logger_severity,
)
from subsmith.onscreen.types import Frame
from subsmith.paths import app_paths
from tests.onscreen.fixtures import FIXTURES, load_ppm

# --- helpers --------------------------------------------------------------------------


def blank_frame() -> Frame:
    pixels = np.full((120, 640, 3), 255, dtype=np.uint8)
    return Frame(time_ms=0, width=640, height=120, pixels=pixels.tobytes())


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


def engine_with(
    tmp_path: Path,
    *,
    device: str = "auto",
    available_providers: Sequence[str] = (CPU_PROVIDER,),
    fail_cuda: bool = False,
    registered: Mapping[str, Sequence[str]] | None = None,
    requests: list[Sequence[str]] | None = None,
) -> OnnxOcrEngine:
    """An engine whose sessions are fakes; only the provider decision is under test.

    `registered` names the providers a session reports after loading, keyed by file name;
    a session not named there registered exactly what it was asked for, as ONNX Runtime
    does when the requested provider loads. `requests` records the provider list handed to
    every session the engine opened.
    """
    det = tmp_path / "det.onnx"
    rec = tmp_path / "rec.onnx"
    config = tmp_path / "rec.yml"
    det.write_bytes(b"stub det model")
    rec.write_bytes(b"stub rec model")
    config.write_text(CONFIG, encoding="utf-8")
    registry = dict(registered or {})

    def factory(path: Path, providers: Sequence[str]) -> InferenceSession:
        if requests is not None:
            requests.append(tuple(providers))
        if fail_cuda and CUDA_PROVIDER in providers:
            raise RuntimeError("CUDA execution provider is not loadable")
        return ZeroDetSession(registry.get(path.name, providers))

    return OnnxOcrEngine(
        det,
        rec,
        config,
        device=device,
        available_providers=available_providers,
        session_factory=factory,
    )


# --- which provider ran, and what QA says about it ------------------------------------


def test_the_logger_severity_is_set_before_either_session_opens(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    det = tmp_path / "det.onnx"
    rec = tmp_path / "rec.onnx"
    config = tmp_path / "rec.yml"
    det.write_bytes(b"stub det model")
    rec.write_bytes(b"stub rec model")
    config.write_text(CONFIG, encoding="utf-8")
    calls: list[object] = []

    def open_session(path: Path, providers: Sequence[str]) -> InferenceSession:
        calls.append("session")
        return ZeroDetSession(providers)

    monkeypatch.setattr("subsmith.onscreen.onnx_engine._open_session", open_session)
    monkeypatch.setattr(
        "subsmith.onscreen.onnx_engine.set_logger_severity",
        lambda severity: calls.append(severity),
    )

    OnnxOcrEngine(
        det,
        rec,
        config,
        available_providers=(CPU_PROVIDER,),
        logger_severity=2,
    )

    assert calls == [2, "session", "session"]


def test_set_logger_severity_calls_onnxruntime(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    fake = ModuleType("onnxruntime")
    fake_module: Any = fake
    fake_module.set_default_logger_severity = calls.append
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)

    set_logger_severity(3)

    assert calls == [3]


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

    assert engine.read(blank_frame()) == ()


# --- the on-screen device rule: provider matrix, fallback and refusal ------------------


def test_auto_opens_both_sessions_with_cuda_registered_and_reports_cuda(tmp_path: Path) -> None:
    """OGC29.2: auto on a CUDA-capable runtime opens both sessions with CUDA registered."""
    requests: list[Sequence[str]] = []
    engine = engine_with(
        tmp_path,
        device="auto",
        available_providers=(CPU_PROVIDER, CUDA_PROVIDER),
        requests=requests,
    )

    assert engine.provider == "cuda"
    assert engine.fallback_reason is None
    assert requests == [
        (CUDA_PROVIDER, CPU_PROVIDER),
        (CUDA_PROVIDER, CPU_PROVIDER),
    ]


def test_cpu_opens_the_cpu_provider_only_even_when_cuda_is_listed(tmp_path: Path) -> None:
    """OGC29.3: the cpu setting opens the CPU provider only on a GPU-capable runtime."""
    requests: list[Sequence[str]] = []
    engine = engine_with(
        tmp_path,
        device="cpu",
        available_providers=(CPU_PROVIDER, CUDA_PROVIDER),
        requests=requests,
    )

    assert engine.provider == "cpu"
    assert engine.fallback_reason is None
    assert requests == [(CPU_PROVIDER,), (CPU_PROVIDER,)]


def test_auto_falls_back_to_cpu_when_a_cuda_session_raises_and_records_the_cause(
    tmp_path: Path,
) -> None:
    """OGC29.2: a CUDA session that raises leaves the run on the CPU with the cause kept."""
    requests: list[Sequence[str]] = []
    engine = engine_with(
        tmp_path,
        device="auto",
        available_providers=(CPU_PROVIDER, CUDA_PROVIDER),
        fail_cuda=True,
        requests=requests,
    )

    assert engine.provider == "cpu"
    assert engine.fallback_reason is not None
    assert "CUDA execution provider is not loadable" in engine.fallback_reason
    assert requests == [
        (CUDA_PROVIDER, CPU_PROVIDER),
        (CPU_PROVIDER,),
        (CPU_PROVIDER,),
    ]


def test_auto_falls_back_to_cpu_when_cuda_does_not_register_and_names_the_cause(
    tmp_path: Path,
) -> None:
    engine = engine_with(
        tmp_path,
        device="auto",
        available_providers=(CPU_PROVIDER, CUDA_PROVIDER),
        registered={"det.onnx": (CPU_PROVIDER,), "rec.onnx": (CPU_PROVIDER,)},
    )

    assert engine.provider == "cpu"
    assert engine.fallback_reason is not None
    assert "did not register on both on-screen sessions" in engine.fallback_reason


def test_explicit_cuda_refuses_a_runtime_that_lists_no_cuda_provider(tmp_path: Path) -> None:
    """OGC29.4: an explicit cuda request refuses rather than silently falling back."""
    requests: list[Sequence[str]] = []
    with pytest.raises(OcrDeviceError, match="no CUDA provider"):
        engine_with(
            tmp_path,
            device="cuda",
            available_providers=(CPU_PROVIDER,),
            requests=requests,
        )
    assert requests == []


def test_explicit_cuda_refuses_a_raising_session_naming_the_driver(tmp_path: Path) -> None:
    with pytest.raises(OcrDeviceError, match="NVIDIA driver"):
        engine_with(
            tmp_path,
            device="cuda",
            available_providers=(CPU_PROVIDER, CUDA_PROVIDER),
            fail_cuda=True,
        )


def test_explicit_cuda_refuses_sessions_that_register_no_cuda_naming_the_driver(
    tmp_path: Path,
) -> None:
    with pytest.raises(OcrDeviceError, match="NVIDIA driver"):
        engine_with(
            tmp_path,
            device="cuda",
            available_providers=(CPU_PROVIDER, CUDA_PROVIDER),
            registered={"rec.onnx": (CPU_PROVIDER,)},
        )


def test_gpu_recogniser_build_is_server_where_the_profile_names_one_and_mobile_otherwise(
    tmp_path: Path,
) -> None:
    """OGC29.6: a GPU run takes the server build where the profile names one, else mobile."""
    english = ocr_files(REGISTRY.profile("en").onscreen.recognisers, tmp_path, server=True)
    english_cpu = ocr_files(REGISTRY.profile("en").onscreen.recognisers, tmp_path, server=False)
    korean = ocr_files(REGISTRY.profile("ko").onscreen.recognisers, tmp_path, server=True)

    assert english.rec.variant == "server"
    assert english_cpu.rec.variant == "mobile"
    assert korean.rec.variant == "mobile"


# --- the device planner: card, provisioning and provider triggers ---------------------


def test_auto_plans_cuda_after_provisioning_when_the_card_and_provider_are_present(
    tmp_path: Path,
) -> None:
    calls: list[str] = []
    plan = plan_ocr_device(
        "auto",
        app_paths(home=str(tmp_path / "home")),
        card_present=lambda: True,
        provision=lambda: calls.append("provision"),
        runtime_providers=lambda: (CPU_PROVIDER, CUDA_PROVIDER),
    )

    assert plan.requested == "auto"
    assert plan.resolved == "cuda"
    assert plan.provisioned is True
    assert plan.fallback_reason is None
    assert calls == ["provision"]


def test_auto_without_a_card_plans_cpu_without_provisioning_and_names_the_cause(
    tmp_path: Path,
) -> None:
    def refuses() -> bool:
        raise AssertionError("no card must skip provisioning and the provider probe")

    plan = plan_ocr_device(
        "auto",
        app_paths(home=str(tmp_path / "home")),
        card_present=lambda: False,
        provision=refuses,
        runtime_providers=refuses,  # type: ignore[arg-type]
    )

    assert plan.resolved == "cpu"
    assert plan.provisioned is False
    assert plan.fallback_reason is not None
    assert "no NVIDIA card was found" in plan.fallback_reason
    assert "no NVIDIA card was found" in ocr_fallback_warning(plan.fallback_reason)


def test_auto_provisioning_failure_plans_cpu_naming_the_missing_library(tmp_path: Path) -> None:
    def failing() -> None:
        raise CudaError("cannot provide libcublas.so.12: network unreachable")

    plan = plan_ocr_device(
        "auto",
        app_paths(home=str(tmp_path / "home")),
        card_present=lambda: True,
        provision=failing,
        runtime_providers=lambda: (CPU_PROVIDER, CUDA_PROVIDER),
    )

    assert plan.resolved == "cpu"
    assert plan.fallback_reason is not None
    assert "libcublas.so.12" in plan.fallback_reason
    assert "libcublas.so.12" in ocr_fallback_warning(plan.fallback_reason)


def test_auto_with_no_cuda_provider_after_provisioning_falls_back_with_the_cause(
    tmp_path: Path,
) -> None:
    plan = plan_ocr_device(
        "auto",
        app_paths(home=str(tmp_path / "home")),
        card_present=lambda: True,
        provision=lambda: None,
        runtime_providers=lambda: (CPU_PROVIDER,),
    )

    assert plan.resolved == "cpu"
    assert plan.fallback_reason is not None
    assert "no CUDA provider" in plan.fallback_reason


def test_auto_with_an_unimportable_gpu_site_restores_the_cpu_package_for_the_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR-004: a GPU site whose onnxruntime cannot import falls back to the installed CPU one."""
    site = tmp_path / "gpu-site"
    (site / "onnxruntime").mkdir(parents=True)
    (site / "onnxruntime" / "__init__.py").write_text(
        'raise ImportError("the GPU onnxruntime build cannot be imported")\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in [n for n in sys.modules if n == "onnxruntime" or n.startswith("onnxruntime.")]:
        monkeypatch.delitem(sys.modules, name, raising=False)

    def provision() -> SimpleNamespace:
        cuda_runtime.activate_onnx_gpu(site)
        return SimpleNamespace(site=site)

    plan = plan_ocr_device(
        "auto",
        app_paths(home=str(tmp_path / "home")),
        card_present=lambda: True,
        provision=provision,
    )

    assert plan.resolved == "cpu"
    assert plan.fallback_reason is not None
    assert "no CUDA provider" in plan.fallback_reason
    assert str(site.resolve()) not in sys.path
    assert CPU_PROVIDER in onnx_engine._runtime_providers()


def test_an_onnxruntime_that_cannot_load_raises_model_error_not_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR-004: an OSError while importing onnxruntime is reported as a ModelError."""
    site = tmp_path / "broken-site"
    (site / "onnxruntime").mkdir(parents=True)
    (site / "onnxruntime" / "__init__.py").write_text(
        'raise OSError("libonnxruntime.so.1: cannot open shared object file")\n',
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(site))
    for name in [n for n in sys.modules if n == "onnxruntime" or n.startswith("onnxruntime.")]:
        monkeypatch.delitem(sys.modules, name, raising=False)

    with pytest.raises(ModelError, match="onnxruntime could not be loaded"):
        onnx_engine._runtime_providers()


def test_cpu_never_probes_the_card_provisions_or_asks_the_runtime(tmp_path: Path) -> None:
    """OGC29.3: the cpu setting touches nothing CUDA-related even when a card exists."""

    def refuses() -> bool:
        raise AssertionError("the cpu setting must not probe the card, provision or probe ORT")

    plan = plan_ocr_device(
        "cpu",
        app_paths(home=str(tmp_path / "home")),
        card_present=refuses,
        provision=refuses,
        runtime_providers=refuses,  # type: ignore[arg-type]
    )

    assert plan.resolved == "cpu"
    assert plan.provisioned is False
    assert plan.fallback_reason is None


def test_explicit_cuda_without_a_card_refuses_naming_the_driver_without_provisioning(
    tmp_path: Path,
) -> None:
    def refuses() -> None:
        raise AssertionError("a machine with no card must refuse before provisioning")

    with pytest.raises(OcrDeviceError, match="NVIDIA card or CUDA driver"):
        plan_ocr_device(
            "cuda",
            app_paths(home=str(tmp_path / "home")),
            card_present=lambda: False,
            provision=refuses,
            runtime_providers=lambda: (CUDA_PROVIDER,),
        )


def test_explicit_cuda_provisioning_failure_refuses_naming_the_missing_library(
    tmp_path: Path,
) -> None:
    def failing() -> None:
        raise CudaError("cannot provide libcudnn.so.9: no pinned CUDA runtime")

    with pytest.raises(OcrDeviceError, match=r"libcudnn\.so\.9"):
        plan_ocr_device(
            "cuda",
            app_paths(home=str(tmp_path / "home")),
            card_present=lambda: True,
            provision=failing,
            runtime_providers=lambda: (CUDA_PROVIDER,),
        )


def test_explicit_cuda_without_a_listed_provider_refuses_naming_the_missing_runtime(
    tmp_path: Path,
) -> None:
    with pytest.raises(OcrDeviceError, match="no CUDA provider"):
        plan_ocr_device(
            "cuda",
            app_paths(home=str(tmp_path / "home")),
            card_present=lambda: True,
            provision=lambda: None,
            runtime_providers=lambda: (CPU_PROVIDER,),
        )


# --- the language the engine is built for ---------------------------------------------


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

    assert engine.read(blank_frame()) == ()
