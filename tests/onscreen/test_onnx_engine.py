"""The local engine: the provider decision and the language file setup.

The provider is the subject: the engine reports the execution provider it actually used.
The model catalogue and the download live in `tests/test_models.py`; this file never
touches the network and needs no model on disk. The two `slow` tests read the committed
fixture frame only when the Korean pair is installed.
"""

import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from subsmith.models import ModelError, ModelFiles, ensure_ocr
from subsmith.onscreen.onnx_engine import (
    CPU_PROVIDER,
    CUDA_PROVIDER,
    InferenceSession,
    OnnxOcrEngine,
    set_logger_severity,
)
from subsmith.onscreen.types import Frame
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
