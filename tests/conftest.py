"""Shared pytest setup: the src layout on the path, and no host GPU probe in the default suite.

`scripts/check.sh` runs `pytest` in a venv that holds only ruff, mypy and pytest, so the
package is not installed and `src` has to reach `sys.path` from here.
"""

import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(autouse=True)
def no_host_gpu_probe(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """The default suite must not probe the host for an NVIDIA card (PR-009).

    `plan_ocr_device("auto")`, `prepare_cuda_runtime("auto")` and
    `models_cli._server_choice_for_machine(None)` call
    `cuda_runtime.nvidia_card_present`, and a card-probe true on a developer machine sends
    an un-stubbed test into the CUDA runtime and ONNX Runtime wheel downloads or the server
    recovery models. A test that reads the host hardware passes on card-less CI and fails or
    downloads on a GPU machine, against AGENTS.md's "No network in tests" and "no GPU in
    the default suite". Tests that need the real host are marked `slow`, `integration` or
    `gpu`; every other test that reaches the probe fails here with its own name instead.
    """
    if any(request.node.get_closest_marker(marker) for marker in ("slow", "integration", "gpu")):
        return
    from subsmith import cuda_runtime

    def refuse() -> bool:
        raise AssertionError(
            "the default suite must not probe the host for an NVIDIA card: pass a card_present "
            "seam or stub cuda_runtime.nvidia_card_present (tests/test_cli_run.py "
            "patch_device_plan, tests/test_models_cli.py cardless_machine)"
        )

    monkeypatch.setattr(cuda_runtime, "nvidia_card_present", refuse)
