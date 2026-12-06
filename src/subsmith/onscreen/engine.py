"""The seam that keeps a model, a GPU and a network out of the test suite (OS10.8).

`local` recognition is ONNX Runtime and `llm` recognition is an HTTP call; neither can run
in CI, so both sit behind this protocol and every test uses `FakeEngine` from
`tests/onscreen/fakes.py`. This package talks to the protocol and never imports a runtime.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from subsmith.onscreen.types import Fragment, Frame


class OcrEngine(Protocol):
    """Text recognition over one sampled frame, behind a seam."""

    @property
    def provider(self) -> str:
        """The execution provider that actually ran, recorded in QA (OS10.6).

        `cpu` or `cuda` for the local engine, the endpoint name for the vision engine,
        `fake` for the test double.
        """
        ...

    def read(self, frame: Frame) -> Sequence[Fragment]:
        """Return every fragment of text in `frame` with its confidence and its box.

        A frame with no text returns an empty sequence and never raises (OS10.10).
        """
        ...
