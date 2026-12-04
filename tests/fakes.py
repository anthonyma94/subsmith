"""Fakes for the two seams: no model, no GPU, no network, no files on disk.

`FakeTranscriber` returns a golden transcript with real word times, and `FakeTranslator`
returns a canned map, with modes that produce the malformed responses the validator and
its retry path exist to survive (XL4.2, XL4.3). Both record every call they receive so a
test can assert what the pipeline asked for, not only what it got back.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from subsmith.pipeline.protocols import ProgressCallback, TranslationRequest
from subsmith.pipeline.types import PASS_ONE, PASS_TWO, PASSES, FieldError, Segment, Word

# A three-segment Korean transcript with hand-checked word times. Segment ends sit a few
# tens of milliseconds past the last word, which is what a recognizer returns.
GOLDEN_SEGMENTS: tuple[Segment, ...] = (
    Segment(
        id=1,
        start_ms=1240,
        end_ms=2800,
        text="오늘은 진짜 일찍 왔네요.",
        words=(
            Word(text="오늘은", start_ms=1240, end_ms=1580),
            Word(text="진짜", start_ms=1660, end_ms=1880),
            Word(text="일찍", start_ms=1960, end_ms=2240),
            Word(text="왔네요", start_ms=2300, end_ms=2740),
        ),
    ),
    Segment(
        id=2,
        start_ms=3400,
        end_ms=4900,
        text="무슨 일 있어서 그래요?",
        words=(
            Word(text="무슨", start_ms=3400, end_ms=3620),
            Word(text="일", start_ms=3660, end_ms=3780),
            Word(text="있어서", start_ms=3820, end_ms=4280),
            Word(text="그래요", start_ms=4400, end_ms=4860),
        ),
    ),
    Segment(
        id=3,
        start_ms=7200,
        end_ms=8660,
        text="그냥 잠이 안 와서요.",
        words=(
            Word(text="그냥", start_ms=7200, end_ms=7480),
            Word(text="잠이", start_ms=7560, end_ms=7840),
            Word(text="안", start_ms=7920, end_ms=8060),
            Word(text="와서요", start_ms=8140, end_ms=8600),
        ),
    ),
)

# The pass-two disagreement fixture: the raw pass mishears one name, the glossary pass
# spells it as the glossary does (TR2.6).
GOLDEN_SEGMENTS_PASS_TWO: tuple[Segment, ...] = (
    GOLDEN_SEGMENTS[0],
    replace(GOLDEN_SEGMENTS[1], text="무슨 일이 있어서 그래요?"),
    GOLDEN_SEGMENTS[2],
)

GOLDEN_TRANSLATIONS: dict[int, str] = {
    1: "You really came early today.",
    2: "Is something going on?",
    3: "I just could not sleep.",
}

MalformedMode = Literal["ok", "missing", "missing_once", "extra", "non_string"]
MALFORMED_MODES: tuple[MalformedMode, ...] = (
    "ok",
    "missing",
    "missing_once",
    "extra",
    "non_string",
)

EXTRA_ID = 999_999
NON_STRING_VALUE = 42


@dataclass(frozen=True, slots=True)
class TranscribeCall:
    """One recorded `FakeTranscriber.transcribe` call."""

    audio_path: Path
    language: str
    hotwords: tuple[str, ...]
    pass_index: int


class FakeTranscriber:
    """Returns golden segments, whatever the audio is, and records every call."""

    def __init__(
        self,
        segments: Sequence[Segment] = GOLDEN_SEGMENTS,
        *,
        segments_pass_two: Sequence[Segment] | None = None,
        device: str = "cpu",
        model: str = "fake-whisper",
        report_progress: bool = True,
    ) -> None:
        if not isinstance(device, str) or not device.strip():
            raise FieldError("fake transcriber device must not be blank")
        if not isinstance(model, str) or not model.strip():
            raise FieldError("fake transcriber model must not be blank")
        self._segments = tuple(segments)
        self._segments_pass_two = None if segments_pass_two is None else tuple(segments_pass_two)
        self._device = device
        self._model = model
        self._report_progress = report_progress
        self.calls: list[TranscribeCall] = []

    @property
    def device(self) -> str:
        return self._device

    @property
    def model(self) -> str:
        return self._model

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str,
        hotwords: Sequence[str] = (),
        pass_index: int = PASS_ONE,
        on_progress: ProgressCallback | None = None,
    ) -> list[Segment]:
        if pass_index not in PASSES:
            raise FieldError(f"pass_index must be one of {PASSES}, got {pass_index}")
        if not isinstance(language, str) or not language.strip():
            raise FieldError("fake transcriber needs a language")
        self.calls.append(
            TranscribeCall(
                audio_path=Path(audio_path),
                language=language,
                hotwords=tuple(hotwords),
                pass_index=pass_index,
            )
        )
        if pass_index == PASS_TWO and self._segments_pass_two is not None:
            source = self._segments_pass_two
        else:
            source = self._segments
        segments = [replace(segment, pass_index=pass_index) for segment in source]
        if on_progress is not None and self._report_progress:
            on_progress(len(segments), len(segments))
        return segments


class FakeTranslator:
    """Answers from a canned map, or from a deliberate defect for retry tests.

    `mode` says what to do to the response:

    - `ok`: every requested id, translated.
    - `missing`: `broken_ids` are absent from every response, so the chunk can never pass
      validation (XL4.6).
    - `missing_once`: `broken_ids` are absent from the first response only, so a retry
      that carries the validation error recovers them (XL4.2).
    - `extra`: one id that was never requested is added (XL4.3).
    - `non_string`: one requested id maps to an int instead of a string (XL4.3).
    """

    def __init__(
        self,
        canned: Mapping[Any, str] | None = None,
        *,
        mode: MalformedMode = "ok",
        broken_ids: Sequence[int] = (),
    ) -> None:
        if mode not in MALFORMED_MODES:
            raise FieldError(f"mode must be one of {MALFORMED_MODES}, got {mode!r}")
        if mode in ("missing", "missing_once") and not broken_ids:
            raise FieldError(f"mode {mode!r} needs at least one id in broken_ids")
        if canned is not None and not isinstance(canned, Mapping):
            raise FieldError("canned translations must be a mapping of id to text")
        self.canned: dict[int, str] = {}
        for key, text in (canned or {}).items():
            if isinstance(key, bool) or not isinstance(key, int):
                try:
                    key = int(key)
                except TypeError, ValueError:
                    raise FieldError(f"canned key {key!r} is not an id") from None
            if not isinstance(text, str):
                raise FieldError(f"canned translation for id {key} is not a string")
            self.canned[key] = text
        self.mode = mode
        self.broken_ids = tuple(broken_ids)
        self.requests: list[TranslationRequest] = []
        self.responses: list[dict[str, object]] = []

    @property
    def call_count(self) -> int:
        return len(self.requests)

    def translate(self, request: TranslationRequest) -> Mapping[str, object]:
        self.requests.append(request)
        call = len(self.requests)
        response: dict[str, object] = {
            str(unit.id): self.canned.get(unit.id, f"[{request.target_lang}] {unit.text}")
            for unit in request.units
        }
        if self.mode == "missing" or (self.mode == "missing_once" and call == 1):
            for broken in self.broken_ids:
                response.pop(str(broken), None)
        elif self.mode == "extra":
            response[str(EXTRA_ID)] = "an id nobody asked for"
        elif self.mode == "non_string":
            target = str(self.broken_ids[0]) if self.broken_ids else str(request.units[0].id)
            if target in response:
                response[target] = NON_STRING_VALUE
        self.responses.append(response)
        return response
