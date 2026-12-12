"""Transcribe: faster-whisper behind the `Transcriber` protocol.

The adapter owns four decisions a real run depends on: which device it resolves to
(TR2.5), how the recognizer's float seconds become the word times every cue edge derives
from (TR2.2), what it asks the model for (beam, word timestamps, the glossary as hotwords
on the second pass, TR2.6), and that speech-free audio produces no segment at all (TR2.4).

Nothing else in the pipeline imports `faster_whisper`: the package is imported on first
use, only when no model factory was injected, so `make check` needs neither weights nor
CTranslate2. `model_dir` points at a local directory (the slow test resolves the cached
weights and passes it) and takes precedence over the model name.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from importlib import import_module
from pathlib import Path
from typing import Any, cast

from subsmith.pipeline.protocols import ProgressCallback
from subsmith.pipeline.types import PASS_ONE, PASSES, FieldError, Segment, Word

DEVICES: tuple[str, ...] = ("auto", "cpu", "cuda")
CPU_COMPUTE_TYPE = "int8"
CUDA_COMPUTE_TYPE = "float16"

# CTranslate2 is already parallel; more threads than this spends memory for no gain on a
# 30 s clip, and fewer makes the CPU path needlessly slow.
DEFAULT_CPU_THREADS = 8
BEAM_SIZE = 5

# TR2.4: speech-free audio must yield no segment. Measured on `large-v3`, the job default:
# digital silence, white noise at -50 and -40 dBFS and a 440 Hz tone each came back with
# one fabricated but word-timed segment whose own confidence was high (avg_logprob -0.31
# to -0.50), so the recognizer's `no_speech_threshold` cannot be the witness: its skip rule
# fires only when the log-probability is poor as well. Silero VAD is a second model that
# decides before decoding, and it ships inside the package
# (`faster_whisper/assets/silero_vad_v6.onnx`), so nothing is fetched at run time and the
# offline suite can rely on it. On speech it changed nothing: three fixtures kept the same
# segments, text, word times and probabilities with the filter on.
VAD_FILTER = True

_MILLI = 1000


class TranscriptionError(RuntimeError):
    """Recognition ran, but its output cannot be carried as word-timed segments."""


def cuda_device_count() -> int:
    """How many CUDA devices CTranslate2 can see; a driver fault means zero."""
    try:
        engine = import_module("ctranslate2")
    except ImportError:
        return 0
    try:
        return int(engine.get_cuda_device_count())
    except Exception:
        return 0


def resolve_device(requested: str, *, cuda_devices: int | None = None) -> str:
    """TR2.5: keep an explicit device, and turn `auto` into what the machine has."""
    if requested not in DEVICES:
        raise ValueError(f"device must be one of {', '.join(DEVICES)}, got {requested!r}")
    if requested != "auto":
        return requested
    count = cuda_device_count() if cuda_devices is None else cuda_devices
    return "cuda" if count > 0 else "cpu"


def _milliseconds(seconds: Any) -> int:
    """TR2.2: word and segment times are whole milliseconds from the first sample."""
    return round(float(seconds) * _MILLI)


def _model_class() -> Callable[..., Any]:
    try:
        module = import_module("faster_whisper")
    except ImportError as error:  # pragma: no cover - the package is a hard dependency
        raise TranscriptionError("faster-whisper is not installed") from error
    return cast(Callable[..., Any], module.WhisperModel)


class FasterWhisperTranscriber:
    """A `Transcriber` over faster-whisper, with the model loaded on first use."""

    def __init__(
        self,
        model: str = "large-v3",
        *,
        device: str = "auto",
        compute_type: str | None = None,
        cpu_threads: int = DEFAULT_CPU_THREADS,
        model_dir: Path | None = None,
        model_factory: Callable[..., Any] | None = None,
        cuda_devices: int | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise FieldError("transcriber model must be a non-blank name")
        self._device = resolve_device(device, cuda_devices=cuda_devices)
        self._model_name = model.strip()
        self._model_dir = model_dir
        self._compute_type = compute_type or (
            CPU_COMPUTE_TYPE if self._device == "cpu" else CUDA_COMPUTE_TYPE
        )
        self._cpu_threads = cpu_threads
        self._model_factory = model_factory
        self._model: Any | None = None

    @property
    def device(self) -> str:
        return self._device

    @property
    def model(self) -> str:
        return self._model_name

    def _load(self) -> Any:
        if self._model is None:
            factory = self._model_factory or _model_class()
            source = str(self._model_dir) if self._model_dir is not None else self._model_name
            self._model = factory(
                source,
                device=self._device,
                compute_type=self._compute_type,
                cpu_threads=self._cpu_threads,
            )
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
        """Recognize `audio_path` once, returning word-timed segments in time order.

        The recognizer's own segment text is kept when present; a segment whose text is
        blank falls back to its words rather than being dropped, because the words carry
        the boundaries the fit stage needs.
        """
        if pass_index not in PASSES:
            raise FieldError(f"pass_index must be one of {PASSES}, got {pass_index!r}")
        if not isinstance(language, str) or not language.strip():
            raise FieldError("transcribe needs a language token")
        terms = tuple(term.strip() for term in hotwords if term.strip())
        segments, _info = self._load().transcribe(
            str(audio_path),
            language=language.strip(),
            beam_size=BEAM_SIZE,
            word_timestamps=True,
            # Off for the raw pass: a repeated line feeds itself back into the next window.
            condition_on_previous_text=False,
            hotwords=", ".join(terms) if terms else None,
            # TR2.4: voice-activity detection drops non-speech before the decoder runs, so
            # a silent or music-only file cannot come back with a fabricated segment.
            vad_filter=VAD_FILTER,
        )
        recognized: list[Segment] = []
        for raw in segments:
            segment = self._segment(raw, pass_index=pass_index, id=len(recognized) + 1)
            if segment is None:
                continue
            recognized.append(segment)
            if on_progress is not None:
                # The total is not known before the generator is exhausted; 0 says so.
                on_progress(len(recognized), 0)
        return recognized

    def _segment(self, raw: Any, *, pass_index: int, id: int) -> Segment | None:
        words: list[Word] = []
        for candidate in getattr(raw, "words", None) or ():
            token = (getattr(candidate, "word", "") or "").strip()
            if not token:
                continue
            words.append(
                Word(
                    text=token,
                    start_ms=_milliseconds(getattr(candidate, "start", 0.0)),
                    end_ms=_milliseconds(getattr(candidate, "end", 0.0)),
                )
            )
        text = (getattr(raw, "text", "") or "").strip()
        if not text and not words:
            return None
        start_ms = _milliseconds(getattr(raw, "start", 0.0))
        end_ms = _milliseconds(getattr(raw, "end", 0.0))
        if text and not words:
            # TR2.2: a cue edge comes from a word time, so a segment the recognizer timed
            # but did not word-time cannot be carried: the only times it has are the ones
            # the fit stage must not use.
            raise TranscriptionError(
                f"the recognizer returned a segment at {start_ms} ms with text but no word"
                f" times: {text!r}"
            )
        if words:
            # TR2.2: the word is the accurate boundary, so a segment that misses one is
            # widened to cover it rather than having the word clamped or dropped.
            start_ms = min(start_ms, words[0].start_ms)
            end_ms = max(end_ms, words[-1].end_ms)
        if end_ms <= start_ms:
            return None
        try:
            return Segment(
                id=id,
                start_ms=start_ms,
                end_ms=end_ms,
                text=text or " ".join(word.text for word in words),
                words=tuple(words),
                pass_index=pass_index,
            )
        except FieldError as error:
            raise TranscriptionError(
                f"the recognizer returned a segment at {start_ms} ms that cannot be carried:"
                f" {error}"
            ) from error


__all__ = [
    "BEAM_SIZE",
    "CPU_COMPUTE_TYPE",
    "CUDA_COMPUTE_TYPE",
    "DEFAULT_CPU_THREADS",
    "DEVICES",
    "VAD_FILTER",
    "FasterWhisperTranscriber",
    "TranscriptionError",
    "cuda_device_count",
    "resolve_device",
]
