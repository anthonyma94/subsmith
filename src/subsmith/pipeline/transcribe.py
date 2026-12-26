"""Transcribe: faster-whisper behind the `Transcriber` protocol.

The adapter owns five decisions a real run depends on: which device it resolves to,
how the recognizer's float seconds become the word times every cue edge derives from,
where each decode window starts and ends (voice-activity pauses and language changes,
so one window is one language), what it asks the model for (multilingual detection per
window, beam, word timestamps, the glossary as hotwords on the second pass), and that
speech-free audio produces no segment at all.

Nothing else in the pipeline imports `faster_whisper`: the package is imported on first
use, only when no model factory was injected, so `make check` needs neither weights nor
CTranslate2. `model_dir` points at a local directory (the slow test resolves the cached
weights and passes it) and takes precedence over the model name.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from subsmith.pipeline.interpretation import DETECTION_WINDOW_MS, SpeechRun
from subsmith.pipeline.protocols import (
    PHASE_DOWNLOADING,
    PHASE_LOADING,
    PHASE_RECOGNIZING,
    PhaseCallback,
    ProgressCallback,
)
from subsmith.pipeline.types import PASS_ONE, PASSES, FieldError, Segment, Word

DEVICES: tuple[str, ...] = ("auto", "cpu", "cuda")
CPU_COMPUTE_TYPE = "int8"
CUDA_COMPUTE_TYPE = "float16"

# The extracted audio is 16 kHz mono, and faster-whisper's language detector reads
# float samples at that rate. One millisecond is sixteen samples.
SAMPLE_RATE_HZ = 16_000

# CTranslate2 is already parallel; more threads than this spends memory for no gain on a
# 30 s clip, and fewer makes the CPU path needlessly slow.
DEFAULT_CPU_THREADS = 8
BEAM_SIZE = 5

# Voice-activity silence that ends one voice-activity clip. faster-whisper's library
# default (two seconds) merges a reply in one language into the speech run of an answer
# in another, and the decoder then detects one language for both. Four hundred milliseconds
# keeps each turn in its own clip without cutting inside a word; the clips are merged back
# into candidate decode windows up to `DECODE_CLIP_MS` before any detection runs.
DECODE_SILENCE_MS = 400

# Longest candidate decode window handed to the model. The recogniser reads 30 s of audio
# at once and pads every window to that encoder input, so adjacent voice-activity clips
# are packed up to this span and a longer run is split at its pauses.
DECODE_CLIP_MS = 30_000

# A clip whose detected language is at least this confident is decoded as one window.
# Below it the clip is bisected until each half names one language: a window that
# straddles a language change is detected near a tie and can pick either language from
# one model load to the next, routing the wrong language as spoken.
LANGUAGE_SPLIT_CONFIDENCE = 0.9

# Shortest clip a language detection can bisect: a two-second window is too noisy to
# name one language, so a shorter clip is decoded as detected.
MIN_SPLIT_MS = 2400

# faster-whisper's multilingual mode: detect a language for each decode window instead of
# forcing one over the whole file. The adapter decodes one window per merged voice-activity
# candidate and per language switch, so each window is one language.
MULTILINGUAL = True

_MILLI = 1000


class TranscriptionError(RuntimeError):
    """Recognition ran, but its output cannot be carried as word-timed segments."""


def cuda_device_count() -> int:
    """How many CUDA devices CTranslate2 can see; a driver fault means zero."""
    try:
        import ctranslate2
    except ImportError:
        return 0
    try:
        return int(ctranslate2.get_cuda_device_count())
    except Exception:
        return 0


def resolve_device(requested: str, *, cuda_devices: int | None = None) -> str:
    """Keep an explicit device, and turn `auto` into what the machine has."""
    if requested not in DEVICES:
        raise ValueError(f"device must be one of {', '.join(DEVICES)}, got {requested!r}")
    if requested != "auto":
        return requested
    count = cuda_device_count() if cuda_devices is None else cuda_devices
    return "cuda" if count > 0 else "cpu"


def _milliseconds(seconds: Any) -> int:
    """Word and segment times are whole milliseconds from the first sample."""
    return round(float(seconds) * _MILLI)


def _model_class() -> Callable[..., Any]:
    try:
        import faster_whisper
    except ImportError as error:  # pragma: no cover - the package is a hard dependency
        raise TranscriptionError("faster-whisper is not installed") from error
    return cast(Callable[..., Any], faster_whisper.WhisperModel)


def _decode_audio(path: Path) -> Any:
    """Read the extracted audio as 16 kHz float samples, through faster-whisper."""
    try:
        from faster_whisper.audio import decode_audio
    except ImportError as error:  # pragma: no cover - the package is a hard dependency
        raise TranscriptionError("faster-whisper is not installed") from error
    return decode_audio(str(path), sampling_rate=SAMPLE_RATE_HZ)


def _vad_entries(
    samples: Any,
    *,
    min_silence_ms: int = 2000,
    max_speech_s: float = float("inf"),
) -> Sequence[Mapping[str, Any]]:
    """The Silero VAD speech chunks in sample indices; the model ships in the package.

    The defaults are faster-whisper's own (two seconds of silence ends a run, 400 ms of
    padding each side). Speech runs keep them; a decode clip asks for a shorter silence
    and a 30 s cap so each clip is one turn the recogniser can read in one window.
    """
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
    except ImportError as error:  # pragma: no cover - the package is a hard dependency
        raise TranscriptionError("faster-whisper is not installed") from error
    try:
        return cast(
            Sequence[Mapping[str, Any]],
            get_speech_timestamps(
                samples,
                VadOptions(
                    max_speech_duration_s=max_speech_s,
                    min_silence_duration_ms=min_silence_ms,
                ),
                sampling_rate=SAMPLE_RATE_HZ,
            ),
        )
    except Exception as error:
        raise TranscriptionError(f"voice activity detection failed: {error}") from error


def _candidate_groups(
    clips: Sequence[tuple[int, int]],
    *,
    limit_ms: int = DECODE_CLIP_MS,
) -> list[list[tuple[int, int]]]:
    """Group ordered voice-activity clips into candidate decode windows up to `limit_ms`.

    Pauses mark where turns end, but one utterance is not one decode window: the encoder
    reads 30 s at a time and every window pays one detection, so a clip per utterance
    spends an encoder pass for every pause. Adjacent clips are packed while the merged span
    (first clip start to last clip end) fits in `limit_ms`; a single clip longer than that
    stays its own group. Each group is detected once as one candidate window, and only a
    candidate whose language is uncertain is split, at its internal pauses before any
    midpoint.
    """
    groups: list[list[tuple[int, int]]] = []
    for start, end in clips:
        if end <= start:
            continue
        if groups:
            left = groups[-1][0][0]
            right = max(groups[-1][-1][1], end)
            if right - left <= limit_ms:
                groups[-1].append((start, end))
                continue
        groups.append([(start, end)])
    return groups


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
        audio_loader: Callable[[Path], Any] | None = None,
        speech_segmenter: Callable[[Any], Sequence[Mapping[str, Any]]] | None = None,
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
        self._audio_loader = audio_loader
        self._speech_segmenter = speech_segmenter
        self._samples_path: Path | None = None
        self._samples: Any | None = None

    @property
    def device(self) -> str:
        return self._device

    @property
    def model(self) -> str:
        return self._model_name

    def _load(
        self,
        on_progress: ProgressCallback | None = None,
        on_phase: PhaseCallback | None = None,
    ) -> Any:
        """Open the model once; a first run fetches the weights with byte progress.

        An injected `model_factory` or `model_dir` names an already-resolved model, so no
        fetch runs and `on_progress` is not called. A model name is fetched into `HF_HOME`
        through the catalogue's own snapshot download with a byte meter, and the local
        directory that yields is what `WhisperModel` opens, so the library does not fetch
        a second time. The phases are reported in order: `downloading` around the fetch
        (when the model has to be resolved by name), `loading` around the model open.
        """
        if self._model is None:
            factory = self._model_factory or _model_class()
            if self._model_factory is not None or self._model_dir is not None:
                source = str(self._model_dir) if self._model_dir is not None else self._model_name
            else:
                candidate = Path(self._model_name).expanduser()
                if candidate.is_dir():
                    source = str(candidate)
                else:
                    from subsmith.models import fetch_whisper

                    if on_phase is not None:
                        on_phase(PHASE_DOWNLOADING)

                    def report(_name: str, done: int, total: int) -> None:
                        if on_progress is not None:
                            on_progress(done, total)

                    source = str(fetch_whisper(self._model_name, progress=report))
            if on_phase is not None:
                on_phase(PHASE_LOADING)
            self._model = factory(
                source,
                device=self._device,
                compute_type=self._compute_type,
                cpu_threads=self._cpu_threads,
            )
        return self._model

    def _samples_for(self, audio_path: Path) -> Any:
        """Decode the audio once for speech runs and per-run detections, which share it."""
        path = Path(audio_path)
        if self._samples_path != path or self._samples is None:
            loader = self._audio_loader or _decode_audio
            self._samples = loader(path)
            self._samples_path = path
        return self._samples

    def speech_runs(self, audio_path: Path) -> tuple[SpeechRun, ...]:
        """The speech runs Silero VAD finds in the audio, in milliseconds, time ordered.

        The VAD chunks are faster-whisper's library defaults (two seconds of silence ends
        a run, with 400 ms of padding each side), so a pause shorter than that keeps two
        turns in one run.
        """
        samples = self._samples_for(audio_path)
        segmenter = self._speech_segmenter or _vad_entries
        runs: list[SpeechRun] = []
        for entry in segmenter(samples):
            start = int(entry["start"])
            end = int(entry["end"])
            if end <= start:
                continue
            runs.append(
                SpeechRun(
                    start_ms=round(start * 1000 / SAMPLE_RATE_HZ),
                    end_ms=round(end * 1000 / SAMPLE_RATE_HZ),
                )
            )
        return tuple(runs)

    def _entries(self, samples: Any, *, decoding: bool) -> Sequence[Mapping[str, Any]]:
        """The VAD entries for one job: speech runs by default, decode clips when asked."""
        if self._speech_segmenter is not None:
            return self._speech_segmenter(samples)
        if decoding:
            return _vad_entries(
                samples,
                min_silence_ms=DECODE_SILENCE_MS,
                max_speech_s=DECODE_CLIP_MS / _MILLI,
            )
        return _vad_entries(samples)

    def _clip_entries(self, samples: Any) -> list[tuple[int, int]]:
        """The voice-activity utterance spans of the audio in milliseconds, time ordered."""
        clips: list[tuple[int, int]] = []
        for entry in self._entries(samples, decoding=True):
            start = int(entry["start"])
            end = int(entry["end"])
            if end <= start:
                continue
            clips.append(
                (
                    round(start * _MILLI / SAMPLE_RATE_HZ),
                    round(end * _MILLI / SAMPLE_RATE_HZ),
                )
            )
        return sorted(clips)

    def _detect_clip_language(
        self, model: Any, samples: Any, start_ms: int, end_ms: int
    ) -> tuple[str | None, float]:
        """The model's language token and its confidence for one span of the audio."""
        start = round(start_ms * SAMPLE_RATE_HZ / _MILLI)
        stop = round(end_ms * SAMPLE_RATE_HZ / _MILLI)
        if stop <= start:
            return None, 0.0
        language, probability, _all = model.detect_language(audio=samples[start:stop])
        if not isinstance(language, str) or not language.strip():
            return None, 0.0
        confidence = (
            float(probability)
            if isinstance(probability, int | float) and not isinstance(probability, bool)
            else 0.0
        )
        return language.strip().lower(), confidence

    def _language_windows(
        self,
        model: Any,
        samples: Any,
        spans: Sequence[tuple[int, int]],
    ) -> list[tuple[int, int, str | None]]:
        """Split one candidate decode window where its language changes.

        A candidate the detector names confidently is one decode window. A candidate named
        below `LANGUAGE_SPLIT_CONFIDENCE` is cut at the voice-activity pause nearest its
        middle when it spans more than one clip, so a language change lands on a pause
        instead of inside a word, and a single clip that is still uncertain is bisected in
        half; recursively until every piece names one language or is shorter than
        `MIN_SPLIT_MS`. Adjacent pieces of one language are merged back into one window.
        """
        start_ms = spans[0][0]
        end_ms = max(span[1] for span in spans)
        language, confidence = self._detect_clip_language(model, samples, start_ms, end_ms)
        if confidence >= LANGUAGE_SPLIT_CONFIDENCE or end_ms - start_ms < MIN_SPLIT_MS:
            return [(start_ms, end_ms, language)]
        if len(spans) > 1:
            middle = start_ms + (end_ms - start_ms) // 2
            cut = min(
                range(1, len(spans)),
                key=lambda index: (abs(spans[index][0] - middle), index),
            )
            pieces = [
                *self._language_windows(model, samples, spans[:cut]),
                *self._language_windows(model, samples, spans[cut:]),
            ]
        else:
            middle = start_ms + (end_ms - start_ms) // 2
            pieces = [
                *self._language_windows(model, samples, [(start_ms, middle)]),
                *self._language_windows(model, samples, [(middle, end_ms)]),
            ]
        merged: list[tuple[int, int, str | None]] = []
        for piece in pieces:
            if merged and merged[-1][2] == piece[2]:
                merged[-1] = (merged[-1][0], piece[1], piece[2])
            else:
                merged.append(piece)
        return merged

    def detect_language(
        self,
        audio_path: Path,
        run: SpeechRun,
        *,
        on_progress: ProgressCallback | None = None,
        on_phase: PhaseCallback | None = None,
    ) -> str | None:
        """The model's language token for one speech run, from its first 30 seconds.

        One detection per run keeps the cost to one call per VAD run; the lane measured
        5.0 to 6.0 s per 30 s window on CPU with eight threads. The first call that opens
        the model reports the download and load phases and byte progress.
        """
        samples = self._samples_for(audio_path)
        start = round(run.start_ms * SAMPLE_RATE_HZ / 1000)
        end = min(len(samples), round(run.end_ms * SAMPLE_RATE_HZ / 1000))
        stop = min(end, start + round(DETECTION_WINDOW_MS * SAMPLE_RATE_HZ / 1000))
        if stop <= start:
            return None
        language, _probability, _all = self._load(
            on_progress=on_progress, on_phase=on_phase
        ).detect_language(audio=samples[start:stop])
        if not isinstance(language, str) or not language.strip():
            return None
        return language.strip().lower()

    def transcribe(
        self,
        audio_path: Path,
        *,
        hotwords: Sequence[str] = (),
        pass_index: int = PASS_ONE,
        on_progress: ProgressCallback | None = None,
        on_phase: PhaseCallback | None = None,
    ) -> list[Segment]:
        """Recognize `audio_path` once, returning word-timed segments in time order.

        No language is forced on the file: the decoder runs in multilingual mode over
        candidate windows merged from voice-activity clips up to `DECODE_CLIP_MS` and split
        at language changes the detector finds inside a candidate, so every decode window
        is one language and detects it itself. That keeps a file whose speech switches
        language inside one speech run from coming back with both turns in one language,
        and keeps the detected language of a mixed window from flipping between model
        loads, while paying one detection and one decode window per 30 s of speech rather
        than one per utterance. The line's language label
        used for routing arrives from the labelling stage afterwards, not from the
        recogniser. The recognizer's own segment text is kept when present; a segment
        whose text is blank falls back to its words rather than being dropped, because
        the words carry the boundaries the fit stage needs. `on_phase` names the
        download, load and recognition phases this pass enters, and `on_progress` reports
        segment ends against the media duration.
        """
        if pass_index not in PASSES:
            raise FieldError(f"pass_index must be one of {PASSES}, got {pass_index!r}")
        samples = self._samples_for(audio_path)
        terms = tuple(term.strip() for term in hotwords if term.strip())
        model = self._load(on_progress=on_progress, on_phase=on_phase)
        if on_phase is not None:
            on_phase(PHASE_RECOGNIZING)
        clips: list[tuple[int, int]] = []
        for spans in _candidate_groups(self._clip_entries(samples)):
            clips.extend(
                (left, right)
                for left, right, _language in self._language_windows(model, samples, spans)
            )
        if not clips:
            return []
        clip_timestamps: list[float] = []
        for start_ms, end_ms in clips:
            clip_timestamps.extend((start_ms / _MILLI, end_ms / _MILLI))
        options: dict[str, Any] = {
            # One decode window per clipped span; multilingual mode detects each window's
            # language instead of forcing one over the whole file.
            "multilingual": MULTILINGUAL,
            "beam_size": BEAM_SIZE,
            "word_timestamps": True,
            # Off for the raw pass: a repeated line feeds itself back into the next window.
            "condition_on_previous_text": False,
            "hotwords": ", ".join(terms) if terms else None,
            # Voice-activity detection already cut and merged the windows above, so the
            # decoder reads exactly those spans instead of running its own filter again.
            "clip_timestamps": clip_timestamps,
            "vad_filter": False,
        }
        segments, info = model.transcribe(samples, **options)
        total_ms = max(0, round(float(getattr(info, "duration", 0.0) or 0.0) * _MILLI))
        recognized: list[Segment] = []
        for raw in segments:
            segment = self._segment(raw, pass_index=pass_index, id=len(recognized) + 1)
            if segment is None:
                continue
            recognized.append(segment)
            if on_progress is not None:
                # A segment's end against the media duration: how much of the audio the
                # decoder has reached, in milliseconds. A zero duration says it cannot say.
                on_progress(segment.end_ms, total_ms)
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
            # A cue edge comes from a word time, so a segment the recognizer timed
            # but did not word-time cannot be carried: the only times it has are the ones
            # the fit stage must not use.
            raise TranscriptionError(
                f"the recognizer returned a segment at {start_ms} ms with text but no word"
                f" times: {text!r}"
            )
        if words:
            # The word is the accurate boundary, so a segment that misses one is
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
    "DECODE_CLIP_MS",
    "DECODE_SILENCE_MS",
    "DEFAULT_CPU_THREADS",
    "DEVICES",
    "LANGUAGE_SPLIT_CONFIDENCE",
    "MIN_SPLIT_MS",
    "MULTILINGUAL",
    "SAMPLE_RATE_HZ",
    "FasterWhisperTranscriber",
    "TranscriptionError",
    "cuda_device_count",
    "resolve_device",
]
