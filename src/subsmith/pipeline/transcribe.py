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
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

from subsmith.pipeline import timing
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

# A decode window is closed at the first pause once it has been speech for this long: a
# window this short cannot be mislabelled outside the job's set (a 0.9 to 1.2 s clip was
# read as Spanish or Russian), and one language detection per window is reliable.
SENTENCE_MIN_MS = 10_000

# Voice-activity detection runs with fresh Silero state per chunk this long: the model is
# stateful over a whole file, and after about thirty seconds of music it stops reporting
# speech for the rest of the file. Each chunk is detected on its own and its clips are
# shifted back onto the audio timeline.
VAD_CHUNK_MS = 10_000

# A decoded segment's own audio slice is re-read in its own language only when its own
# detection is at least this confident and names another language than its window's.
# Measured over the whole 650 s clip (123 segments, 33 windows): at 0.85 every re-read
# repaired a real switch (0.85 to 0.91); lower thresholds re-read noise slices into wrong
# text (0.81 on a Japanese syllable read as Portuguese, 0.83 on a Korean line read as
# Japanese).
LINE_LANGUAGE_MIN_CONFIDENCE = 0.85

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


def _chunked_vad_entries(
    samples: Any,
    *,
    chunk_ms: int = VAD_CHUNK_MS,
    min_silence_ms: int = DECODE_SILENCE_MS,
    max_speech_s: float = DECODE_CLIP_MS / _MILLI,
) -> list[Mapping[str, Any]]:
    """The Silero VAD entries with fresh state per chunk, shifted onto the audio timeline.

    The model carries state from chunk to chunk, so a long stretch of music or noise can
    stop it reporting speech afterwards; a fresh call per chunk does not. Each entry's
    sample indices are offset by the chunk's start so the result is the whole file's.
    """
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
    except ImportError as error:  # pragma: no cover - the package is a hard dependency
        raise TranscriptionError("faster-whisper is not installed") from error
    step = int(chunk_ms * SAMPLE_RATE_HZ / _MILLI)
    length = len(samples)
    entries: list[Mapping[str, Any]] = []
    try:
        for offset in range(0, length, step):
            piece = samples[offset : offset + step]
            if len(piece) == 0:
                continue
            chunks = get_speech_timestamps(
                piece,
                VadOptions(
                    max_speech_duration_s=max_speech_s,
                    min_silence_duration_ms=min_silence_ms,
                ),
                sampling_rate=SAMPLE_RATE_HZ,
            )
            for entry in chunks:
                entries.append(
                    {
                        "start": int(entry["start"]) + offset,
                        "end": int(entry["end"]) + offset,
                    }
                )
    except Exception as error:
        raise TranscriptionError(f"voice activity detection failed: {error}") from error
    return entries


def _merge_clips(
    clips: Sequence[tuple[int, int]], *, max_ms: int = DECODE_CLIP_MS
) -> list[tuple[int, int]]:
    """Merge touching or overlapping clips across chunk boundaries, up to `max_ms`.

    A speech run longer than the encoder read is closed at the cap and the next clip
    opens a new clip, so no merged clip exceeds `max_ms` and no voice-activity clip is
    cut. The chunked VAD's own speech-run cap keeps a single clip within `max_ms`.
    """
    merged: list[tuple[int, int]] = []
    for start, end in sorted(clips):
        if end <= start:
            continue
        if merged and start <= merged[-1][1] and max(merged[-1][1], end) - merged[-1][0] <= max_ms:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _sentence_windows(
    clips: Sequence[tuple[int, int]],
    *,
    min_ms: int = SENTENCE_MIN_MS,
    max_ms: int = DECODE_CLIP_MS,
) -> list[tuple[tuple[int, int], list[tuple[int, int]]]]:
    """Pack voice-activity clips into sentence-shaped decode windows.

    A window closes at the first pause once its span has reached `min_ms`; a single clip
    stays whole up to `max_ms` (the encoder's 30 s input) and is never cut here, and a
    window never grows past `max_ms` between clips. Cuts land only at pauses between
    clips. Returns each window's span and the clips it holds.
    """
    windows: list[tuple[tuple[int, int], list[tuple[int, int]]]] = []
    span: tuple[int, int] | None = None
    held: list[tuple[int, int]] = []
    for start, end in clips:
        if end <= start:
            continue
        if span is None:
            span, held = (start, end), [(start, end)]
            continue
        grown = (span[0], max(span[1], end))
        if grown[1] - grown[0] <= max_ms and span[1] - span[0] < min_ms:
            span = grown
            held.append((start, end))
        else:
            windows.append((span, held))
            span, held = (start, end), [(start, end)]
    if span is not None:
        windows.append((span, held))
    return windows


# Decoding runs at temperature 0 only: the fallback ladder (0.2 to 1.0) re-generates a
# window up to six times on audio that trips the compression-ratio gate (a crowd cheer turns
# into a run of one character), which measured 291 to 408 s for one 11.5 s window on CPU with
# different text each run. A degenerate run is truncated instead (see
# `_truncate_repeated_characters`), never retried.
TRANSCRIBE_TEMPERATURE = 0.0

# Longest run of one repeated character a line may keep. Measured: human subtitles repeat a
# character at most a handful of times (ㅋㅋㅋ, あああ, Noooo!); 3 or more runs on this clip are
# decoder degeneration (the 33 and 224 character runs of `오`). A limit of 8 touched no real
# line of the clip.
MAX_REPEATED_CHARACTERS = 8


def _truncate_repeated_characters(text: str, limit: int = MAX_REPEATED_CHARACTERS) -> str:
    """Cap any run of one repeated character (spaces between the copies included) at `limit`.

    The recogniser writes one token per frame over a crowd cheer, producing a run of tens or
    hundreds of one character, sometimes separated by spaces (`오 오 오 ...`). A run longer
    than `limit` is cut to `limit` copies with the spaces removed; everything else is left
    exactly as decoded.
    """
    out: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        ch = text[index]
        if ch.isspace():
            out.append(ch)
            index += 1
            continue
        end = index
        count = 0
        while True:
            if end < length and text[end] == ch:
                count += 1
                end += 1
            elif end < length and text[end] == " " and end + 1 < length and text[end + 1] == ch:
                end += 1
            else:
                break
        if count > limit:
            out.append(ch * limit)
        else:
            out.append(text[index:end])
        index = end
    return "".join(out)


# faster-whisper keeps at most half the model's 448-token context for the hotword hint and
# silently cuts a longer string from the tail; the list is trimmed here at a term
# boundary instead (finding 03, measured: a 57-cell table truncated mid-word).
HOTWORD_TOKEN_BUDGET = 220


def _bounded_hotwords(model: Any, terms: Sequence[str]) -> str | None:
    """The hotword string, trimmed at a term boundary to fit the prompt budget."""
    if not terms:
        return None
    tokenizer = getattr(model, "hf_tokenizer", None)
    joined = ", ".join(terms)
    if tokenizer is None:
        return joined
    limit = HOTWORD_TOKEN_BUDGET

    def count(text: str) -> int:
        return len(tokenizer.encode(" " + text).ids)

    if count(joined) <= limit:
        return joined
    kept: list[str] = []
    for term in terms:
        candidate = ", ".join([*kept, term])
        if count(candidate) > limit:
            break
        kept.append(term)
    return ", ".join(kept) if kept else None


class FasterWhisperRepairer:
    """Re-decodes a flagged line from windows extended one clip back and one forward.

    Uses the transcriber's already-loaded model and decoded samples, so no second model
    load and no second audio decode. Each extension snaps to the voice-activity clip
    boundaries, stays under the 30 s encoder read, decodes in the language the extended
    window detects at temperature 0, and gets the window's hotwords plus the flag's term.
    """

    def __init__(self, transcriber: FasterWhisperTranscriber) -> None:
        self._transcriber = transcriber
        self._clips: list[tuple[int, int]] | None = None

    def candidates(
        self,
        segment: Any,
        *,
        hotwords: Sequence[str] = (),
        flag: Any,
    ) -> list[Any]:
        from subsmith.pipeline.repair import RepairCandidate

        transcriber = self._transcriber
        samples = transcriber._samples
        if samples is None:
            return []
        model = transcriber._model
        if model is None:
            return []
        if self._clips is None:
            self._clips = transcriber._clip_entries(samples)
        clips = self._clips
        hits = [
            i for i, (ca, cb) in enumerate(clips) if ca < segment.end_ms and cb > segment.start_ms
        ]
        if not hits:
            return []
        lo, hi = hits[0], hits[-1]
        terms = [term for term in hotwords if term.strip()]
        for extra in (getattr(flag, "term", "") or "", getattr(flag, "rendering", "") or ""):
            if extra.strip() and extra not in terms:
                terms.append(extra)
        hint = _bounded_hotwords(model, tuple(dict.fromkeys(terms)))
        out: list[Any] = [
            RepairCandidate(
                text=segment.text,
                language=segment.language or "",
                start_ms=segment.start_ms,
                end_ms=segment.end_ms,
                words=segment.words,
                origin="original",
            )
        ]
        for origin, (i0, i1) in (
            ("back", (max(0, lo - 1), hi)),
            ("forward", (lo, min(len(clips) - 1, hi + 1))),
        ):
            ws, we = clips[i0][0], clips[i1][1]
            if we - ws > DECODE_CLIP_MS or (ws, we) == (segment.start_ms, segment.end_ms):
                continue
            start = round(ws * SAMPLE_RATE_HZ / _MILLI)
            stop = round(we * SAMPLE_RATE_HZ / _MILLI)
            language, _p = transcriber._detect_clip_language(model, samples, ws, we)
            options: dict[str, Any] = {
                "language": language,
                "temperature": [TRANSCRIBE_TEMPERATURE],
                "beam_size": BEAM_SIZE,
                "word_timestamps": True,
                "condition_on_previous_text": False,
                "vad_filter": False,
            }
            if hint:
                options["hotwords"] = hint
            with timing.timed("repair_decode"):
                raw_iter, _info = model.transcribe(samples[start:stop], **options)
                raw_segments = list(raw_iter)
            pieces = []
            for raw in raw_segments:
                built = transcriber._segment(raw, pass_index=segment.pass_index, id=0, offset_ms=ws)
                if built is None:
                    continue
                if built.end_ms > segment.start_ms and built.start_ms < segment.end_ms:
                    pieces.append(built)
            if not pieces:
                continue
            text = " ".join(piece.text.strip() for piece in pieces).strip()
            words = tuple(word for piece in pieces for word in piece.words)
            out.append(
                RepairCandidate(
                    text=text,
                    language=language or segment.language or "",
                    start_ms=segment.start_ms,
                    end_ms=segment.end_ms,
                    words=words,
                    origin=origin,
                )
            )
        return out


class FasterWhisperLanguageAuditor:
    """Re-decodes a line's own slice in the other candidate languages and compares scores.

    Candidates are `(token, script)` pairs the caller admits (a Latin-script language is
    never one: the recogniser treats it as a translation target, finding 03). The line's
    labelled language is decoded the same way as the baseline; another candidate wins only
    when its avg_logprob beats the baseline by `LANGUAGE_MARGIN`, its text is written in
    its own script and it is not blank. Everything is temperature 0, beam 1, on the same
    samples the transcriber already decoded.
    """

    def __init__(
        self,
        transcriber: FasterWhisperTranscriber,
        candidates: Sequence[tuple[str, Any]],
        *,
        margin: float | None = None,
    ) -> None:
        from subsmith.pipeline.audit import LANGUAGE_MARGIN

        self._transcriber = transcriber
        self._candidates = tuple(candidates)
        self._margin = LANGUAGE_MARGIN if margin is None else margin

    def better(self, segment: Any) -> Any:
        from subsmith.pipeline.audit import LanguageFinding
        from subsmith.pipeline.repair import words_within

        transcriber = self._transcriber
        samples = transcriber._samples
        model = transcriber._model
        if samples is None or model is None:
            return None
        label = (segment.language or "").strip().lower()
        if not label:
            return None
        start = round(segment.start_ms * SAMPLE_RATE_HZ / _MILLI)
        stop = round(segment.end_ms * SAMPLE_RATE_HZ / _MILLI)
        if stop <= start:
            return None
        piece = samples[start:stop]
        baseline = self._score(model, piece, label)
        if baseline is None or baseline == float("-inf"):
            return None
        best: tuple[float, str, list[Any]] | None = None
        for token, script in self._candidates:
            key = token.strip().lower()
            if not key or key == label:
                continue
            decoded = self._decode(model, piece, key)
            if decoded is None:
                continue
            score, raws = decoded
            if score == float("-inf"):
                continue
            text = " ".join((getattr(raw, "text", "") or "").strip() for raw in raws).strip()
            if not text or not script.covers(text):
                continue
            if score < baseline + self._margin:
                continue
            if best is None or score > best[0]:
                best = (score, key, raws)
        if best is None:
            return None
        score, key, raws = best
        pieces = [
            built
            for raw in raws
            if (
                built := transcriber._segment(
                    raw, pass_index=segment.pass_index, id=segment.id, offset_ms=segment.start_ms
                )
            )
            is not None
        ]
        text = " ".join(piece.text.strip() for piece in pieces).strip()
        words = words_within(
            tuple(word for piece in pieces for word in piece.words),
            segment.start_ms,
            segment.end_ms,
        )
        if not text or not words:
            return None
        return LanguageFinding(
            line_id=segment.id,
            language=key,
            text=text,
            words=words,
            margin=round(score - baseline, 3),
        )

    def _decode(self, model: Any, piece: Any, language: str) -> tuple[float, list[Any]] | None:
        options: dict[str, Any] = {
            "language": language,
            "temperature": [TRANSCRIBE_TEMPERATURE],
            "beam_size": 1,
            "word_timestamps": True,
            "condition_on_previous_text": False,
            "vad_filter": False,
        }
        try:
            with timing.timed("audit_decode"):
                raw_iter, _info = model.transcribe(piece, **options)
                raws = list(raw_iter)
        except Exception:
            return None
        return self._mean_logprob(raws), raws

    def _score(self, model: Any, piece: Any, language: str) -> float | None:
        decoded = self._decode(model, piece, language)
        if decoded is None:
            return None
        score, raws = decoded
        if not raws:
            return None
        return score

    @staticmethod
    def _mean_logprob(raws: Sequence[Any]) -> float:
        values = [
            float(value)
            for raw in raws
            if isinstance(value := getattr(raw, "avg_logprob", None), int | float)
            and not isinstance(value, bool)
        ]
        return min(values) if values else float("-inf")


class FasterWhisperListener:
    """Re-decodes one line's own audio on demand, for the rescue tool's `listen` action.

    Reads the same samples the transcriber already decoded; the language is the one the
    action asked for, or the line's label when none was named, or a detection over the
    span when the label is missing. Returns the decoded text, or None on no speech.
    """

    def __init__(self, transcriber: FasterWhisperTranscriber) -> None:
        self._transcriber = transcriber

    def listen(self, segment: Any, *, language: str = "") -> str | None:
        transcriber = self._transcriber
        samples = transcriber._samples
        model = transcriber._model
        if samples is None or model is None:
            return None
        start = round(segment.start_ms * SAMPLE_RATE_HZ / _MILLI)
        stop = round(segment.end_ms * SAMPLE_RATE_HZ / _MILLI)
        if stop <= start:
            return None
        key = (language or "").strip().lower() or (segment.language or "").strip().lower()
        if not key:
            key, _confidence = transcriber._detect_clip_language(
                model, samples, segment.start_ms, segment.end_ms
            )
        if not key:
            return None
        options: dict[str, Any] = {
            "language": key,
            "temperature": [TRANSCRIBE_TEMPERATURE],
            "beam_size": BEAM_SIZE,
            "word_timestamps": True,
            "condition_on_previous_text": False,
            "vad_filter": False,
        }
        try:
            raws, _info = model.transcribe(samples[start:stop], **options)
            text = " ".join((getattr(raw, "text", "") or "").strip() for raw in raws).strip()
        except Exception:
            return None
        return text or None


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

    def _clip_entries(self, samples: Any) -> list[tuple[int, int]]:
        """The voice-activity utterance spans of the audio in milliseconds, time ordered.

        An injected `speech_segmenter` answers as-is; the shipped path runs Silero with
        fresh state per `VAD_CHUNK_MS` chunk and merges touching clips across the chunk
        boundaries.
        """
        if self._speech_segmenter is not None:
            entries: Sequence[Mapping[str, Any]] = self._speech_segmenter(samples)
        else:
            entries = _chunked_vad_entries(samples)
        clips: list[tuple[int, int]] = []
        for entry in entries:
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
        return _merge_clips(clips)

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

    def _window_language(self, model: Any, samples: Any, start_ms: int, end_ms: int) -> str | None:
        """The language a decode window is read in: its own detection over the whole span."""
        language, _confidence = self._detect_clip_language(model, samples, start_ms, end_ms)
        return language

    def _reread_slice(
        self,
        model: Any,
        samples: Any,
        start_ms: int,
        end_ms: int,
        language: str,
        *,
        hotwords: str | None,
    ) -> list[Any] | None:
        """Decode one slice forced to `language`; None when the call cannot be made."""
        start = round(start_ms * SAMPLE_RATE_HZ / _MILLI)
        stop = round(end_ms * SAMPLE_RATE_HZ / _MILLI)
        if stop <= start:
            return None
        options: dict[str, Any] = {
            "language": language,
            "temperature": [TRANSCRIBE_TEMPERATURE],
            "beam_size": BEAM_SIZE,
            "word_timestamps": True,
            "condition_on_previous_text": False,
            "vad_filter": False,
        }
        if hotwords:
            options["hotwords"] = hotwords
        try:
            segments, _info = model.transcribe(samples[start:stop], **options)
        except Exception:
            return None
        return list(segments)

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
        window_hotwords: Callable[[int, int], Sequence[str]] | None = None,
        pass_index: int = PASS_ONE,
        on_progress: ProgressCallback | None = None,
        on_phase: PhaseCallback | None = None,
    ) -> list[Segment]:
        """Recognize `audio_path` once, returning word-timed segments in time order.

        Each sentence window (voice-activity clips packed to at least 10 s, closed at a
        pause, capped at the 30 s encoder read) is decoded as one span in the language its
        own detection names over the whole window, at temperature 0 only, with the glossary
        rows as hotwords. A decoded line whose own audio slice detects another language
        confidently is read again in that language. The line's language label used for
        routing arrives from the labelling stage afterwards, not from the recogniser. The
        recognizer's own segment text is kept when present; a segment whose text is blank
        falls back to its words rather than being dropped, because the words carry the
        boundaries the fit stage needs. `on_phase` names the download, load and
        recognition phases this pass enters, and `on_progress` reports segment ends
        against the media duration.
        """
        if pass_index not in PASSES:
            raise FieldError(f"pass_index must be one of {PASSES}, got {pass_index!r}")
        samples = self._samples_for(audio_path)
        terms = tuple(term.strip() for term in hotwords if term.strip())
        model = self._load(on_progress=on_progress, on_phase=on_phase)
        if on_phase is not None:
            on_phase(PHASE_RECOGNIZING)
        windows = _sentence_windows(self._clip_entries(samples))
        if not windows:
            return []
        total_ms = round(len(samples) * _MILLI / SAMPLE_RATE_HZ)
        recognized: list[Segment] = []

        for (win_start, win_end), _clips in windows:
            if window_hotwords is not None:
                window_terms = tuple(
                    term.strip() for term in window_hotwords(win_start, win_end) if term.strip()
                )
            else:
                window_terms = terms
            hint = _bounded_hotwords(model, window_terms)
            with timing.timed("whisper_window_language"):
                language = self._window_language(model, samples, win_start, win_end)
            start = round(win_start * SAMPLE_RATE_HZ / _MILLI)
            stop = round(win_end * SAMPLE_RATE_HZ / _MILLI)
            piece = samples[start:stop]
            options: dict[str, Any] = {
                # The window's own language over the whole span (at least 10 s except the
                # last window), so a short clip inside it cannot be mislabelled.
                "language": language,
                # Temperature 0 only: no retry ladder over a degenerate window.
                "temperature": [TRANSCRIBE_TEMPERATURE],
                "beam_size": BEAM_SIZE,
                "word_timestamps": True,
                # Off for the raw pass: a repeated line feeds itself back into the next window.
                "condition_on_previous_text": False,
                "hotwords": hint,
                "vad_filter": False,
            }
            with timing.timed("whisper_window_decode"):
                raw_iter, _info = model.transcribe(piece, **options)
                raw_segments = list(raw_iter)
            for raw in raw_segments:
                segment = self._segment(raw, pass_index=pass_index, id=0, offset_ms=win_start)
                if segment is None:
                    continue
                # Per-line language check: a segment whose own slice detects another
                # language, confidently, is read again in that language. A low-confidence
                # answer alone never cuts or rewrites anything.
                if language is not None:
                    with timing.timed("whisper_line_language"):
                        own, confidence = self._detect_clip_language(
                            model, samples, segment.start_ms, segment.end_ms
                        )
                    if (
                        own is not None
                        and own != language
                        and confidence >= LINE_LANGUAGE_MIN_CONFIDENCE
                    ):
                        with timing.timed("whisper_line_reread"):
                            reread = self._reread_slice(
                                model,
                                samples,
                                segment.start_ms,
                                segment.end_ms,
                                own,
                                hotwords=hint,
                            )
                        if reread:
                            for raw_again in reread:
                                replaced = self._segment(
                                    raw_again,
                                    pass_index=pass_index,
                                    id=0,
                                    offset_ms=segment.start_ms,
                                )
                                if replaced is None:
                                    continue
                                recognized.append(replace(replaced, language=own))
                            continue
                recognized.append(segment)

        recognized.sort(key=lambda item: (item.start_ms, item.end_ms))
        numbered: list[Segment] = []
        for index, segment in enumerate(recognized, start=1):
            numbered.append(
                Segment(
                    id=index,
                    start_ms=segment.start_ms,
                    end_ms=segment.end_ms,
                    text=segment.text,
                    words=segment.words,
                    pass_index=segment.pass_index,
                    speaker=segment.speaker,
                    language=segment.language,
                )
            )
            if on_progress is not None:
                # A segment's end against the media duration: how much of the audio the
                # decoder has reached, in milliseconds. A zero duration says it cannot say.
                on_progress(segment.end_ms, total_ms)
        return numbered

    def _segment(self, raw: Any, *, pass_index: int, id: int, offset_ms: int = 0) -> Segment | None:
        words: list[Word] = []
        for candidate in getattr(raw, "words", None) or ():
            token = (getattr(candidate, "word", "") or "").strip()
            if not token:
                continue
            words.append(
                Word(
                    text=token,
                    start_ms=_milliseconds(getattr(candidate, "start", 0.0)) + offset_ms,
                    end_ms=_milliseconds(getattr(candidate, "end", 0.0)) + offset_ms,
                )
            )
        text = _truncate_repeated_characters((getattr(raw, "text", "") or "").strip())
        if not text and not words:
            return None
        start_ms = _milliseconds(getattr(raw, "start", 0.0)) + offset_ms
        end_ms = _milliseconds(getattr(raw, "end", 0.0)) + offset_ms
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
    "HOTWORD_TOKEN_BUDGET",
    "LINE_LANGUAGE_MIN_CONFIDENCE",
    "MAX_REPEATED_CHARACTERS",
    "SAMPLE_RATE_HZ",
    "SENTENCE_MIN_MS",
    "TRANSCRIBE_TEMPERATURE",
    "VAD_CHUNK_MS",
    "FasterWhisperLanguageAuditor",
    "FasterWhisperListener",
    "FasterWhisperRepairer",
    "FasterWhisperTranscriber",
    "TranscriptionError",
    "cuda_device_count",
    "resolve_device",
]
