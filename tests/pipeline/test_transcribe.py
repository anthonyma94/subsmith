"""Transcribe: the faster-whisper adapter, driven through an injected model factory.

The adapter owns three decisions a real run depends on: which device it resolves to, how
a recognizer's float seconds become the word times every cue edge comes from, and what it
asks the model for (beam, word timestamps, hotwords).

No test here imports faster-whisper or loads weights: `model_factory` stands in for
`WhisperModel`, exactly as `ChatClient` does for the SDK.
"""

from __future__ import annotations

import gc
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from subsmith.pipeline.interpretation import SpeechRun
from subsmith.pipeline.transcribe import (
    CPU_COMPUTE_TYPE,
    CUDA_COMPUTE_TYPE,
    FasterWhisperTranscriber,
    TranscriptionError,
    resolve_device,
)
from subsmith.pipeline.types import PASS_ONE, PASS_TWO


def raw_segment(start: float, end: float, text: str, *words: tuple[str, float, float]) -> Any:
    """One object shaped like a faster-whisper segment."""
    return SimpleNamespace(
        start=start,
        end=end,
        text=text,
        words=[SimpleNamespace(word=word, start=s, end=e) for word, s, e in words],
    )


class FakeModel:
    """Returns canned raw segments and records every transcribe and detect call."""

    def __init__(self, segments: list[Any], *, language: str = "ko") -> None:
        self.segments = segments
        self.language = language
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.detected: list[Any] = []

    def transcribe(self, audio: str, **options: Any) -> tuple[Any, Any]:
        self.calls.append((audio, options))
        return iter(self.segments), SimpleNamespace(duration=30.0, language="en")

    def detect_language(self, *, audio: Any) -> tuple[str, float, list[tuple[str, float]]]:
        self.detected.append(audio)
        return self.language, 0.9, [(self.language, 0.9)]


class Factory:
    """Records the arguments a real WhisperModel would have received."""

    def __init__(self, model: FakeModel) -> None:
        self.model = model
        self.created: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, model: str, **options: Any) -> FakeModel:
        self.created.append((model, options))
        return self.model


# --- device resolution ----------------------------------------------------------------


def test_a_requested_device_is_kept_as_asked() -> None:
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("cuda") == "cuda"


def test_auto_resolves_to_cpu_when_ctranslate2_reports_no_cuda_device() -> None:
    assert resolve_device("auto", cuda_devices=0) == "cpu"


def test_auto_resolves_to_cuda_when_a_cuda_device_is_present() -> None:
    assert resolve_device("auto", cuda_devices=1) == "cuda"


def test_an_unknown_device_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="auto, cpu, cuda"):
        resolve_device("tpu")


def test_the_adapter_reports_the_device_it_resolved(tmp_path: Path) -> None:
    transcriber = FasterWhisperTranscriber(
        "tiny", device="auto", cuda_devices=0, model_factory=Factory(FakeModel([]))
    )
    assert transcriber.device == "cpu"
    assert transcriber.model == "tiny"


def test_cpu_is_int8_and_cuda_is_float16_unless_overridden() -> None:
    factory = Factory(FakeModel([]))
    FasterWhisperTranscriber("tiny", device="cpu", model_factory=factory)._load()
    FasterWhisperTranscriber("tiny", device="cuda", model_factory=factory)._load()
    FasterWhisperTranscriber(
        "tiny", device="cpu", compute_type="float32", model_factory=factory
    )._load()
    assert factory.created[0][1]["compute_type"] == CPU_COMPUTE_TYPE
    assert factory.created[1][1]["compute_type"] == CUDA_COMPUTE_TYPE
    assert factory.created[2][1]["compute_type"] == "float32"


def test_a_local_model_directory_is_loaded_instead_of_a_name(tmp_path: Path) -> None:
    factory = Factory(FakeModel([]))
    transcriber = FasterWhisperTranscriber(
        "tiny", model_dir=tmp_path, device="cpu", model_factory=factory
    )
    transcriber._load()
    assert factory.created[0][0] == str(tmp_path)
    assert transcriber.model == "tiny"


# --- segments, word times, pass label -------------------------------------------------


def transcribe_once(
    segments: list[Any],
    *,
    pass_index: int = PASS_ONE,
    hotwords: tuple[str, ...] = (),
    on_progress: Any = None,
) -> tuple[list[Any], FakeModel]:
    model = FakeModel(segments)
    transcriber = FasterWhisperTranscriber("tiny", device="cpu", model_factory=Factory(model))
    recognized = transcriber.transcribe(
        Path("audio.wav"),
        language="en",
        hotwords=hotwords,
        pass_index=pass_index,
        on_progress=on_progress,
    )
    return recognized, model


def test_word_times_are_whole_milliseconds_and_the_pass_is_stamped() -> None:
    segments, _ = transcribe_once(
        [raw_segment(0.5, 1.25, " hello there", (" hello", 0.5, 0.8), (" there", 0.9, 1.2))]
    )
    assert len(segments) == 1
    segment = segments[0]
    assert (segment.id, segment.start_ms, segment.end_ms) == (1, 500, 1250)
    assert segment.text == "hello there"
    assert segment.pass_index == PASS_ONE
    assert [(word.text, word.start_ms, word.end_ms) for word in segment.words] == [
        ("hello", 500, 800),
        ("there", 900, 1200),
    ]

    pass_two, _ = transcribe_once(
        [raw_segment(0.5, 1.25, " hello there", (" hello", 0.5, 0.8))], pass_index=PASS_TWO
    )
    assert pass_two[0].pass_index == PASS_TWO


def test_a_word_outside_the_segment_widens_the_segment_instead_of_being_dropped() -> None:
    segments, _ = transcribe_once(
        [raw_segment(0.6, 1.2, " hello there", (" hello", 0.5, 0.8), (" there", 0.9, 1.35))]
    )
    assert (segments[0].start_ms, segments[0].end_ms) == (500, 1350)


def test_a_blank_word_is_dropped_and_blank_text_falls_back_to_the_words() -> None:
    segments, _ = transcribe_once(
        [raw_segment(1.0, 2.0, "  ", (" hello", 1.0, 1.4), ("  ", 1.4, 1.5), ("there", 1.5, 1.9))]
    )
    assert segments[0].text == "hello there"
    assert [word.text for word in segments[0].words] == ["hello", "there"]


def test_a_segment_with_neither_text_nor_words_is_skipped() -> None:
    segments, _ = transcribe_once(
        [raw_segment(1.0, 2.0, "   "), raw_segment(2.0, 3.0, " yes", (" yes", 2.0, 2.5))]
    )
    assert [segment.id for segment in segments] == [1]
    assert segments[0].text == "yes"


def test_a_non_empty_segment_without_word_times_is_a_transcription_error() -> None:
    # Cue edges come from word times, so a segment the recognizer timed but did
    # not word-time cannot be carried. Refusing it here names the cause instead of
    # leaving a segment whose only times are the ones the fit stage must not use.
    with pytest.raises(TranscriptionError, match="word time"):
        transcribe_once([raw_segment(1.0, 2.0, " hello there")])


def test_an_empty_recognition_returns_an_empty_list() -> None:
    segments, _ = transcribe_once([])
    assert segments == []


def test_segment_ids_are_sequential_from_one() -> None:
    segments, _ = transcribe_once(
        [
            raw_segment(0.0, 1.0, " one", (" one", 0.0, 1.0)),
            raw_segment(1.0, 2.0, " two", (" two", 1.0, 2.0)),
            raw_segment(2.0, 3.0, " three", (" three", 2.0, 3.0)),
        ]
    )
    assert [segment.id for segment in segments] == [1, 2, 3]


def test_a_word_out_of_order_is_a_transcription_error_naming_the_segment() -> None:
    raw = raw_segment(0.0, 3.0, " there hello", (" there", 1.5, 2.0), (" hello", 0.5, 1.0))
    with pytest.raises(TranscriptionError, match="segment"):
        transcribe_once([raw])


# --- What the model is asked for ------------------------------------------------------


def test_the_request_carries_word_timestamps_no_context_and_the_hotword_line() -> None:
    _, model = transcribe_once(
        [raw_segment(0.0, 1.0, " hi", (" hi", 0.0, 1.0))],
        hotwords=("Minjun", "Seoul"),
    )
    _, options = model.calls[0]
    assert options["language"] == "en"
    assert options["word_timestamps"] is True
    assert options["beam_size"] == 5
    assert options["condition_on_previous_text"] is False
    assert options["hotwords"] == "Minjun, Seoul"


def test_no_hotwords_means_no_hotword_argument() -> None:
    _, model = transcribe_once([raw_segment(0.0, 1.0, " hi", (" hi", 0.0, 1.0))])
    assert model.calls[0][1]["hotwords"] is None


def test_the_request_drops_non_speech_before_the_decoder_runs() -> None:
    # On speech-free audio the recognizer fabricates a segment it is confident
    # about (measured on large-v3: avg_logprob -0.31 to -0.50), so the filter has to run
    # before decoding. The VAD model ships inside faster-whisper, so this needs no fetch.
    _, model = transcribe_once([raw_segment(0.0, 1.0, " hi", (" hi", 0.0, 1.0))])
    assert model.calls[0][1]["vad_filter"] is True


def test_progress_is_reported_once_per_segment() -> None:
    seen: list[tuple[int, int]] = []
    segments, _ = transcribe_once(
        [
            raw_segment(0.0, 1.0, " one", (" one", 0.0, 1.0)),
            raw_segment(1.0, 2.0, " two", (" two", 1.0, 2.0)),
        ],
        on_progress=lambda current, total: seen.append((current, total)),
    )
    assert len(segments) == 2
    assert [current for current, _ in seen] == [1, 2]


# --- speech runs, per-run language detection and span-limited decoding -----------------


class RecordingSamples:
    """A 16 kHz sample buffer that records each slice taken from it."""

    def __init__(self, count: int) -> None:
        self.count = count
        self.slices: list[tuple[int, int]] = []

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, key: slice) -> tuple[str, int, int]:
        start, stop, _ = key.indices(self.count)
        self.slices.append((start, stop))
        return ("window", start, stop)


def detecting_transcriber(
    model: FakeModel,
    *,
    samples: Any,
    entries: Any = (),
) -> tuple[FasterWhisperTranscriber, list[Path], list[int]]:
    loaded: list[Path] = []
    segmented: list[int] = []

    def load(path: Path) -> Any:
        loaded.append(path)
        return samples

    def segment(buffer: Any) -> Any:
        segmented.append(len(buffer))
        return entries

    transcriber = FasterWhisperTranscriber(
        "tiny",
        device="cpu",
        model_factory=Factory(model),
        audio_loader=load,
        speech_segmenter=segment,
    )
    return transcriber, loaded, segmented


def test_spans_restrict_decoding_to_their_seconds_as_clip_timestamps() -> None:
    model = FakeModel([])
    transcriber, _, _ = detecting_transcriber(model, samples=RecordingSamples(160_000))
    spans = (SpeechRun(1_000, 2_500), SpeechRun(5_000, 6_000))

    transcriber.transcribe(Path("audio.wav"), language="ko", spans=spans)

    _, options = model.calls[0]
    assert options["clip_timestamps"] == [1.0, 2.5, 5.0, 6.0]
    # No span means the whole audio is decoded exactly as before this stage existed.
    transcriber.transcribe(Path("audio.wav"), language="ko")
    assert "clip_timestamps" not in model.calls[1][1]


def test_speech_runs_convert_the_vad_sample_entries_to_audio_milliseconds() -> None:
    model = FakeModel([])
    entries = [
        {"start": 16_000, "end": 48_000},
        {"start": 72_000, "end": 72_000},
        {"start": 160_000, "end": 200_500},
    ]
    transcriber, loaded, segmented = detecting_transcriber(
        model, samples=RecordingSamples(320_000), entries=entries
    )

    runs = transcriber.speech_runs(Path("audio.wav"))

    # The empty entry is not a speech run; every boundary is milliseconds at 16 kHz.
    assert runs == (SpeechRun(1_000, 3_000), SpeechRun(10_000, round(200_500 * 1000 / 16_000)))
    assert loaded == [Path("audio.wav")]
    assert segmented == [320_000]


def test_detect_language_reads_only_the_first_thirty_seconds_of_a_run() -> None:
    model = FakeModel([], language="ja")
    samples = RecordingSamples(16_000 * 60)
    transcriber, loaded, _ = detecting_transcriber(model, samples=samples)

    token = transcriber.detect_language(Path("audio.wav"), SpeechRun(1_000, 51_000))

    assert token == "ja"
    # One millisecond is 16 samples; the window is the first 30 s of the run.
    assert samples.slices == [(16_000, 16_000 + 480_000)]
    assert model.detected == [("window", 16_000, 16_000 + 480_000)]
    # A shorter run reads only the run itself.
    assert transcriber.detect_language(Path("audio.wav"), SpeechRun(1_000, 5_000)) == "ja"
    assert samples.slices[-1] == (16_000, 80_000)
    # The decoded audio is loaded once for runs and detections on the same file.
    assert loaded == [Path("audio.wav")]


def test_detect_language_returns_none_when_the_model_names_no_language() -> None:
    model = FakeModel([], language="")
    transcriber, _, _ = detecting_transcriber(model, samples=RecordingSamples(160_000))
    assert transcriber.detect_language(Path("audio.wav"), SpeechRun(0, 5_000)) is None
    assert transcriber.detect_language(Path("audio.wav"), SpeechRun(20_000, 21_000)) is None


def test_the_decoded_samples_are_released_before_recognition_decodes_the_audio() -> None:
    """Recognition decodes the audio itself, so the cache only spans detection."""
    model = FakeModel([raw_segment(0.0, 1.0, " hi", (" hi", 0.0, 1.0))])
    offered: list[weakref.ref[Any]] = []

    def load(path: Path) -> Any:
        buffer = RecordingSamples(160_000)
        offered.append(weakref.ref(buffer))
        return buffer

    transcriber = FasterWhisperTranscriber(
        "tiny",
        device="cpu",
        model_factory=Factory(model),
        audio_loader=load,
        speech_segmenter=lambda _samples: [{"start": 0, "end": 16_000}],
    )
    transcriber.speech_runs(Path("audio.wav"))
    transcriber.detect_language(Path("audio.wav"), SpeechRun(0, 1_000))
    assert len(offered) == 1
    assert offered[0]() is not None

    transcriber.transcribe(Path("audio.wav"), language="ko")
    gc.collect()

    assert offered[0]() is None
