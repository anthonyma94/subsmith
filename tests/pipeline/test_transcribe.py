"""Transcribe: the faster-whisper adapter, driven through an injected model factory.

The adapter owns four decisions a real run depends on: which device it resolves to, how
a recognizer's float seconds become the word times every cue edge comes from, where each
decode window starts and ends (merged voice-activity clips and language switches), and what
it asks the model for (multilingual detection per window, beam, word timestamps, hotwords).

No test here imports faster-whisper or loads weights: `model_factory` stands in for
`WhisperModel`, `audio_loader` for the decoded samples and `speech_segmenter` for the
voice-activity detector, exactly as `ChatClient` does for the SDK.
"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from subsmith.pipeline.interpretation import SpeechRun
from subsmith.pipeline.transcribe import (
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

    def __init__(
        self,
        segments: list[Any],
        *,
        language: str = "ko",
        confidence: float = 0.95,
        duration: float = 30.0,
    ) -> None:
        self.segments = segments
        self.language = language
        self.confidence = confidence
        self.duration = duration
        self.calls: list[tuple[Any, dict[str, Any]]] = []
        self.detected: list[Any] = []

    def transcribe(self, audio: Any, **options: Any) -> tuple[Any, Any]:
        self.calls.append((audio, options))
        return iter(self.segments), SimpleNamespace(duration=self.duration, language="en")

    def detect_language(self, *, audio: Any) -> tuple[str, float, list[tuple[str, float]]]:
        self.detected.append(audio)
        return self.language, self.confidence, [(self.language, self.confidence)]


class Factory:
    """Records the arguments a real WhisperModel would have received."""

    def __init__(self, model: FakeModel) -> None:
        self.model = model
        self.created: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, model: str, **options: Any) -> FakeModel:
        self.created.append((model, options))
        return self.model


# --- device resolution ----------------------------------------------------------------


def test_a_requested_device_is_kept_and_auto_follows_cuda_availability() -> None:
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("cuda") == "cuda"
    assert resolve_device("auto", cuda_devices=0) == "cpu"
    assert resolve_device("auto", cuda_devices=1) == "cuda"


def test_an_unknown_device_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="auto, cpu, cuda"):
        resolve_device("tpu")


# --- segments, word times, pass label -------------------------------------------------


FAKE_SAMPLES = 16_000 * 30


def fake_audio(_path: Path) -> list[float]:
    """Thirty seconds of 16 kHz silence, enough for the fake segmenter and detector."""
    return [0.0] * FAKE_SAMPLES


def whole_clip(samples: Any) -> list[dict[str, int]]:
    """One voice-activity clip covering the whole buffer."""
    return [{"start": 0, "end": len(samples)}]


def transcribe_once(
    segments: list[Any],
    *,
    pass_index: int = PASS_ONE,
    hotwords: tuple[str, ...] = (),
    on_progress: Any = None,
    on_phase: Any = None,
) -> tuple[list[Any], FakeModel]:
    model = FakeModel(segments)
    transcriber = FasterWhisperTranscriber(
        "tiny",
        device="cpu",
        model_factory=Factory(model),
        audio_loader=fake_audio,
        speech_segmenter=whole_clip,
    )
    recognized = transcriber.transcribe(
        Path("audio.wav"),
        hotwords=hotwords,
        pass_index=pass_index,
        on_progress=on_progress,
        on_phase=on_phase,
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


def test_a_segment_without_content_is_skipped_and_an_empty_recognition_returns_nothing() -> None:
    segments, _ = transcribe_once(
        [raw_segment(1.0, 2.0, "   "), raw_segment(2.0, 3.0, " yes", (" yes", 2.0, 2.5))]
    )
    assert [segment.id for segment in segments] == [1]
    assert segments[0].text == "yes"
    assert transcribe_once([])[0] == []


def test_a_non_empty_segment_without_word_times_is_a_transcription_error() -> None:
    # Cue edges come from word times, so a segment the recognizer timed but did
    # not word-time cannot be carried. Refusing it here names the cause instead of
    # leaving a segment whose only times are the ones the fit stage must not use.
    with pytest.raises(TranscriptionError, match="word time"):
        transcribe_once([raw_segment(1.0, 2.0, " hello there")])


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


def test_the_request_decodes_each_speech_clip_unforced_with_word_timings_and_hotwords() -> None:
    model = FakeModel([raw_segment(0.0, 1.0, " hi", (" hi", 0.0, 1.0))])
    entries = [{"start": 16_000, "end": 48_000}]
    transcriber = FasterWhisperTranscriber(
        "tiny",
        device="cpu",
        model_factory=Factory(model),
        audio_loader=fake_audio,
        speech_segmenter=lambda _samples: entries,
    )
    transcriber.transcribe(Path("audio.wav"), hotwords=("Minjun", "Seoul"))

    audio, options = model.calls[0]
    # The decoded samples are handed to the decoder as an array over the clips cut here.
    assert len(audio) == FAKE_SAMPLES
    # No language is forced onto the decoder: multilingual mode detects the language of
    # each decode clip instead of one language over the whole file.
    assert "language" not in options
    assert options["multilingual"] is True
    assert options["word_timestamps"] is True
    assert options["beam_size"] == 5
    assert options["condition_on_previous_text"] is False
    assert options["hotwords"] == "Minjun, Seoul"
    # The voice-activity clip is the decode window; the decoder does not filter again.
    assert options["clip_timestamps"] == [1.0, 3.0]
    assert options["vad_filter"] is False

    _, no_hotwords = transcribe_once([raw_segment(0.0, 1.0, " hi", (" hi", 0.0, 1.0))])
    assert no_hotwords.calls[0][1]["hotwords"] is None


# --- the unforced decode, speech runs and per-run language detection ------------------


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


def test_voice_activity_clips_within_the_window_cap_merge_into_one_decode_window() -> None:
    model = FakeModel([])
    entries = [
        {"start": 0, "end": 16_000},
        {"start": 32_000, "end": 64_000},
    ]
    transcriber = FasterWhisperTranscriber(
        "tiny",
        device="cpu",
        model_factory=Factory(model),
        audio_loader=fake_audio,
        speech_segmenter=lambda _samples: entries,
    )

    transcriber.transcribe(Path("audio.wav"))

    _, options = model.calls[0]
    assert options["multilingual"] is True
    assert "language" not in options
    # The two pause-separated utterances fit in one 30 s candidate window, so they pay
    # one detection and one decode window instead of a 30 s-padded encoder pass each.
    assert len(model.detected) == 1
    assert options["clip_timestamps"] == [0.0, 4.0]


def test_candidate_windows_break_at_the_decode_clip_cap() -> None:
    model = FakeModel([])
    entries = [
        {"start": 0, "end": 320_000},
        {"start": 400_000, "end": 720_000},
        {"start": 800_000, "end": 1_120_000},
    ]
    transcriber = FasterWhisperTranscriber(
        "tiny",
        device="cpu",
        model_factory=Factory(model),
        audio_loader=lambda _path: RecordingSamples(1_120_000),
        speech_segmenter=lambda _samples: entries,
    )

    transcriber.transcribe(Path("audio.wav"))

    _, options = model.calls[0]
    # Merging any two 20 s utterances with its pause spans more than 30 s, so each is its
    # own candidate window and gets one detection.
    assert len(model.detected) == 3
    assert options["clip_timestamps"] == [0.0, 20.0, 25.0, 45.0, 50.0, 70.0]


class RegionModel(FakeModel):
    """A fake whose language detection names the half of a 10 s clip it is asked about.

    A clip spanning the 5 s boundary is reported uncertain, so the adapter bisects it
    and asks each half again.
    """

    def __init__(self) -> None:
        super().__init__([raw_segment(0.0, 1.0, " hi", (" hi", 0.0, 1.0))])
        self.split_at = 80_000

    def detect_language(self, *, audio: Any) -> tuple[str, float, list[tuple[str, float]]]:
        self.detected.append(audio)
        _tag, start, stop = audio
        if start < self.split_at < stop:
            return "ko", 0.6, [("ko", 0.6), ("en", 0.4)]
        language = "ko" if stop <= self.split_at else "en"
        return language, 0.95, [(language, 0.95)]


def test_a_merged_candidate_spanning_a_language_change_is_split_at_its_pause() -> None:
    model = RegionModel()
    entries = [
        {"start": 0, "end": 80_000},
        {"start": 80_000, "end": 160_000},
    ]
    transcriber = FasterWhisperTranscriber(
        "tiny",
        device="cpu",
        model_factory=Factory(model),
        audio_loader=lambda _path: RecordingSamples(160_000),
        speech_segmenter=lambda _samples: entries,
    )

    transcriber.transcribe(Path("audio.wav"))

    _, options = model.calls[0]
    # The two pause clips merge into one 10 s candidate; its detection is uncertain, so it
    # is split at the pause at 5 s and each side is detected once more.
    assert len(model.detected) == 3
    assert options["clip_timestamps"] == [0.0, 5.0, 5.0, 10.0]


def test_a_single_clip_with_an_uncertain_language_is_bisected_in_half() -> None:
    model = RegionModel()
    entries = [{"start": 0, "end": 160_000}]
    transcriber = FasterWhisperTranscriber(
        "tiny",
        device="cpu",
        model_factory=Factory(model),
        audio_loader=lambda _path: RecordingSamples(160_000),
        speech_segmenter=lambda _samples: entries,
    )

    transcriber.transcribe(Path("audio.wav"))

    _, options = model.calls[0]
    # No pause inside the 10 s clip, so the uncertain detection bisects it at 5 s.
    assert options["clip_timestamps"] == [0.0, 5.0, 5.0, 10.0]


class SameLanguageModel(FakeModel):
    """A fake that names one language uncertainly over a whole span and confidently per piece.

    Every detection returns `ko`; a span of `uncertain_ms` or more is reported at 0.5
    confidence and a shorter one at 0.95, so a split whose pieces agree on the language
    can be recognised as one window again.
    """

    def __init__(self, *, uncertain_ms: int) -> None:
        super().__init__([raw_segment(0.0, 1.0, " hi", (" hi", 0.0, 1.0))])
        self.uncertain_ms = uncertain_ms

    def detect_language(self, *, audio: Any) -> tuple[str, float, list[tuple[str, float]]]:
        self.detected.append(audio)
        _tag, start, stop = audio
        if (stop - start) * 1000 // 16_000 >= self.uncertain_ms:
            return "ko", 0.5, [("ko", 0.5), ("en", 0.5)]
        return "ko", 0.95, [("ko", 0.95)]


def test_same_language_pieces_from_a_pause_split_merge_back_into_one_window() -> None:
    model = SameLanguageModel(uncertain_ms=6_000)
    entries = [
        {"start": 0, "end": 64_000},
        {"start": 80_000, "end": 128_000},
    ]
    transcriber = FasterWhisperTranscriber(
        "tiny",
        device="cpu",
        model_factory=Factory(model),
        audio_loader=lambda _path: RecordingSamples(128_000),
        speech_segmenter=lambda _samples: entries,
    )

    transcriber.transcribe(Path("audio.wav"))

    _, options = model.calls[0]
    # The 8 s candidate is uncertain, so it splits at the 1 s pause into 0-4 s and
    # 5-8 s; both pieces detect as ko at 0.95, so the merge restores the single
    # candidate window instead of decoding the same language twice.
    assert [audio[1:] for audio in model.detected] == [
        (0, 128_000),
        (0, 64_000),
        (80_000, 128_000),
    ]
    assert len(model.calls) == 1
    assert options["clip_timestamps"] == [0.0, 8.0]


def test_same_language_halves_of_a_bisected_clip_merge_back_into_one_window() -> None:
    model = SameLanguageModel(uncertain_ms=3_000)
    entries = [{"start": 0, "end": 64_000}]
    transcriber = FasterWhisperTranscriber(
        "tiny",
        device="cpu",
        model_factory=Factory(model),
        audio_loader=lambda _path: RecordingSamples(64_000),
        speech_segmenter=lambda _samples: entries,
    )

    transcriber.transcribe(Path("audio.wav"))

    _, options = model.calls[0]
    # The 4 s clip has no pause to cut at, so the uncertain detection bisects it at 2 s;
    # both halves detect as ko at 0.95 and merge back, so no cue edge is split at the
    # artificial midpoint.
    assert [audio[1:] for audio in model.detected] == [
        (0, 64_000),
        (0, 32_000),
        (32_000, 64_000),
    ]
    assert len(model.calls) == 1
    assert options["clip_timestamps"] == [0.0, 4.0]


def test_an_uncertain_clip_shorter_than_the_split_minimum_is_decoded_as_detected() -> None:
    model = FakeModel([], language="ko", confidence=0.5)
    entries = [{"start": 0, "end": 32_000}]
    transcriber = FasterWhisperTranscriber(
        "tiny",
        device="cpu",
        model_factory=Factory(model),
        audio_loader=lambda _path: RecordingSamples(32_000),
        speech_segmenter=lambda _samples: entries,
    )

    transcriber.transcribe(Path("audio.wav"))

    _, options = model.calls[0]
    assert options["clip_timestamps"] == [0.0, 2.0]


def test_silent_audio_yields_no_segment_and_no_decode_call() -> None:
    model = FakeModel([raw_segment(0.0, 1.0, " hi", (" hi", 0.0, 1.0))])
    transcriber, _, _ = detecting_transcriber(model, samples=RecordingSamples(160_000), entries=())

    assert transcriber.transcribe(Path("audio.wav")) == []
    # No speech clip exists, so the decoder is never asked and nothing can be fabricated.
    assert model.calls == []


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


def test_detect_language_reads_the_first_thirty_seconds_and_reports_none_when_unnamed() -> None:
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

    unnamed, _, _ = detecting_transcriber(
        FakeModel([], language=""), samples=RecordingSamples(160_000)
    )
    assert unnamed.detect_language(Path("audio.wav"), SpeechRun(0, 5_000)) is None


def test_progress_reports_each_segments_end_against_the_media_duration() -> None:
    seen: list[tuple[int, int]] = []
    segments, _model = transcribe_once(
        [
            raw_segment(0.5, 1.5, " hello", (" hello", 0.5, 1.4)),
            raw_segment(2.0, 4.0, " there", (" there", 2.0, 3.9)),
        ],
        on_progress=lambda current, total: seen.append((current, total)),
    )

    assert len(segments) == 2
    # FakeModel reports a 30 s media duration; each segment reports its end against it.
    assert seen == [(1500, 30_000), (4000, 30_000)]


def test_a_model_name_reports_downloading_loading_and_recognizing_phases_in_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model = FakeModel([raw_segment(0.5, 1.5, " hello", (" hello", 0.5, 1.4))])
    factory = Factory(model)
    weights = tmp_path / "whisper-tiny"
    fetched: list[str] = []

    def fetch(name: str, *, progress: Any = None) -> Path:
        fetched.append(name)
        assert progress is not None
        progress("whisper model", 500, 1000)
        return weights

    monkeypatch.setattr("subsmith.pipeline.transcribe._model_class", lambda: factory)
    monkeypatch.setattr("subsmith.models.fetch_whisper", fetch)
    phases: list[str] = []
    samples: list[tuple[int, int]] = []
    transcriber = FasterWhisperTranscriber(
        "tiny",
        device="cpu",
        audio_loader=fake_audio,
        speech_segmenter=whole_clip,
    )

    recognized = transcriber.transcribe(
        Path("audio.wav"),
        on_progress=lambda current, total: samples.append((current, total)),
        on_phase=phases.append,
    )

    assert len(recognized) == 1
    assert phases == ["downloading", "loading", "recognizing"]
    # The download bytes arrive under the downloading phase, then segment ends under
    # recognition against the media duration.
    assert samples == [(500, 1000), (1500, 30_000)]
    assert factory.created[0][0] == str(weights)
    assert fetched == ["tiny"]


def test_a_local_model_directory_reports_only_loading_and_recognizing() -> None:
    phases: list[str] = []
    transcription = transcribe_once(
        [raw_segment(0.5, 1.5, " hello", (" hello", 0.5, 1.4))], on_phase=phases.append
    )
    assert len(transcription[0]) == 1
    # An injected factory opens an already-resolved model: no download phase.
    assert phases == ["loading", "recognizing"]


def test_pass_two_on_a_loaded_model_reports_only_recognizing() -> None:
    model = FakeModel([raw_segment(0.5, 1.5, " hello", (" hello", 0.5, 1.4))])
    transcriber = FasterWhisperTranscriber(
        "tiny",
        device="cpu",
        model_factory=Factory(model),
        audio_loader=fake_audio,
        speech_segmenter=whole_clip,
    )
    phases: list[str] = []

    transcriber.transcribe(Path("audio.wav"), on_phase=phases.append)
    transcriber.transcribe(Path("audio.wav"), pass_index=PASS_TWO, on_phase=phases.append)

    assert phases == ["loading", "recognizing", "recognizing"]


def test_detect_language_reports_the_load_phase_before_it_reads_the_window() -> None:
    model = FakeModel([], language="ja")
    transcriber = FasterWhisperTranscriber(
        "tiny",
        device="cpu",
        model_factory=Factory(model),
        audio_loader=lambda _path: [0.0] * (16_000 * 5),
    )
    phases: list[str] = []

    token = transcriber.detect_language(
        Path("audio.wav"), SpeechRun(0, 5_000), on_phase=phases.append
    )

    assert token == "ja"
    assert phases == ["loading"]


def test_a_local_model_directory_is_opened_without_fetching_weights(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model = FakeModel([raw_segment(0.5, 1.5, " hello", (" hello", 0.5, 1.4))])
    factory = Factory(model)
    model_dir = tmp_path / "whisper-tiny"
    model_dir.mkdir()

    def refuse_download(*args: Any, **kwargs: Any) -> Path:
        raise AssertionError("a local model directory must not be downloaded")

    monkeypatch.setattr("subsmith.pipeline.transcribe._model_class", lambda: factory)
    monkeypatch.setattr("subsmith.models.fetch_whisper", refuse_download)
    transcriber = FasterWhisperTranscriber(
        str(model_dir),
        device="cpu",
        audio_loader=fake_audio,
        speech_segmenter=whole_clip,
    )

    transcriber.transcribe(Path("audio.wav"))

    assert factory.created[0][0] == str(model_dir)
