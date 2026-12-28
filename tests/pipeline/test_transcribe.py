"""Transcribe: the faster-whisper adapter, driven through an injected model factory.

The adapter owns four decisions a real run depends on: which device it resolves to, how
a recognizer's float seconds become the word times every cue edge comes from, where each
decode window starts and ends (sentence windows packed from fresh-state voice-activity
clips), and what it asks the model for (the window's own language, beam, word timestamps,
hotwords, the window's inner clips as clip_timestamps pairs, a per-line language re-read).

No test here imports faster-whisper or loads weights: `model_factory` stands in for
`WhisperModel`, `audio_loader` for the decoded samples and `speech_segmenter` for the
voice-activity detector, exactly as `ChatClient` does for the SDK.
"""

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from subsmith.languages.script import HANGUL, JAPANESE
from subsmith.pipeline.audit import LANGUAGE_MARGIN, LanguageFinding
from subsmith.pipeline.interpretation import SpeechRun
from subsmith.pipeline.localization import LineFlag
from subsmith.pipeline.transcribe import (
    SAMPLE_RATE_HZ,
    FasterWhisperLanguageAuditor,
    FasterWhisperListener,
    FasterWhisperRepairer,
    FasterWhisperTranscriber,
    TranscriptionError,
    resolve_device,
)
from subsmith.pipeline.types import PASS_ONE, PASS_TWO, Segment, Word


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

    hf_tokenizer: Any = None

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
    # The window's own span is handed to the decoder as one slice of samples; no
    # clip_timestamps pairs (finding 02's span decode, not finding 06's clip pieces).
    assert len(audio) == 32_000
    # The window is decoded in the language its own detection named over the whole span.
    assert options["language"] == "ko"
    assert "multilingual" not in options
    # Temperature 0 only: the retry ladder is gone.
    assert options["temperature"] == [0.0]
    assert options["word_timestamps"] is True
    assert options["beam_size"] == 5
    assert options["condition_on_previous_text"] is False
    assert options["hotwords"] == "Minjun, Seoul"
    assert "clip_timestamps" not in options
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


def test_voice_activity_clips_within_the_window_cap_pack_into_one_sentence_window() -> None:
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
    # Two clips 4 s apart, together 4 s of span, stay one sentence window (under the 10 s
    # minimum it closes only at the next pause or the 30 s cap).
    assert len(model.detected) == 1
    assert len(model.calls) == 1
    assert "clip_timestamps" not in options
    assert len(model.calls[0][0]) == 64_000


def test_sentence_windows_close_at_a_pause_once_ten_seconds_and_break_at_the_cap() -> None:
    model = FakeModel([])
    # 0-8 s and 9-16 s: span reaches 16 s at the first pause after 10 s, so one window;
    # 25-45 s and 50-70 s: each is 20 s, merging would span 45 s > 30 s, so two windows.
    entries = [
        {"start": 0, "end": 128_000},
        {"start": 144_000, "end": 256_000},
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

    assert len(model.calls) == 3
    assert [audio[1:] for audio in model.detected] == [
        (0, 256_000),
        (400_000, 720_000),
        (800_000, 1_120_000),
    ]
    first = model.calls[0][1]
    assert "clip_timestamps" not in first
    assert model.calls[0][0][1:] == (0, 256_000)


def test_continuous_speech_longer_than_the_cap_becomes_cap_sized_windows() -> None:
    model = FakeModel([])
    # Four touching 10 s voice-activity clips, which chunked VAD and the merge produce
    # for 35 s of continuous speech: the run must be cut at the 30 s encoder cap.
    entries = [
        {"start": 0, "end": 160_000},
        {"start": 160_000, "end": 320_000},
        {"start": 320_000, "end": 480_000},
        {"start": 480_000, "end": 560_000},
    ]
    transcriber = FasterWhisperTranscriber(
        "tiny",
        device="cpu",
        model_factory=Factory(model),
        audio_loader=lambda _path: RecordingSamples(560_000),
        speech_segmenter=lambda _samples: entries,
    )

    transcriber.transcribe(Path("audio.wav"))

    assert [audio[1:] for audio in model.detected] == [(0, 480_000), (480_000, 560_000)]
    assert [audio[1:] for audio, _options in model.calls] == [(0, 480_000), (480_000, 560_000)]


def test_touching_clips_merge_only_up_to_the_decode_clip_cap() -> None:
    from subsmith.pipeline.transcribe import _merge_clips

    # A continuous speech run closes at the cap and the next clip opens a new one, so no
    # merged clip outgrows the encoder read and no input clip is cut.
    assert _merge_clips([(0, 10_000), (10_000, 20_000), (20_000, 30_000), (30_000, 35_000)]) == [
        (0, 30_000),
        (30_000, 35_000),
    ]
    assert _merge_clips([(0, 20_000), (20_000, 40_000)]) == [(0, 20_000), (20_000, 40_000)]
    assert _merge_clips([(0, 10_000), (10_000, 12_000), (13_000, 14_000)]) == [
        (0, 12_000),
        (13_000, 14_000),
    ]


def test_pass_two_decodes_each_window_with_its_own_bounded_hint_from_the_callback() -> None:
    model = FakeModel([])

    class CharacterTokenizer:
        def encode(self, text: str) -> Any:
            return SimpleNamespace(ids=list(text))

    model.hf_tokenizer = CharacterTokenizer()
    entries = [
        {"start": 0, "end": 128_000},
        {"start": 160_000, "end": 256_000},
        {"start": 400_000, "end": 720_000},
    ]
    asked: list[tuple[int, int]] = []
    terms = tuple(f"Term{index:03d}" for index in range(60))

    def hints(start_ms: int, end_ms: int) -> tuple[str, ...]:
        asked.append((start_ms, end_ms))
        return terms

    transcriber = FasterWhisperTranscriber(
        "tiny",
        device="cpu",
        model_factory=Factory(model),
        audio_loader=lambda _path: RecordingSamples(1_120_000),
        speech_segmenter=lambda _samples: entries,
    )

    transcriber.transcribe(
        Path("audio.wav"),
        hotwords=("VideoWide",),
        window_hotwords=hints,
        pass_index=PASS_TWO,
    )

    assert asked == [(0, 16_000), (25_000, 45_000)]
    assert len(model.calls) == 2
    for _audio, options in model.calls:
        hint = options["hotwords"]
        assert hint is not None
        # The video-wide list is not used when the callback answers: each window gets
        # the callback's own terms, trimmed at a term boundary under the prompt budget.
        assert "VideoWide" not in hint
        assert len(" " + hint) <= 220
        kept = hint.split(", ")
        assert kept == list(terms[: len(kept)])
        assert 0 < len(kept) < len(terms)


class SliceLanguageModel(FakeModel):
    """A fake whose detection answers by the audio slice it is asked about.

    `language` and `confidence` are the window's answer; `by_slice` maps (start_s, end_s)
    of the slice in samples to (language, confidence). A slice not in the map answers the
    window's language. `rereads` maps a slice to the segments a forced re-read returns.
    """

    def __init__(
        self,
        *,
        language: str = "ja",
        confidence: float = 0.9,
        by_slice: dict[tuple[int, int], tuple[str, float]] | None = None,
        rereads: dict[tuple[int, int], list[Any]] | None = None,
        segments: list[Any] | None = None,
    ) -> None:
        super().__init__(
            segments if segments is not None else [raw_segment(0.0, 1.0, " hi", (" hi", 0.0, 1.0))],
            language=language,
            confidence=confidence,
        )
        self.by_slice = dict(by_slice or {})
        self.rereads = dict(rereads or {})
        self.forced: list[dict[str, Any]] = []

    def detect_language(self, *, audio: Any) -> tuple[str, float, list[tuple[str, float]]]:
        self.detected.append(audio)
        _tag, start, stop = audio
        language, confidence = self.by_slice.get((start, stop), (self.language, self.confidence))
        return language, confidence, [(language, confidence)]

    def transcribe(self, audio: Any, **options: Any) -> tuple[Any, Any]:
        self.calls.append((audio, options))
        _tag, start, stop = audio
        if (start, stop) in self.rereads:
            # A per-line re-read of a slice: its answer comes from `rereads`.
            self.forced.append(options)
            return iter(self.rereads[(start, stop)]), SimpleNamespace(
                duration=self.duration, language=options.get("language", "en")
            )
        return iter(self.segments), SimpleNamespace(duration=self.duration, language="en")


def slice_model(
    *,
    window_language: str = "ja",
    window_confidence: float = 0.9,
    by_slice: dict[tuple[int, int], tuple[str, float]] | None = None,
    rereads: dict[tuple[int, int], list[Any]] | None = None,
    segments: list[Any] | None = None,
) -> tuple[FasterWhisperTranscriber, SliceLanguageModel]:
    model = SliceLanguageModel(
        language=window_language,
        confidence=window_confidence,
        by_slice=by_slice,
        rereads=rereads,
        segments=segments,
    )
    entries = [{"start": 0, "end": 160_000}]
    transcriber = FasterWhisperTranscriber(
        "tiny",
        device="cpu",
        model_factory=Factory(model),
        audio_loader=lambda _path: RecordingSamples(160_000),
        speech_segmenter=lambda _samples: entries,
    )
    return transcriber, model


def test_a_line_whose_own_slice_names_another_language_confidently_is_reread_in_it() -> None:
    # Window 0-10 s read as ja; segment 4-5 s is Korean speech: its own slice detects ko at
    # 0.92, so the slice is decoded again forced ko and the re-read text replaces it.
    transcriber, model = slice_model(
        window_language="ja",
        by_slice={(64_000, 80_000): ("ko", 0.92)},
        rereads={(64_000, 80_000): [raw_segment(0.0, 1.0, " 안녕", (" 안녕", 0.0, 0.95))]},
        segments=[
            raw_segment(0.0, 4.0, " こんにちは", (" こんにちは", 0.0, 3.9)),
            raw_segment(4.0, 5.0, " こんにちは?", (" こんにちは?", 4.0, 4.9)),
        ],
    )

    segments = transcriber.transcribe(Path("audio.wav"))

    assert [segment.text for segment in segments] == ["こんにちは", "안녕"]
    assert [segment.language for segment in segments] == [None, "ko"]
    assert (segments[1].start_ms, segments[1].end_ms) == (4_000, 5_000)
    # One forced call, for the mismatched slice only.
    assert [options["language"] for options in model.forced] == ["ko"]


def test_a_low_confidence_disagreement_keeps_the_window_language_and_rereads_nothing() -> None:
    # The slice answers en at 0.40, below the threshold: no re-read, the line stays as the
    # window read it.
    transcriber, model = slice_model(
        window_language="ja",
        by_slice={(64_000, 80_000): ("en", 0.40)},
        segments=[raw_segment(4.0, 5.0, " こんにちは", (" こんにちは", 4.0, 4.9))],
    )

    segments = transcriber.transcribe(Path("audio.wav"))

    assert [segment.text for segment in segments] == ["こんにちは"]
    assert model.forced == []


def test_a_run_of_one_repeated_character_is_cut_to_eight_copies() -> None:
    from subsmith.pipeline.transcribe import _truncate_repeated_characters

    assert _truncate_repeated_characters("오" * 224) == "오" * 8
    assert _truncate_repeated_characters("오 " * 40 + "뭔데 뭔데?") == "오" * 8 + " 뭔데 뭔데?"
    # Human repetitions stay untouched: laughter, a drawn-out vowel, an intense word.
    assert _truncate_repeated_characters("ㅋㅋㅋ あああ Noooo!") == "ㅋㅋㅋ あああ Noooo!"
    assert _truncate_repeated_characters("fine") == "fine"


def test_a_degenerate_repeated_run_in_decoded_text_is_truncated() -> None:
    segments, _ = transcribe_once(
        [
            raw_segment(
                0.0,
                2.0,
                " " + "오" * 60 + " 뭔데?",
                (" 오", 0.0, 1.0),
                (" 뭔데?", 1.0, 2.0),
            )
        ]
    )
    assert segments[0].text == "오" * 8 + " 뭔데?"


def test_a_hotword_list_over_the_prompt_budget_is_trimmed_at_a_term_boundary() -> None:
    from subsmith.pipeline.transcribe import _bounded_hotwords

    class Tokenizer:
        def encode(self, text: str) -> Any:
            # one token per 4 characters, like a byte-level BPE on short terms
            return SimpleNamespace(ids=[text[i : i + 4] for i in range(0, len(text), 4)])

    model = SimpleNamespace(hf_tokenizer=Tokenizer())
    # two tokens per term (5 chars -> 2 chunks) + comma/space -> roughly 3 tokens per term
    terms = tuple(f"term{index:03d}" for index in range(150))
    trimmed = _bounded_hotwords(model, terms)
    assert trimmed is not None
    kept = trimmed.split(", ")
    assert 0 < len(kept) < len(terms)
    assert kept == list(terms[: len(kept)])  # a prefix, cut at a term boundary
    assert len(Tokenizer().encode(" " + trimmed).ids) <= 220
    assert _bounded_hotwords(model, ("ONCE", "TWICE")) == "ONCE, TWICE"
    assert _bounded_hotwords(model, ()) is None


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


# --- the language auditor: a line's own audio against its label ------------------------


def scored_segment(start: float, end: float, text: str, logprob: float) -> Any:
    """One object shaped like a faster-whisper segment, with an avg_logprob."""
    return SimpleNamespace(
        start=start,
        end=end,
        text=text,
        avg_logprob=logprob,
        words=[SimpleNamespace(word=text, start=start, end=end)],
    )


class LanguageScoringModel(SliceLanguageModel):
    """Forced decodes answer from `by_language`: language -> (score, text)."""

    def __init__(self, by_language: dict[str, tuple[float, str]]) -> None:
        super().__init__()
        self.by_language = by_language
        self.forced_languages: list[str] = []

    def transcribe(self, audio: Any, **options: Any) -> tuple[Any, Any]:
        language = str(options.get("language", ""))
        self.forced_languages.append(language)
        if language in self.by_language:
            score, text = self.by_language[language]
            segment = scored_segment(0.0, 1.0, text, score)
            if text == "":
                return iter([]), SimpleNamespace(duration=self.duration, language=language)
            return iter([segment]), SimpleNamespace(duration=self.duration, language=language)
        return iter([]), SimpleNamespace(duration=self.duration, language=language)


def auditor_for(
    by_language: dict[str, tuple[float, str]],
) -> tuple[FasterWhisperLanguageAuditor, LanguageScoringModel]:
    model = LanguageScoringModel(by_language)
    transcriber = FasterWhisperTranscriber(
        "tiny",
        device="cpu",
        model_factory=Factory(model),
        audio_loader=lambda _path: RecordingSamples(160_000),
        speech_segmenter=lambda _samples: [{"start": 0, "end": 160_000}],
    )
    transcriber.transcribe(Path("audio.wav"))
    model.forced_languages.clear()
    auditor = FasterWhisperLanguageAuditor(
        transcriber, (("ko", HANGUL), ("ja", JAPANESE)), margin=LANGUAGE_MARGIN
    )
    return auditor, model


def test_a_line_whose_own_audio_fits_another_language_better_is_reported() -> None:
    auditor, model = auditor_for(
        {"ko": (-0.79, "오늘 와주셔서"), "ja": (-0.29, "今日来てくださって")}
    )
    segment = Segment(
        id=13,
        start_ms=0,
        end_ms=1_000,
        text="오늘 와주셔서",
        words=(Word(text="오늘", start_ms=0, end_ms=1_000),),
        language="ko",
    )

    finding = auditor.better(segment)

    assert isinstance(finding, LanguageFinding)
    assert finding.language == "ja"
    assert finding.text == "今日来てくださって"
    assert finding.margin == round(-0.29 - -0.79, 3)
    assert [word.text for word in finding.words] == ["今日来てくださって"]
    assert model.forced_languages == ["ko", "ja"]


def test_a_margin_under_the_threshold_or_a_label_that_agrees_keeps_the_line() -> None:
    close, _ = auditor_for({"ko": (-0.41, "오늘 와주셔서"), "ja": (-0.37, "今日来てくださって")})
    segment = Segment(
        id=1,
        start_ms=0,
        end_ms=1_000,
        text="오늘 와주셔서",
        words=(Word(text="오늘", start_ms=0, end_ms=1_000),),
        language="ko",
    )
    assert close.better(segment) is None

    agrees, _ = auditor_for({"ko": (-0.20, "오늘 와주셔서"), "ja": (-0.90, "今日来てくださって")})
    assert agrees.better(segment) is None


def test_a_candidate_whose_text_is_not_in_its_own_script_is_not_a_finding() -> None:
    auditor, _ = auditor_for({"ko": (-0.79, "오늘 와주셔서"), "ja": (-0.29, "오늘 와주셔서")})
    segment = Segment(
        id=1,
        start_ms=0,
        end_ms=1_000,
        text="오늘 와주셔서",
        words=(Word(text="오늘", start_ms=0, end_ms=1_000),),
        language="ko",
    )

    assert auditor.better(segment) is None


def test_the_listener_decodes_the_lines_own_span_in_the_asked_or_label_language() -> None:
    class EchoModel(FakeModel):
        def __init__(self, text: str) -> None:
            super().__init__([])
            self.text = text
            self.asked: list[dict[str, Any]] = []

        def transcribe(self, audio: Any, **options: Any) -> tuple[Any, Any]:
            self.asked.append(options)
            raw = raw_segment(0.0, 1.0, self.text, (self.text, 0.0, 1.0))
            return iter([raw]), SimpleNamespace(duration=30.0, language="en")

    model = EchoModel(" こんにちは")
    samples = RecordingSamples(160_000)
    transcriber = FasterWhisperTranscriber(
        "tiny",
        device="cpu",
        model_factory=Factory(model),
        audio_loader=lambda _path: samples,
        speech_segmenter=lambda _samples: [{"start": 0, "end": 160_000}],
    )
    transcriber.transcribe(Path("audio.wav"))
    model.asked.clear()
    samples.slices.clear()
    listener = FasterWhisperListener(transcriber)
    segment = Segment(
        id=1,
        start_ms=1_000,
        end_ms=2_000,
        text="안녕",
        words=(Word(text="안녕", start_ms=1_000, end_ms=2_000),),
        language="ko",
    )

    assert listener.listen(segment, language="ja") == "こんにちは"
    assert model.asked[-1]["language"] == "ja"
    assert samples.slices[-1] == (16_000, 32_000)
    assert listener.listen(segment) == "こんにちは"
    assert model.asked[-1]["language"] == "ko"

    quiet = EchoModel("   ")
    quiet_transcriber = FasterWhisperTranscriber(
        "tiny",
        device="cpu",
        model_factory=Factory(quiet),
        audio_loader=lambda _path: RecordingSamples(160_000),
        speech_segmenter=lambda _samples: [{"start": 0, "end": 160_000}],
    )
    quiet_transcriber.transcribe(Path("audio.wav"))
    assert FasterWhisperListener(quiet_transcriber).listen(segment) is None


class WindowRepairModel(SliceLanguageModel):
    """Answers detection and decode per audio slice, for the repairer's extended windows."""

    def __init__(
        self,
        by_slice: dict[tuple[int, int], tuple[str, float]],
        segments_by_slice: dict[tuple[int, int], list[Any]],
    ) -> None:
        super().__init__(segments=[], by_slice=by_slice)
        self.segments_by_slice = dict(segments_by_slice)

    def transcribe(self, audio: Any, **options: Any) -> tuple[Any, Any]:
        self.calls.append((audio, options))
        _tag, start, stop = audio
        decoded = self.segments_by_slice.get((start, stop), [])
        return iter(decoded), SimpleNamespace(
            duration=self.duration, language=str(options.get("language") or "en")
        )


def repair_transcriber(
    model: WindowRepairModel,
    *,
    samples_count: int,
    clips_ms: Sequence[tuple[int, int]],
) -> tuple[FasterWhisperTranscriber, RecordingSamples]:
    """A loaded transcriber whose voice-activity clips are the given millisecond spans."""
    samples = RecordingSamples(samples_count)
    entries = [
        {
            "start": round(start * SAMPLE_RATE_HZ / 1000),
            "end": round(end * SAMPLE_RATE_HZ / 1000),
        }
        for start, end in clips_ms
    ]
    transcriber = FasterWhisperTranscriber(
        "tiny",
        device="cpu",
        model_factory=Factory(model),
        audio_loader=lambda _path: samples,
        speech_segmenter=lambda _samples: entries,
    )
    transcriber.transcribe(Path("audio.wav"))
    model.calls.clear()
    model.detected.clear()
    samples.slices.clear()
    return transcriber, samples


def test_the_repairer_decodes_windows_one_voice_clip_back_and_one_forward() -> None:
    model = WindowRepairModel(
        by_slice={
            (96_000, 256_000): ("ko", 0.9),
            (192_000, 352_000): ("ja", 0.88),
        },
        segments_by_slice={
            (96_000, 256_000): [
                raw_segment(0.5, 3.0, " 앞말", (" 앞말", 0.5, 3.0)),
                raw_segment(
                    6.6,
                    9.2,
                    " 그리고 원 인 어",
                    (" 그리고", 6.6, 7.6),
                    (" 원", 7.8, 8.4),
                    (" 인", 8.5, 8.8),
                    (" 어", 8.9, 9.2),
                ),
            ],
            (192_000, 352_000): [
                raw_segment(
                    0.6,
                    3.8,
                    " 원 인 어 밀리언",
                    (" 원", 0.6, 1.2),
                    (" 인", 1.3, 1.6),
                    (" 어", 1.7, 2.0),
                    (" 밀리언", 2.1, 3.8),
                ),
            ],
        },
    )
    transcriber, samples = repair_transcriber(
        model,
        samples_count=480_000,
        clips_ms=[
            (0, 4_000),
            (6_000, 10_000),
            (12_000, 16_000),
            (18_000, 22_000),
            (24_000, 28_000),
        ],
    )
    segment = Segment(
        id=2,
        start_ms=12_600,
        end_ms=15_800,
        text="원 인 어",
        words=(Word(text="원", start_ms=12_600, end_ms=13_000),),
        language="ko",
    )
    flag = LineFlag(line_id=2, reason="mis-heard name", term="밀리언", rendering="Million")

    candidates = FasterWhisperRepairer(transcriber).candidates(
        segment, hotwords=("TWICE",), flag=flag
    )

    assert [candidate.origin for candidate in candidates] == ["original", "back", "forward"]
    original, back, forward = candidates
    assert (original.text, original.language) == ("원 인 어", "ko")
    # The back window is voice clip 1 through the line's own clip (6-16 s); the forward
    # window is the line's clip through the next one only (12-22 s), not the fifth clip
    # that follows at 24-28 s. Detection and decode both read that extended slice, and each
    # window is decoded in the language its own span detects.
    assert [audio[1:] for audio in model.detected] == [
        (96_000, 256_000),
        (192_000, 352_000),
    ]
    assert samples.slices == [
        (96_000, 256_000),
        (96_000, 256_000),
        (192_000, 352_000),
        (192_000, 352_000),
    ]
    assert len(model.calls) == 2
    back_options = model.calls[0][1]
    forward_options = model.calls[1][1]
    assert back_options["language"] == "ko"
    assert forward_options["language"] == "ja"
    for options in (back_options, forward_options):
        assert options["temperature"] == [0.0]
        # The window's hotwords plus the flag's own term and rendering.
        assert options["hotwords"] == "TWICE, 밀리언, Million"
        assert options["word_timestamps"] is True
        assert options["condition_on_previous_text"] is False
        assert options["vad_filter"] is False
    # Only the piece overlapping the line's span is kept, and each candidate stays on the
    # line's own span.
    assert (back.text, back.language, back.start_ms, back.end_ms) == (
        "그리고 원 인 어",
        "ko",
        12_600,
        15_800,
    )
    assert (forward.text, forward.language, forward.start_ms, forward.end_ms) == (
        "원 인 어 밀리언",
        "ja",
        12_600,
        15_800,
    )


def test_a_repair_window_past_thirty_seconds_is_not_decoded() -> None:
    model = WindowRepairModel(
        by_slice={(288_000, 672_000): ("ko", 0.9)},
        segments_by_slice={
            (288_000, 672_000): [
                raw_segment(
                    4.0,
                    7.0,
                    " 원 인",
                    (" 원", 4.0, 5.0),
                    (" 인", 6.0, 7.0),
                ),
            ],
        },
    )
    transcriber, samples = repair_transcriber(
        model,
        samples_count=672_000,
        clips_ms=[(0, 16_000), (18_000, 36_000), (38_000, 42_000)],
    )
    segment = Segment(
        id=2,
        start_ms=22_000,
        end_ms=26_000,
        text="원 인",
        words=(Word(text="원", start_ms=22_000, end_ms=23_000),),
        language="ko",
    )
    flag = LineFlag(line_id=2, reason="mis-heard name")

    candidates = FasterWhisperRepairer(transcriber).candidates(segment, flag=flag)

    # One clip back would span 0-36 s, over the 30 s encoder read, so only the forward
    # window (18-42 s, 24 s) is decoded.
    assert [candidate.origin for candidate in candidates] == ["original", "forward"]
    assert [audio[1:] for audio in model.detected] == [(288_000, 672_000)]
    assert samples.slices == [(288_000, 672_000), (288_000, 672_000)]
    options = model.calls[0][1]
    assert options["language"] == "ko"
    assert options["temperature"] == [0.0]
    assert "hotwords" not in options
    assert (candidates[1].text, candidates[1].language) == ("원 인", "ko")
    assert (candidates[1].start_ms, candidates[1].end_ms) == (22_000, 26_000)


def test_a_repair_window_of_exactly_thirty_seconds_is_decoded() -> None:
    model = WindowRepairModel(
        by_slice={
            (0, 480_000): ("ko", 0.9),
            (224_000, 480_000): ("ko", 0.9),
        },
        segments_by_slice={
            (0, 480_000): [
                raw_segment(
                    16.0,
                    20.0,
                    " 원 인",
                    (" 원", 16.0, 17.0),
                    (" 인", 18.0, 19.0),
                ),
            ],
            (224_000, 480_000): [
                raw_segment(
                    2.0,
                    6.0,
                    " 원 인",
                    (" 원", 2.0, 3.0),
                    (" 인", 4.0, 5.0),
                ),
            ],
        },
    )
    transcriber, samples = repair_transcriber(
        model,
        samples_count=480_000,
        clips_ms=[(0, 12_000), (14_000, 30_000)],
    )
    segment = Segment(
        id=2,
        start_ms=16_000,
        end_ms=20_000,
        text="원 인",
        words=(Word(text="원", start_ms=16_000, end_ms=17_000),),
        language="ko",
    )
    flag = LineFlag(line_id=2, reason="mis-heard name")

    candidates = FasterWhisperRepairer(transcriber).candidates(segment, flag=flag)

    # The back window spans 0-30 s (exactly the 30 s encoder read) and the forward window
    # spans 14-30 s; a window at the limit is still decoded.
    assert [candidate.origin for candidate in candidates] == ["original", "back", "forward"]
    assert [audio[1:] for audio in model.detected] == [(0, 480_000), (224_000, 480_000)]
    assert samples.slices == [
        (0, 480_000),
        (0, 480_000),
        (224_000, 480_000),
        (224_000, 480_000),
    ]


def test_a_forward_repair_window_past_thirty_seconds_is_not_decoded() -> None:
    model = WindowRepairModel(
        by_slice={(288_000, 896_000): ("ko", 0.9)},
        segments_by_slice={
            (288_000, 896_000): [
                raw_segment(
                    4.0,
                    8.0,
                    " 원 인",
                    (" 원", 4.0, 5.0),
                    (" 인", 6.0, 7.0),
                ),
            ],
        },
    )
    transcriber, samples = repair_transcriber(
        model,
        samples_count=896_000,
        clips_ms=[(0, 16_000), (18_000, 40_000), (42_000, 56_000)],
    )
    segment = Segment(
        id=2,
        start_ms=22_000,
        end_ms=26_000,
        text="원 인",
        words=(Word(text="원", start_ms=22_000, end_ms=23_000),),
        language="ko",
    )
    flag = LineFlag(line_id=2, reason="mis-heard name")

    candidates = FasterWhisperRepairer(transcriber).candidates(segment, flag=flag)

    # One clip back spans 0-40 s (40 s) and one clip forward spans 18-56 s (38 s); both are
    # over the 30 s encoder read, so no extended window is detected or decoded.
    assert [candidate.origin for candidate in candidates] == ["original"]
    assert model.detected == []
    assert model.calls == []
    assert samples.slices == []
