"""Fakes for the pipeline's seams: no model, no GPU, no network, no committed media.

`FakeTranscriber` returns a golden transcript with real word times, and `FakeTranslator`
returns a canned map, with modes that produce the malformed responses the validator and
its retry path exist to survive. `FakeMediaRunner` stands in for ffprobe
and ffmpeg so a whole job runs without a media file. Each fake records every call it
receives, so a test can assert what the pipeline asked for, not only what it got back.
"""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from subsmith.pipeline.glossary import NominatedTerm, NominatorError
from subsmith.pipeline.interpretation import SpeechRun
from subsmith.pipeline.labelling import LabellingError
from subsmith.pipeline.localization import LineFlag
from subsmith.pipeline.protocols import (
    PHASE_DOWNLOADING,
    PHASE_LOADING,
    PHASE_RECOGNIZING,
    PhaseCallback,
    ProgressCallback,
    Transcriber,
    TranslationRequest,
)
from subsmith.pipeline.types import PASS_ONE, PASS_TWO, PASSES, FieldError, Segment, Word

# A three-segment Korean transcript with hand-checked word times. Segment ends sit a few
# tens of milliseconds past the last word, which is what a recognizer returns. Each line
# carries the language label routing reads.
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
        language="ko",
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
        language="ko",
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
        language="ko",
    ),
)

# The pass-two disagreement fixture: the raw pass mishears one name, the glossary pass
# spells it as the glossary does.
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
    """One recorded `FakeTranscriber.transcribe` call.

    The call carries no language and no spans: recognition decodes the whole audio in
    multilingual mode and labels every line afterwards.
    """

    audio_path: Path
    hotwords: tuple[str, ...]
    pass_index: int


@dataclass(frozen=True, slots=True)
class RunDetection:
    """One canned speech run and the language token the fake detector reports for it."""

    run: SpeechRun
    language: str | None


class FakeLanguageDetector:
    """Reports canned speech runs and their languages, and records every call."""

    def __init__(self, detections: Sequence[RunDetection] = ()) -> None:
        self._detections = tuple(detections)
        self.run_calls: list[Path] = []
        self.detect_calls: list[tuple[Path, SpeechRun]] = []

    def speech_runs(self, audio_path: Path) -> list[SpeechRun]:
        self.run_calls.append(Path(audio_path))
        return [detection.run for detection in self._detections]

    def detect_language(
        self,
        audio_path: Path,
        run: SpeechRun,
        *,
        on_progress: ProgressCallback | None = None,
        on_phase: PhaseCallback | None = None,
    ) -> str | None:
        self.detect_calls.append((Path(audio_path), run))
        for detection in self._detections:
            if detection.run == run:
                return detection.language
        raise FieldError(f"the fake detector was asked about an unlisted run {run!r}")


class FakeLabeller:
    """Answers one canned label per line, with the job's context recorded; can fail.

    The reply is a raw mapping, so a test can hand back a bad label, a missing id or an
    extra one and prove the pipeline validates or falls back rather than trusting it.
    """

    def __init__(
        self,
        labels: Mapping[int, str] | None = None,
        *,
        error: str | None = None,
    ) -> None:
        self.labels = None if labels is None else dict(labels)
        self.error = error
        self.calls: list[dict[str, object]] = []

    def label(
        self,
        segments: Sequence[Segment],
        *,
        context: str = "",
    ) -> Mapping[int, str]:
        self.calls.append({"segments": tuple(segments), "context": context})
        if self.error is not None:
            raise LabellingError(self.error)
        if self.labels is not None:
            return self.labels
        return {segment.id: segment.language or "other" for segment in segments}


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
        report_phases: bool = False,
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
        self._report_phases = report_phases
        # The shipped adapter fetches and opens its model once; download and load phases are
        # announced only while the model is unloaded, and recognizing on every call.
        self._loaded = False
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
        hotwords: Sequence[str] = (),
        window_hotwords: Callable[[int, int], Sequence[str]] | None = None,
        pass_index: int = PASS_ONE,
        on_progress: ProgressCallback | None = None,
        on_phase: PhaseCallback | None = None,
    ) -> list[Segment]:
        if pass_index not in PASSES:
            raise FieldError(f"pass_index must be one of {PASSES}, got {pass_index!r}")
        self.calls.append(
            TranscribeCall(
                audio_path=Path(audio_path),
                hotwords=tuple(hotwords),
                pass_index=pass_index,
            )
        )
        if pass_index == PASS_TWO and self._segments_pass_two is not None:
            source = self._segments_pass_two
        else:
            source = self._segments
        segments = [replace(segment, pass_index=pass_index) for segment in source]
        if on_phase is not None and self._report_phases:
            if not self._loaded:
                on_phase(PHASE_DOWNLOADING)
                on_phase(PHASE_LOADING)
                self._loaded = True
            on_phase(PHASE_RECOGNIZING)
        if on_progress is not None and self._report_progress:
            on_progress(len(segments), len(segments))
        return segments


class DetectingFakeTranscriber(FakeTranscriber, FakeLanguageDetector):
    """One fake that is both the speech seam and the detector, as the shipped adapter is."""

    def __init__(
        self,
        detections: Sequence[RunDetection] = (),
        segments: Sequence[Segment] = GOLDEN_SEGMENTS,
        *,
        segments_pass_two: Sequence[Segment] | None = None,
    ) -> None:
        FakeTranscriber.__init__(self, segments, segments_pass_two=segments_pass_two)
        FakeLanguageDetector.__init__(self, detections)


class FakeNominator:
    """Returns nominated terms, or an error, and records what the glossary stage asked."""

    def __init__(
        self,
        terms: Sequence[NominatedTerm] = (),
        *,
        error: str | None = None,
        selector: Callable[[Sequence[Segment]], Sequence[NominatedTerm]] | None = None,
    ) -> None:
        self.terms = tuple(terms)
        self.error = error
        self.selector = selector
        self.calls: list[dict[str, object]] = []

    def nominate(
        self, segments: Sequence[Segment], *, context: str = ""
    ) -> Sequence[NominatedTerm]:
        self.calls.append({"segments": tuple(segments), "context": context})
        if self.error is not None:
            raise NominatorError(self.error)
        if self.selector is not None:
            return tuple(self.selector(segments))
        return self.terms


class FakeLocalizer:
    """Answers canned flags (a flag object per id), or an error, and records each check.

    `flags` is answered on every call. With `script`, each call takes the next entry and
    a call past the end answers clean.
    """

    def __init__(
        self,
        flags: Mapping[int, Any] | Sequence[Any] | None = None,
        *,
        error: Exception | None = None,
        script: Sequence[Any] | None = None,
    ) -> None:
        self.flags = _review_flags(flags)
        self.script: list[tuple[Any, ...]] | None = (
            None if script is None else [_review_flags(entry) for entry in script]
        )
        self.error = error
        self.calls: list[dict[str, object]] = []

    def check(
        self,
        segments: Sequence[Segment],
        *,
        context: str = "",
        translations: Mapping[int, str] | None = None,
    ) -> tuple[Any, ...]:
        self.calls.append(
            {
                "segments": tuple(segments),
                "context": context,
                "translations": dict(translations or {}),
            }
        )
        if self.error is not None:
            raise self.error
        if self.script is None:
            return self.flags
        if not self.script:
            return ()
        return self.script.pop(0)


class FakeReviewer:
    """Answers canned output-review flags, or an error, and records each call.

    `flags` is answered on every call. With `script`, each call takes the next entry
    (a mapping of id to reason, a sequence of flags, or None for a clean answer) and a
    call past the end answers clean.
    """

    def __init__(
        self,
        flags: Mapping[int, Any] | Sequence[Any] | None = None,
        *,
        error: Exception | None = None,
        script: Sequence[Any] | None = None,
    ) -> None:
        self.flags = _review_flags(flags)
        self.script: list[tuple[Any, ...]] | None = (
            None if script is None else [_review_flags(entry) for entry in script]
        )
        self.error = error
        self.calls: list[dict[str, object]] = []

    def review(
        self,
        lines: Sequence[Any],
        *,
        context: str = "",
        target_language: str = "",
        glossary: Sequence[Any] = (),
        earlier: Any = None,
    ) -> tuple[Any, ...]:
        self.calls.append(
            {
                "lines": tuple(lines),
                "context": context,
                "target_language": target_language,
                "glossary": tuple(glossary),
                "earlier": earlier,
            }
        )
        if self.error is not None:
            raise self.error
        if self.script is None:
            return self.flags
        if not self.script:
            return ()
        return self.script.pop(0)


def _review_flags(flags: Mapping[int, Any] | Sequence[Any] | None) -> tuple[Any, ...]:
    if isinstance(flags, Mapping):
        return tuple(
            value if not isinstance(value, str) else LineFlag(line_id=key, reason=value)
            for key, value in flags.items()
        )
    return tuple(flags or ())


class FakeRescueModel:
    """Plays a fixed list of actions per call, or gives up when the list runs dry."""

    def __init__(self, actions: Sequence[Any] = ()) -> None:
        self.actions = list(actions)
        self.requests: list[Any] = []

    def act(self, request: Any) -> Any:
        from subsmith.pipeline.rescue import RescueAction

        self.requests.append(request)
        if not self.actions:
            return RescueAction(kind="give_up")
        return self.actions.pop(0)


class FakeRescueTools:
    """Records listen and translate asks and answers from canned maps."""

    def __init__(
        self,
        heard: Mapping[str, str] | None = None,
        translated: Mapping[str, str] | None = None,
        *,
        fail_listen: bool = False,
        fail_translate: bool = False,
    ) -> None:
        self.heard = dict(heard or {})
        self.translated = dict(translated or {})
        self.fail_listen = fail_listen
        self.fail_translate = fail_translate
        self.listened: list[tuple[int, str]] = []
        self.translated_calls: list[tuple[int, str]] = []

    def listen(self, segment: Any, *, language: str = "") -> str | None:
        self.listened.append((segment.id, language))
        if self.fail_listen:
            raise RuntimeError("audio gone")
        return self.heard.get(language or segment.language or "")

    def translate(self, segment: Any, text: str) -> str | None:
        self.translated_calls.append((segment.id, text))
        if self.fail_translate:
            raise RuntimeError("gateway gone")
        return self.translated.get(text)


class FakeLanguageAuditor:
    """Answers a `LanguageFinding` per segment id, or None, and records each ask."""

    def __init__(self, findings: Mapping[int, Any] | None = None) -> None:
        self.findings = dict(findings or {})
        self.calls: list[Any] = []

    def better(self, segment: Any) -> Any:
        self.calls.append(segment)
        return self.findings.get(segment.id)


class RecordingTranscriber:
    """Delegates to a transcriber and records every call for the slow end-to-end proof."""

    def __init__(self, inner: Transcriber) -> None:
        self.inner = inner
        self.calls: list[TranscribeCall] = []

    @property
    def device(self) -> str:
        return self.inner.device

    @property
    def model(self) -> str:
        return self.inner.model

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
        self.calls.append(
            TranscribeCall(
                audio_path=Path(audio_path),
                hotwords=tuple(hotwords),
                pass_index=pass_index,
            )
        )
        return self.inner.transcribe(
            audio_path,
            hotwords=hotwords,
            window_hotwords=window_hotwords,
            pass_index=pass_index,
            on_progress=on_progress,
            on_phase=on_phase,
        )


class FakeTranslator:
    """Answers from a canned map, or from a deliberate defect for retry tests.

    `mode` says what to do to the response:

    - `ok`: every requested id, translated.
    - `missing`: `broken_ids` are absent from every response, so the chunk can never pass
      validation.
    - `missing_once`: `broken_ids` are absent from the first response only, so a retry
      that carries the validation error recovers them.
    - `extra`: one id that was never requested is added.
    - `non_string`: one requested id maps to an int instead of a string.
    """

    def __init__(
        self,
        canned: Mapping[Any, str] | None = None,
        *,
        mode: MalformedMode = "ok",
        broken_ids: Sequence[int] = (),
        raises: BaseException | None = None,
        on_request: Callable[[Any], None] | None = None,
        cycle: Sequence[str] | None = None,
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
        self.raises = raises
        self.on_request = on_request
        self.cycle = None if cycle is None else tuple(cycle)
        self.requests: list[TranslationRequest] = []
        self.responses: list[dict[str, object]] = []

    @property
    def call_count(self) -> int:
        return len(self.requests)

    def translate(self, request: TranslationRequest) -> Mapping[str, object]:
        self.requests.append(request)
        if self.on_request is not None:
            self.on_request(self)
        if self.raises is not None:
            raise self.raises
        call = len(self.requests)

        def text_for(unit: Any) -> str:
            if self.cycle:
                return self.cycle[(unit.id - 1) % len(self.cycle)]
            return self.canned.get(unit.id, f"[{request.target_lang}] {unit.text}")

        response: dict[str, object] = {str(unit.id): text_for(unit) for unit in request.units}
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


class FakeMediaRunner:
    """A runner that answers ffprobe with canned JSON and writes a silent WAV for ffmpeg.

    The payloads describe a 10.4 s Matroska file whose audio starts at 400 ms, so a job
    driven through this runner exercises the offset path without any media on
    disk. The WAV it writes is real: a stage that reads the file (the energy onset) gets
    a readable, silent stream rather than a stub.
    """

    def __init__(
        self,
        *,
        audio_start: str = "0.400000",
        duration: str = "10.400000",
        video: bool = True,
        title: str | None = None,
    ) -> None:
        self.calls: list[list[str]] = []
        self.audio_start = audio_start
        self.duration = duration
        self.video = video
        self.title = title

    def run(self, argv: Sequence[str]) -> Any:
        from subsmith.pipeline.ingest import CommandResult

        self.calls.append(list(argv))
        if argv[0] == "ffprobe":
            target = Path(argv[-1])
            payload = (
                _wav_payload() if target.name.endswith((".wav", ".part")) else self._input_payload()
            )
            return CommandResult(0, json.dumps(payload), "")
        if argv[0] == "ffmpeg":
            _write_silent_wav(Path(argv[-1]))
            return CommandResult(0, "", "")
        raise FileNotFoundError(argv[0])

    def _input_payload(self) -> dict[str, Any]:
        streams: list[dict[str, Any]] = []
        if self.video:
            streams.append(
                {
                    "index": 0,
                    "codec_type": "video",
                    "codec_name": "h264",
                    "start_time": self.audio_start,
                    "width": 320,
                    "height": 240,
                }
            )
        streams.append(
            {
                "index": len(streams),
                "codec_type": "audio",
                "codec_name": "aac",
                "start_time": self.audio_start,
                # ffprobe reports no stream `duration` for Matroska; the muxer writes the
                # track's end timestamp as a DURATION tag instead.
                "tags": {"DURATION": _matroska_duration_tag(self.audio_start)},
            }
        )
        fmt: dict[str, Any] = {
            "format_name": "matroska,webm",
            "start_time": self.audio_start,
            "duration": self.duration,
        }
        if self.title is not None:
            fmt["tags"] = {"title": self.title}
        return {"streams": streams, "format": fmt}


def _matroska_duration_tag(audio_start: str) -> str:
    """The Matroska DURATION tag for the fake's 10 s audio track, an end timestamp."""
    millis = int((Decimal(audio_start) + Decimal("10")) * 1000)
    hours, remainder = divmod(millis, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, ms = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{ms:03d}000000"


def _wav_payload() -> dict[str, Any]:
    return {
        "streams": [
            {
                "index": 0,
                "codec_type": "audio",
                "codec_name": "pcm_s16le",
                "start_time": "0.000000",
                "sample_rate": "16000",
                "channels": 1,
                "sample_fmt": "s16",
                "duration": "10.000000",
            }
        ],
        "format": {"format_name": "wav", "duration": "10.000000"},
    }


def _write_silent_wav(path: Path) -> None:
    import wave

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16_000)
        stream.writeframes(bytes(2 * 16_000 * 10))
