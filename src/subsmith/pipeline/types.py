"""Data shapes shared by every pipeline stage.

Pure data: no I/O, no Qt, no network. Each type checks the invariants that have to hold
for every job. Constraints a real recording can legitimately violate but the pipeline
must not enforce silently (a word outside its segment, an offset that would move a cue
before zero) are rejected here rather than carried, because a violation that reaches the
SRT is exactly the drift this project exists to remove.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar, Literal

# The recorder field. Pass one is raw recognition, pass two is the glossary pass.
PASS_ONE = 1
PASS_TWO = 2
PASSES: tuple[int, ...] = (PASS_ONE, PASS_TWO)

# What the fit stage may do to a cue, in the order the ladder tries them.
AdjustmentKind = Literal["merge", "split", "extend", "condense", "trim"]
ADJUSTMENT_KINDS: tuple[AdjustmentKind, ...] = ("merge", "split", "extend", "condense", "trim")

DEVICES: tuple[str, ...] = ("auto", "cuda", "cpu")


class EngineName(StrEnum):
    """Which on-screen reader a job asks for: local OCR, an endpoint, or none."""

    LOCAL = "local"
    LLM = "llm"
    OFF = "off"


# Subtitle codecs whose text can be read directly. Image tracks are not in this set.
TEXT_SUBTITLE_CODECS: frozenset[str] = frozenset(
    {"subrip", "srt", "ass", "ssa", "mov_text", "webvtt"}
)

# The screen budget: three lines at most, graphics first and dialogue last.
# Dialogue never grows because graphics shrank, and graphics never exceed two lines.
MAX_DIALOGUE_LINES = 2
MAX_GRAPHICS_LINES = 2
MAX_BLOCK_LINES = 3

# ASS timestamps carry centiseconds, so both halves of a deliverable pair round cue edges
# to this grid; an SRT and an ASS written from one cue list then name the same millisecond.
SHARED_TIME_STEP_MS = 10


def shared_time_ms(ms: int) -> int:
    """Round a millisecond time onto the 10 ms grid both subtitle writers carry."""
    return (ms + SHARED_TIME_STEP_MS // 2) // SHARED_TIME_STEP_MS * SHARED_TIME_STEP_MS


class FieldError(ValueError):
    """A value failed an invariant. The message names the field that was wrong."""


def _take(data: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in data:
        raise FieldError(f"{where} is missing required field {key!r}")
    return data[key]


def _reject_unknown(data: Mapping[str, Any], allowed: tuple[str, ...], where: str) -> None:
    unknown = sorted(set(data) - set(allowed))
    if unknown:
        raise FieldError(f"{where} has unknown field(s): {', '.join(unknown)}")


def _int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FieldError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _ms(value: object, name: str) -> int:
    ms = _int(value, name)
    if ms < 0:
        raise FieldError(f"{name} must not be negative, got {ms}")
    return ms


def _text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise FieldError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise FieldError(f"{name} must not be blank")
    return value


def _code(value: object, name: str) -> str:
    code = _text(value, name)
    if any(character.isspace() for character in code):
        raise FieldError(f"{name} must be a single token, got {code!r}")
    return code


def _words(value: object, name: str) -> tuple[Word, ...]:
    if not isinstance(value, tuple | list):
        raise FieldError(f"{name} must be a sequence of Word, got {type(value).__name__}")
    words: tuple[Word, ...] = tuple(value)
    for word in words:
        if not isinstance(word, Word):
            raise FieldError(f"{name} must contain Word values, got {type(word).__name__}")
    return words


@dataclass(frozen=True, slots=True)
class Word:
    """One recognized word with its own boundaries.

    Word times are the source of truth for every cue edge; a segment's
    own times are never allowed to set a cue.
    """

    text: str
    start_ms: int
    end_ms: int

    def __post_init__(self) -> None:
        _text(self.text, "word.text")
        _ms(self.start_ms, "word.start_ms")
        _ms(self.end_ms, "word.end_ms")
        if self.end_ms < self.start_ms:
            raise FieldError(f"word.end_ms {self.end_ms} is before word.start_ms {self.start_ms}")

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "start_ms": self.start_ms, "end_ms": self.end_ms}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], where: str = "word") -> Word:
        _reject_unknown(data, ("text", "start_ms", "end_ms"), where)
        return cls(
            text=_take(data, "text", where),
            start_ms=_take(data, "start_ms", where),
            end_ms=_take(data, "end_ms", where),
        )


@dataclass(frozen=True, slots=True)
class Segment:
    """One recognition segment: what was said, when, and which pass produced it.

    `words` must lie inside the segment. A transcriber that gets a word outside its own
    segment must widen the segment to cover the word, because the word time is the
    accurate one and dropping or clamping it would lose the boundary the cue edge needs.
    """

    id: int
    start_ms: int
    end_ms: int
    text: str
    words: tuple[Word, ...] = ()
    pass_index: int = PASS_ONE
    # Who said it, when a turn identity is known. The producer is a later stage;
    # the fit stage only consumes the value, and a segment without one is a valid segment.
    speaker: str | None = None
    # The routing label: the language the line is spoken in, as a shipped tag or the
    # `other` token for a language without a profile. Decoding leaves it unset; the
    # labelling step fills it before routing, and every routed line carries one.
    language: str | None = None

    def __post_init__(self) -> None:
        _ms(self.id, "segment.id")
        _ms(self.start_ms, "segment.start_ms")
        _ms(self.end_ms, "segment.end_ms")
        _text(self.text, "segment.text")
        if self.speaker is not None:
            _text(self.speaker, "segment.speaker")
        if self.language is not None:
            _code(self.language, "segment.language")
        if self.end_ms < self.start_ms:
            raise FieldError(
                f"segment.end_ms {self.end_ms} is before segment.start_ms {self.start_ms}"
            )
        if self.pass_index not in PASSES:
            raise FieldError(f"segment.pass_index must be one of {PASSES}, got {self.pass_index}")
        words = _words(self.words, "segment.words")
        object.__setattr__(self, "words", words)
        previous_start = -1
        for word in words:
            if word.start_ms < previous_start:
                raise FieldError(f"segment {self.id} has words out of order at {word.text!r}")
            previous_start = word.start_ms
            if word.start_ms < self.start_ms or word.end_ms > self.end_ms:
                raise FieldError(
                    f"segment {self.id} [{self.start_ms}, {self.end_ms}] does not contain"
                    f" word {word.text!r} [{word.start_ms}, {word.end_ms}]"
                )

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "text": self.text,
            "words": [word.to_dict() for word in self.words],
            "pass_index": self.pass_index,
            "speaker": self.speaker,
            "language": self.language,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], where: str = "segment") -> Segment:
        _reject_unknown(
            data,
            ("id", "start_ms", "end_ms", "text", "words", "pass_index", "speaker", "language"),
            where,
        )
        raw_words = data.get("words", [])
        if not isinstance(raw_words, list):
            raise FieldError(f"{where}.words must be a list")
        return cls(
            id=_take(data, "id", where),
            start_ms=_take(data, "start_ms", where),
            end_ms=_take(data, "end_ms", where),
            text=_take(data, "text", where),
            words=tuple(
                Word.from_dict(word, f"{where}.words[{index}]")
                for index, word in enumerate(raw_words)
            ),
            pass_index=data.get("pass_index", PASS_ONE),
            speaker=data.get("speaker"),
            language=data.get("language"),
        )


@dataclass(frozen=True, slots=True)
class Adjustment:
    """A fit decision that changed a cue, kept so the QA report can count it."""

    kind: AdjustmentKind
    cue_id: int
    detail: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ADJUSTMENT_KINDS:
            raise FieldError(
                f"adjustment.kind must be one of {ADJUSTMENT_KINDS}, got {self.kind!r}"
            )
        _ms(self.cue_id, "adjustment.cue_id")
        if not isinstance(self.detail, str):
            raise FieldError(f"adjustment.detail must be a str, got {type(self.detail).__name__}")

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "cue_id": self.cue_id, "detail": self.detail}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], where: str = "adjustment") -> Adjustment:
        _reject_unknown(data, ("kind", "cue_id", "detail"), where)
        return cls(
            kind=_take(data, "kind", where),
            cue_id=_take(data, "cue_id", where),
            detail=data.get("detail", ""),
        )


@dataclass(frozen=True, slots=True)
class Cue:
    """A final, readable cue: one or more display lines inside one span."""

    id: int
    start_ms: int
    end_ms: int
    lines: tuple[str, ...]
    adjustments: tuple[Adjustment, ...] = ()
    # How many of `lines` are on-screen graphics. Graphics come first, dialogue last;
    # 0 means the whole cue is dialogue.
    graphics_count: int = 0

    def __post_init__(self) -> None:
        _ms(self.id, "cue.id")
        _ms(self.start_ms, "cue.start_ms")
        _ms(self.end_ms, "cue.end_ms")
        if self.end_ms <= self.start_ms:
            raise FieldError(
                f"cue {self.id} ends at {self.end_ms}, not after its start {self.start_ms}"
            )
        if not isinstance(self.lines, tuple | list):
            raise FieldError(
                f"cue.lines must be a sequence of strings, got {type(self.lines).__name__}"
            )
        lines = tuple(self.lines)
        if not lines:
            raise FieldError(f"cue {self.id} has no display lines")
        for line in lines:
            _text(line, f"cue {self.id} line")
        object.__setattr__(self, "lines", lines)
        if not isinstance(self.adjustments, tuple | list):
            raise FieldError("cue.adjustments must be a sequence of Adjustment")
        adjustments = tuple(self.adjustments)
        for adjustment in adjustments:
            if not isinstance(adjustment, Adjustment):
                raise FieldError(
                    "cue.adjustments must contain Adjustment values,"
                    f" got {type(adjustment).__name__}"
                )
        object.__setattr__(self, "adjustments", adjustments)
        _int(self.graphics_count, f"cue {self.id} graphics_count")
        if len(lines) > MAX_BLOCK_LINES:
            raise FieldError(
                f"cue {self.id} would put {len(lines)} lines on screen;"
                f" the screen budget is {MAX_BLOCK_LINES}"
            )
        if self.graphics_count < 0:
            raise FieldError(f"cue {self.id} has a negative graphics_count")
        if self.graphics_count > MAX_GRAPHICS_LINES:
            raise FieldError(
                f"cue {self.id} carries {self.graphics_count} graphics lines;"
                f" at most {MAX_GRAPHICS_LINES} fit"
            )
        dialogue_lines = len(lines) - self.graphics_count
        if dialogue_lines < 0:
            raise FieldError(
                f"cue {self.id} says {self.graphics_count} of its {len(lines)} lines are"
                " graphics, which is more lines than it has"
            )
        if dialogue_lines > MAX_DIALOGUE_LINES:
            raise FieldError(
                f"cue {self.id} carries {dialogue_lines} dialogue lines;"
                f" at most {MAX_DIALOGUE_LINES} fit"
            )

    @property
    def text(self) -> str:
        """The cue as an SRT writes it: lines joined by a single newline."""
        return "\n".join(self.lines)

    @property
    def graphics_lines(self) -> tuple[str, ...]:
        """The lines drawn as on-screen text, always the first lines of the block."""
        return self.lines[: self.graphics_count]

    @property
    def dialogue_lines(self) -> tuple[str, ...]:
        """The spoken lines, always after the graphics lines."""
        return self.lines[self.graphics_count :]

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms

    def shift(self, offset_ms: int) -> Cue:
        """Return a copy moved by the display offset, leaving the stored cue untouched.

        The offset is applied at write time only. A shift that would put a cue
        before zero is refused instead of written with a negative time.
        """
        _int(offset_ms, "offset_ms")
        if offset_ms == 0:
            return self
        return replace(
            self,
            start_ms=self.start_ms + offset_ms,
            end_ms=self.end_ms + offset_ms,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "lines": list(self.lines),
            "adjustments": [adjustment.to_dict() for adjustment in self.adjustments],
            "graphics_count": self.graphics_count,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], where: str = "cue") -> Cue:
        _reject_unknown(
            data,
            ("id", "start_ms", "end_ms", "lines", "adjustments", "graphics_count"),
            where,
        )
        raw_lines = _take(data, "lines", where)
        if not isinstance(raw_lines, list):
            raise FieldError(f"{where}.lines must be a list")
        raw_adjustments = data.get("adjustments", [])
        if not isinstance(raw_adjustments, list):
            raise FieldError(f"{where}.adjustments must be a list")
        return cls(
            id=_take(data, "id", where),
            start_ms=_take(data, "start_ms", where),
            end_ms=_take(data, "end_ms", where),
            lines=tuple(raw_lines),
            adjustments=tuple(
                Adjustment.from_dict(adjustment, f"{where}.adjustments[{index}]")
                for index, adjustment in enumerate(raw_adjustments)
            ),
            graphics_count=data.get("graphics_count", 0),
        )


@dataclass(frozen=True, slots=True)
class Stream:
    """One stream as ffprobe reported it.

    `usable` is False for a subtitle stream the pipeline will not read, which in v1 means
    every image-based track (PGS, VobSub). Such a track is still listed.

    The marker fields are what the skip rule reads to decide whether a track already
    satisfies a target: the muxer's BCP 47 tag when ffprobe reported one, the legacy
    `language` code, the track title, and the two dispositions that mean the track is not
    the whole dialogue (a forced track carries only foreign lines, a commentary carries the
    talk over the film). An untracked stream carries none of them.

    `attached_pic` is the disposition ffprobe sets on the cover picture an mp3 or m4a
    carries as a video stream: it is album art, not a picture the on-screen stage reads.
    """

    index: int
    codec_type: str
    codec_name: str
    language: str | None = None
    start_time_ms: int = 0
    usable: bool = True
    language_ietf: str | None = None
    title: str | None = None
    forced: bool = False
    commentary: bool = False
    attached_pic: bool = False

    def __post_init__(self) -> None:
        _ms(self.index, "stream.index")
        _code(self.codec_type, "stream.codec_type")
        _code(self.codec_name, "stream.codec_name")
        if self.language is not None:
            _code(self.language, "stream.language")
        if self.language_ietf is not None:
            _code(self.language_ietf, "stream.language_ietf")
        if self.title is not None:
            _text(self.title, "stream.title")
        _int(self.start_time_ms, "stream.start_time_ms")
        for name in ("usable", "forced", "commentary", "attached_pic"):
            flag = getattr(self, name)
            if not isinstance(flag, bool):
                raise FieldError(f"stream.{name} must be a bool, got {type(flag).__name__}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "codec_type": self.codec_type,
            "codec_name": self.codec_name,
            "language": self.language,
            "language_ietf": self.language_ietf,
            "title": self.title,
            "start_time_ms": self.start_time_ms,
            "usable": self.usable,
            "forced": self.forced,
            "commentary": self.commentary,
            "attached_pic": self.attached_pic,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], where: str = "stream") -> Stream:
        _reject_unknown(
            data,
            (
                "index",
                "codec_type",
                "codec_name",
                "language",
                "language_ietf",
                "title",
                "start_time_ms",
                "usable",
                "forced",
                "commentary",
                "attached_pic",
            ),
            where,
        )
        return cls(
            index=_take(data, "index", where),
            codec_type=_take(data, "codec_type", where),
            codec_name=_take(data, "codec_name", where),
            language=data.get("language"),
            start_time_ms=data.get("start_time_ms", 0),
            usable=data.get("usable", True),
            language_ietf=data.get("language_ietf"),
            title=data.get("title"),
            forced=data.get("forced", False),
            commentary=data.get("commentary", False),
            attached_pic=data.get("attached_pic", False),
        )


@dataclass(frozen=True, slots=True)
class Probe:
    """The ingest record: what the container holds and where its audio starts.

    Both offsets are kept because a container reports both. Only one of them is added to a
    cue: the recognized audio begins at the audio stream's own start time, so the offset is
    that start and never the container's. An MP4 edit list is one such case: it can delay
    the audio stream alone, so the container start it reports and the audio stream's own
    start differ, and only the audio stream's start belongs in the timing.
    """

    container: str
    duration_ms: int
    format_start_time_ms: int = 0
    audio_start_time_ms: int = 0
    streams: tuple[Stream, ...] = ()
    device: str = "unknown"
    model: str = ""
    audio_duration_ms: int | None = None
    # The container's own format-level `title` tag, whitespace-collapsed; None when the
    # container carries none. A stream's or track's title describes that track, not the
    # video, and is never read here.
    video_title: str | None = None
    source_size_bytes: int | None = None
    source_mtime_ns: int | None = None
    source_sha256: str | None = None

    def __post_init__(self) -> None:
        _code(self.container, "probe.container")
        _ms(self.duration_ms, "probe.duration_ms")
        _int(self.format_start_time_ms, "probe.format_start_time_ms")
        _int(self.audio_start_time_ms, "probe.audio_start_time_ms")
        if not isinstance(self.streams, tuple | list):
            raise FieldError("probe.streams must be a sequence of Stream")
        streams = tuple(self.streams)
        for stream in streams:
            if not isinstance(stream, Stream):
                raise FieldError(
                    f"probe.streams must contain Stream values, got {type(stream).__name__}"
                )
        object.__setattr__(self, "streams", streams)
        _code(self.device, "probe.device")
        if not isinstance(self.model, str):
            raise FieldError(f"probe.model must be a str, got {type(self.model).__name__}")
        if self.audio_duration_ms is not None:
            _ms(self.audio_duration_ms, "probe.audio_duration_ms")
        if self.video_title is not None:
            _text(self.video_title, "probe.video_title")
        if self.source_size_bytes is not None:
            _int(self.source_size_bytes, "probe.source_size_bytes")
            if self.source_size_bytes < 0:
                raise FieldError(
                    f"probe.source_size_bytes must not be negative, got {self.source_size_bytes}"
                )
        if self.source_mtime_ns is not None:
            _int(self.source_mtime_ns, "probe.source_mtime_ns")
        if self.source_sha256 is not None:
            digest = self.source_sha256
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(character not in "0123456789abcdef" for character in digest)
            ):
                raise FieldError(
                    f"probe.source_sha256 must be 64 lowercase hex characters, got {digest!r}"
                )

    @property
    def start_offset_ms(self) -> int:
        """The offset every cue gains at write time."""
        return self.audio_start_time_ms

    @property
    def audio_stream(self) -> Stream | None:
        return next((stream for stream in self.streams if stream.codec_type == "audio"), None)

    @property
    def has_audio(self) -> bool:
        """A file without this must be refused before any recognition."""
        return self.audio_stream is not None

    @property
    def video_streams(self) -> tuple[Stream, ...]:
        """The picture streams, which the on-screen stage needs and a job does not.

        An attached picture is not one: an mp3 or m4a carries its album art as a video
        stream flagged `attached_pic`, and sampling it would read a card from a cover.
        """
        return tuple(
            stream
            for stream in self.streams
            if stream.codec_type == "video" and not stream.attached_pic
        )

    @property
    def subtitle_streams(self) -> tuple[Stream, ...]:
        return tuple(stream for stream in self.streams if stream.codec_type == "subtitle")

    @property
    def usable_subtitle_streams(self) -> tuple[Stream, ...]:
        """Text subtitle tracks only: the ones the skip-recognition path may use."""
        return tuple(
            stream
            for stream in self.subtitle_streams
            if stream.usable and stream.codec_name in TEXT_SUBTITLE_CODECS
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "container": self.container,
            "duration_ms": self.duration_ms,
            "format_start_time_ms": self.format_start_time_ms,
            "audio_start_time_ms": self.audio_start_time_ms,
            "streams": [stream.to_dict() for stream in self.streams],
            "device": self.device,
            "model": self.model,
            "audio_duration_ms": self.audio_duration_ms,
            "video_title": self.video_title,
            "source_size_bytes": self.source_size_bytes,
            "source_mtime_ns": self.source_mtime_ns,
            "source_sha256": self.source_sha256,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], where: str = "probe") -> Probe:
        _reject_unknown(
            data,
            (
                "container",
                "duration_ms",
                "format_start_time_ms",
                "audio_start_time_ms",
                "streams",
                "device",
                "model",
                "audio_duration_ms",
                "video_title",
                "source_size_bytes",
                "source_mtime_ns",
                "source_sha256",
            ),
            where,
        )
        raw_streams = data.get("streams", [])
        if not isinstance(raw_streams, list):
            raise FieldError(f"{where}.streams must be a list")
        return cls(
            container=_take(data, "container", where),
            duration_ms=_take(data, "duration_ms", where),
            format_start_time_ms=data.get("format_start_time_ms", 0),
            audio_start_time_ms=data.get("audio_start_time_ms", 0),
            streams=tuple(
                Stream.from_dict(stream, f"{where}.streams[{index}]")
                for index, stream in enumerate(raw_streams)
            ),
            device=data.get("device", "unknown"),
            model=data.get("model", ""),
            audio_duration_ms=data.get("audio_duration_ms"),
            video_title=data.get("video_title"),
            source_size_bytes=data.get("source_size_bytes"),
            source_mtime_ns=data.get("source_mtime_ns"),
            source_sha256=data.get("source_sha256"),
        )


@dataclass(frozen=True, slots=True)
class JobConfig:
    """The job description: what to subtitle, into what, with which machine settings.

    This is `job.json`. A missing required field raises `FieldError` naming the
    field, so the worker can exit 2 with the name instead of a traceback. A job has no
    source language: the language of every spoken line is detected per line. A v0.2.0
    file that still carries `source_lang` loads, and the value is not written back.
    """

    input_path: Path
    job_dir: Path
    target_lang: str
    context: str = ""
    model: str = "large-v3"
    device: str = "auto"
    onscreen_device: str = "auto"
    overwrite: bool = False
    # Accepted from an older job file and never required or written. The pipeline does
    # not read it: every line's language is labelled from its text.
    source_lang: str | None = None

    REQUIRED: ClassVar[tuple[str, ...]] = ("input_path", "job_dir", "target_lang")
    OPTIONAL: ClassVar[tuple[str, ...]] = (
        "context",
        "model",
        "device",
        "onscreen_device",
        "overwrite",
        "source_lang",
    )

    def __post_init__(self) -> None:
        for name in ("input_path", "job_dir"):
            value = getattr(self, name)
            if not isinstance(value, Path):
                raise FieldError(f"job.{name} must be a Path, got {type(value).__name__}")
            if not str(value).strip():
                raise FieldError(f"job.{name} must not be blank")
        _code(self.target_lang, "job.target_lang")
        if self.source_lang is not None:
            _code(self.source_lang, "job.source_lang")
        if not isinstance(self.context, str):
            raise FieldError(f"job.context must be a str, got {type(self.context).__name__}")
        _code(self.model, "job.model")
        if self.device not in DEVICES:
            raise FieldError(f"job.device must be one of {DEVICES}, got {self.device!r}")
        if self.onscreen_device not in DEVICES:
            raise FieldError(
                f"job.onscreen_device must be one of {DEVICES}, got {self.onscreen_device!r}"
            )
        if not isinstance(self.overwrite, bool):
            raise FieldError(f"job.overwrite must be a bool, got {type(self.overwrite).__name__}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_path": str(self.input_path),
            "job_dir": str(self.job_dir),
            "target_lang": self.target_lang,
            "context": self.context,
            "model": self.model,
            "device": self.device,
            "onscreen_device": self.onscreen_device,
            "overwrite": self.overwrite,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], where: str = "job") -> JobConfig:
        _reject_unknown(data, cls.REQUIRED + cls.OPTIONAL, where)
        for name in cls.REQUIRED:
            _take(data, name, where)
        for name in ("input_path", "job_dir"):
            if not isinstance(data[name], str):
                raise FieldError(f"{where}.{name} must be a str, got {type(data[name]).__name__}")
            if not data[name].strip():
                raise FieldError(f"{where}.{name} must not be blank")
        return cls(
            input_path=Path(data["input_path"]),
            job_dir=Path(data["job_dir"]),
            target_lang=data["target_lang"],
            context=data.get("context", ""),
            model=data.get("model", "large-v3"),
            device=data.get("device", "auto"),
            onscreen_device=data.get("onscreen_device", "auto"),
            overwrite=data.get("overwrite", False),
            source_lang=data.get("source_lang"),
        )
