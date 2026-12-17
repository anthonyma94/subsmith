"""Ingest: probe a container, refuse silence, extract 16 kHz mono PCM.

This stage turns one local file into the pair every later stage reads: `probe.json` and
`audio.wav`. A file that cannot be read, or that carries no audio, fails here with a
message naming the file and the tool's own error, before any recognition is attempted.

ffprobe and ffmpeg run through `Runner`, so every decision this module makes is
testable without either binary on disk; `SubprocessRunner` is the only place that
starts a process. Extraction is one pass with no trimming, no loudnorm and no VAD:
any pre-ASR silence removal destroys the mapping back to the original timeline, and
the container offset recorded here is what later stages apply to every cue.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import wave
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Protocol

from subsmith.pipeline.types import TEXT_SUBTITLE_CODECS, FieldError, Probe, Stream

FFPROBE = "ffprobe"
FFMPEG = "ffmpeg"

SAMPLE_RATE_HZ = 16_000
CHANNELS = 1
SAMPLE_CODEC = "pcm_s16le"
SAMPLE_FMT = "s16"
DURATION_TOLERANCE_MS = 50

PROBE_FILENAME = "probe.json"
AUDIO_FILENAME = "audio.wav"

_MILLI = Decimal(1000)
_ONE = Decimal(1)
_ERROR_DETAIL_LIMIT = 400


class IngestError(Exception):
    """Ingest could not produce trustworthy artifacts, and says why."""


class ProbeError(IngestError):
    """ffprobe could not read the file, or answered in a shape ingest cannot use."""


class NoAudioStreamError(IngestError):
    """The file carries no audio stream, so there is nothing to recognize."""


class ExtractionError(IngestError):
    """ffmpeg failed, or wrote audio that is not 16 kHz mono signed 16-bit."""


@dataclass(frozen=True, slots=True)
class CommandResult:
    """One finished process: its exit code and both captured streams."""

    returncode: int
    stdout: str
    stderr: str


class Runner(Protocol):
    """The seam ffprobe and ffmpeg run behind, so tests can fake both."""

    def run(self, argv: Sequence[str]) -> CommandResult:
        """Run one command and return its result; raise OSError if it cannot start."""
        ...


@dataclass(frozen=True, slots=True)
class SubprocessRunner:
    """The real runner: the only code in this module that starts a process.

    On POSIX the child gets its own session, so a terminal Ctrl-C reaches this process
    and not ffmpeg or ffprobe: the stage can finish, report its artifacts, and the run
    then stops at the next boundary with exit 130 instead of reporting a tool failure.
    """

    def run(self, argv: Sequence[str]) -> CommandResult:
        completed = subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            check=False,
            start_new_session=os.name == "posix",
        )
        return CommandResult(completed.returncode, completed.stdout or "", completed.stderr or "")


@dataclass(frozen=True, slots=True)
class AudioFile:
    """What `audio.wav` turned out to be, measured after extraction."""

    path: Path
    codec_name: str
    sample_rate_hz: int
    channels: int
    duration_ms: int


@dataclass(frozen=True, slots=True)
class IngestResult:
    """A job directory that later stages can trust, plus the values they need."""

    probe: Probe
    audio: AudioFile
    probe_path: Path


def probe_argv(source: Path) -> list[str]:
    """One ffprobe call that reports the format and every stream."""
    return [
        FFPROBE,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_streams",
        "-show_format",
        str(source),
    ]


def extract_argv(source: Path, audio_index: int, output: Path) -> list[str]:
    """One pass, the audio stream only, 16 kHz mono s16le, no filters."""
    return [
        FFMPEG,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-map",
        f"0:{audio_index}",
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        str(CHANNELS),
        "-ar",
        str(SAMPLE_RATE_HZ),
        "-c:a",
        SAMPLE_CODEC,
        "-f",
        "wav",
        str(output),
    ]


def _error_detail(stderr: str, returncode: int) -> str:
    lines = [line.strip() for line in stderr.strip().splitlines() if line.strip()]
    if not lines:
        return f"exited {returncode} without an error message"
    return " ".join(lines)[-_ERROR_DETAIL_LIMIT:]


def _call(
    runner: Runner,
    argv: Sequence[str],
    tool: str,
    subject: Path,
    error: type[IngestError],
) -> CommandResult:
    try:
        return runner.run(argv)
    except FileNotFoundError as exc:
        raise error(f"{tool} is not installed or not on PATH; it is needed for {subject}") from exc
    except OSError as exc:
        raise error(f"{tool} could not start for {subject}: {exc}") from exc


def _seconds_to_ms(value: object, field: str, source: Path) -> int | None:
    """Convert ffprobe's seconds string to whole milliseconds, or None when absent.

    ffprobe writes `start_time` and `duration` as decimal strings and uses "N/A" when
    the container does not carry the value. Round half up keeps a 0.400000 offset at
    exactly 400 ms and a negative start time (common on remuxed TS sources) intact.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ProbeError(
            f"ffprobe reported {field} as {type(value).__name__}, not a string, in {source}"
        )
    text = value.strip()
    if not text or text.upper() == "N/A":
        return None
    try:
        seconds = Decimal(text)
        return int((seconds * _MILLI).quantize(_ONE, rounding=ROUND_HALF_UP))
    except (InvalidOperation, ValueError) as exc:
        raise ProbeError(
            f"ffprobe reported {field} as {value!r}, which is not a number, in {source}"
        ) from exc


def _timestamp_to_ms(value: str, field: str, source: Path) -> int:
    """Convert ffprobe's `HH:MM:SS.nnnnnnnnn` tag timestamp to whole milliseconds.

    A Matroska DURATION tag is written as an end timestamp rather than seconds, and the
    muxer writes nine fractional digits.
    """
    parts = value.strip().split(":")
    if len(parts) != 3:
        raise ProbeError(
            f"ffprobe reported {field} as {value!r}, which is not a timestamp, in {source}"
        )
    try:
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = Decimal(parts[2])
    except (InvalidOperation, ValueError) as exc:
        raise ProbeError(
            f"ffprobe reported {field} as {value!r}, which is not a timestamp, in {source}"
        ) from exc
    if hours < 0 or not 0 <= minutes < 60 or not Decimal(0) <= seconds < Decimal(60):
        raise ProbeError(
            f"ffprobe reported {field} as {value!r}, which is not a timestamp, in {source}"
        )
    total = Decimal(hours * 3600 + minutes * 60) + seconds
    return int((total * _MILLI).quantize(_ONE, rounding=ROUND_HALF_UP))


def _token(value: object, fallback: str) -> str:
    if isinstance(value, str) and value.strip() and not any(c.isspace() for c in value.strip()):
        return value.strip()
    return fallback


def _tags_of(raw: Mapping[str, Any]) -> Mapping[str, Any]:
    """A stream's tags, or nothing when ffprobe reported no stream tags."""
    tags = raw.get("tags")
    return tags if isinstance(tags, Mapping) else {}


def _tag_text(raw: Mapping[str, Any], *keys: str) -> str | None:
    """The first of `keys` that ffprobe wrote as a stream tag, or None.

    Keys are matched without regard to case and tried in the order given: ffprobe reports
    the tag name as the muxer wrote it, and the Matroska muxer upper-cases metadata keys
    (`LANGUAGE_IETF`), so an exact-case lookup misses tags ffmpeg itself wrote.
    """
    tags = _tags_of(raw)
    lowered = [
        (key.casefold(), value)
        for key, value in tags.items()
        if isinstance(key, str) and isinstance(value, str)
    ]
    for wanted in keys:
        for key, value in lowered:
            if key == wanted.casefold() and value.strip():
                return value.strip()
    return None


def _language(raw: Mapping[str, Any]) -> str | None:
    language = _tag_text(raw, "language")
    return None if language is None else _token(language, "und")


_IETF_TAG_KEYS = ("language_ietf", "language_bcp47", "locale")


def _language_ietf(raw: Mapping[str, Any]) -> str | None:
    """The muxer's BCP 47 tag element, when ffprobe reported one.

    ffprobe writes it as one of a few tag names depending on the muxer, so each candidate
    is read, in the same case-insensitive way as every other tag. A tag carrying whitespace
    is not a language tag, so it is read as absent rather than failing the probe.
    """
    value = _tag_text(raw, *_IETF_TAG_KEYS)
    if value is None or any(character.isspace() for character in value):
        return None
    return value


def _title(raw: Mapping[str, Any]) -> str | None:
    """The track's title: free text, which is why it is not read as a code.

    An MP4 or MOV `mov_text` track's title comes back as the `name` tag, so that is the
    fallback when the container wrote no `title` tag.
    """
    return _tag_text(raw, "title", "name")


def _flag(raw: Mapping[str, Any], key: str) -> bool:
    """One ffprobe disposition flag: set when ffprobe wrote a non-zero value for it."""
    disposition = raw.get("disposition")
    if not isinstance(disposition, Mapping):
        return False
    value = disposition.get(key)
    if isinstance(value, bool):
        return value
    return isinstance(value, int) and value != 0


def _probe_payload(source: Path, runner: Runner) -> dict[str, Any]:
    result = _call(runner, probe_argv(source), FFPROBE, source, ProbeError)
    if result.returncode != 0:
        raise ProbeError(
            f"ffprobe could not read {source}: {_error_detail(result.stderr, result.returncode)}"
        )
    try:
        payload: Any = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise ProbeError(
            f"ffprobe returned output ingest cannot parse for {source}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise ProbeError(
            f"ffprobe returned {type(payload).__name__} for {source}, expected an object"
        )
    return payload


def _streams_of(payload: Mapping[str, Any], source: Path) -> list[Any]:
    streams = payload.get("streams")
    if not isinstance(streams, list):
        raise ProbeError(f"ffprobe did not describe the streams of {source}")
    return streams


def _format_of(payload: Mapping[str, Any], source: Path) -> Mapping[str, Any]:
    fmt = payload.get("format")
    if not isinstance(fmt, Mapping):
        raise ProbeError(f"ffprobe did not describe the format of {source}")
    return fmt


def _longest_stream_ms(streams: Sequence[Any], source: Path) -> int:
    durations = [
        ms
        for raw in streams
        if isinstance(raw, Mapping)
        for ms in [_seconds_to_ms(raw.get("duration"), "stream duration", source)]
        if ms is not None
    ]
    if not durations:
        raise ProbeError(f"ffprobe reported no duration for {source}")
    return max(durations)


def _parse_probe(
    payload: Mapping[str, Any],
    source: Path,
    *,
    device: str,
    model: str,
) -> Probe:
    """The container, its duration, and the whole stream table."""
    fmt = _format_of(payload, source)
    format_name = fmt.get("format_name")
    if not isinstance(format_name, str) or not format_name.strip():
        raise ProbeError(f"ffprobe did not name the container format of {source}")
    raw_streams = _streams_of(payload, source)
    duration_ms = _seconds_to_ms(fmt.get("duration"), "format.duration", source)
    if duration_ms is None:
        duration_ms = _longest_stream_ms(raw_streams, source)

    streams: list[Stream] = []
    for raw in raw_streams:
        if not isinstance(raw, Mapping):
            raise ProbeError(f"ffprobe reported a stream that is not an object in {source}")
        index = raw.get("index")
        if isinstance(index, bool) or not isinstance(index, int):
            raise ProbeError(f"ffprobe reported a stream without an integer index in {source}")
        codec_type = _token(raw.get("codec_type"), "unknown")
        codec_name = _token(raw.get("codec_name"), "unknown")
        start_ms = _seconds_to_ms(raw.get("start_time"), f"stream {index} start_time", source)
        # An image-based subtitle track is listed, and marked unusable.
        usable = codec_type != "subtitle" or codec_name in TEXT_SUBTITLE_CODECS
        streams.append(
            Stream(
                index=index,
                codec_type=codec_type,
                codec_name=codec_name,
                language=_language(raw),
                language_ietf=_language_ietf(raw),
                title=_title(raw),
                start_time_ms=start_ms or 0,
                usable=usable,
                forced=_flag(raw, "forced"),
                commentary=_flag(raw, "comment"),
                attached_pic=_flag(raw, "attached_pic"),
            )
        )

    audio_start_ms = next(
        (stream.start_time_ms for stream in streams if stream.codec_type == "audio"), 0
    )
    audio_stream = next((stream for stream in streams if stream.codec_type == "audio"), None)
    audio_duration_ms: int | None = None
    if audio_stream is not None:
        raw_audio = next(
            raw
            for raw in raw_streams
            if isinstance(raw, Mapping) and raw.get("index") == audio_stream.index
        )
        audio_duration_ms = _audio_duration_ms(raw_audio, audio_stream.start_time_ms, source)
    try:
        return Probe(
            container=format_name.strip(),
            duration_ms=duration_ms,
            format_start_time_ms=_seconds_to_ms(fmt.get("start_time"), "format.start_time", source)
            or 0,
            audio_start_time_ms=audio_start_ms,
            streams=tuple(streams),
            device=device,
            model=model,
            audio_duration_ms=audio_duration_ms,
        )
    except FieldError as exc:
        raise ProbeError(f"ffprobe described {source} in a shape ingest cannot use: {exc}") from exc


@dataclass(frozen=True, slots=True)
class MediaReading:
    """One ffprobe read: the parsed probe and the source audio's reported duration.

    `audio_duration_ms` is the duration ffprobe reported for the audio stream extraction
    will copy, which ingest compares the extracted file against; it is None when the
    source has no audio stream or ffprobe reported no stream duration.
    """

    probe: Probe
    audio_duration_ms: int | None = None


def read_media(
    source: str | Path,
    runner: Runner | None = None,
    *,
    device: str = "unknown",
    model: str = "",
) -> MediaReading:
    """Read one file once: the parsed probe and the audio duration extraction verifies.

    A caller that needs the probe before a job directory exists (the CLI's existing-target
    gate) hands this reading to ingest, so the input is probed once per run instead of once
    per consumer. `audio_duration_ms` is the audio stream's own length, the same field
    `probe.json` records, not the file's `format.duration`.
    """
    path = Path(source)
    payload = _probe_payload(path, runner or SubprocessRunner())
    probe = _parse_probe(payload, path, device=device, model=model)
    return MediaReading(probe=probe, audio_duration_ms=probe.audio_duration_ms)


def probe_media(
    source: str | Path,
    runner: Runner | None = None,
    *,
    device: str = "unknown",
    model: str = "",
) -> Probe:
    """Probe one file without writing anything.

    `duration_ms` is ffprobe's own `format.duration`, unadjusted: on a Matroska file
    with a 400 ms offset it reads 2400 ms for 2 s of audio, because Matroska stores
    the end time. Use `audio.duration_ms` when the length of the audio matters.
    """
    return read_media(source, runner, device=device, model=model).probe


def _audio_duration_ms(raw_audio: Mapping[str, Any], start_ms: int, source: Path) -> int | None:
    """The length of one audio stream, from whichever field its container reports.

    MP4, MOV and WAV carry a stream `duration` that is already a length. Matroska has no
    stream duration field: ffprobe reports the track's end timestamp as a `DURATION` tag,
    so the length is that end minus the stream's own start time. A container that reports
    neither leaves the length unknown rather than guessing from the whole-file duration,
    which a longer video stream would inflate.
    """
    index = raw_audio.get("index")
    duration_ms = _seconds_to_ms(raw_audio.get("duration"), f"stream {index} duration", source)
    if duration_ms is not None:
        return duration_ms
    tag = _tag_text(raw_audio, "DURATION")
    if tag is None:
        return None
    end_ms = _timestamp_to_ms(tag, f"stream {index} DURATION tag", source)
    if end_ms < start_ms:
        raise ProbeError(
            f"ffprobe reported stream {index} DURATION tag {tag!r} ends before its start"
            f" time {start_ms} ms in {source}"
        )
    return end_ms - start_ms


def _verify_audio(
    output: Path,
    payload: Mapping[str, Any],
    source: Path,
    expected_duration_ms: int | None,
) -> AudioFile:
    """Refuse anything ffmpeg wrote that is not 16 kHz mono s16le WAV."""
    raw_audio: Mapping[str, Any] | None = None
    for raw in _streams_of(payload, output):
        if isinstance(raw, Mapping) and raw.get("codec_type") == "audio":
            raw_audio = raw
            break
    if raw_audio is None:
        raise ExtractionError(f"ffmpeg produced {output} with no audio stream")

    codec_name = _token(raw_audio.get("codec_name"), "unknown")
    sample_fmt = raw_audio.get("sample_fmt")
    sample_rate = raw_audio.get("sample_rate")
    channels = raw_audio.get("channels")
    rate = int(sample_rate) if isinstance(sample_rate, str) and sample_rate.isdigit() else None
    channel_count = (
        channels if isinstance(channels, int) and not isinstance(channels, bool) else None
    )
    if codec_name != SAMPLE_CODEC or rate != SAMPLE_RATE_HZ or channel_count != CHANNELS:
        raise ExtractionError(
            f"ffmpeg produced {output} as {codec_name}, {rate} Hz, {channel_count} channel(s);"
            f" ingest needs {SAMPLE_CODEC}, {SAMPLE_RATE_HZ} Hz, {CHANNELS} channel"
        )
    if isinstance(sample_fmt, str) and sample_fmt != SAMPLE_FMT:
        raise ExtractionError(
            f"ffmpeg produced {output} as {sample_fmt}; ingest needs {SAMPLE_FMT}"
        )

    duration_ms = _seconds_to_ms(raw_audio.get("duration"), "stream duration", output)
    if duration_ms is None:
        duration_ms = _seconds_to_ms(
            _format_of(payload, output).get("duration"), "format.duration", output
        )
    if duration_ms is None:
        raise ExtractionError(f"ffmpeg produced {output} with no measurable duration")
    if expected_duration_ms is not None:
        difference = abs(duration_ms - expected_duration_ms)
        if difference > DURATION_TOLERANCE_MS:
            raise ExtractionError(
                f"ffmpeg produced {output} with duration {duration_ms} ms; the source audio"
                f" stream is {expected_duration_ms} ms, beyond the"
                f" {DURATION_TOLERANCE_MS} ms tolerance"
            )
    return AudioFile(
        path=output,
        codec_name=codec_name,
        sample_rate_hz=rate,
        channels=channel_count,
        duration_ms=duration_ms,
    )


def extract_audio(
    source: str | Path,
    probe: Probe,
    output: str | Path,
    *,
    expected_duration_ms: int | None = None,
    runner: Runner | None = None,
) -> AudioFile:
    """Extract the file's first audio stream to `output` and verify what landed.

    The file is written beside `output` as `<name>.part` and renamed only after it
    passes verification, so a failed run never leaves a plausible-looking `audio.wav`.
    """
    input_path = Path(source)
    output_path = Path(output)
    tool = runner or SubprocessRunner()
    audio_stream = probe.audio_stream
    if audio_stream is None:
        raise NoAudioStreamError(
            f"{input_path} has no audio stream; there is nothing to transcribe"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial = output_path.with_name(output_path.name + ".part")
    partial.unlink(missing_ok=True)
    try:
        result = _call(
            tool,
            extract_argv(input_path, audio_stream.index, partial),
            FFMPEG,
            input_path,
            ExtractionError,
        )
        if result.returncode != 0:
            raise ExtractionError(
                f"ffmpeg could not extract audio from {input_path}:"
                f" {_error_detail(result.stderr, result.returncode)}"
            )
        try:
            payload = _probe_payload(partial, tool)
        except ProbeError as exc:
            raise ExtractionError(
                f"ffmpeg produced {partial.name} but ffprobe cannot read it: {exc}"
            ) from exc
        audio_file = _verify_audio(partial, payload, input_path, expected_duration_ms)
        os.replace(partial, output_path)
    finally:
        partial.unlink(missing_ok=True)
    return replace(audio_file, path=output_path)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    partial = path.with_name(path.name + ".part")
    try:
        partial.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


def ingest(
    source: str | Path,
    job_dir: str | Path,
    *,
    device: str = "unknown",
    model: str = "",
    runner: Runner | None = None,
    reading: MediaReading | None = None,
) -> IngestResult:
    """Build a job directory: `probe.json` and `audio.wav`, in that trust order.

    Order matters. The file is probed and refused before any extraction; the audio is
    extracted and verified before `probe.json` is written, and `probe.json`
    commits the pair: if it exists, the `audio.wav` beside it passed verification.
    `device` and `model` are the recognition settings the caller recorded in
    `job.json`; ingest does not choose them.

    `reading` is an ffprobe answer the caller already paid for, for example the CLI's
    existing-target gate read. Passing it skips the second probe; its device and model
    are replaced by this call's, because the reading was taken before the transcriber
    was resolved.
    """
    input_path = Path(source)
    output_dir = Path(job_dir)
    tool = runner or SubprocessRunner()
    if not input_path.is_file():
        raise IngestError(f"input file not found: {input_path}")

    if reading is None:
        payload = _probe_payload(input_path, tool)
        probe = _parse_probe(payload, input_path, device=device, model=model)
    else:
        probe = replace(reading.probe, device=device, model=model)
    audio_stream = probe.audio_stream
    if not probe.has_audio or audio_stream is None:
        raise NoAudioStreamError(
            f"{input_path} has no audio stream; there is nothing to transcribe"
        )
    try:
        stat = input_path.stat()
        digest = _sha256_file(input_path)
    except OSError as error:
        raise IngestError(f"cannot read input file {input_path}: {error}") from error
    probe = replace(
        probe,
        source_size_bytes=stat.st_size,
        source_mtime_ns=stat.st_mtime_ns,
        source_sha256=digest,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    audio = extract_audio(
        input_path,
        probe,
        output_dir / AUDIO_FILENAME,
        expected_duration_ms=probe.audio_duration_ms,
        runner=tool,
    )
    probe_path = output_dir / PROBE_FILENAME
    _write_json_atomic(probe_path, probe.to_dict())
    return IngestResult(probe=probe, audio=audio, probe_path=probe_path)


def _sha256_file(path: Path) -> str:
    """The content digest of one file, read in bounded blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_ingested(job_dir: str | Path, *, source: str | Path | None = None) -> IngestResult | None:
    """The committed `probe.json` + `audio.wav` pair, or None when it cannot be trusted.

    `probe.json` commits the pair in ingest, so resume reads it back only after checking
    the WAV beside it is still the 16 kHz mono s16le file ingest verified: its data holds
    every frame the header declares and its duration matches the probed audio stream. It
    also checks the source file against the same identity (size, modification time and
    SHA-256) the probe record carries. A missing, truncated, re-encoded or replaced input
    answers None and the stage runs again.
    """
    directory = Path(job_dir)
    probe_path = directory / PROBE_FILENAME
    audio_path = directory / AUDIO_FILENAME
    if not probe_path.is_file() or not audio_path.is_file():
        return None
    try:
        payload: Any = json.loads(probe_path.read_text(encoding="utf-8"))
    except OSError, UnicodeDecodeError, json.JSONDecodeError:
        return None
    if not isinstance(payload, Mapping):
        return None
    try:
        probe = Probe.from_dict(payload)
    except FieldError:
        return None
    if not probe.has_audio:
        return None
    if (
        probe.source_size_bytes is None
        or probe.source_mtime_ns is None
        or probe.source_sha256 is None
    ):
        return None
    if source is not None:
        input_path = Path(source)
        try:
            stat = input_path.stat()
            digest = _sha256_file(input_path)
        except OSError:
            return None
        if (
            stat.st_size != probe.source_size_bytes
            or stat.st_mtime_ns != probe.source_mtime_ns
            or digest != probe.source_sha256
        ):
            return None
    try:
        with wave.open(str(audio_path), "rb") as stream:
            if (
                stream.getcomptype() != "NONE"
                or stream.getnchannels() != CHANNELS
                or stream.getsampwidth() != 2
                or stream.getframerate() != SAMPLE_RATE_HZ
            ):
                return None
            frames = stream.getnframes()
            rate = stream.getframerate()
            if frames <= 0:
                return None
            frame_size = stream.getsampwidth() * stream.getnchannels()
            # Reading the last declared frame is the cheapest proof the data chunk holds
            # every byte the header promises; a truncated file comes back short here.
            stream.setpos(frames - 1)
            if len(stream.readframes(1)) != frame_size:
                return None
    except OSError, EOFError, wave.Error, ValueError:
        return None
    duration_ms = round(frames * 1000 / rate)
    if probe.audio_duration_ms is None:
        # A record that names no audio length cannot bound the WAV beside it, so the
        # pair is not trusted on resume and ingest runs again instead.
        return None
    if abs(duration_ms - probe.audio_duration_ms) > DURATION_TOLERANCE_MS:
        return None
    return IngestResult(
        probe=probe,
        audio=AudioFile(
            path=audio_path,
            codec_name=SAMPLE_CODEC,
            sample_rate_hz=rate,
            channels=CHANNELS,
            duration_ms=duration_ms,
        ),
        probe_path=probe_path,
    )
