"""Ingest: probe a container, refuse silence, extract 16 kHz mono PCM.

This stage turns one local file into the pair every later stage reads: `probe.json`
(IN1.1, IN1.2, IN1.5) and `audio.wav` (IN1.4). A file that cannot be read, or that
carries no audio, fails here with a message naming the file and the tool's own error,
before any recognition is attempted (IN1.6, IN1.7).

A container often already carries the dialogue as text. When the job asks for a source
language and a usable text track is tagged for it, ingest converts that track to
`source.srt` and says so, which is the skip-recognition path: the audio is still
extracted, because the picture and the QA report need it, but nothing has to listen to
it. A track the container marks forced or commentary holds something other than the
dialogue, so it never takes that path even when its language matches. The marker is the
IETF tag element, the `language` element, then the leading language word of the track
title; a container spelling (`kor`), a plain tag (`ko`) and the English name (`Korean`)
all resolve through the language registry's table rather than being compared as text.
The candidate order, normalisation and qualifiers live in `pipeline.markers`, so this
stage and the watch skip rule read one track the same way.

ffprobe and ffmpeg run through `Runner`, so every decision this module makes is
testable without either binary on disk; `SubprocessRunner` is the only place that
starts a process. Extraction is one pass with no trimming, no loudnorm and no VAD:
any pre-ASR silence removal destroys the mapping back to the original timeline, and
the container offset recorded here is what later stages apply to every cue.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Protocol

from subsmith.languages.profiles import REGISTRY
from subsmith.pipeline.markers import MarkerLookup, read_stream_marker
from subsmith.pipeline.srt import count_cues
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
SOURCE_SRT_FILENAME = "source.srt"

_MILLI = Decimal(1000)
_ONE = Decimal(1)
_ERROR_DETAIL_LIMIT = 400


class IngestError(Exception):
    """Ingest could not produce trustworthy artifacts, and says why."""


class ProbeError(IngestError):
    """ffprobe could not read the file, or answered in a shape ingest cannot use."""


class NoAudioStreamError(IngestError):
    """IN1.7: the file carries no audio stream, so there is nothing to recognize."""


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
    """The real runner: the only code in this module that starts a process."""

    def run(self, argv: Sequence[str]) -> CommandResult:
        completed = subprocess.run(list(argv), capture_output=True, text=True, check=False)
        return CommandResult(completed.returncode, completed.stdout or "", completed.stderr or "")


@dataclass(frozen=True, slots=True)
class AudioFile:
    """What `audio.wav` turned out to be, measured after extraction (IN1.4)."""

    path: Path
    codec_name: str
    sample_rate_hz: int
    channels: int
    duration_ms: int


@dataclass(frozen=True, slots=True)
class EmbeddedSource:
    """A text track that replaces recognition for this job."""

    stream: Stream
    path: Path
    cues: int


@dataclass(frozen=True, slots=True)
class IngestResult:
    """A job directory that later stages can trust, plus the values they need."""

    probe: Probe
    audio: AudioFile
    probe_path: Path
    # The embedded track, when one matched and converted; `source_declined` then says
    # nothing. Otherwise `source` is None and the reason is recorded, never swallowed.
    source: EmbeddedSource | None = None
    source_declined: str = ""

    @property
    def skips_recognition(self) -> bool:
        """The dialogue is already text, so nothing has to listen to the audio."""
        return self.source is not None


def probe_argv(source: Path) -> list[str]:
    """IN1.1: one ffprobe call that reports the format and every stream."""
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
    """IN1.4: one pass, the audio stream only, 16 kHz mono s16le, no filters."""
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


def tagged_source_tracks(
    probe: Probe,
    source_lang: str,
    *,
    tags_for_marker: MarkerLookup | None = None,
) -> tuple[Stream, ...]:
    """Every usable text track whose marker names `source_lang`, in container order.

    A container writes free text where a language should be (`kor`, `ko`, `Korean`), so the
    marker is read by `pipeline.markers` and resolved through the language registry's own
    table, never compared as text: an ISO 639-2 code, a BCP 47 tag and an English name are
    the same language and only the table knows it. An untagged, unnamed or unrecognized
    track is not a match, because guessing is a silent skip.

    Being tagged for the language is not enough to source the job: the caller still has to
    rule out a forced or commentary track, so both the match and the refusal are visible
    to whoever reports the decline.
    """
    resolve = tags_for_marker if tags_for_marker is not None else REGISTRY.tags_for_marker
    wanted = source_lang.strip().lower()
    matches: list[Stream] = []
    for stream in probe.usable_subtitle_streams:
        if read_stream_marker(stream, tags_for_marker=resolve).resolves_to(wanted):
            matches.append(stream)
    return tuple(matches)


def source_track_rejection(
    stream: Stream,
    *,
    tags_for_marker: MarkerLookup | None = None,
) -> str:
    """Why one tagged track cannot carry the dialogue, or "" when it can.

    Two independent places refuse a track: the container's disposition flags and the
    track's own name. A disc rip or a muxer session often sets only the second, and the
    name is also where a commentary track is identified, so both are read and each refusal
    names the field it came from.
    """
    resolve = tags_for_marker if tags_for_marker is not None else REGISTRY.tags_for_marker
    marker = read_stream_marker(stream, tags_for_marker=resolve)
    reasons: list[str] = []
    if stream.forced:
        reasons.append("is forced")
    elif marker.carries("forced"):
        reasons.append(f"is forced by its {marker.label_for('forced')}")
    if stream.commentary:
        reasons.append("is commentary")
    elif marker.carries("commentary"):
        reasons.append(f"is commentary by its {marker.label_for('commentary')}")
    return ", ".join(reasons)


def select_source_track(
    probe: Probe,
    source_lang: str,
    *,
    tags_for_marker: MarkerLookup | None = None,
) -> Stream | None:
    """The first tagged text track that can carry the dialogue, or None.

    The first match wins, because the stream table is already in the container's own
    order. A forced track is skipped even when it comes first: it holds only the lines
    for foreign dialogue, so taking it would skip recognition and then write a couple of
    cues per episode. A commentary track is skipped for the same reason.
    """
    for stream in tagged_source_tracks(probe, source_lang, tags_for_marker=tags_for_marker):
        if not source_track_rejection(stream, tags_for_marker=tags_for_marker):
            return stream
    return None


def source_track_argv(source: Path, index: int, output: Path) -> list[str]:
    """Convert one embedded text track to SRT, and touch nothing else."""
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
        f"0:{index}",
        "-c:s",
        "srt",
        "-f",
        "srt",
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


def _token(value: object, fallback: str) -> str:
    if isinstance(value, str) and value.strip() and not any(c.isspace() for c in value.strip()):
        return value.strip()
    return fallback


def _tags_of(raw: Mapping[str, Any]) -> Mapping[str, str]:
    """A stream's tags with the keys folded to lowercase.

    ffprobe keeps the case the muxer wrote: measured on ffmpeg 8.1.3, `language` and
    `title` come back lowercase while the IETF element, which the Matroska muxer writes as
    a generic tag, comes back as `LANGUAGE-IETF`. Folding the key is how one lookup finds
    both.
    """
    tags = raw.get("tags")
    if not isinstance(tags, Mapping):
        return {}
    return {
        str(key).strip().lower(): value
        for key, value in tags.items()
        if isinstance(value, str) and value.strip()
    }


def _language(raw: Mapping[str, Any], element: str = "language") -> str | None:
    value = _tags_of(raw).get(element)
    if value is None:
        return None
    return _token(value, "und")


def _title(raw: Mapping[str, Any]) -> str | None:
    value = _tags_of(raw).get("title")
    return value.strip() if value is not None else None


def _flag(raw: Mapping[str, Any], name: str) -> bool:
    """One disposition flag as a bool: ffprobe writes 0 or 1, and omits the block."""
    disposition = raw.get("disposition")
    if not isinstance(disposition, Mapping):
        return False
    value = disposition.get(name)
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
    """IN1.1 and IN1.2: the container, its duration, and the whole stream table."""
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
        # IN1.2: an image-based subtitle track is listed, and marked unusable.
        usable = codec_type != "subtitle" or codec_name in TEXT_SUBTITLE_CODECS
        streams.append(
            Stream(
                index=index,
                codec_type=codec_type,
                codec_name=codec_name,
                language=_language(raw, "language"),
                language_ietf=_language(raw, "language-ietf"),
                title=_title(raw),
                start_time_ms=start_ms or 0,
                usable=usable,
                forced=_flag(raw, "forced"),
                commentary=_flag(raw, "comment"),
            )
        )

    audio_start_ms = next(
        (stream.start_time_ms for stream in streams if stream.codec_type == "audio"), 0
    )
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
        )
    except FieldError as exc:
        raise ProbeError(f"ffprobe described {source} in a shape ingest cannot use: {exc}") from exc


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
    path = Path(source)
    return _parse_probe(
        _probe_payload(path, runner or SubprocessRunner()), path, device=device, model=model
    )


def _stream_duration_ms(payload: Mapping[str, Any], index: int, source: Path) -> int | None:
    for raw in _streams_of(payload, source):
        if isinstance(raw, Mapping) and raw.get("index") == index:
            return _seconds_to_ms(raw.get("duration"), f"stream {index} duration", source)
    return None


def _verify_audio(
    output: Path,
    payload: Mapping[str, Any],
    source: Path,
    expected_duration_ms: int | None,
) -> AudioFile:
    """IN1.4: refuse anything ffmpeg wrote that is not 16 kHz mono s16le WAV."""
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


def _excluded_tracks(
    tracks: Sequence[Stream],
    *,
    tags_for_marker: MarkerLookup | None = None,
) -> str:
    """Name each tagged track and the evidence that keeps it out, e.g. `stream 2 is forced`."""
    return "; ".join(
        f"stream {track.index} {source_track_rejection(track, tags_for_marker=tags_for_marker)}"
        for track in tracks
    )


def _embedded_source(
    input_path: Path,
    probe: Probe,
    output_dir: Path,
    *,
    source_lang: str | None,
    tags_for_marker: MarkerLookup | None,
    runner: Runner,
) -> tuple[EmbeddedSource | None, str]:
    """Try the embedded text track, and say why when it is not used.

    Declining is not a failure. A track that ffmpeg cannot convert, or that converts to
    no cue at all, leaves the job on the recognition path with the reason recorded, which
    is the outcome the user wanted (subtitles) rather than a job that dies over a bad
    track. Only a missing ffmpeg or an unreadable file raises, and the audio extraction
    before this has already proved both are fine.

    The destination is cleared before anything else: the job directory can be reused, and
    `source.srt` exists only when *this* run converted a track. Leaving an earlier run's
    file behind would make the file exist on a declined run, so "the file exists" would
    stop proving the skip path was taken.
    """
    destination = output_dir / SOURCE_SRT_FILENAME
    destination.unlink(missing_ok=True)
    if source_lang is None:
        return None, ""
    track = select_source_track(probe, source_lang, tags_for_marker=tags_for_marker)
    if track is None:
        tagged = tagged_source_tracks(probe, source_lang, tags_for_marker=tags_for_marker)
        if not tagged:
            return None, f"no usable subtitle track is tagged for {source_lang} in {input_path}"
        return None, (
            f"the subtitle tracks tagged for {source_lang} in {input_path} cannot carry the"
            f" dialogue: {_excluded_tracks(tagged, tags_for_marker=tags_for_marker)}"
        )

    partial = destination.with_name(destination.name + ".part")
    partial.unlink(missing_ok=True)
    try:
        result = _call(
            runner,
            source_track_argv(input_path, track.index, partial),
            FFMPEG,
            input_path,
            ExtractionError,
        )
        if result.returncode != 0:
            return None, (
                f"ffmpeg could not convert subtitle stream {track.index} of {input_path}:"
                f" {_error_detail(result.stderr, result.returncode)}"
            )
        cues = count_cues(partial.read_text(encoding="utf-8", errors="replace"))
        if cues == 0:
            return None, (
                f"subtitle stream {track.index} of {input_path} converted to no cue,"
                " so it cannot carry the dialogue"
            )
        os.replace(partial, destination)
    finally:
        partial.unlink(missing_ok=True)
    return EmbeddedSource(stream=track, path=destination, cues=cues), ""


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
    source_lang: str | None = None,
    tags_for_marker: MarkerLookup | None = None,
) -> IngestResult:
    """Build a job directory: `probe.json` and `audio.wav`, in that trust order.

    Order matters. The file is probed and refused before any extraction (IN1.7), the
    audio is extracted and verified before `probe.json` is written, and `probe.json`
    commits the pair: if it exists, the `audio.wav` beside it passed verification.
    `device` and `model` are the recognition settings the caller recorded in
    `job.json`; ingest does not choose them.

    `source_lang` is what the job asked to subtitle. Giving it lets an embedded track
    replace recognition: the matching track is converted to `source.srt` and
    named in the result. Without it nothing is converted, so a caller that only wants the
    audio pays for nothing extra.
    """
    input_path = Path(source)
    output_dir = Path(job_dir)
    tool = runner or SubprocessRunner()
    if not input_path.is_file():
        raise IngestError(f"input file not found: {input_path}")

    payload = _probe_payload(input_path, tool)
    probe = _parse_probe(payload, input_path, device=device, model=model)
    if not probe.has_audio or probe.audio_stream is None:
        raise NoAudioStreamError(
            f"{input_path} has no audio stream; there is nothing to transcribe"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    audio = extract_audio(
        input_path,
        probe,
        output_dir / AUDIO_FILENAME,
        expected_duration_ms=_stream_duration_ms(payload, probe.audio_stream.index, input_path),
        runner=tool,
    )
    embedded, declined = _embedded_source(
        input_path,
        probe,
        output_dir,
        source_lang=source_lang,
        tags_for_marker=tags_for_marker,
        runner=tool,
    )
    probe_path = output_dir / PROBE_FILENAME
    _write_json_atomic(probe_path, probe.to_dict())
    return IngestResult(
        probe=probe,
        audio=audio,
        probe_path=probe_path,
        source=embedded,
        source_declined=declined,
    )
