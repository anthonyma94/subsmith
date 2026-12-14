"""Ingest: probe offsets, refuse files without audio, extract 16 kHz mono PCM.

Each test is named after the behaviour it protects: the container, its duration and
both start offsets; subtitle tracks with codec and language; a matching embedded track
becoming `source.srt` in place of recognition; a track whose own name says forced or
commentary refused even when the container's flags are clear; a track whose only marker
is its title still used; the shape and length of `audio.wav`; the recorded offset
reaching the written cues; a readable error naming the file and the ffprobe failure; a
file with no audio refused before extraction.

Unit tests drive a fake runner built from ffprobe-shaped JSON. The integration tests
generate media at run time with `ffmpeg -f lavfi`; no binary media is committed.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from subsmith.languages.profiles import REGISTRY
from subsmith.languages.tags import Tag
from subsmith.pipeline.ingest import (
    SAMPLE_CODEC,
    CommandResult,
    ExtractionError,
    IngestError,
    NoAudioStreamError,
    ProbeError,
    ingest,
    probe_media,
)
from subsmith.pipeline.srt import write_srt
from subsmith.pipeline.types import Cue

FFMPEG_PREFIX = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]


# --- ffprobe-shaped payloads -----------------------------------------------------------


def stream(
    index: int,
    codec_type: str,
    codec_name: str,
    *,
    start: str | None = "0.000000",
    duration: str | None = None,
    language: str | None = None,
    title: str | None = None,
    tags: dict[str, str] | None = None,
    disposition: dict[str, int] | None = None,
) -> dict[str, Any]:
    raw: dict[str, Any] = {"index": index, "codec_type": codec_type, "codec_name": codec_name}
    if start is not None:
        raw["start_time"] = start
    if duration is not None:
        raw["duration"] = duration
    merged = dict(tags or {})
    if language is not None:
        merged["language"] = language
    if title is not None:
        merged["title"] = title
    if merged:
        raw["tags"] = merged
    if disposition is not None:
        raw["disposition"] = disposition
    return raw


def payload(
    *,
    streams: list[dict[str, Any]],
    format_start: str | None = "0.400000",
    duration: str | None = "2.400000",
    format_name: str = "matroska,webm",
) -> dict[str, Any]:
    fmt: dict[str, Any] = {"format_name": format_name}
    if format_start is not None:
        fmt["start_time"] = format_start
    if duration is not None:
        fmt["duration"] = duration
    return {"streams": streams, "format": fmt}


def audio_video_payload(*, audio_start: str | None = "0.400000") -> dict[str, Any]:
    return payload(
        streams=[
            stream(0, "video", "h264", start="0.400000"),
            stream(1, "audio", "aac", start=audio_start, duration="2.000000"),
        ]
    )


def wav_payload(
    *,
    duration: str = "2.000000",
    sample_rate: str = "16000",
    channels: int = 1,
    codec_name: str = SAMPLE_CODEC,
    sample_fmt: str = "s16",
) -> dict[str, Any]:
    return {
        "streams": [
            {
                "index": 0,
                "codec_type": "audio",
                "codec_name": codec_name,
                "sample_rate": sample_rate,
                "channels": channels,
                "sample_fmt": sample_fmt,
                "duration": duration,
            }
        ],
        "format": {"format_name": "wav", "duration": duration},
    }


def ok(raw: dict[str, Any]) -> CommandResult:
    return CommandResult(returncode=0, stdout=json.dumps(raw), stderr="")


def write_output(argv: Sequence[str]) -> None:
    Path(argv[-1]).write_bytes(b"RIFF")


class FakeRunner:
    """A runner that returns queued results and records every argv it was given."""

    def __init__(
        self,
        *results: CommandResult | BaseException,
        on_ffmpeg: Callable[[Sequence[str]], None] | None = write_output,
    ) -> None:
        self.calls: list[list[str]] = []
        self._results = list(results)
        self._on_ffmpeg = on_ffmpeg

    def run(self, argv: Sequence[str]) -> CommandResult:
        self.calls.append(list(argv))
        if self._on_ffmpeg is not None and argv[0] == "ffmpeg":
            self._on_ffmpeg(argv)
        result = self._results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


def value_after(argv: Sequence[str], flag: str) -> str:
    index = list(argv).index(flag)
    return argv[index + 1]


def prober(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "input.mkv"
    source.write_bytes(b"not really media")
    return source, tmp_path / "job"


# --- IN1.1 and IN1.5: offsets and stream table -----------------------------------------


def test_probe_records_format_and_audio_offsets(tmp_path: Path) -> None:
    runner = FakeRunner(ok(audio_video_payload()))
    source, _ = prober(tmp_path)
    probe = probe_media(source, runner)

    assert probe.container == "matroska,webm"
    assert probe.duration_ms == 2400
    assert probe.format_start_time_ms == 400
    assert probe.audio_start_time_ms == 400


@pytest.mark.parametrize(
    ("audio_start", "expected_ms"),
    [("-0.023220", -23), ("N/A", 0), (None, 0)],
)
def test_probe_converts_an_audio_start_time_to_whole_milliseconds(
    tmp_path: Path, audio_start: str | None, expected_ms: int
) -> None:
    raw = payload(
        streams=[
            stream(0, "video", "h264"),
            stream(1, "audio", "aac", start=audio_start),
        ]
    )
    runner = FakeRunner(ok(raw))
    source, _ = prober(tmp_path)
    probe = probe_media(source, runner)

    assert probe.audio_start_time_ms == expected_ms
    assert probe.format_start_time_ms == 400


def test_probe_falls_back_to_the_audio_stream_duration(tmp_path: Path) -> None:
    raw = payload(
        streams=[stream(0, "audio", "aac", duration="2.000000")],
        format_start=None,
        duration=None,
    )
    runner = FakeRunner(ok(raw))
    source, _ = prober(tmp_path)
    probe = probe_media(source, runner)

    assert probe.duration_ms == 2000
    assert probe.format_start_time_ms == 0


# --- IN1.2: subtitle tracks -------------------------------------------------------------


@pytest.mark.parametrize(
    ("streams", "expected"),
    [
        (
            [
                stream(1, "audio", "aac"),
                stream(2, "subtitle", "subrip", language="kor"),
                stream(3, "subtitle", "ass", language="eng"),
            ],
            [(2, "subrip", "kor"), (3, "ass", "eng")],
        ),
        (
            [stream(1, "audio", "aac"), stream(2, "subtitle", "subrip")],
            [(2, "subrip", None)],
        ),
    ],
)
def test_probe_lists_subtitle_tracks_with_codec_and_language(
    tmp_path: Path, streams: list[dict[str, Any]], expected: list[tuple[int, str, str | None]]
) -> None:
    runner = FakeRunner(ok(payload(streams=streams)))
    source, _ = prober(tmp_path)
    probe = probe_media(source, runner)

    assert [(s.index, s.codec_name, s.language) for s in probe.subtitle_streams] == expected
    assert all(s.usable for s in probe.subtitle_streams)


def test_probe_marks_image_subtitle_tracks_unusable(tmp_path: Path) -> None:
    raw = payload(
        streams=[
            stream(1, "audio", "aac"),
            stream(2, "subtitle", "subrip", language="kor"),
            stream(3, "subtitle", "hdmv_pgs_subtitle", language="eng"),
            stream(4, "subtitle", "dvd_subtitle", language="eng"),
        ]
    )
    runner = FakeRunner(ok(raw))
    source, _ = prober(tmp_path)
    probe = probe_media(source, runner)

    unusable = [s for s in probe.subtitle_streams if not s.usable]
    assert [(s.index, s.codec_name) for s in unusable] == [
        (3, "hdmv_pgs_subtitle"),
        (4, "dvd_subtitle"),
    ]
    assert [s.index for s in probe.usable_subtitle_streams] == [2]


# --- an embedded source track ---------------------------------------------------------

KOREAN_SUBTITLES = (
    "1\n00:00:00,500 --> 00:00:01,200\n안녕하세요\n\n2\n00:00:01,400 --> 00:00:02,100\n반갑습니다\n"
)


def write_media_or_subtitles(argv: Sequence[str]) -> None:
    """The fake ffmpeg: real bytes for audio, a real SRT for a subtitle conversion."""
    output = Path(argv[-1])
    if "-c:s" in argv:
        output.write_text(KOREAN_SUBTITLES, encoding="utf-8")
    else:
        output.write_bytes(b"RIFF")


def write_nothing_usable(argv: Sequence[str]) -> None:
    """A subtitle conversion that produced an empty file, which ffmpeg does too."""
    output = Path(argv[-1])
    if "-c:s" in argv:
        output.write_text("", encoding="utf-8")
    else:
        output.write_bytes(b"RIFF")


def subtitled_payload(
    *,
    codec_name: str = "subrip",
    language: str = "kor",
    disposition: dict[str, int] | None = None,
) -> dict[str, Any]:
    return payload(
        streams=[
            stream(0, "video", "h264"),
            stream(1, "audio", "aac", duration="2.000000"),
            stream(2, "subtitle", codec_name, language=language, disposition=disposition),
        ]
    )


def test_a_matching_text_track_is_extracted_as_source_srt(tmp_path: Path) -> None:
    alias = REGISTRY.profiles[Tag("ko")].codes.aliases[0]
    source, job_dir = prober(tmp_path)
    runner = FakeRunner(
        ok(subtitled_payload(language=alias)),
        ok(wav_payload()),
        ok(wav_payload()),
        ok({}),
        on_ffmpeg=write_media_or_subtitles,
    )

    result = ingest(source, job_dir, source_lang="ko", runner=runner)

    assert result.skips_recognition
    assert result.source is not None
    assert result.source.stream.index == 2
    assert result.source.path == job_dir / "source.srt"
    assert result.source.cues == 2
    assert result.source.path.read_text(encoding="utf-8") == KOREAN_SUBTITLES
    conversion = next(call for call in runner.calls if "-c:s" in call)
    assert conversion[0] == "ffmpeg"
    assert value_after(conversion, "-map") == "0:2"
    assert value_after(conversion, "-c:s") == "srt"


@pytest.mark.parametrize(
    ("codec_name", "language"),
    [("subrip", "eng"), ("hdmv_pgs_subtitle", "kor")],
    ids=["another-language", "image-track"],
)
def test_a_track_that_cannot_source_the_job_is_declined(
    tmp_path: Path, codec_name: str, language: str
) -> None:
    source, job_dir = prober(tmp_path)
    runner = FakeRunner(
        ok(subtitled_payload(codec_name=codec_name, language=language)),
        ok(wav_payload()),
        ok(wav_payload()),
        on_ffmpeg=write_media_or_subtitles,
    )

    result = ingest(source, job_dir, source_lang="ko", runner=runner)

    assert not result.skips_recognition
    assert result.source is None
    assert not (job_dir / "source.srt").exists()
    assert "ko" in result.source_declined


@pytest.mark.parametrize(
    ("disposition", "expected"),
    [({"forced": 1}, "forced"), ({"comment": 1}, "commentary")],
    ids=["forced", "commentary"],
)
def test_a_forced_or_commentary_track_is_declined(
    tmp_path: Path, disposition: dict[str, int], expected: str
) -> None:
    """ffprobe's own flags say the track is not the dialogue, whatever its language tag.

    A forced track carries only the lines for foreign dialogue and a commentary track
    carries people talking about the film; accepting either would skip recognition and
    then subtitle a handful of lines instead of the episode.
    """
    source, job_dir = prober(tmp_path)
    runner = FakeRunner(
        ok(subtitled_payload(disposition=disposition)),
        ok(wav_payload()),
        ok(wav_payload()),
        on_ffmpeg=write_media_or_subtitles,
    )

    result = ingest(source, job_dir, source_lang="ko", runner=runner)

    assert not result.skips_recognition
    assert result.source is None
    assert not (job_dir / "source.srt").exists()
    assert expected in result.source_declined
    assert not any("-c:s" in call for call in runner.calls)


def test_probe_records_forced_and_commentary_tracks(tmp_path: Path) -> None:
    raw = payload(
        streams=[
            stream(1, "audio", "aac"),
            stream(2, "subtitle", "subrip", language="kor", disposition={"forced": 1}),
            stream(3, "subtitle", "subrip", language="kor", disposition={"comment": 1}),
            stream(
                4,
                "subtitle",
                "subrip",
                language="kor",
                disposition={"default": 0, "forced": 0},
            ),
            stream(5, "subtitle", "subrip", language="kor"),
        ]
    )
    runner = FakeRunner(ok(raw))
    source, _ = prober(tmp_path)
    probe = probe_media(source, runner)

    flags = [(s.index, s.forced, s.commentary) for s in probe.subtitle_streams]
    assert flags == [
        (2, True, False),
        (3, False, True),
        (4, False, False),
        (5, False, False),
    ]


def test_probe_records_a_track_title_and_its_ietf_element(tmp_path: Path) -> None:
    """The probe layer keeps the two marker fields the selector reads.

    ffprobe folds a muxer's generic tag to uppercase (`LANGUAGE-IETF`), which the parser
    has to read case-insensitively; measured on ffmpeg and ffprobe 8.1.3.
    """
    raw = payload(
        streams=[
            stream(1, "audio", "aac"),
            stream(2, "subtitle", "subrip", language="kor", title="Korean (Forced)"),
            stream(3, "subtitle", "subrip", tags={"LANGUAGE-IETF": "ko"}),
        ]
    )
    runner = FakeRunner(ok(raw))
    source, _ = prober(tmp_path)
    probe = probe_media(source, runner)

    assert [(s.index, s.title, s.language_ietf) for s in probe.subtitle_streams] == [
        (2, "Korean (Forced)", None),
        (3, None, "ko"),
    ]


def test_a_track_titled_forced_is_declined(tmp_path: Path) -> None:
    """A track name that says forced refuses the track even with both flags clear.

    Disc rips and muxer sessions set the track name without the disposition flag, so the
    selector reads both; the decline names the stream and the title it read.
    """
    source, job_dir = prober(tmp_path)
    raw = payload(
        streams=[
            stream(0, "video", "h264"),
            stream(1, "audio", "aac", duration="2.000000"),
            stream(
                2,
                "subtitle",
                "subrip",
                language="kor",
                title="Korean (Forced)",
                disposition={"forced": 0, "comment": 0},
            ),
        ]
    )
    runner = FakeRunner(
        ok(raw),
        ok(wav_payload()),
        ok(wav_payload()),
        on_ffmpeg=write_media_or_subtitles,
    )

    result = ingest(source, job_dir, source_lang="ko", runner=runner)

    assert not result.skips_recognition
    assert result.source is None
    assert not (job_dir / "source.srt").exists()
    assert not any("-c:s" in call for call in runner.calls)
    assert "stream 2" in result.source_declined
    assert "Korean (Forced)" in result.source_declined


def test_a_track_titled_commentary_is_declined(tmp_path: Path) -> None:
    """A title that says commentary carries people talking about the film, not the dialogue."""
    source, job_dir = prober(tmp_path)
    raw = payload(
        streams=[
            stream(0, "video", "h264"),
            stream(1, "audio", "aac", duration="2.000000"),
            stream(
                2,
                "subtitle",
                "subrip",
                language="kor",
                title="Korean Commentary",
                disposition={"forced": 0, "comment": 0},
            ),
        ]
    )
    runner = FakeRunner(
        ok(raw),
        ok(wav_payload()),
        ok(wav_payload()),
        on_ffmpeg=write_media_or_subtitles,
    )

    result = ingest(source, job_dir, source_lang="ko", runner=runner)

    assert not result.skips_recognition
    assert result.source is None
    assert not (job_dir / "source.srt").exists()
    assert not any("-c:s" in call for call in runner.calls)
    assert "stream 2" in result.source_declined
    assert "Korean Commentary" in result.source_declined


@pytest.mark.parametrize("language", [None, "und"], ids=["absent", "und"])
def test_a_title_only_marker_resolves_the_requested_language(
    tmp_path: Path, language: str | None
) -> None:
    """A track whose only language marker is its title still takes the skip path."""
    source, job_dir = prober(tmp_path)
    raw = payload(
        streams=[
            stream(0, "video", "h264"),
            stream(1, "audio", "aac", duration="2.000000"),
            stream(2, "subtitle", "subrip", language=language, title="Korean"),
        ]
    )
    runner = FakeRunner(
        ok(raw),
        ok(wav_payload()),
        ok(wav_payload()),
        ok({}),
        on_ffmpeg=write_media_or_subtitles,
    )

    result = ingest(source, job_dir, source_lang="ko", runner=runner)

    assert result.skips_recognition
    assert result.source is not None
    assert result.source.stream.index == 2
    conversion = next(call for call in runner.calls if "-c:s" in call)
    assert value_after(conversion, "-map") == "0:2"


def test_the_ietf_tag_element_outranks_the_language_element(tmp_path: Path) -> None:
    """ffprobe writes the IETF element as an uppercased tag; it wins over `language`.

    Measured with ffmpeg and ffprobe 8.1.3: muxing `language=eng` beside
    `language-ietf=ko` reports tags `{'language': 'eng', 'LANGUAGE-IETF': 'ko'}`.
    """
    source, job_dir = prober(tmp_path)
    raw = payload(
        streams=[
            stream(0, "video", "h264"),
            stream(1, "audio", "aac", duration="2.000000"),
            stream(2, "subtitle", "subrip", tags={"language": "eng", "LANGUAGE-IETF": "ko"}),
        ]
    )
    runner = FakeRunner(
        ok(raw),
        ok(wav_payload()),
        ok(wav_payload()),
        ok({}),
        on_ffmpeg=write_media_or_subtitles,
    )

    result = ingest(source, job_dir, source_lang="ko", runner=runner)

    assert result.skips_recognition
    assert result.source is not None
    assert result.source.stream.index == 2


def test_a_full_track_after_a_forced_one_is_used(tmp_path: Path) -> None:
    source, job_dir = prober(tmp_path)
    raw = payload(
        streams=[
            stream(0, "video", "h264"),
            stream(1, "audio", "aac", duration="2.000000"),
            stream(2, "subtitle", "subrip", language="kor", disposition={"forced": 1}),
            stream(3, "subtitle", "subrip", language="kor"),
        ]
    )
    runner = FakeRunner(
        ok(raw),
        ok(wav_payload()),
        ok(wav_payload()),
        ok({}),
        on_ffmpeg=write_media_or_subtitles,
    )

    result = ingest(source, job_dir, source_lang="ko", runner=runner)

    assert result.skips_recognition
    assert result.source is not None
    assert result.source.stream.index == 3
    conversion = next(call for call in runner.calls if "-c:s" in call)
    assert value_after(conversion, "-map") == "0:3"


def test_a_track_that_converted_to_no_cue_falls_back_to_recognition(tmp_path: Path) -> None:
    source, job_dir = prober(tmp_path)
    runner = FakeRunner(
        ok(subtitled_payload()),
        ok(wav_payload()),
        ok(wav_payload()),
        ok({}),
        on_ffmpeg=write_nothing_usable,
    )

    result = ingest(source, job_dir, source_lang="ko", runner=runner)

    assert not result.skips_recognition
    assert result.source is None
    assert not (job_dir / "source.srt").exists()
    assert "no cue" in result.source_declined


def test_a_later_run_that_declines_removes_the_earlier_source_srt(tmp_path: Path) -> None:
    """The skip decision belongs to this run, so a reused job directory cannot keep the
    file the last run converted."""
    alias = REGISTRY.profiles[Tag("ko")].codes.aliases[0]
    source, job_dir = prober(tmp_path)
    converted = FakeRunner(
        ok(subtitled_payload(language=alias)),
        ok(wav_payload()),
        ok(wav_payload()),
        ok({}),
        on_ffmpeg=write_media_or_subtitles,
    )
    declined = FakeRunner(
        ok(subtitled_payload(language="eng")),
        ok(wav_payload()),
        ok(wav_payload()),
        on_ffmpeg=write_media_or_subtitles,
    )
    ingest(source, job_dir, source_lang="ko", runner=converted)
    assert (job_dir / "source.srt").exists()

    result = ingest(source, job_dir, source_lang="ja", runner=declined)

    assert not result.skips_recognition
    assert result.source is None
    assert "ja" in result.source_declined
    assert not (job_dir / "source.srt").exists()


# --- the recorded offset reaches every written cue -------------------------------------


def test_the_offset_recorded_in_probe_json_shifts_every_written_cue(tmp_path: Path) -> None:
    source, job_dir = prober(tmp_path)
    runner = FakeRunner(ok(audio_video_payload()), ok(wav_payload()), ok(wav_payload()))
    ingest(source, job_dir, runner=runner)
    recorded = json.loads((job_dir / "probe.json").read_text(encoding="utf-8"))[
        "audio_start_time_ms"
    ]
    cues = (
        Cue(id=1, start_ms=100, end_ms=900, lines=("첫 번째",)),
        Cue(id=2, start_ms=1_000, end_ms=1_800, lines=("두 번째",)),
    )

    written = write_srt(cues, job_dir / "out.srt", offset_ms=recorded)
    text = written.read_text(encoding="utf-8")

    assert recorded == 400
    assert "00:00:00,500 --> 00:00:01,300" in text
    assert "00:00:01,400 --> 00:00:02,200" in text


# --- IN1.6 and IN1.7: refusals ----------------------------------------------------------


def test_a_file_with_no_audio_stream_is_refused_before_extraction(tmp_path: Path) -> None:
    raw = payload(streams=[stream(0, "video", "h264"), stream(1, "subtitle", "subrip")])
    runner = FakeRunner(ok(raw))
    source, job_dir = prober(tmp_path)

    with pytest.raises(NoAudioStreamError) as caught:
        ingest(source, job_dir, runner=runner)

    assert source.name in str(caught.value)
    assert not (job_dir / "audio.wav").exists()
    assert not (job_dir / "probe.json").exists()


@pytest.mark.parametrize(
    ("runner", "source_present", "expected_error", "fragments"),
    [
        pytest.param(
            FakeRunner(CommandResult(1, "", "moov atom not found\nInvalid data found")),
            True,
            ProbeError,
            ("moov atom not found",),
            id="ffprobe-cannot-read",
        ),
        pytest.param(
            FakeRunner(FileNotFoundError("ffprobe")),
            True,
            IngestError,
            ("ffprobe",),
            id="ffprobe-not-installed",
        ),
        pytest.param(
            FakeRunner(CommandResult(0, "{not json", "")),
            True,
            ProbeError,
            (),
            id="ffprobe-output-unparseable",
        ),
        pytest.param(FakeRunner(), False, IngestError, (), id="input-missing"),
    ],
)
def test_an_unusable_input_is_refused_naming_the_file(
    tmp_path: Path,
    runner: FakeRunner,
    source_present: bool,
    expected_error: type[IngestError],
    fragments: tuple[str, ...],
) -> None:
    source, job_dir = prober(tmp_path)
    if not source_present:
        source.unlink()

    with pytest.raises(expected_error) as caught:
        ingest(source, job_dir, runner=runner)

    message = str(caught.value)
    assert source.name in message
    for fragment in fragments:
        assert fragment in message


# --- IN1.4: the extraction command and its verification --------------------------------


def test_extraction_takes_the_first_audio_stream_and_trims_nothing(tmp_path: Path) -> None:
    raw = payload(
        streams=[stream(0, "video", "h264"), stream(1, "audio", "aac"), stream(2, "audio", "ac3")]
    )
    runner = FakeRunner(ok(raw), ok(wav_payload()), ok(wav_payload()))
    source, job_dir = prober(tmp_path)

    ingest(source, job_dir, runner=runner)

    ffmpeg = next(call for call in runner.calls if call[0] == "ffmpeg")
    assert value_after(ffmpeg, "-map") == "0:1"
    joined = " ".join(ffmpeg)
    for forbidden in ("-af", "-filter", "loudnorm", "silenceremove", " -ss ", " -t ", " -to "):
        assert forbidden not in f" {joined} "


def test_successful_ingest_writes_audio_and_probe_json(tmp_path: Path) -> None:
    raw = audio_video_payload()
    runner = FakeRunner(ok(raw), ok(wav_payload()), ok(wav_payload()))
    source, job_dir = prober(tmp_path)

    result = ingest(source, job_dir, runner=runner)

    assert result.audio.path == job_dir / "audio.wav"
    assert result.audio.sample_rate_hz == 16000
    assert result.audio.channels == 1
    assert result.audio.codec_name == SAMPLE_CODEC
    assert result.audio.duration_ms == 2000
    assert result.probe_path == job_dir / "probe.json"
    assert (job_dir / "audio.wav").read_bytes() == b"RIFF"
    stored = json.loads((job_dir / "probe.json").read_text(encoding="utf-8"))
    assert stored["container"] == "matroska,webm"
    assert stored["duration_ms"] == 2400
    assert stored["audio_start_time_ms"] == 400
    assert stored["format_start_time_ms"] == 400
    assert not list(job_dir.glob("*.part"))


def test_a_failed_extraction_leaves_no_audio_and_no_probe(tmp_path: Path) -> None:
    runner = FakeRunner(
        ok(audio_video_payload()),
        CommandResult(1, "", "Invalid data found when processing input"),
    )
    source, job_dir = prober(tmp_path)

    with pytest.raises(ExtractionError) as caught:
        ingest(source, job_dir, runner=runner)

    assert source.name in str(caught.value)
    assert "Invalid data found" in str(caught.value)
    assert not (job_dir / "audio.wav").exists()
    assert not (job_dir / "probe.json").exists()
    assert not list(job_dir.glob("*.part"))


@pytest.mark.parametrize(
    ("measured", "fragments"),
    [
        (wav_payload(sample_rate="44100", channels=2), ("44100", "16000")),
        (wav_payload(duration="1.000000"), ("1000", "2000")),
    ],
)
def test_extraction_output_that_does_not_match_the_source_is_refused(
    tmp_path: Path, measured: dict[str, Any], fragments: tuple[str, ...]
) -> None:
    runner = FakeRunner(ok(audio_video_payload()), ok(wav_payload()), ok(measured))
    source, job_dir = prober(tmp_path)

    with pytest.raises(ExtractionError) as caught:
        ingest(source, job_dir, runner=runner)

    for fragment in fragments:
        assert fragment in str(caught.value)
    assert not (job_dir / "audio.wav").exists()
    assert not list(job_dir.glob("*.part"))


# --- Integration: media generated at run time ------------------------------------------


def run_ffmpeg(*args: str) -> None:
    argv = [*FFMPEG_PREFIX, *args]
    result = subprocess.run(argv, capture_output=True, text=True, check=False)
    assert result.returncode == 0, f"fixture generation failed: {result.stderr}"


def probe_json(path: Path) -> dict[str, Any]:
    argv = ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format"]
    result = subprocess.run([*argv, str(path)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    data: dict[str, Any] = json.loads(result.stdout)
    return data


@pytest.fixture(scope="session")
def offset_media(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Two seconds of tone whose audio and format both start at exactly 400 ms."""
    directory = tmp_path_factory.mktemp("offset-media")
    path = directory / "offset.mkv"
    run_ffmpeg(
        "-itsoffset",
        "0.4",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=2",
        "-c:a",
        "pcm_s16le",
        str(path),
    )
    return path


@pytest.fixture(scope="session")
def tone_media(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Two seconds of AAC tone, a container that reports the audio stream duration."""
    directory = tmp_path_factory.mktemp("tone-media")
    path = directory / "tone.mp4"
    run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=2",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        str(path),
    )
    return path


@pytest.fixture(scope="session")
def subtitled_media(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("subtitled-media")
    srt = directory / "subs.srt"
    srt.write_text("1\n00:00:00,100 --> 00:00:01,000\nhello\n\n", encoding="utf-8")
    path = directory / "subtitled.mkv"
    run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=2",
        "-i",
        str(srt),
        "-map",
        "0:a",
        "-map",
        "1:0",
        "-c:a",
        "pcm_s16le",
        "-c:s",
        "srt",
        "-metadata:s:s:0",
        "language=kor",
        str(path),
    )
    return path


@pytest.mark.slow
def test_a_real_400_ms_fixture_is_recorded_in_probe_json(
    offset_media: Path, tmp_path: Path
) -> None:
    job_dir = tmp_path / "job"

    result = ingest(offset_media, job_dir)

    assert result.probe.container == "matroska,webm"
    assert result.probe.format_start_time_ms == 400
    assert result.probe.audio_start_time_ms == 400
    stored = json.loads((job_dir / "probe.json").read_text(encoding="utf-8"))
    assert stored["format_start_time_ms"] == 400
    assert stored["audio_start_time_ms"] == 400


@pytest.mark.slow
def test_a_real_extraction_is_16k_mono_s16le_and_untrimmed(
    offset_media: Path, tmp_path: Path
) -> None:
    job_dir = tmp_path / "job"

    result = ingest(offset_media, job_dir)

    wav = probe_json(job_dir / "audio.wav")
    stream = wav["streams"][0]
    assert stream["codec_name"] == "pcm_s16le"
    assert stream["sample_fmt"] == "s16"
    assert int(stream["sample_rate"]) == 16000
    assert int(stream["channels"]) == 1
    # Two seconds of source audio, not the 2.4 s container span: nothing trimmed,
    # no leading silence added for the offset.
    assert abs(result.audio.duration_ms - 2000) <= 50
    assert abs(float(wav["format"]["duration"]) * 1000 - 2000) <= 50


@pytest.mark.slow
def test_a_real_mp4_matches_its_audio_stream_duration(tone_media: Path, tmp_path: Path) -> None:
    job_dir = tmp_path / "job"

    result = ingest(tone_media, job_dir)

    source = probe_json(tone_media)
    source_audio = next(s for s in source["streams"] if s["codec_type"] == "audio")
    source_ms = round(float(source_audio["duration"]) * 1000)
    assert source_ms > 0
    assert abs(result.audio.duration_ms - source_ms) <= 50


@pytest.mark.slow
def test_a_real_mkv_lists_its_text_subtitle_track(subtitled_media: Path, tmp_path: Path) -> None:
    result = ingest(subtitled_media, tmp_path / "job")

    assert [(s.index, s.codec_name, s.language) for s in result.probe.subtitle_streams] == [
        (1, "subrip", "kor")
    ]


@pytest.fixture(scope="session")
def forced_subtitled_media(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A Korean track the container itself marks forced, as a real disc rip does."""
    directory = tmp_path_factory.mktemp("forced-subtitled-media")
    srt = directory / "subs.srt"
    srt.write_text("1\n00:00:00,100 --> 00:00:01,000\nhello\n\n", encoding="utf-8")
    path = directory / "forced.mkv"
    run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=2",
        "-i",
        str(srt),
        "-map",
        "0:a",
        "-map",
        "1:0",
        "-c:a",
        "pcm_s16le",
        "-c:s",
        "srt",
        "-metadata:s:s:0",
        "language=kor",
        "-disposition:s:0",
        "forced",
        str(path),
    )
    return path


@pytest.mark.slow
def test_a_real_forced_korean_track_is_declined(
    forced_subtitled_media: Path, tmp_path: Path
) -> None:
    """The flag is read from what ffprobe really writes, not only from a fake payload."""
    job_dir = tmp_path / "job"

    result = ingest(forced_subtitled_media, job_dir, source_lang="ko")

    assert not result.skips_recognition
    assert result.source is None
    assert "forced" in result.source_declined
    assert not (job_dir / "source.srt").exists()


@pytest.fixture(scope="session")
def titled_forced_media(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A Korean track whose title says forced while the disposition block is clear."""
    directory = tmp_path_factory.mktemp("titled-forced-media")
    srt = directory / "subs.srt"
    srt.write_text("1\n00:00:00,100 --> 00:00:01,000\nhello\n\n", encoding="utf-8")
    path = directory / "titled_forced.mkv"
    run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=2",
        "-i",
        str(srt),
        "-map",
        "0:a",
        "-map",
        "1:0",
        "-c:a",
        "pcm_s16le",
        "-c:s",
        "srt",
        "-metadata:s:s:0",
        "language=kor",
        "-metadata:s:s:0",
        "title=Korean (Forced)",
        str(path),
    )
    return path


@pytest.mark.slow
def test_a_real_track_titled_forced_is_declined(titled_forced_media: Path, tmp_path: Path) -> None:
    """The title rule reads what ffprobe really writes for a muxed track name."""
    job_dir = tmp_path / "job"

    result = ingest(titled_forced_media, job_dir, source_lang="ko")

    track = result.probe.subtitle_streams[0]
    assert track.title == "Korean (Forced)"
    assert not track.forced
    assert not result.skips_recognition
    assert result.source is None
    assert "stream 1" in result.source_declined
    assert "Korean (Forced)" in result.source_declined
    assert not (job_dir / "source.srt").exists()


@pytest.mark.slow
def test_a_real_korean_track_is_converted_to_source_srt(
    subtitled_media: Path, tmp_path: Path
) -> None:
    job_dir = tmp_path / "job"

    result = ingest(subtitled_media, job_dir, source_lang="ko")

    assert result.skips_recognition
    assert result.source is not None
    assert result.source.cues == 1
    written = (job_dir / "source.srt").read_text(encoding="utf-8")
    assert written.startswith("1\n00:00:00,100 --> 00:00:01,000\n")


@pytest.mark.slow
def test_a_real_file_without_audio_is_refused(tmp_path: Path) -> None:
    directory = tmp_path / "media"
    directory.mkdir()
    source = directory / "video.mp4"
    run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=1:size=160x120:rate=10",
        "-c:v",
        "mpeg4",
        "-pix_fmt",
        "yuv420p",
        str(source),
    )
    job_dir = tmp_path / "job"

    with pytest.raises(NoAudioStreamError) as caught:
        ingest(source, job_dir)

    assert source.name in str(caught.value)
    assert not (job_dir / "audio.wav").exists()


@pytest.mark.slow
def test_a_real_unreadable_file_names_the_file_and_the_ffprobe_error(tmp_path: Path) -> None:
    source = tmp_path / "broken.mp4"
    source.write_bytes(b"\x00\x01\x02 not a container" * 8)

    with pytest.raises(ProbeError) as caught:
        ingest(source, tmp_path / "job")

    message = str(caught.value)
    assert source.name in message
    assert "Invalid data found" in message or "moov atom not found" in message
