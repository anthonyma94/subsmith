"""Ingest: probe offsets, refuse files without audio, extract 16 kHz mono PCM.

Each test is named after the behaviour it protects: the container, its duration and both
start offsets; subtitle tracks with codec and language; the shape and length of
`audio.wav`; the recorded offset; a readable error naming the file and the ffprobe
failure; a file with no audio refused before extraction.

Unit tests drive a fake runner built from ffprobe-shaped JSON. The integration tests
generate media at run time with `ffmpeg -f lavfi`; no binary media is committed.
"""

import json
import subprocess
import wave
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from subsmith.pipeline.ingest import (
    SAMPLE_CODEC,
    CommandResult,
    ExtractionError,
    IngestError,
    NoAudioStreamError,
    ProbeError,
    ingest,
    load_ingested,
    probe_media,
)

FFMPEG_PREFIX = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]


# --- ffprobe-shaped payloads ----------------------------------------------------------


def stream(
    index: int,
    codec_type: str,
    codec_name: str,
    *,
    start: str | None = "0.000000",
    duration: str | None = None,
    duration_tag: str | None = None,
    language: str | None = None,
    language_ietf: str | None = None,
    title: str | None = None,
    disposition: dict[str, int] | None = None,
) -> dict[str, Any]:
    raw: dict[str, Any] = {"index": index, "codec_type": codec_type, "codec_name": codec_name}
    if start is not None:
        raw["start_time"] = start
    if duration is not None:
        raw["duration"] = duration
    tags: dict[str, str] = {}
    if duration_tag is not None:
        tags["DURATION"] = duration_tag
    if language is not None:
        tags["language"] = language
    if language_ietf is not None:
        tags["language_ietf"] = language_ietf
    if title is not None:
        tags["title"] = title
    if tags:
        raw["tags"] = tags
    if disposition is not None:
        raw["disposition"] = disposition
    return raw


def payload(
    *,
    streams: list[dict[str, Any]],
    format_start: str | None = "0.400000",
    duration: str | None = "2.400000",
    format_name: str = "matroska,webm",
    format_tags: dict[str, str] | None = None,
) -> dict[str, Any]:
    fmt: dict[str, Any] = {"format_name": format_name}
    if format_start is not None:
        fmt["start_time"] = format_start
    if duration is not None:
        fmt["duration"] = duration
    if format_tags:
        fmt["tags"] = format_tags
    return {"streams": streams, "format": fmt}


def audio_video_payload(*, audio_start: str | None = "0.400000") -> dict[str, Any]:
    """A Matroska-shaped probe payload: the audio length lives only in tags.DURATION."""
    return payload(
        streams=[
            stream(0, "video", "h264", start="0.400000"),
            stream(1, "audio", "aac", start=audio_start, duration_tag="00:00:02.400000000"),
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


# --- offsets and the stream table -----------------------------------------------------


def test_probe_records_format_and_audio_offsets(tmp_path: Path) -> None:
    runner = FakeRunner(ok(audio_video_payload()))
    source, _ = prober(tmp_path)
    probe = probe_media(source, runner)

    assert probe.container == "matroska,webm"
    assert probe.duration_ms == 2400
    assert probe.format_start_time_ms == 400
    assert probe.audio_start_time_ms == 400
    assert [stream.codec_name for stream in probe.video_streams] == ["h264"]
    assert probe.streams[0].attached_pic is False


@pytest.mark.parametrize(
    ("audio_start", "expected_ms"),
    [("-0.023220", -23), ("N/A", 0)],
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


def test_probe_records_the_audio_length_from_its_duration_tag_or_leaves_it_unrecorded(
    tmp_path: Path,
) -> None:
    tagged = payload(
        streams=[stream(0, "audio", "aac", start="0.400000", duration_tag="00:00:02.423000000")],
        format_start="0.400000",
        duration="2.423000",
    )
    runner = FakeRunner(ok(tagged))
    source, _ = prober(tmp_path)
    assert probe_media(source, runner).audio_duration_ms == 2023

    untagged = payload(
        streams=[stream(0, "audio", "aac", start="0.000000")],
        format_start="0.000000",
        duration="2.000000",
    )
    runner = FakeRunner(ok(untagged))
    assert probe_media(source, runner).audio_duration_ms is None


def test_probe_reads_the_format_title_tag_and_ignores_stream_and_track_titles(
    tmp_path: Path,
) -> None:
    raw = payload(
        streams=[
            stream(0, "video", "h264", start="0.400000", title="Video Stream Title"),
            stream(
                1,
                "audio",
                "aac",
                start="0.400000",
                duration_tag="00:00:02.400000000",
                title="Audio Track Title",
            ),
        ],
        format_tags={"title": "  TWICE\tMISAMO\nInterview  "},
    )
    runner = FakeRunner(ok(raw))
    source, job_dir = prober(tmp_path)

    probe = probe_media(source, runner)

    assert probe.video_title == "TWICE MISAMO Interview"
    assert [item.title for item in probe.streams] == ["Video Stream Title", "Audio Track Title"]

    ingest_runner = FakeRunner(ok(raw), ok(wav_payload()), ok(wav_payload()))
    result = ingest(source, job_dir, runner=ingest_runner)
    stored = json.loads((job_dir / "probe.json").read_text(encoding="utf-8"))
    assert result.probe.video_title == "TWICE MISAMO Interview"
    assert stored["video_title"] == "TWICE MISAMO Interview"


def test_probe_records_no_title_when_the_container_has_only_stream_titles(tmp_path: Path) -> None:
    raw = payload(
        streams=[
            stream(0, "video", "h264", start="0.400000", title="Video Stream Title"),
            stream(1, "audio", "aac", start="0.400000", duration_tag="00:00:02.400000000"),
        ],
        format_tags={"title": "   "},
    )
    runner = FakeRunner(ok(raw))
    source, _ = prober(tmp_path)

    assert probe_media(source, runner).video_title is None


def write_wav(path: Path, seconds: int) -> None:
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16_000)
        stream.writeframes(bytes(2 * 16_000 * seconds))


def test_load_ingested_rejects_a_wav_whose_length_or_probe_duration_disagrees(
    tmp_path: Path,
) -> None:
    runner = FakeRunner(ok(audio_video_payload()), ok(wav_payload()), ok(wav_payload()))
    source, job_dir = prober(tmp_path)
    ingest(source, job_dir, runner=runner)
    write_wav(job_dir / "audio.wav", 2)
    assert load_ingested(job_dir, source=source) is not None

    write_wav(job_dir / "audio.wav", 5)
    assert load_ingested(job_dir, source=source) is None

    write_wav(job_dir / "audio.wav", 2)
    stored = json.loads((job_dir / "probe.json").read_text(encoding="utf-8"))
    stored["audio_duration_ms"] = None
    (job_dir / "probe.json").write_text(json.dumps(stored), encoding="utf-8")
    assert load_ingested(job_dir, source=source) is None


# --- subtitle tracks ------------------------------------------------------------------


def test_probe_lists_subtitle_tracks_with_codec_and_language(tmp_path: Path) -> None:
    cases: list[tuple[list[dict[str, Any]], list[tuple[int, str, str | None]]]] = [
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
    ]
    for streams, expected in cases:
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


# --- stream markers: language tags, title and disposition flags -----------------------


def test_probe_records_a_subtitle_streams_marker_fields(tmp_path: Path) -> None:
    cases: list[tuple[dict[str, Any], tuple[str | None, str | None, str | None, bool, bool]]] = [
        (
            stream(
                2,
                "subtitle",
                "subrip",
                language="kor",
                language_ietf="ko-KR",
                title="Korean (Forced)",
                disposition={"forced": 1, "comment": 0},
            ),
            ("ko-KR", "kor", "Korean (Forced)", True, False),
        ),
        (
            stream(
                3,
                "subtitle",
                "hdmv_pgs_subtitle",
                language="eng",
                title="English Commentary",
                disposition={"forced": 0, "comment": 1},
            ),
            (None, "eng", "English Commentary", False, True),
        ),
        (
            stream(4, "subtitle", "subrip"),
            (None, None, None, False, False),
        ),
    ]
    for raw_stream, expected in cases:
        runner = FakeRunner(ok(payload(streams=[stream(1, "audio", "aac"), raw_stream])))
        source, _ = prober(tmp_path)

        probe = probe_media(source, runner)

        track = probe.subtitle_streams[0]
        assert (
            track.language_ietf,
            track.language,
            track.title,
            track.forced,
            track.commentary,
        ) == expected


def test_probe_reads_cover_art_as_an_attached_picture_and_not_a_video_stream(
    tmp_path: Path,
) -> None:
    # ffprobe reports an mp3's ID3 artwork as a video stream with attached_pic set.
    raw = payload(
        streams=[
            stream(0, "audio", "mp3", duration="3.000000"),
            stream(1, "video", "mjpeg", disposition={"attached_pic": 1}),
        ],
        format_name="mp3",
        duration="3.000000",
    )
    runner = FakeRunner(ok(raw))
    source, _ = prober(tmp_path)

    probe = probe_media(source, runner)

    assert probe.video_streams == ()
    assert probe.streams[1].attached_pic is True
    assert probe.streams[0].attached_pic is False


def test_probe_reads_marker_tags_whatever_case_the_muxer_wrote_them_in(tmp_path: Path) -> None:
    # The Matroska muxer upper-cases metadata keys, so ffmpeg-written tags arrive as
    # `LANGUAGE_IETF` and an exact-case lookup finds nothing.
    raw = payload(
        streams=[
            stream(1, "audio", "aac"),
            {
                "index": 2,
                "codec_type": "subtitle",
                "codec_name": "subrip",
                "tags": {
                    "LANGUAGE": "kor",
                    "LANGUAGE_IETF": "ko-KR",
                    "TITLE": "Korean (Forced)",
                },
            },
        ]
    )
    runner = FakeRunner(ok(raw))
    source, _ = prober(tmp_path)

    track = probe_media(source, runner).subtitle_streams[0]

    assert (track.language_ietf, track.language, track.title) == (
        "ko-KR",
        "kor",
        "Korean (Forced)",
    )


def test_probe_reads_the_ietf_tag_under_each_muxer_tag_name(tmp_path: Path) -> None:
    for tag_key in ("language_ietf", "language_bcp47", "locale"):
        raw = payload(
            streams=[
                stream(1, "audio", "aac"),
                {
                    "index": 2,
                    "codec_type": "subtitle",
                    "codec_name": "mov_text",
                    "tags": {"language": "ko", tag_key: "ko-KR"},
                },
            ]
        )
        runner = FakeRunner(ok(raw))
        source, _ = prober(tmp_path)

        assert probe_media(source, runner).subtitle_streams[0].language_ietf == "ko-KR"


def test_probe_prefers_the_title_tag_and_falls_back_to_the_mp4_name_tag(tmp_path: Path) -> None:
    # ffprobe reports a `mov_text` track's title as `tags.name` when there is no `title` tag.
    cases = [
        (
            {"language": "eng", "handler_name": "SubtitleHandler", "name": "English SDH"},
            "English SDH",
        ),
        (
            {"language": "eng", "title": "English SDH", "name": "SubtitleHandler"},
            "English SDH",
        ),
    ]
    for tags, expected in cases:
        raw = payload(
            streams=[
                stream(1, "audio", "aac"),
                {
                    "index": 2,
                    "codec_type": "subtitle",
                    "codec_name": "mov_text",
                    "tags": tags,
                },
            ]
        )
        runner = FakeRunner(ok(raw))
        source, _ = prober(tmp_path)

        track = probe_media(source, runner).subtitle_streams[0]

        assert (track.language, track.title) == ("eng", expected)


def test_probe_json_records_each_subtitle_streams_marker_fields(tmp_path: Path) -> None:
    raw = payload(
        streams=[
            stream(0, "audio", "aac"),
            stream(
                1,
                "subtitle",
                "subrip",
                language="kor",
                language_ietf="ko-KR",
                title="Korean",
                disposition={"forced": 1, "comment": 0},
            ),
            stream(
                2,
                "subtitle",
                "subrip",
                language="eng",
                title="English Commentary",
                disposition={"forced": 0, "comment": 1},
            ),
        ]
    )
    runner = FakeRunner(ok(raw), ok(wav_payload()), ok(wav_payload()))
    source, job_dir = prober(tmp_path)

    ingest(source, job_dir, runner=runner)

    stored = json.loads((job_dir / "probe.json").read_text(encoding="utf-8"))
    tracks = [entry for entry in stored["streams"] if entry["codec_type"] == "subtitle"]
    assert [
        (
            entry["index"],
            entry["language_ietf"],
            entry["language"],
            entry["title"],
            entry["forced"],
            entry["commentary"],
        )
        for entry in tracks
    ] == [
        (1, "ko-KR", "kor", "Korean", True, False),
        (2, None, "eng", "English Commentary", False, True),
    ]


# --- refusals -------------------------------------------------------------------------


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


# --- the extraction command and its verification --------------------------------------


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


def test_extraction_output_that_does_not_match_the_source_is_refused(tmp_path: Path) -> None:
    cases = [
        (wav_payload(sample_rate="44100", channels=2), ("44100", "16000")),
        (wav_payload(duration="1.000000"), ("1000", "2000")),
    ]
    for measured, fragments in cases:
        runner = FakeRunner(ok(audio_video_payload()), ok(wav_payload()), ok(measured))
        source, job_dir = prober(tmp_path)

        with pytest.raises(ExtractionError) as caught:
            ingest(source, job_dir, runner=runner)

        for fragment in fragments:
            assert fragment in str(caught.value)
        assert not (job_dir / "audio.wav").exists()
        assert not list(job_dir.glob("*.part"))


# --- Integration: media generated at run time -----------------------------------------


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
def test_a_real_400_ms_fixture_records_its_offset_and_extracts_untrimmed_16k_mono(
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
def marked_tracks_media(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Two subtitle tracks: one titled and forced, one titled commentary."""
    directory = tmp_path_factory.mktemp("marked-tracks-media")
    srt = directory / "subs.srt"
    srt.write_text("1\n00:00:00,100 --> 00:00:01,000\nhello\n\n", encoding="utf-8")
    path = directory / "marked.mkv"
    run_ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=2",
        "-i",
        str(srt),
        "-i",
        str(srt),
        "-map",
        "0:a",
        "-map",
        "1:0",
        "-map",
        "2:0",
        "-c:a",
        "pcm_s16le",
        "-c:s",
        "srt",
        "-metadata:s:s:0",
        "language=kor",
        "-metadata:s:s:0",
        "language_ietf=ko-KR",
        "-metadata:s:s:0",
        "title=Korean (Forced)",
        "-disposition:s:0",
        "forced",
        "-metadata:s:s:1",
        "language=eng",
        "-metadata:s:s:1",
        "title=English Commentary",
        "-disposition:s:1",
        "comment",
        str(path),
    )
    return path


@pytest.mark.slow
def test_a_real_mkv_records_its_subtitle_track_markers(
    marked_tracks_media: Path, tmp_path: Path
) -> None:
    result = ingest(marked_tracks_media, tmp_path / "job")

    assert [
        (
            track.index,
            track.language,
            track.language_ietf,
            track.title,
            track.forced,
            track.commentary,
        )
        for track in result.probe.subtitle_streams
    ] == [
        (1, "kor", "ko-KR", "Korean (Forced)", True, False),
        (2, "eng", None, "English Commentary", False, True),
    ]


@pytest.fixture(scope="session")
def titled_mp4_media(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An MP4 with one `mov_text` subtitle track titled through the container."""
    directory = tmp_path_factory.mktemp("mp4-subtitle-media")
    srt = directory / "subs.srt"
    srt.write_text("1\n00:00:00,100 --> 00:00:01,000\nhello\n\n", encoding="utf-8")
    path = directory / "titled.mp4"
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
        "aac",
        "-c:s",
        "mov_text",
        "-metadata:s:s:0",
        "language=eng",
        "-metadata:s:s:0",
        "title=English SDH",
        str(path),
    )
    return path


@pytest.mark.slow
def test_a_real_mp4_records_the_title_ffprobe_reports_as_the_name_tag(
    titled_mp4_media: Path, tmp_path: Path
) -> None:
    # ffprobe exposes an MP4 track's `name` tag only from version 8.1 onward: 8.0.1, the
    # Ubuntu CI runner's ffmpeg, reports `handler_name` and `language` for the same file.
    # The title therefore follows what the running ffprobe reported, never `handler_name`.
    reported = probe_json(titled_mp4_media)
    subtitle_tags = next(
        stream.get("tags", {})
        for stream in reported["streams"]
        if stream.get("codec_type") == "subtitle"
    )
    expected_title = subtitle_tags.get("name")
    assert expected_title in (None, "English SDH")

    result = ingest(titled_mp4_media, tmp_path / "job")

    assert [
        (track.codec_name, track.language, track.title) for track in result.probe.subtitle_streams
    ] == [("mov_text", "eng", expected_title)]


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
