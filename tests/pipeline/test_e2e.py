"""The end-to-end proof: a real video becomes an SRT on CPU, with no network.

`slow`, because it is the one test that loads a real recognizer. Everything else in the
chain is the production code: ffprobe and ffmpeg read the fixture, `ingest` extracts
16 kHz audio, `FasterWhisperTranscriber` runs the tiny model twice on CPU, the glossary
is extracted from pass one, `translate_segments` chunks and validates against a canned
translator, the fit stage shapes the cues and the writer applies the offset.

The fixture is generated here, never committed: espeak-ng speaks a short English script
and ffmpeg muxes it into a 30 second mp4. Translation is the only faked stage. The model
is loaded from the local Hugging Face cache with `local_files_only`, so a run that would
have reached the network fails instead of passing quietly.

Provisioning, once per machine (the `NOT cached` failure names this too):

    nix profile add nixpkgs#espeak-ng            # or: apt-get install espeak-ng
    .venv/bin/python -c "from huggingface_hub import snapshot_download as d; \\
        d('Systran/faster-whisper-tiny')"
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from subsmith.languages import load_pair
from subsmith.languages.profile import LanguagePair, PromptRules, require_role_fragments
from subsmith.languages.profiles import REGISTRY
from subsmith.pipeline.glossary import GLOSSARY_FILENAME, NominatedTerm
from subsmith.pipeline.protocols import TranslationRequest
from subsmith.pipeline.run import RunResult, run_job
from subsmith.pipeline.transcribe import FasterWhisperTranscriber
from subsmith.pipeline.types import JobConfig, Segment
from tests.fakes import GOLDEN_TRANSLATIONS, FakeTranscriber, FakeTranslator

pytestmark = pytest.mark.slow

FIXTURE_SECONDS = 30
MODEL_NAME = "tiny"
MODEL_REPO = "Systran/faster-whisper-tiny"

# About thirty seconds at 150 words per minute, with a name repeated so the glossary
# extractor has something real to find.
SCRIPT = (
    "You really came early today. Is something going on? I just could not sleep. "
    "Minjun said we should leave before the traffic starts, so the plan is to be out "
    "of the door by half past six. The train leaves at seven and the station is a "
    "fifteen minute walk from here. Minjun already has the tickets, and he put them "
    "on the kitchen table last night. Do not forget your coat, because it is cold "
    "this morning and the platform is outside. We can get coffee at the station if "
    "there is time before the train arrives."
)

# Canned translations, one per id, cycling. The translator is the only faked stage, and
# its job here is to be faithful to the id set so the validator and the writer see a real
# answer shape.
KOREAN_LINES = (
    "오늘은 정말 일찍 왔네요.",
    "무슨 일이 있어서 그래요?",
    "그냥 잠이 안 와서요.",
    "민준이가 길이 막히기 전에 나가자고 했어요.",
    "기차는 일곱 시에 떠나요.",
    "역까지 걸어서 십오 분이에요.",
    "민준이가 표를 가지고 있어요.",
    "부엌 식탁 위에 두었어요.",
)

SRT_BLOCK = re.compile(
    r"^(?P<index>\d+)\n"
    r"(?P<start>\d{2}:\d{2}:\d{2},\d{3}) --> (?P<end>\d{2}:\d{2}:\d{2},\d{3})\n"
    r"(?P<text>(?:[^\n]+\n)+)$"
)


class CannedTranslator:
    """Answers every requested id with a canned line, and records the requests."""

    def __init__(self) -> None:
        self.requests: list[TranslationRequest] = []

    def translate(self, request: TranslationRequest) -> Mapping[str, object]:
        self.requests.append(request)
        return {
            str(unit.id): KOREAN_LINES[(unit.id - 1) % len(KOREAN_LINES)] for unit in request.units
        }


class CannedNominator:
    """Nominates a word the fixture's pass-one text actually contains.

    The tiny model mishears the scripted name ("Minjun" came back as "Mind and"), so a
    fixed name would be dropped by the literal gate. The test is about the path, not the
    spelling: it picks a term the recognizer produced and asserts that exact term.
    """

    def __init__(self) -> None:
        self.term = ""

    def nominate(
        self, segments: Sequence[Segment], *, context: str = ""
    ) -> tuple[NominatedTerm, ...]:
        text = " ".join(segment.text for segment in segments).casefold()
        self.term = "today" if "today" in text else "the"
        return (NominatedTerm(self.term, self.term, "term"),)


class RecordingTranscriber:
    """Wraps the real transcriber so the test can count passes without changing it."""

    def __init__(self, inner: FasterWhisperTranscriber) -> None:
        self.inner = inner
        self.calls: list[dict[str, Any]] = []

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
        language: str,
        hotwords: Sequence[str] = (),
        pass_index: int = 1,
        on_progress: Any = None,
    ) -> list[Segment]:
        self.calls.append(
            {"pass_index": pass_index, "hotwords": tuple(hotwords), "language": language}
        )
        return self.inner.transcribe(
            audio_path,
            language=language,
            hotwords=hotwords,
            pass_index=pass_index,
            on_progress=on_progress,
        )


# --- Fixture and provisioning ---------------------------------------------------------


def run_tool(argv: Sequence[str]) -> None:
    result = subprocess.run(list(argv), capture_output=True, text=True, check=False)
    assert result.returncode == 0, f"{argv[0]} failed: {result.stderr.strip()[:600]}"


def espeak_binary() -> str:
    found = shutil.which("espeak-ng") or shutil.which("espeak")
    if found is None:
        pytest.fail(
            "the slow fixture needs a speech synthesizer on PATH: "
            "`nix profile add nixpkgs#espeak-ng` or `apt-get install espeak-ng`"
        )
    return found


def cached_model_path() -> Path:
    """The cached tiny weights, resolved offline. A miss is a provisioning failure."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError:  # pragma: no cover - faster-whisper installs it
        pytest.fail("huggingface_hub is not installed; faster-whisper's install provides it")
    # Only the files CTranslate2 reads. faster-whisper's own download fetches exactly
    # these, so asking for anything else (README, .gitattributes) reports a cache that is
    # complete enough to run as incomplete.
    weights = [
        "config.json",
        "model.bin",
        "preprocessor_config.json",
        "tokenizer.json",
        "vocabulary.json",
        "vocabulary.txt",
    ]
    try:
        return Path(snapshot_download(MODEL_REPO, local_files_only=True, allow_patterns=weights))
    except Exception as error:
        pytest.fail(
            f"the {MODEL_NAME} weights are not cached ({error}). Provision them with:\n"
            f'  python -c "from huggingface_hub import snapshot_download as d; '
            f"d('{MODEL_REPO}')\""
        )


@pytest.fixture(scope="session")
def fixture_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Thirty seconds of synthesized speech in an mp4 with a video stream."""
    directory = tmp_path_factory.mktemp("e2e-fixture")
    speech = directory / "speech.wav"
    run_tool([espeak_binary(), "-v", "en-us", "-s", "150", "-w", str(speech), SCRIPT])
    video = directory / "fixture.mp4"
    run_tool(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size=320x240:rate=10:duration={FIXTURE_SECONDS}",
            "-i",
            str(speech),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-af",
            f"apad=whole_dur={FIXTURE_SECONDS}",
            "-t",
            str(FIXTURE_SECONDS),
            str(video),
        ]
    )
    assert video.stat().st_size > 0
    return video


@pytest.fixture(scope="session")
def profile_pair() -> LanguagePair:
    """A test-only en -> ko pair: the shipped profiles are role-specific.

    The English profile ships as a target and the Korean one as a source, so English needs
    a source fragment and Korean a target fragment to form a pair. They are added in memory
    rather than to the shipped modules, which keeps the language data honest.
    """
    english = REGISTRY.profile("en")
    korean = REGISTRY.profile("ko")
    pair = LanguagePair(
        source=english.model_copy(
            update={
                "prompt": PromptRules(
                    source_rules="English source: keep proper nouns capitalised and as spoken.",
                    target_rules=english.prompt.target_rules,
                )
            }
        ),
        target=korean.model_copy(
            update={
                "prompt": PromptRules(
                    source_rules=korean.prompt.source_rules,
                    target_rules="Write natural spoken Korean.",
                )
            }
        ),
    )
    require_role_fragments(pair)
    return pair


# --- The run --------------------------------------------------------------------------


def test_a_thirty_second_video_becomes_a_clean_srt_on_cpu(
    fixture_video: Path, profile_pair: LanguagePair, tmp_path: Path
) -> None:
    job = JobConfig(
        input_path=fixture_video,
        job_dir=tmp_path / "job",
        source_lang="en",
        target_lang="ko",
        context="Two friends discussing an early train.",
        model=MODEL_NAME,
        device="cpu",
    )
    transcriber = RecordingTranscriber(
        FasterWhisperTranscriber(
            MODEL_NAME, device="cpu", cpu_threads=8, model_dir=cached_model_path()
        )
    )
    translator = CannedTranslator()
    nominator = CannedNominator()
    stages: list[str] = []

    started = time.monotonic()
    result = run_job(
        job,
        transcriber=transcriber,
        translator=translator,
        nominator=nominator,
        pair=profile_pair,
        on_stage=lambda stage, status: stages.append(stage),
    )
    wall = time.monotonic() - started

    print(
        f"\n[slow] device={transcriber.device} model={transcriber.model}"
        f" segments={len(result.segments)} cues={len(result.fit.cues)}"
        f" wall={wall:.1f}s srt={result.srt_path}"
    )

    # The chain itself: every stage in order, two recognition passes on a real model.
    assert stages == [
        "probe",
        "extract",
        "transcribe",
        "glossary",
        "transcribe",
        "translate",
        "fit",
        "write",
    ]
    assert [call["pass_index"] for call in transcriber.calls] == [1, 2]
    assert transcriber.calls[0]["language"] == "en"
    assert translator.requests, "the translate stage was never asked for a chunk"

    # The artifacts a user keeps, all present.
    for name in (
        "job.json",
        "probe.json",
        "audio.wav",
        "segments.json",
        GLOSSARY_FILENAME,
        "translated.json",
        "cues.json",
        "qa.json",
    ):
        assert (job.job_dir / name).is_file(), name
    assert result.srt_path.name == f"{fixture_video.stem}.ko.srt"

    # The deliverable parses as SRT: sequential indices, increasing non-overlapping times.
    parsed = parse_srt(result.srt_path.read_text(encoding="utf-8"))
    assert parsed, "the SRT has no cues"
    assert [index for index, _, _, _ in parsed] == list(range(1, len(parsed) + 1))
    previous_end = 0
    for _, start, end, lines in parsed:
        assert start < end
        assert start >= previous_end
        assert lines and all(line.strip() for line in lines)
        previous_end = end
        # A cue may be extended to the profile minimum duration, so its end can sit up to
        # that minimum past the last word, and the last word can be at the media's edge.
        assert end <= FIXTURE_SECONDS * 1000 + profile_pair.target.cue.min_duration_ms

    # The QA report measures the same cues and names the machine that ran them.
    qa = json.loads((job.job_dir / "qa.json").read_text(encoding="utf-8"))
    assert qa["device"] == "cpu"
    assert qa["model"] == MODEL_NAME
    assert qa["cue_count"] == len(parsed)
    assert qa["overlap_count"] == 0
    assert qa["first_speech_onset_ms"] is not None
    # A cue may be extended to the profile minimum duration, so its end can sit up to
    # that minimum past its last word without any text having moved.
    assert qa["max_cue_to_word_delta_ms"] <= profile_pair.target.cue.min_duration_ms

    # Ingest recorded what it really read, and the second pass ran with the glossary.
    probe = json.loads((job.job_dir / "probe.json").read_text(encoding="utf-8"))
    assert probe["device"] == "cpu"
    assert probe["model"] == MODEL_NAME
    assert 29_500 <= probe["duration_ms"] <= 30_500
    glossary_lines = (job.job_dir / GLOSSARY_FILENAME).read_text(encoding="utf-8-sig").splitlines()
    assert glossary_lines[0] == "source_term\ttarget_term\tnote"
    hotwords = transcriber.calls[1]["hotwords"]
    assert nominator.term in hotwords
    assert set(hotwords) == {line.split("\t")[0] for line in glossary_lines[1:] if line}

    # The translation answer was accepted whole, one entry per segment.
    translated = json.loads((job.job_dir / "translated.json").read_text(encoding="utf-8"))
    assert all(chunk["status"] == "ok" for chunk in translated["chunks"])
    assert len(translated["translations"]) == len(result.segments)


# --- the no-offset ruling against real ffmpeg -----------------------------------------

EMBEDDED_CUES = (
    "1\n00:00:00,500 --> 00:00:01,500\n첫 번째 줄\n\n"
    "2\n00:00:02,000 --> 00:00:03,000\n두 번째 줄\n\n"
    "3\n00:00:03,500 --> 00:00:04,500\n세 번째 줄\n"
)


def mux_embedded_fixture(
    directory: Path, *, video_offset: float, audio_offset: float, subtitle_offset: float
) -> Path:
    """A Matroska container carrying a Korean text track, one stream offset per argument.

    Offsetting an input with `-itsoffset` is what makes a stream start late without
    rewriting its content, which is the shape the no-offset ruling is about.

    The audio is uncompressed on purpose. An AAC track carries the encoder's priming
    samples, and ffmpeg 8.0 writes the first packet one frame before the offset, so the
    audio stream starts 23 ms early and the container's own start moves with it (measured:
    `-itsoffset 0.4` reports `start_time 0.377` on ffmpeg 8.0.1, `0.400` on 8.1.3). The
    offsets below are asserted exactly, so the fixture uses a codec with no priming delay
    and every ffmpeg reports the times it was asked for.
    """
    track = directory / "track.srt"
    track.write_text(EMBEDDED_CUES, encoding="utf-8")
    output = directory / "embedded.mkv"
    argv = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
    for offset, spec in (
        (video_offset, ["-f", "lavfi", "-i", "testsrc=size=160x120:rate=10:duration=5"]),
        (audio_offset, ["-f", "lavfi", "-i", "sine=frequency=440:duration=5"]),
        (subtitle_offset, ["-i", str(track)]),
    ):
        if offset:
            argv += ["-itsoffset", f"{offset}"]
        argv += spec
    argv += [
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-map",
        "2:s",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "pcm_s16le",
        "-c:s",
        "srt",
        "-metadata:s:s:0",
        "language=kor",
        str(output),
    ]
    run_tool(argv)
    return output


def run_embedded_job(fixture: Path, job_dir: Path) -> tuple[RunResult, FakeTranscriber]:
    """Run one job on a container with a text track; the fake transcriber must not be called."""
    job = JobConfig(
        input_path=fixture,
        job_dir=job_dir,
        source_lang="ko",
        target_lang="en",
        model=MODEL_NAME,
        device="cpu",
    )
    transcriber = FakeTranscriber()
    result = run_job(
        job,
        transcriber=transcriber,
        translator=FakeTranslator(GOLDEN_TRANSLATIONS),
        pair=load_pair("ko", "en"),
    )
    return result, transcriber


def test_a_real_converted_track_keeps_its_own_times_past_an_audio_lead_in(tmp_path: Path) -> None:
    fixture = mux_embedded_fixture(
        tmp_path, video_offset=0.0, audio_offset=0.4, subtitle_offset=0.0
    )

    result, transcriber = run_embedded_job(fixture, tmp_path / "job")

    assert transcriber.calls == []
    assert result.skips_recognition
    probe = json.loads((result.job.job_dir / "probe.json").read_text(encoding="utf-8"))
    assert probe["audio_start_time_ms"] == 400
    text = result.srt_path.read_text(encoding="utf-8")
    # ffmpeg writes the converted track relative to the container's own start, so the
    # authored times survive; adding the audio's 400 ms lead-in would move them to 900.
    assert "00:00:00,500 --> 00:00:01,500" in text
    assert "00:00:02,000 --> 00:00:03,000" in text
    assert "00:00:00,900" not in text
    qa = json.loads(result.qa_path.read_text(encoding="utf-8"))
    assert qa["offset_ms"] == 0


def test_a_track_in_a_late_starting_container_keeps_the_tracks_authored_times(
    tmp_path: Path,
) -> None:
    # Every stream starts 400 ms late here, so the format's own start is 400 ms and the
    # authored cue at 0.500 sits at 0.900 absolute. The conversion subtracts the format
    # start, so the delivered file keeps 0.500 rather than gaining another offset.
    fixture = mux_embedded_fixture(
        tmp_path, video_offset=0.4, audio_offset=0.4, subtitle_offset=0.4
    )

    result, _ = run_embedded_job(fixture, tmp_path / "job")

    probe = json.loads((result.job.job_dir / "probe.json").read_text(encoding="utf-8"))
    assert probe["audio_start_time_ms"] == 400
    text = result.srt_path.read_text(encoding="utf-8")
    assert "00:00:00,500 --> 00:00:01,500" in text
    assert "00:00:00,900" not in text
    qa = json.loads(result.qa_path.read_text(encoding="utf-8"))
    assert qa["offset_ms"] == 0


def parse_srt(text: str) -> list[tuple[int, int, int, list[str]]]:
    """Strict reader: one arrow, two-or-more digit hours, at least one text line."""
    assert text.endswith("\n"), "an SRT file ends with a newline"
    parsed: list[tuple[int, int, int, list[str]]] = []
    for block in text[:-1].split("\n\n"):
        match = SRT_BLOCK.match(block + "\n")
        assert match is not None, f"block does not parse as SRT: {block!r}"
        lines = [line for line in match.group("text").split("\n") if line]
        parsed.append(
            (
                int(match.group("index")),
                parse_time(match.group("start")),
                parse_time(match.group("end")),
                lines,
            )
        )
    return parsed


def parse_time(stamp: str) -> int:
    hours, minutes, rest = stamp.split(":")
    seconds, millis = rest.split(",")
    return ((int(hours) * 60 + int(minutes)) * 60 + int(seconds)) * 1000 + int(millis)
