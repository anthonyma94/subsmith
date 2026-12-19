"""Burned-in captions: the sparse check, its script rule, its off switch and its fallback.

The check samples the picture sparsely in the lower band, reads each sampled frame with the
target's OCR engine, and counts the frames that carry a line in the target's script. The
watch loop adds that verdict after the cheap skip checks: a file whose coverage reaches
`min_coverage` is skipped, a same-script source and target pair reports
`burned_in_ambiguous` and generates, `detect = false` reports the check was off and
generates, and repeated OCR failures report `burned_in_unavailable` and generate.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from subsmith.languages.profile import LanguageProfile
from subsmith.languages.profiles import REGISTRY
from subsmith.onscreen.engine import OcrEngine
from subsmith.onscreen.frames import FrameError
from subsmith.onscreen.types import Box, Fragment, Frame
from subsmith.paths import AppPaths, app_paths
from subsmith.pipeline.types import Probe
from subsmith.settings import BurnedInSettings, Settings, load_settings
from subsmith.watch.burned import (
    BURNED_IN,
    BURNED_IN_AMBIGUOUS,
    BURNED_IN_OFF,
    BURNED_IN_UNAVAILABLE,
    BurnedInChecker,
    BurnedInVerdict,
    lower_band,
    sample_times,
)
from subsmith.watch.loop import ChildProcess, WatchLoop

KO = REGISTRY.profile("ko")
EN = REGISTRY.profile("en")
JA = REGISTRY.profile("ja")

FRAME_WIDTH = 16
FRAME_HEIGHT = 8
CAPTION_BOX = Box(x=1, y=5, width=10, height=2)


def frame_at(time_ms: int) -> Frame:
    pixels = bytes([0x80]) * (FRAME_WIDTH * FRAME_HEIGHT * 3)
    return Frame(time_ms=time_ms, width=FRAME_WIDTH, height=FRAME_HEIGHT, pixels=pixels)


class FakeFrameSource:
    def __init__(self, *, fail_on: Sequence[int] = ()) -> None:
        self.times: list[int] = []
        self.fail_on = frozenset(fail_on)

    def frame_at(self, time_ms: int) -> Frame:
        self.times.append(time_ms)
        if time_ms in self.fail_on:
            raise FrameError(f"ffmpeg decoded no frame at {time_ms} ms")
        return frame_at(time_ms)


def fragment(text: str) -> Fragment:
    return Fragment(text=text, confidence=0.9, box=CAPTION_BOX)


class FakeEngine:
    """Answers from a script keyed by sample time and records every frame it read."""

    provider = "fake"

    def __init__(self, script: Mapping[int, Sequence[Fragment]] | None = None) -> None:
        self.script = {time_ms: tuple(found) for time_ms, found in (script or {}).items()}
        self.frames: list[Frame] = []

    def read(self, frame: Frame) -> tuple[Fragment, ...]:
        self.frames.append(frame)
        return self.script.get(frame.time_ms, ())


class FailingEngine:
    """An OCR engine whose read fails the way a broken backend does."""

    provider = "fake"

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error or RuntimeError("ocr backend failed")
        self.reads = 0

    def read(self, frame: Frame) -> tuple[Fragment, ...]:
        del frame
        self.reads += 1
        raise self.error


def probe(duration_ms: int = 40_000) -> Probe:
    return Probe(container="matroska", duration_ms=duration_ms, streams=())


def checker(
    frames: FakeFrameSource,
    engine: OcrEngine,
    *,
    source: LanguageProfile = KO,
    detect: bool = True,
    min_coverage: float = 0.25,
) -> BurnedInChecker:
    settings = BurnedInSettings(detect=detect, min_coverage=min_coverage)
    return BurnedInChecker(
        source=source,
        settings=settings,
        frames_for=lambda _video: frames,
        ocr_for=lambda _target: engine,
    )


def test_burned_in_skips_only_with_target_script_dominance_at_or_above_min_coverage() -> None:
    """Only frames carrying a target-script line vote, and the floor is inclusive."""
    latin_times = {0: (fragment("Hello"),), 20_000: (fragment("world"),)}
    margined = checker(
        FakeFrameSource(),
        FakeEngine({**latin_times, 10_000: (fragment("안녕하세요"),)}),
        min_coverage=0.5,
    )
    below = checker(FakeFrameSource(), FakeEngine({0: (fragment("Hello"),)}), min_coverage=0.4)

    at_floor = margined.check("Movie.mkv", probe(), EN)
    under_floor = below.check("Movie.mkv", probe(), EN)
    korean_only = checker(
        FakeFrameSource(),
        FakeEngine({0: (fragment("안녕하세요"),), 10_000: (fragment("반갑습니다"),)}),
    ).check("Movie.mkv", probe(), EN)

    assert at_floor.skip
    assert at_floor.coverage == 0.5
    assert not under_floor.skip
    assert under_floor.coverage == 0.25
    assert not korean_only.skip
    assert korean_only.coverage == 0.0


def test_a_same_script_pair_reports_burned_in_ambiguous_and_generates() -> None:
    """Latin captions cannot be attributed to English over a Latin source; the job runs."""
    frames = FakeFrameSource()
    result = checker(
        frames,
        FakeEngine(),
        source=LanguageProfile.model_validate({**EN.model_dump(), "tag": "fr"}),
    ).check("Movie.mkv", probe(), EN)

    assert not result.skip
    assert result.verdict == BURNED_IN_AMBIGUOUS
    assert BURNED_IN_AMBIGUOUS in result.lines()[0]
    assert frames.times == []


def test_a_japanese_source_against_an_english_target_runs_the_burned_in_check() -> None:
    engine = FakeEngine({0: (fragment("Hello"),), 20_000: (fragment("world"),)})

    result = checker(FakeFrameSource(), engine, source=JA).check("Movie.mkv", probe(), EN)

    assert result.verdict == BURNED_IN
    assert result.skip
    assert engine.frames, "the check must sample frames instead of reporting the pair ambiguous"


def test_a_japanese_same_language_pair_reports_burned_in_ambiguous() -> None:
    frames = FakeFrameSource()

    result = checker(frames, FakeEngine(), source=JA).check("Movie.mkv", probe(), JA)

    assert not result.skip
    assert result.verdict == BURNED_IN_AMBIGUOUS
    assert frames.times == []


def test_detect_false_never_skips_and_the_line_says_the_check_was_off() -> None:
    """With `detect = false` no frame is decoded and no target is skipped."""
    frames = FakeFrameSource()

    def forbidden(_target: LanguageProfile) -> object:
        raise AssertionError("the OCR engine must not be built when detect is false")

    built = BurnedInChecker(
        source=KO,
        settings=BurnedInSettings(detect=False),
        frames_for=lambda _video: frames,
        ocr_for=forbidden,  # type: ignore[arg-type]
    )
    result = built.check("Movie.mkv", probe(), EN)

    assert not result.skip
    assert result.verdict == BURNED_IN_OFF
    line = result.lines()[0]
    assert "burned_in off" in line
    assert "was off" in line or "is off" in line
    assert frames.times == []


def test_an_ocr_failure_yields_burned_in_unavailable_and_generates() -> None:
    """Repeated OCR failures abort one file's check as unavailable, not as a skip."""
    engine = FailingEngine()
    result = checker(FakeFrameSource(), engine).check("Movie.mkv", probe(120_000), EN)

    assert not result.skip
    assert result.verdict == BURNED_IN_UNAVAILABLE
    assert BURNED_IN_UNAVAILABLE in result.lines()[0]
    assert engine.reads == 5


def test_a_single_ocr_failure_is_tolerated_and_the_check_continues() -> None:
    """One failed read does not abort the check; the remaining samples still vote."""
    engine = FakeEngine({20_000: (fragment("Hello"),), 30_000: (fragment("world"),)})
    frames = FakeFrameSource(fail_on=[0])

    result = checker(frames, engine).check("Movie.mkv", probe(), EN)

    assert result.skip
    assert result.coverage == 0.5


def test_only_the_lower_band_of_each_frame_reaches_the_engine() -> None:
    """Signage in the middle of the picture does not reach the detector."""
    engine = FakeEngine()

    checker(FakeFrameSource(), engine).check("Movie.mkv", probe(10_000), EN)

    assert [frame.height for frame in engine.frames] == [round(FRAME_HEIGHT * 0.4)]


def test_sampling_is_sparse_capped_and_spread_from_start_to_end() -> None:
    """The interval spaces samples, and a cap spreads the same count across the video."""
    assert sample_times(100_000, interval_s=30, max_samples=10) == (0, 30_000, 60_000, 90_000)
    assert sample_times(100_000, interval_s=30, max_samples=2) == (0, 50_000)
    capped = sample_times(1_000_000, interval_s=1, max_samples=4)
    assert capped == (0, 250_000, 500_000, 750_000)
    assert sample_times(0, interval_s=10, max_samples=400) == ()


def test_lower_band_crops_the_bottom_fraction_of_the_frame() -> None:
    """The band is the bottom `band` share of the frame's height."""
    full = Frame(time_ms=0, width=2, height=4, pixels=bytes(range(24)))

    cropped = lower_band(full, 0.5)

    assert cropped.height == 2
    assert cropped.width == 2
    assert cropped.pixels == full.pixels[12:]


# --- through the watch loop: skip, off switch and generated subtitle ----------------------


SETTINGS = """\
[translate]
base_url = "https://example.test/v1"
model = "test-model"
api_key = "sk-test"

[transcribe]
model = "tiny"
device = "cpu"

[output]
format = "both"
name = "plex"
location = "same_dir"
target_languages = ["en"]

[paths]
job_root = {job_root}

[onscreen]
engine = "off"

[watch]
include = [{include}]
exclude = []
events = "scan"
reconcile_interval_s = 900
settle_s = 0
max_attempts = 3

[watch.burned_in]
detect = {detect}
"""


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.value = start

    def now(self) -> float:
        return self.value

    def wait(self, timeout_s: float) -> None:
        self.value += timeout_s


class RecordingChild:
    def __init__(self, launcher: RecordingLauncher) -> None:
        self.launcher = launcher
        self.finished = False
        self.terminated = False
        self.killed = False

    def wait(self, timeout_s: float) -> int | None:
        del timeout_s
        if self.finished:
            return 0
        self.finished = True
        self.launcher.active -= 1
        return 0

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True


class RecordingLauncher:
    def __init__(self) -> None:
        self.argvs: list[list[str]] = []
        self.active = 0
        self.children: list[RecordingChild] = []

    def spawn(self, argv: Sequence[str], *, timeout_s: float) -> ChildProcess:
        del timeout_s
        self.argvs.append(list(argv))
        self.active += 1
        child = RecordingChild(self)
        self.children.append(child)
        return child


def no_probe(_video: Path) -> Probe:
    return probe(120_000)


def write_home(tmp_path: Path, root: Path, *, detect: bool = True) -> tuple[AppPaths, Settings]:
    home = tmp_path / "home"
    path = home / "config" / "settings.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        SETTINGS.format(
            job_root=json.dumps(str(tmp_path / "jobs")),
            include=json.dumps(str(root)),
            detect="true" if detect else "false",
        ),
        encoding="utf-8",
    )
    paths = app_paths(home=home)
    return paths, load_settings(paths.settings)


def build_loop(
    paths: AppPaths,
    settings: Settings,
    root: Path,
    check: Callable[[Path, Probe | None, LanguageProfile], BurnedInVerdict],
    launcher: RecordingLauncher,
    emits: list[str],
) -> WatchLoop:
    return WatchLoop(
        settings=settings,
        include=[str(root)],
        paths=paths,
        source=KO,
        targets=[EN],
        launcher=launcher,
        prober=no_probe,
        clock=FakeClock(),
        stop_grace_s=0.01,
        warn=lambda _message: None,
        emit=emits.append,
        burned_in=check,
    )


def test_burned_in_coverage_skips_the_file_in_the_watch_loop(tmp_path: Path) -> None:
    """The loop applies a covered verdict as a skip, with a skip line naming coverage."""
    root = tmp_path / "tv"
    root.mkdir()
    (root / "show.mkv").write_bytes(b"video")
    paths, settings = write_home(tmp_path, root)
    launcher = RecordingLauncher()
    emits: list[str] = []
    latin = {
        0: (fragment("Hello"),),
        10_000: (fragment("world"),),
        20_000: (fragment("again"),),
    }
    burned = checker(FakeFrameSource(), FakeEngine(latin))
    loop = build_loop(paths, settings, root, burned.check, launcher, emits)

    code = loop.run(max_iterations=8)

    assert code == 0
    assert launcher.argvs == []
    skips = [line for line in emits if line.startswith("skip ")]
    assert len(skips) == 1
    assert "burned_in coverage=0.25" in skips[0]


def test_detect_false_in_the_watch_loop_never_skips_and_logs_the_check_was_off(
    tmp_path: Path,
) -> None:
    """A file with the check off is queued for a job, and the log says why."""
    root = tmp_path / "tv"
    root.mkdir()
    (root / "show.mkv").write_bytes(b"video")
    paths, settings = write_home(tmp_path, root, detect=False)
    launcher = RecordingLauncher()
    emits: list[str] = []
    burned = checker(FakeFrameSource(), FakeEngine(), detect=False)
    loop = build_loop(paths, settings, root, burned.check, launcher, emits)

    code = loop.run(max_iterations=8)

    assert code == 0
    assert len(launcher.argvs) == 1
    off = [line for line in emits if "burned_in off" in line]
    assert len(off) == 1
    assert "detect = false" in off[0]
    assert [line for line in emits if line.startswith("skip ")] == []


def test_an_ocr_failure_in_the_watch_loop_yields_burned_in_unavailable_and_a_job(
    tmp_path: Path,
) -> None:
    """A file whose OCR fails is generated rather than skipped, with the verdict logged."""
    root = tmp_path / "tv"
    root.mkdir()
    (root / "show.mkv").write_bytes(b"video")
    paths, settings = write_home(tmp_path, root)
    launcher = RecordingLauncher()
    emits: list[str] = []
    burned = checker(FakeFrameSource(), FailingEngine())
    loop = build_loop(paths, settings, root, burned.check, launcher, emits)

    code = loop.run(max_iterations=8)

    assert code == 0
    assert len(launcher.argvs) == 1
    unavailable = [line for line in emits if BURNED_IN_UNAVAILABLE in line]
    assert len(unavailable) == 1
    assert [line for line in emits if line.startswith("skip ")] == []
