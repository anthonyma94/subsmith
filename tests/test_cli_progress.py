"""The CLI's progress view, prelude, log levels and top-level help page.

The model tests use a fake clock so an ETA is an exact number, not a race. The view tests
assert what a terminal sees (one line rewritten with `\\r`), what a pipe sees (one line per
finished step, phase change or throttle, never `\\r`) and what `--json` carries. The
caption and spec tests hold every `StepSpec` to the plain-caption and known-phase rules.
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from subsmith.cli import log, main
from subsmith.cli.help import VERBS, help_text
from subsmith.cli.log import Verbosity, configure_third_party
from subsmith.cli.progress import (
    PRELUDE_DEVICE,
    PRELUDE_ONSCREEN,
    PROGRESS_UNITS,
    STEP_SPECS,
    TRANSCRIBE_PASS_ONE,
    TRANSCRIBE_PASS_TWO,
    PhaseSpec,
    Prelude,
    Progress,
    ProgressView,
    Snapshot,
    Step,
    build_plan,
    event_payload,
    format_duration,
    render_line,
    spec_for,
)
from subsmith.pipeline.run import STAGES


class FakeClock:
    """A monotonic clock the test moves by hand."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def one_target_plan(*, onscreen: bool = False) -> tuple[Step, ...]:
    return build_plan([("en", True)], onscreen=onscreen)


def test_the_plan_is_the_fixed_head_then_translate_fit_write_per_target() -> None:
    plan = build_plan([("en", True), ("de", True), ("ko", False)], onscreen=True)

    assert [step.caption for step in plan] == [
        "checking video streams",
        "extracting the audio",
        "transcribing the speech",
        "picking key terms",
        "rechecking with key terms",
        "reading on-screen text",
        "translating the subtitles",
        "fitting subtitle timing",
        "writing subtitle files",
        "translating the subtitles",
        "fitting subtitle timing",
        "writing subtitle files",
        "fitting subtitle timing",
        "writing subtitle files",
    ]
    assert [step.spec.id for step in plan] == [
        "probe",
        "extract",
        "transcribe",
        "glossary",
        "transcribe",
        "onscreen",
        "translate",
        "fit",
        "write",
        "translate",
        "fit",
        "write",
        "fit",
        "write",
    ]
    assert [step.spec.pass_index for step in plan if step.spec.id == "transcribe"] == [1, 2]
    assert [(step.spec.id, step.target) for step in plan[-8:]] == [
        ("translate", "en"),
        ("fit", "en"),
        ("write", "en"),
        ("translate", "de"),
        ("fit", "de"),
        ("write", "de"),
        ("fit", "ko"),
        ("write", "ko"),
    ]
    assert [step.label for step in one_target_plan(onscreen=False)] == [
        "probe",
        "extract",
        "transcribe 1/2",
        "glossary",
        "transcribe 2/2",
        "translate en",
        "fit en",
        "write en",
    ]


def test_every_caption_is_three_to_five_plain_words_and_every_phase_is_known() -> None:
    jargon = {"probe", "extract", "glossary", "onscreen", "translate", "fit", "write"}
    for spec in STEP_SPECS:
        words = spec.caption.split()
        assert 3 <= len(words) <= 5, spec
        assert spec.caption not in jargon, spec
        assert "/" not in spec.caption, spec
        for phase in spec.phases:
            assert phase.label.strip(), phase
            assert phase.unit is None or phase.unit in PROGRESS_UNITS, phase
    transcribe = [spec for spec in STEP_SPECS if spec.id == "transcribe"]
    assert [(spec.pass_index, spec.caption) for spec in transcribe] == [
        (1, "transcribing the speech"),
        (2, "rechecking with key terms"),
    ]
    assert [(phase.id, phase.label, phase.unit) for phase in transcribe[0].phases] == [
        ("downloading", "downloading model", "bytes"),
        ("loading", "loading model", None),
        ("recognizing", "recognizing", "duration_ms"),
    ]


def test_every_stage_the_pipeline_reports_maps_to_a_defined_spec() -> None:
    passes = 0
    for stage in STAGES:
        if stage == "transcribe":
            passes += 1
            spec = spec_for(stage, passes)
        else:
            spec = spec_for(stage)
        assert spec is not None, stage
        assert spec.id == stage
    assert {spec.id for spec in STEP_SPECS} <= set(STAGES)
    assert spec_for("transcribe") is None
    assert spec_for("transcribe", 3) is None
    assert spec_for("nonsense") is None


def test_a_transcribe_step_reports_its_phases_in_order_with_their_own_label_and_eta() -> None:
    clock = FakeClock()
    progress = Progress(one_target_plan(), clock=clock)
    progress.advance("probe")
    progress.advance("extract")
    clock.advance(1.0)

    downloading = progress.update("transcribe", 0, 1000, pass_index=1, phase="downloading")
    assert downloading is not None and downloading.phase is not None
    assert (downloading.phase.label, downloading.fraction, downloading.eta_ms) == (
        "downloading model",
        0.0,
        None,
    )
    clock.advance(2.0)
    halfway = progress.update("transcribe", 500, 1000, pass_index=1, phase="downloading")
    assert halfway is not None
    # 0.5 of the download took 2 s over two samples, so the remaining 0.5 takes 2 s.
    assert (halfway.fraction, halfway.eta_ms) == (0.5, 2_000)

    clock.advance(1.0)
    loading = progress.update("transcribe", 0, 0, pass_index=1, phase="loading")
    assert loading is not None and loading.phase is not None
    # The finished download never stays on screen at 100% while the model loads.
    assert (loading.phase.label, loading.fraction, loading.eta_ms) == ("loading model", None, None)
    assert (
        render_line(loading)
        == "subsmith-cli: 3/8 transcribing the speech: loading model estimating 4s"
    )

    clock.advance(3.0)
    recognizing = progress.update("transcribe", 1000, 4000, pass_index=1, phase="recognizing")
    assert recognizing is not None and recognizing.phase is not None
    assert (recognizing.phase.label, recognizing.fraction, recognizing.eta_ms) == (
        "recognizing",
        0.25,
        None,
    )
    assert (
        render_line(recognizing)
        == "subsmith-cli: 3/8 transcribing the speech: recognizing 25% estimating 7s"
    )


def test_a_drop_inside_one_phase_never_shows_falling_and_a_phase_change_resets() -> None:
    clock = FakeClock()
    progress = Progress(one_target_plan(), clock=clock)
    progress.advance("probe")
    progress.advance("extract")
    clock.advance(1.0)
    progress.update("transcribe", 800, 1000, pass_index=1, phase="downloading")
    clock.advance(1.0)
    clamped = progress.update("transcribe", 100, 1000, pass_index=1, phase="downloading")
    assert clamped is not None
    # Same phase: the drop heuristic is gone and the displayed percent never falls.
    assert clamped.fraction == 0.8

    loading = progress.update("transcribe", 0, 0, pass_index=1, phase="loading")
    assert loading is not None
    assert "100%" not in render_line(loading)
    assert "loading model" in render_line(loading)
    assert "estimating" in render_line(loading)


def test_a_phases_eta_reads_estimating_until_two_samples_then_uses_the_recent_window() -> None:
    clock = FakeClock()
    progress = Progress(one_target_plan(), clock=clock)
    progress.advance("probe")
    progress.advance("extract")
    clock.advance(5.0)

    first = progress.update("transcribe", 0, 1000, pass_index=1, phase="recognizing")
    assert first is not None
    assert (first.fraction, first.eta_ms) == (0.0, None)
    assert "estimating" in render_line(first)

    clock.advance(1.0)
    second = progress.update("transcribe", 100, 1000, pass_index=1, phase="recognizing")
    assert second is not None
    # 0.1 gained in 1 s, so the remaining 0.9 takes 9 s.
    assert second.eta_ms == 9_000

    clock.advance(1.0)
    third = progress.update("transcribe", 200, 1000, pass_index=1, phase="recognizing")
    assert third is not None
    # 0.2 gained over 2 s: the rate is from the window's first and last sample.
    assert third.eta_ms == 8_000

    # A 30 s pause ages every earlier sample out of the 20 s window, so one sample is left
    # and the line reads estimating again until a second one arrives.
    clock.advance(30.0)
    stale = progress.update("transcribe", 300, 1000, pass_index=1, phase="recognizing")
    assert stale is not None
    assert stale.eta_ms is None
    assert "estimating" in render_line(stale)

    clock.advance(2.0)
    fresh = progress.update("transcribe", 400, 1000, pass_index=1, phase="recognizing")
    assert fresh is not None
    # 0.1 gained in 2 s, so the remaining 0.6 takes 12 s.
    assert fresh.eta_ms == 12_000


def test_two_samples_milliseconds_apart_still_read_estimating() -> None:
    clock = FakeClock()
    progress = Progress(one_target_plan(), clock=clock)
    progress.advance("probe")
    progress.advance("extract")
    clock.advance(5.0)
    progress.update("transcribe", 1000, 100_000, pass_index=1, phase="recognizing")
    clock.advance(0.003)
    burst = progress.update("transcribe", 2000, 100_000, pass_index=1, phase="recognizing")
    assert burst is not None
    assert burst.fraction == 0.02
    assert burst.eta_ms is None
    assert "estimating" in render_line(burst)


def test_an_undefined_stage_or_phase_is_not_shown() -> None:
    clock = FakeClock()
    progress = Progress(one_target_plan(), clock=clock)
    assert progress.update("nonsense", 1, 2) is None
    assert progress.update("transcribe", 1, 2, pass_index=1, phase="nonsense") is None
    assert progress.update("transcribe", 1, 2, pass_index=3, phase="recognizing") is None


def test_an_indeterminate_step_has_no_fraction_and_no_eta() -> None:
    clock = FakeClock()
    progress = Progress(one_target_plan(), clock=clock)
    progress.advance("probe")
    progress.advance("extract")
    progress.advance("transcribe")

    glossary = progress.snapshot()
    assert glossary is not None
    assert (glossary.stage_id, glossary.fraction, glossary.eta_ms) == ("glossary", None, None)
    assert render_line(glossary) == "subsmith-cli: 4/8 picking key terms: estimating 0s"


def test_translation_keeps_its_progress_and_elapsed_while_the_onscreen_step_is_open() -> None:
    """PR-001: an overlapped translate step reports its own fraction, ETA and elapsed."""
    clock = FakeClock()
    progress = Progress(one_target_plan(onscreen=True), clock=clock)
    for stage in ("probe", "extract", "transcribe", "glossary", "transcribe"):
        progress.advance(stage)
    progress.update("translate", 0, 4)
    clock.advance(1.0)
    progress.update("onscreen", 1, 10)
    clock.advance(1.0)
    sample = progress.update("translate", 1, 4)
    assert sample is not None
    assert sample.stage_id == "onscreen"
    clock.advance(2.0)
    progress.update("translate", 2, 4)

    onscreen_done = progress.advance("onscreen")
    assert onscreen_done is not None
    assert (onscreen_done.spec.id, onscreen_done.elapsed_ms) == ("onscreen", 4_000)
    current = progress.snapshot()
    assert current is not None
    assert (current.spec.id, current.fraction, current.eta_ms, current.elapsed_ms) == (
        "translate",
        0.5,
        4_000,
        4_000,
    )
    clock.advance(2.0)
    progress.update("translate", 4, 4)
    translate_done = progress.advance("translate")
    assert translate_done is not None
    assert (translate_done.spec.id, translate_done.elapsed_ms) == ("translate", 6_000)


def test_a_translation_finishing_first_leaves_the_onscreen_step_open_with_its_own_clock() -> None:
    """PR-001: a later step completes without closing the earlier step running beside it."""
    clock = FakeClock()
    progress = Progress(one_target_plan(onscreen=True), clock=clock)
    for stage in ("probe", "extract", "transcribe", "glossary", "transcribe"):
        progress.advance(stage)
    clock.advance(1.0)
    progress.update("onscreen", 1, 10)
    progress.update("translate", 1, 2)
    clock.advance(2.0)
    progress.update("translate", 2, 2)

    translate_done = progress.advance("translate")
    assert translate_done is not None
    assert (translate_done.spec.id, translate_done.elapsed_ms) == ("translate", 2_000)
    current = progress.current
    assert current is not None
    assert current.spec.id == "onscreen"
    clock.advance(2.0)

    onscreen_done = progress.advance("onscreen")
    assert onscreen_done is not None
    assert (onscreen_done.spec.id, onscreen_done.elapsed_ms) == ("onscreen", 5_000)
    following = progress.current
    assert following is not None
    assert following.spec.id == "fit"


def test_the_piped_view_prints_one_caption_line_per_finished_step_and_phase_change() -> None:
    clock = FakeClock()
    progress = Progress(one_target_plan(), clock=clock)
    out = io.StringIO()
    view = ProgressView(progress, human_stream=out, clock=clock, ticker=False)
    view.start()
    assert out.getvalue() == ""

    view.advance("probe")
    view.advance("extract")
    assert out.getvalue().splitlines() == [
        "subsmith-cli: 1/8 checking video streams: 100% 0s",
        "subsmith-cli: 2/8 extracting the audio: 100% 0s",
    ]

    clock.advance(3.0)
    first = view.update("transcribe", 250, 1000, pass_index=1, phase="downloading")
    assert first is not None
    assert out.getvalue().splitlines()[-1] == (
        "subsmith-cli: 3/8 transcribing the speech: downloading model 25% estimating 3s"
    )

    clock.advance(1.0)
    view.update("transcribe", 500, 1000, pass_index=1, phase="downloading")
    # Inside the 2 s pipe throttle and the same phase: no new line.
    assert len(out.getvalue().splitlines()) == 3

    clock.advance(1.0)
    view.update("transcribe", 0, 0, pass_index=1, phase="loading")
    assert out.getvalue().splitlines()[-1] == (
        "subsmith-cli: 3/8 transcribing the speech: loading model estimating 5s"
    )

    clock.advance(1.0)
    view.update("transcribe", 1000, 4000, pass_index=1, phase="recognizing")
    assert out.getvalue().splitlines()[-1] == (
        "subsmith-cli: 3/8 transcribing the speech: recognizing 25% estimating 6s"
    )
    assert "\r" not in out.getvalue()


def test_a_piped_refresh_emits_one_line_and_json_event_per_elapsed_two_seconds() -> None:
    """The background ticker's step is deterministic through `refresh` and a fake clock."""
    clock = FakeClock()
    progress = Progress(one_target_plan(), clock=clock)
    out = io.StringIO()
    events: list[dict[str, Any]] = []
    view = ProgressView(
        progress, human_stream=out, json_emit=events.append, clock=clock, ticker=False
    )
    view.start()
    view.refresh()
    assert out.getvalue() == ""
    assert events == []

    clock.advance(2.0)
    view.refresh()
    assert out.getvalue().splitlines() == [
        "subsmith-cli: 1/8 checking video streams: estimating 2s"
    ]
    assert events[-1] == {
        "event": "stage",
        "stage": "probe",
        "stage_id": "probe",
        "pass": None,
        "caption": "checking video streams",
        "phase": None,
        "status": "running",
        "step": 1,
        "total": 8,
        "fraction": None,
        "eta_ms": None,
        "elapsed_ms": 2_000,
    }
    clock.advance(1.0)
    view.refresh()
    # Inside the 2 s pipe throttle: no second line or event.
    assert len(events) == 1
    clock.advance(1.0)
    view.refresh()
    assert len(events) == 2
    assert events[-1]["elapsed_ms"] == 4_000


def test_the_terminal_view_rewrites_one_line_with_carriage_returns() -> None:
    clock = FakeClock()
    progress = Progress(one_target_plan(), clock=clock)
    out = io.StringIO()
    view = ProgressView(progress, human_stream=out, clock=clock, terminal=True, ticker=False)
    view.start()
    assert out.getvalue().startswith("\rsubsmith-cli: 1/8 checking video streams: estimating 0s")
    assert "\n" not in out.getvalue()

    clock.advance(1.5)
    view.advance("probe")
    assert "\rsubsmith-cli: 1/8 checking video streams: 100% 2s" in out.getvalue()
    assert out.getvalue().endswith("\n")
    view.close()
    assert out.getvalue().endswith("\n")


def test_verbose_timing_starts_on_a_new_line_after_the_finished_terminal_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """stdout and stderr share a terminal; the timing line must not land on the open line."""
    shared = io.StringIO()
    monkeypatch.setattr(sys, "stderr", shared)
    monkeypatch.setattr(log, "_current", Verbosity.VERBOSE)
    clock = FakeClock()
    progress = Progress(one_target_plan(), clock=clock)
    view = ProgressView(
        progress,
        human_stream=shared,
        clock=clock,
        terminal=True,
        verbose=True,
        ticker=False,
    )
    view.start()
    clock.advance(1.5)
    view.advance("probe")
    view.close()

    lines = shared.getvalue().split("\n")
    assert "subsmith-cli: 1/8 checking video streams: 100% 2s" in lines[0]
    assert lines[1] == "subsmith-cli: step 1/8 checking video streams: 1.50s"


def test_json_events_keep_the_old_fields_and_add_caption_phase_stage_id_and_pass() -> None:
    clock = FakeClock()
    progress = Progress(one_target_plan(), clock=clock)
    events: list[dict[str, Any]] = []
    view = ProgressView(
        progress,
        human_stream=io.StringIO(),
        json_emit=events.append,
        clock=clock,
        ticker=False,
    )
    view.start()
    view.advance("probe")
    view.advance("extract")
    clock.advance(2.0)
    view.update("transcribe", 250, 1000, pass_index=1, phase="recognizing")

    running = events[-1]
    assert running == {
        "event": "stage",
        "stage": "transcribe 1/2",
        "stage_id": "transcribe",
        "pass": 1,
        "caption": "transcribing the speech",
        "phase": "recognizing",
        "status": "running",
        "step": 3,
        "total": 8,
        "fraction": 0.25,
        "eta_ms": None,
        "elapsed_ms": 2_000,
    }

    done = view.advance("transcribe")
    assert done is not None
    final = events[-1]
    assert (final["status"], final["fraction"], final["eta_ms"]) == ("ok", 1.0, 0)
    assert (final["stage"], final["stage_id"], final["pass"]) == ("transcribe 1/2", "transcribe", 1)
    assert final["caption"] == "transcribing the speech"

    view.advance("glossary")
    glossary = events[-1]
    assert (glossary["stage"], glossary["stage_id"], glossary["pass"], glossary["phase"]) == (
        "glossary",
        "glossary",
        None,
        None,
    )
    assert glossary["caption"] == "picking key terms"


def test_a_step_payload_and_line_name_the_caption_phase_count_percent_and_estimate() -> None:
    snapshot = Snapshot(
        step=3,
        total=9,
        spec=TRANSCRIBE_PASS_ONE,
        phase=PhaseSpec("downloading", "downloading model", "bytes"),
        fraction=0.45,
        eta_ms=12_000,
        elapsed_ms=8_000,
    )

    assert render_line(snapshot) == (
        "subsmith-cli: 3/9 transcribing the speech: downloading model 45% eta 12s"
    )
    assert event_payload(snapshot) == {
        "event": "stage",
        "stage": "transcribe 1/2",
        "stage_id": "transcribe",
        "pass": 1,
        "caption": "transcribing the speech",
        "phase": "downloading model",
        "status": "running",
        "step": 3,
        "total": 9,
        "fraction": 0.45,
        "eta_ms": 12_000,
        "elapsed_ms": 8_000,
    }
    assert TRANSCRIBE_PASS_TWO.caption == "rechecking with key terms"


def test_format_duration_adds_hours_and_the_step_and_eta_lines_share_it() -> None:
    assert format_duration(0) == "0s"
    assert format_duration(42_000) == "42s"
    assert format_duration(65_000) == "1m05s"
    assert format_duration(3_600_000) == "1h00m00s"
    assert format_duration(3_725_000) == "1h02m05s"

    finished = Snapshot(
        step=9,
        total=9,
        spec=STEP_SPECS[-1],
        fraction=1.0,
        eta_ms=0,
        elapsed_ms=3_725_000,
        done=True,
    )
    assert render_line(finished) == "subsmith-cli: 9/9 writing subtitle files: 100% 1h02m05s"

    estimating = Snapshot(
        step=3,
        total=9,
        spec=TRANSCRIBE_PASS_ONE,
        phase=PhaseSpec("downloading", "downloading model", "bytes"),
        fraction=0.5,
        eta_ms=3_725_000,
        elapsed_ms=3_725_000,
    )
    assert render_line(estimating) == (
        "subsmith-cli: 3/9 transcribing the speech: downloading model 50% eta 1h02m05s"
    )


def test_the_prelude_line_names_each_startup_phase_with_wheel_percent_and_eta() -> None:
    clock = FakeClock()
    out = io.StringIO()
    prelude = Prelude(human_stream=out, clock=clock, piped_interval_s=0.0, ticker=False)
    prelude.start(PRELUDE_DEVICE)
    assert out.getvalue().splitlines() == [
        "subsmith-cli: preparing the run: checking the device 0s"
    ]

    clock.advance(1.0)
    prelude.download("cublas-12.whl", 500, 1000)
    assert out.getvalue().splitlines()[-1] == (
        "subsmith-cli: preparing the run: checking the device: cublas-12.whl 50% estimating 1s"
    )
    clock.advance(1.0)
    prelude.download("cublas-12.whl", 750, 1000)
    # 0.25 gained in 1 s, so the remaining 0.25 takes 1 s.
    assert out.getvalue().splitlines()[-1] == (
        "subsmith-cli: preparing the run: checking the device: cublas-12.whl 75% eta 1s"
    )

    clock.advance(1.0)
    prelude.phase(PRELUDE_ONSCREEN)
    assert out.getvalue().splitlines()[-1] == (
        "subsmith-cli: preparing the run: loading on-screen models 3s"
    )
    prelude.close()
    assert all("preparing the run" not in step.caption for step in STEP_SPECS)
    assert len(build_plan([("en", True)], onscreen=False)) == 8


def test_the_prelude_refresh_emits_a_throttled_elapsed_line() -> None:
    """The prelude ticker's step through `refresh`: same throttle, fake clock."""
    clock = FakeClock()
    out = io.StringIO()
    prelude = Prelude(human_stream=out, clock=clock, ticker=False)
    prelude.start(PRELUDE_DEVICE)
    prelude.refresh()
    clock.advance(1.0)
    prelude.refresh()
    assert out.getvalue().splitlines() == [
        "subsmith-cli: preparing the run: checking the device 0s"
    ]
    clock.advance(1.0)
    prelude.refresh()
    assert out.getvalue().splitlines() == [
        "subsmith-cli: preparing the run: checking the device 0s",
        "subsmith-cli: preparing the run: checking the device 2s",
    ]
    prelude.close()


def test_the_first_byte_of_a_new_download_is_written_at_once() -> None:
    clock = FakeClock()
    out = io.StringIO()
    prelude = Prelude(human_stream=out, clock=clock, ticker=False)
    prelude.start(PRELUDE_DEVICE)
    clock.advance(0.1)
    prelude.download("cublas-12.whl", 250, 1000)
    assert out.getvalue().splitlines()[-1] == (
        "subsmith-cli: preparing the run: checking the device: cublas-12.whl 25% estimating 0s"
    )


def test_the_prelude_terminal_line_is_rewritten_and_the_quiet_prelude_writes_nothing() -> None:
    clock = FakeClock()
    out = io.StringIO()
    prelude = Prelude(
        human_stream=out,
        clock=clock,
        terminal=True,
        terminal_interval_s=0.0,
        ticker=False,
    )
    prelude.start(PRELUDE_DEVICE)
    clock.advance(1.0)
    prelude.phase(PRELUDE_ONSCREEN)
    assert out.getvalue().startswith("\rsubsmith-cli: preparing the run: checking the device 0s")
    assert "\rsubsmith-cli: preparing the run: loading on-screen models 1s" in out.getvalue()
    prelude.close()
    assert out.getvalue().endswith("\n")

    silent = io.StringIO()
    quiet = Prelude(human_stream=silent, enabled=False, ticker=False)
    quiet.start(PRELUDE_DEVICE)
    quiet.download("wheel.whl", 1, 2)
    quiet.phase(PRELUDE_ONSCREEN)
    quiet.close()
    assert silent.getvalue() == ""


def test_ending_the_prelude_line_puts_the_next_writer_on_a_fresh_terminal_line() -> None:
    """PR-001: a notice printed after `end_line` cannot land on the rewritten prelude line."""
    clock = FakeClock()
    out = io.StringIO()
    prelude = Prelude(human_stream=out, clock=clock, terminal=True, ticker=False)
    prelude.start(PRELUDE_DEVICE)
    clock.advance(1.0)
    prelude.phase(PRELUDE_ONSCREEN)
    prelude.end_line()
    print("subsmith-cli: reading on-screen text: installed rec.onnx", file=out)
    # Ending an already ended line, and closing afterwards, change nothing.
    prelude.end_line()
    prelude.close()

    rendered = out.getvalue()
    assert rendered.startswith("\rsubsmith-cli: preparing the run: checking the device 0s")
    assert "\nsubsmith-cli: reading on-screen text: installed rec.onnx\n" in rendered
    assert "loading on-screen models 1s\n" in rendered
    assert "1ssubsmith-cli" not in rendered
    assert rendered.endswith("installed rec.onnx\n")


def test_a_notice_breaks_the_live_progress_line_and_the_next_sample_redraws_below_it() -> None:
    """PR-005: a notice printed during a step starts on its own line, not on the step line."""
    clock = FakeClock()
    progress = Progress(one_target_plan(onscreen=True), clock=clock)
    out = io.StringIO()
    view = ProgressView(
        progress,
        human_stream=out,
        clock=clock,
        terminal=True,
        terminal_interval_s=0.0,
        ticker=False,
    )
    view.start()
    for stage in ("probe", "extract", "transcribe", "glossary", "transcribe"):
        view.advance(stage)
    clock.advance(1.0)
    view.update("onscreen", 5, 10)
    view.notice("subsmith-cli: reading on-screen text: installed rec.onnx")
    clock.advance(1.0)
    view.update("onscreen", 8, 10)
    view.close()

    rendered = out.getvalue()
    assert "\nsubsmith-cli: reading on-screen text: installed rec.onnx\n" in rendered
    assert "installed rec.onnx\n\rsubsmith-cli: 6/9 reading on-screen text:" in rendered
    # The notice is never glued to the open step line it interrupted.
    assert "6/9 reading on-screen text: 50% estimating 1s\n" in rendered
    assert "50% estimating 1ssubsmith-cli" not in rendered


def test_the_quiet_view_emits_nothing() -> None:
    clock = FakeClock()
    progress = Progress(one_target_plan(), clock=clock)
    out = io.StringIO()
    events: list[dict[str, Any]] = []
    view = ProgressView(
        progress,
        human_stream=out,
        json_emit=events.append,
        clock=clock,
        enabled=False,
        ticker=False,
    )
    view.start()
    view.advance("probe")
    view.update("transcribe", 100, 1000, pass_index=1, phase="downloading")

    assert out.getvalue() == ""
    assert events == []


# --- verbosity and third-party noise ----------------------------------------------------


def test_default_verbosity_silences_third_party_warnings_and_verbose_restores_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    fake = ModuleType("onnxruntime")
    fake_module: Any = fake
    fake_module.set_default_logger_severity = lambda value: calls.append(f"onnx:{value}")
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    from huggingface_hub.utils import logging as hub_logging

    monkeypatch.setattr(hub_logging, "set_verbosity_error", lambda: calls.append("hf:error"))
    monkeypatch.setattr(hub_logging, "set_verbosity_warning", lambda: calls.append("hf:warning"))
    monkeypatch.setenv("HF_HUB_DISABLE_PROGRESS_BARS", "original")

    configure_third_party(Verbosity.INFO)
    assert calls == ["hf:error"]
    assert os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] == "1"

    calls.clear()
    configure_third_party(Verbosity.VERBOSE)
    assert calls == ["hf:warning"]
    assert os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] == "0"


def test_the_onnx_severity_is_error_by_default_and_warning_when_verbose() -> None:
    try:
        log.set_verbosity(Verbosity.QUIET)
        assert log.onnx_severity() == 3
        log.set_verbosity(Verbosity.INFO)
        assert log.onnx_severity() == 3
        log.set_verbosity(Verbosity.VERBOSE)
        assert log.onnx_severity() == 2
    finally:
        log.set_verbosity(Verbosity.INFO)


def test_the_global_flags_set_the_level_for_the_verb(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def ignore(level: Verbosity | None = None) -> None:
        return None

    monkeypatch.setattr(log, "configure_third_party", ignore)
    cases: list[tuple[list[str], Verbosity]] = [
        (["languages"], Verbosity.INFO),
        (["--verbose", "languages"], Verbosity.VERBOSE),
        (["--quiet", "languages"], Verbosity.QUIET),
    ]
    try:
        for arguments, expected in cases:
            capsys.readouterr()
            assert main(arguments) == 0
            assert log.verbosity() is expected
    finally:
        log.set_verbosity(Verbosity.INFO)
        capsys.readouterr()

    assert main(["--verbose", "--quiet", "languages"]) == 2
    assert "cannot both be set" in capsys.readouterr().err


# --- the help page ----------------------------------------------------------------------


def test_help_and_short_help_print_the_top_level_page_with_every_verb_and_exit_zero(
    capsys: pytest.CaptureFixture[str],
) -> None:
    for arguments in (["--help"], ["-h"], ["help"]):
        capsys.readouterr()
        code = main(arguments)
        captured = capsys.readouterr()
        assert code == 0, captured.err
        assert captured.err == ""
        assert "usage: subsmith-cli" in captured.out
        for verb in VERBS:
            assert verb in captured.out, verb
        assert "--home" in captured.out
        assert "--verbose" in captured.out
        assert "--quiet" in captured.out
        assert "examples:" in captured.out
        assert "exit codes:" in captured.out
        assert captured.out == help_text()


def test_help_with_a_verb_prints_that_verbs_own_help_and_an_unknown_verb_exits_two(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["help", "run"])
    run_help = capsys.readouterr()
    assert code == 0, run_help.err
    assert "usage: subsmith-cli run" in run_help.out
    assert "--source" not in run_help.out

    code = main(["help", "settings", "init"])
    init_help = capsys.readouterr()
    assert code == 0, init_help.err
    assert "usage: subsmith-cli settings init" in init_help.out

    code = main(["run", "--help"])
    direct = capsys.readouterr()
    assert code == 0, direct.err
    assert "usage: subsmith-cli run" in direct.out
    assert "Turn one or more videos" in direct.out

    code = main(["help", "nonsense"])
    unknown = capsys.readouterr()
    assert code == 2
    assert "nonsense" in unknown.err

    code = main([])
    bare = capsys.readouterr()
    assert code == 2
    assert "name a verb" in bare.err


def test_run_help_lists_run_ocr_with_its_engine_values(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """ROC34.1: run --help and help run name local and off on the --run-ocr line."""
    for arguments in (["run", "--help"], ["help", "run"]):
        code = main(arguments)
        captured = capsys.readouterr()
        assert code == 0, captured.err
        assert "usage: subsmith-cli run" in captured.out
        flag_lines = [line for line in captured.out.splitlines() if "--run-ocr" in line]
        assert flag_lines, captured.out
        assert any(
            "local" in line and "off" in line and "llm" not in line for line in flag_lines
        ), captured.out
        assert "llm" not in captured.out


def test_readme_run_flags_list_run_ocr_with_its_engine_values() -> None:
    """ROC34.4: README's run-flags list names --run-ocr with its local and off values.

    Static guard because no runtime check reads README: the run help test protects
    `run --help`, not the documentation a user reads before running the command.
    """
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    lines = readme.splitlines()
    start = lines.index("Flags that change one run:")
    bullets: list[str] = []
    for line in lines[start + 1 :]:
        if line.startswith("- "):
            bullets.append(line)
        elif line.startswith("  ") and bullets:
            bullets[-1] = f"{bullets[-1]} {line.strip()}"
        elif line.strip():
            break
    run_ocr = [bullet for bullet in bullets if "--run-ocr" in bullet]
    assert len(run_ocr) == 1, bullets
    assert "local" in run_ocr[0] and "off" in run_ocr[0], run_ocr[0]
    assert "llm" not in run_ocr[0]


def test_progress_view_defaults_are_sane() -> None:
    # A plan with no steps is a programming error, not a silent empty view.
    with pytest.raises(ValueError, match="at least one step"):
        Progress(())
