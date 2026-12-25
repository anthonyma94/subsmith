"""The CLI's progress view, log levels and top-level help page.

The model tests use a fake clock so an ETA is an exact number, not a race. The view tests
assert what a terminal sees (one line rewritten with `\\r`), what a pipe sees (one line per
finished step plus throttled running lines, never `\\r`) and what `--json` carries. The
verbosity tests prove the third-party switches are set at the default level and restored
under `--verbose`.
"""

from __future__ import annotations

import io
import os
import sys
from types import ModuleType
from typing import Any

import pytest

from subsmith.cli import log, main
from subsmith.cli.help import VERBS, help_text
from subsmith.cli.log import Verbosity, configure_third_party
from subsmith.cli.progress import (
    Progress,
    ProgressView,
    Snapshot,
    Step,
    build_plan,
    event_payload,
    render_line,
)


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


# --- the plan ---------------------------------------------------------------------------


def test_the_plan_is_the_fixed_head_then_translate_fit_write_per_target() -> None:
    plan = build_plan([("en", True), ("de", True), ("ko", False)], onscreen=True)

    assert [step.label for step in plan] == [
        "probe",
        "extract",
        "transcribe 1/2",
        "glossary",
        "transcribe 2/2",
        "onscreen",
        "translate en",
        "fit en",
        "write en",
        "translate de",
        "fit de",
        "write de",
        "fit ko",
        "write ko",
    ]
    assert [step.stage for step in one_target_plan(onscreen=False)] == [
        "probe",
        "extract",
        "transcribe 1/2",
        "glossary",
        "transcribe 2/2",
        "translate",
        "fit",
        "write",
    ]


# --- the ETA ----------------------------------------------------------------------------


def test_eta_is_estimating_until_a_sample_then_follows_that_steps_rate() -> None:
    clock = FakeClock()
    progress = Progress(one_target_plan(), clock=clock)
    progress.advance("probe")
    progress.advance("extract")
    clock.advance(1.0)

    waiting = progress.update("transcribe 1/2", 0, 1000)
    assert waiting is not None
    assert (waiting.fraction, waiting.eta_ms) == (0.0, None)

    clock.advance(4.0)
    first_sample = progress.update("transcribe 1/2", 250, 1000)
    assert first_sample is not None
    assert first_sample.fraction == 0.25
    assert first_sample.eta_ms == 15_000

    clock.advance(5.0)
    later = progress.update("transcribe 1/2", 500, 1000)
    assert later is not None
    # 0.5 of the step took 10 s of measured time, so the remaining 0.5 takes 10 s.
    assert later.eta_ms == 10_000

    finished = progress.advance("transcribe 1/2")
    assert finished is not None
    assert (finished.fraction, finished.eta_ms, finished.done) == (1.0, 0, True)


def test_a_fraction_drop_starts_a_new_phase_and_recomputes_the_eta() -> None:
    clock = FakeClock()
    progress = Progress(one_target_plan(), clock=clock)
    progress.advance("probe")
    progress.advance("extract")
    clock.advance(10.0)
    progress.update("transcribe 1/2", 800, 1000)

    clock.advance(1.0)
    reset = progress.update("transcribe 1/2", 100, 1000)
    assert reset is not None
    assert reset.fraction == 0.1
    assert reset.eta_ms is None

    clock.advance(1.0)
    grown = progress.update("transcribe 1/2", 200, 1000)
    assert grown is not None
    # After the reset the phase gained 0.1 in 1 s, so the remaining 0.8 takes 8 s.
    assert grown.eta_ms == 8_000


def test_an_indeterminate_step_has_no_fraction_and_no_eta() -> None:
    clock = FakeClock()
    progress = Progress(one_target_plan(), clock=clock)
    progress.advance("probe")
    progress.advance("extract")
    progress.advance("transcribe 1/2")

    glossary = progress.snapshot()
    assert glossary is not None
    assert (glossary.stage, glossary.fraction, glossary.eta_ms) == ("glossary", None, None)
    assert render_line(glossary).endswith("glossary: 4/8 estimating 0s")


# --- the view ---------------------------------------------------------------------------


def test_the_piped_view_emits_one_line_per_finished_step_and_throttles_progress() -> None:
    clock = FakeClock()
    progress = Progress(one_target_plan(), clock=clock)
    out = io.StringIO()
    view = ProgressView(progress, human_stream=out, clock=clock, ticker=False)
    view.start()
    assert out.getvalue() == ""

    view.advance("probe")
    view.advance("extract")
    clock.advance(1.0)
    view.update("transcribe 1/2", 100, 1000)
    assert out.getvalue().splitlines()[-1] == "subsmith-cli: extract: 2/8 100% 0s"

    clock.advance(1.0)
    view.update("transcribe 1/2", 200, 1000)
    lines = out.getvalue().splitlines()
    assert len(lines) == 3
    assert lines[-1] == "subsmith-cli: transcribe 1/2: 3/8 20% eta 8s"
    assert "\r" not in out.getvalue()


def test_the_terminal_view_rewrites_one_line_with_carriage_returns() -> None:
    clock = FakeClock()
    progress = Progress(one_target_plan(), clock=clock)
    out = io.StringIO()
    view = ProgressView(progress, human_stream=out, clock=clock, terminal=True, ticker=False)
    view.start()
    assert out.getvalue().startswith("\rsubsmith-cli: probe: 1/8 estimating")
    assert "\n" not in out.getvalue()

    clock.advance(1.5)
    view.advance("probe")
    assert "\rsubsmith-cli: probe: 1/8 100% 2s" in out.getvalue()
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
    assert "subsmith-cli: probe: 1/8 100% 2s" in lines[0]
    assert lines[1] == "subsmith-cli: step 1/8 probe: 1.50s"


def test_json_events_carry_stage_step_total_fraction_and_eta() -> None:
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
    view.update("transcribe 1/2", 250, 1000)

    running = events[-1]
    assert running["event"] == "stage"
    assert (running["stage"], running["status"], running["step"], running["total"]) == (
        "transcribe 1/2",
        "running",
        3,
        8,
    )
    assert (running["fraction"], running["eta_ms"]) == (0.25, 6000)

    done = view.advance("transcribe 1/2")
    assert done is not None
    final = events[-1]
    assert (final["status"], final["fraction"], final["eta_ms"]) == ("ok", 1.0, 0)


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
    view.update("transcribe 1/2", 100, 1000)

    assert out.getvalue() == ""
    assert events == []


def test_a_step_payload_and_line_name_the_stage_count_percent_and_estimate() -> None:
    snapshot = Snapshot(
        step=3,
        total=9,
        stage="transcribe 1/2",
        target="",
        fraction=0.45,
        eta_ms=12_000,
        elapsed_ms=8_000,
    )

    assert render_line(snapshot) == "subsmith-cli: transcribe 1/2: 3/9 45% eta 12s"
    assert event_payload(snapshot) == {
        "event": "stage",
        "stage": "transcribe 1/2",
        "status": "running",
        "step": 3,
        "total": 9,
        "fraction": 0.45,
        "eta_ms": 12_000,
        "elapsed_ms": 8_000,
    }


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
    assert "--source" in run_help.out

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


def test_progress_view_defaults_are_sane() -> None:
    # A plan with no steps is a programming error, not a silent empty view.
    with pytest.raises(ValueError, match="at least one step"):
        Progress(())
