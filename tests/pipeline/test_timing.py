"""Timing counters: call count, total wall time and longest call for each named span."""

from pathlib import Path
from typing import Any

from subsmith.pipeline import timing


class FakeClock:
    """A stand-in for the time module whose perf_counter answers from a script."""

    def __init__(self, readings: list[float]) -> None:
        self._readings = list(readings)

    def perf_counter(self) -> float:
        return self._readings.pop(0)


class RefusingClock:
    """A clock that fails if timing reads it while the switch is off."""

    def perf_counter(self) -> float:
        raise AssertionError("timing read the clock while it was switched off")


def test_a_span_records_its_call_count_total_and_longest_wall_time(
    monkeypatch: Any,
) -> None:
    # Three spans: two under gateway_translate (2.0 s and 3.0 s) and one under
    # gateway_localize (0.5 s). The longest single call is not the total.
    monkeypatch.setattr(timing, "time", FakeClock([0.0, 2.0, 10.0, 10.5, 20.0, 23.0]))
    monkeypatch.setenv(timing.ENV_VAR, "1")
    timing.reset()
    try:
        with timing.timed("gateway_translate"):
            pass
        with timing.timed("gateway_localize"):
            pass
        with timing.timed("gateway_translate"):
            pass
        spans = timing.report()
    finally:
        timing.reset()

    assert spans == {
        "gateway_localize": {"calls": 1, "total_s": 0.5, "max_s": 0.5},
        "gateway_translate": {"calls": 2, "total_s": 5.0, "max_s": 3.0},
    }


def test_timing_switch_off_reads_no_clock_and_writes_no_file(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.delenv(timing.ENV_VAR, raising=False)
    monkeypatch.setattr(timing, "time", RefusingClock())
    timing.reset()
    with timing.timed("whisper_pass1"):
        pass

    assert timing.report() == {}
    assert timing.write(tmp_path) is None
    assert list(tmp_path.iterdir()) == []
