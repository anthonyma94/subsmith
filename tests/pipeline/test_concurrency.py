"""Concurrent per-line work, the adaptive provider limiter, and the on-screen overlap.

The provider limiter is driven through the real `OpenAIChatClient` with a scripted SDK
boundary and injected sleep/clock seams, so no test sleeps or reads the wall clock. The
pipeline tests drive the real `run_job` with thread-safe fakes and threading events: the
per-line repair, re-translation and rescue chains meet barriers, their completion order is
forced to differ, and the subtitles, QA report and glossary must still match the serial
line order. The on-screen read is proven to overlap translation and the reviewer with an
ocr fake that waits for the reviewer before it finishes.
"""

from __future__ import annotations

import ast
import json
import threading
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from subsmith.languages import load_pair
from subsmith.onscreen import OnscreenStage
from subsmith.pipeline import timing
from subsmith.pipeline.audit import AuditFlag
from subsmith.pipeline.concurrency import (
    INITIAL_CONCURRENCY,
    MAX_CONCURRENCY,
    DecodeGate,
    ProviderLimiter,
    WorkPool,
    limiter_for,
    reset_limiters,
)
from subsmith.pipeline.localization import LineFlag
from subsmith.pipeline.openai_client import JSON_OBJECT, OpenAIChatClient
from subsmith.pipeline.repair import RepairCandidate
from subsmith.pipeline.rescue import RescueAction, rescue_lines
from subsmith.pipeline.run import run_job
from subsmith.pipeline.translate import RequestFailed
from subsmith.pipeline.types import EngineName, JobConfig, Segment
from tests.fakes import (
    GOLDEN_SEGMENTS,
    GOLDEN_TRANSLATIONS,
    FakeMediaRunner,
    FakeRescueTools,
    FakeTranscriber,
    FakeTranslator,
)
from tests.onscreen.fakes import FakeFrameSource, fragment


@pytest.fixture(autouse=True)
def _fresh_limiters() -> Any:
    reset_limiters()
    yield
    reset_limiters()


def make_job(tmp_path: Path) -> JobConfig:
    source = tmp_path / "input.mkv"
    source.write_bytes(b"not really media")
    return JobConfig(
        input_path=source,
        job_dir=tmp_path / "job",
        source_lang="ko",
        target_lang="en",
        model="tiny",
        device="cpu",
    )


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# --- the provider limiter: five at first, one slot at a time, bounded recovery -------


class HttpFailure(Exception):
    """An SDK-shaped failure carrying a status code and optional reply headers."""

    def __init__(
        self,
        status: int,
        detail: str = "upstream failure",
        *,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(f"Error code: {status} - {detail}")
        self.status_code = status
        self.response = SimpleNamespace(status_code=status, headers=dict(headers or {}))


class ScriptedSDK:
    """The minimal `openai.OpenAI` shape, answering from a script and counting calls."""

    def __init__(self, replies: Sequence[str | Exception]) -> None:
        self.replies = list(replies)
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **_request: Any) -> Any:
        self.calls += 1
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])


def limiter_client(
    sdk: ScriptedSDK,
    *,
    base_url: str,
    delays: list[float] | None = None,
    now: float = 0.0,
    jitter: float = 0.5,
) -> OpenAIChatClient:
    recorded = delays if delays is not None else []
    return OpenAIChatClient(
        base_url=base_url,
        api_key="test-key",
        model="test-model",
        client_factory=lambda **_kwargs: sdk,
        sleep=recorded.append,
        now=lambda: now,
        jitter=lambda: jitter,
    )


def test_provider_starts_at_five_and_ramps_one_slot_at_a_time() -> None:
    first = limiter_for("https://provider-a.test/v1")
    second = limiter_for("https://provider-b.test/v1")
    assert first is limiter_for("https://provider-a.test/v1")
    assert first is not second
    assert first.allowed == INITIAL_CONCURRENCY == 5
    assert MAX_CONCURRENCY == 10

    held = [first.slot() for _ in range(5)]
    for slot in held:
        slot.__enter__()
    acquired = threading.Event()

    def sixth() -> None:
        with first.slot():
            acquired.set()

    waiter = threading.Thread(target=sixth)
    waiter.start()
    try:
        assert not acquired.wait(0.1)
    finally:
        for slot in held:
            slot.__exit__(None, None, None)
    assert acquired.wait(2.0)
    waiter.join(2.0)
    assert not waiter.is_alive()

    ramping = ProviderLimiter()
    for _ in range(3):
        ramping.success()
        assert ramping.allowed == 5
    ramping.success()
    assert ramping.allowed == 6
    for _ in range(4):
        ramping.success()
    assert ramping.allowed == 7
    for _ in range(100):
        ramping.success()
    assert ramping.allowed == MAX_CONCURRENCY == 10

    ramping.rate_limited()
    assert ramping.allowed == 5
    for _ in range(4):
        ramping.success()
    assert ramping.allowed == 6

    reduced = ProviderLimiter()
    reduced.rate_limited()
    assert reduced.allowed == 2
    for _ in range(4):
        reduced.success()
    assert reduced.allowed == 3

    sdk = ScriptedSDK(["ok"])
    client = limiter_client(sdk, base_url="https://ramp.test/v1")
    assert (
        client.complete(({"role": "user", "content": "{}"},), response_format=JSON_OBJECT) == "ok"
    )
    assert limiter_for("https://ramp.test/v1").successes == 1


def test_a_429_halves_capacity_and_honours_retry_after() -> None:
    delays: list[float] = []
    sdk = ScriptedSDK([HttpFailure(429, "slow down", headers={"Retry-After": "2.5"}), "ok"])
    client = limiter_client(sdk, base_url="https://a.test/v1", delays=delays)

    assert client.complete(({"role": "user", "content": "{}"},)) == "ok"
    assert delays == [2.5]
    assert sdk.calls == 2
    limiter = limiter_for("https://a.test/v1")
    assert limiter.allowed == 2
    assert limiter.successes == 1

    reset_limiters()
    now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC).timestamp()
    date_header = "Thu, 01 Jan 2026 12:00:05 GMT"
    date_delays: list[float] = []
    dated = ScriptedSDK([HttpFailure(429, headers={"retry-after": date_header}), "ok"])
    date_client = limiter_client(
        dated, base_url="https://date.test/v1", delays=date_delays, now=now
    )
    assert date_client.complete(({"role": "user", "content": "{}"},)) == "ok"
    assert date_delays == [5.0]

    reset_limiters()
    exhausted_delays: list[float] = []
    failures = ScriptedSDK([HttpFailure(429, "still limited") for _ in range(4)])
    failing = limiter_client(
        failures,
        base_url="https://exhausted.test/v1",
        delays=exhausted_delays,
        jitter=0.5,
    )
    with pytest.raises(RequestFailed, match="still limited"):
        failing.complete(({"role": "user", "content": "{}"},))
    assert failures.calls == 4
    assert exhausted_delays == [0.5, 1.0, 2.0]
    assert limiter_for("https://exhausted.test/v1").allowed == 1

    unreadable = ScriptedSDK([HttpFailure(429, headers={"Retry-After": "soon"}), "ok"])
    unreadable_delays: list[float] = []
    unreadable_client = limiter_client(
        unreadable,
        base_url="https://unreadable.test/v1",
        delays=unreadable_delays,
        jitter=1.0,
    )
    assert unreadable_client.complete(({"role": "user", "content": "{}"},)) == "ok"
    assert unreadable_delays == [1.0]


def test_a_5xx_lowers_capacity_by_one_and_retries() -> None:
    delays: list[float] = []
    sdk = ScriptedSDK([HttpFailure(503), HttpFailure(502), "ok"])
    client = limiter_client(sdk, base_url="https://five.test/v1", delays=delays, jitter=0.5)

    assert client.complete(({"role": "user", "content": "{}"},)) == "ok"
    assert delays == [0.5, 1.0]
    assert sdk.calls == 3
    limiter = limiter_for("https://five.test/v1")
    assert limiter.allowed == 3
    assert limiter.successes == 1

    reset_limiters()
    exhausted = ScriptedSDK([HttpFailure(500) for _ in range(3)])
    failing = limiter_client(exhausted, base_url="https://down.test/v1", delays=[])
    with pytest.raises(RequestFailed, match="Error code: 500"):
        failing.complete(({"role": "user", "content": "{}"},))
    assert exhausted.calls == 3

    floor = ProviderLimiter()
    for _ in range(20):
        floor.server_error()
    assert floor.allowed == 1

    reset_limiters()
    other_delays: list[float] = []
    other = ScriptedSDK([HttpFailure(400, "bad request")])
    client_other = limiter_client(other, base_url="https://other.test/v1", delays=other_delays)
    with pytest.raises(RequestFailed, match="bad request"):
        client_other.complete(({"role": "user", "content": "{}"},))
    assert other.calls == 1
    assert other_delays == []


# --- per-line chains in one pool, merged in input line order ---------------------------


class ScenarioRepairer:
    """Answers the original plus one changed candidate for every decoded line."""

    def candidates(self, segment: Any, *, hotwords: Any = (), flag: Any = None) -> Any:
        return (
            RepairCandidate(
                text=segment.text,
                language=segment.language or "ko",
                start_ms=segment.start_ms,
                end_ms=segment.end_ms,
                words=segment.words,
                origin="original",
            ),
            RepairCandidate(
                text=f"Repaired {segment.id}",
                language=segment.language or "ko",
                start_ms=segment.start_ms,
                end_ms=segment.end_ms,
                words=segment.words,
                origin="back",
            ),
        )


class ScenarioLocalizer:
    """Flags every line once, then clears a repaired line and signals its clearing."""

    def __init__(self, *, reverse: bool) -> None:
        self.reverse = reverse
        self.cleared = {1: threading.Event(), 2: threading.Event(), 3: threading.Event()}

    def check(
        self,
        segments: Sequence[Segment],
        *,
        context: str = "",
        translations: Mapping[int, str] | None = None,
    ) -> tuple[LineFlag, ...]:
        if len(segments) > 1:
            return tuple(LineFlag(segment.id, f"loc {segment.id}") for segment in segments)
        segment = segments[0]
        if segment.text.startswith("Repaired "):
            if self.reverse and segment.id in (2, 3):
                self.cleared[segment.id].set()
            return ()
        return (LineFlag(segment.id, f"loc {segment.id}"),)


class ScenarioPicker:
    """Picks the repaired candidate for every line; holds line 1 until lines 2 and 3 clear."""

    def __init__(self, localizer: ScenarioLocalizer, *, reverse: bool) -> None:
        self.localizer = localizer
        self.reverse = reverse
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.barrier = threading.Barrier(3, timeout=2.0)

    def pick(
        self,
        segment: Any,
        candidates: Any,
        *,
        context: str = "",
        hotwords: Any = (),
    ) -> int | None:
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            self.barrier.wait()
            if self.reverse and segment.id == 1:
                assert self.localizer.cleared[2].wait(5.0)
                assert self.localizer.cleared[3].wait(5.0)
            return 1
        finally:
            with self.lock:
                self.active -= 1


class ScenarioTranslator:
    """Translates chunks, and runs the flagged-line re-translations through a barrier."""

    def __init__(self, *, reverse: bool) -> None:
        self.reverse = reverse
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.first_attempts: set[int] = set()
        self.barrier = threading.Barrier(3, timeout=2.0)

    def translate(self, request: Any) -> Mapping[str, object]:
        ids = [unit.id for unit in request.units]
        retranslation = len(request.units) == 1 and bool(request.feedback.strip())
        if not retranslation:
            return {str(line_id): f"Initial {line_id}" for line_id in ids}
        line_id = ids[0]
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            first = line_id not in self.first_attempts
            self.first_attempts.add(line_id)
        try:
            if first:
                self.barrier.wait()
            if self.reverse and line_id == 1:
                assert self.reviewer is not None
                assert self.reviewer.recheck_done[2].wait(5.0)
                assert self.reviewer.recheck_done[3].wait(5.0)
            return {str(line_id): f"Draft {line_id}"}
        finally:
            with self.lock:
                self.active -= 1

    reviewer: ScenarioReviewer | None = None


class ScenarioReviewer:
    """Flags every line, clears line 1's re-translation, and keeps 2 and 3 flagged."""

    def __init__(self) -> None:
        self.recheck_done = {1: threading.Event(), 2: threading.Event(), 3: threading.Event()}

    def review(
        self,
        lines: Sequence[Any],
        *,
        context: str = "",
        target_language: str = "",
        glossary: Sequence[Any] = (),
        earlier: Any = None,
    ) -> tuple[LineFlag, ...]:
        if earlier is None:
            return tuple(LineFlag(line.line_id, f"wrong {line.line_id}") for line in lines)
        line = next(line for line in lines if line.line_id == earlier.line_id)
        if line.line_id in self.recheck_done:
            self.recheck_done[line.line_id].set()
        if line.line_id == 1 and line.text == "Draft 1":
            return ()
        return (LineFlag(line.line_id, f"still wrong {line.line_id}"),)


class ScenarioRescueModel:
    """Accepts a new text for each unfixed line; runs the two rescue loops concurrently."""

    def __init__(self, *, reverse: bool) -> None:
        self.reverse = reverse
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.first_attempts: set[int] = set()
        self.barrier = threading.Barrier(2, timeout=2.0)
        self.third_acted = threading.Event()

    def act(self, request: Any) -> Any:
        line_id = request.line_id
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            first = line_id not in self.first_attempts
            self.first_attempts.add(line_id)
        try:
            if first:
                self.barrier.wait()
            if line_id == 3:
                self.third_acted.set()
            if self.reverse and line_id == 2:
                assert self.third_acted.wait(5.0)
            return RescueAction(kind="accept", text=f"Final {line_id}")
        finally:
            with self.lock:
                self.active -= 1


def run_scenario(
    tmp_path: Path, *, reverse: bool
) -> tuple[dict[str, Any], str, str, dict[str, int]]:
    job = make_job(tmp_path)
    localizer = ScenarioLocalizer(reverse=reverse)
    picker = ScenarioPicker(localizer, reverse=reverse)
    translator = ScenarioTranslator(reverse=reverse)
    reviewer = ScenarioReviewer()
    translator.reviewer = reviewer
    rescue_model = ScenarioRescueModel(reverse=reverse)
    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=translator,
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        localizer=localizer,
        picker=picker,
        repairer=ScenarioRepairer(),
        reviewer=reviewer,
        rescue_model=rescue_model,
        rescue_tools=FakeRescueTools(),
    )
    assert result.srt_path is not None
    srt = result.srt_path.read_text(encoding="utf-8")
    glossary = (job.job_dir / "glossary.tsv").read_text(encoding="utf-8")
    qa = read_json(result.qa_path)
    observed = {
        "repair": picker.max_active,
        "retranslate": translator.max_active,
        "rescue": rescue_model.max_active,
    }
    return qa, srt, glossary, observed


def test_per_line_chains_run_in_the_pool_and_match_serial_output(tmp_path: Path) -> None:
    forward = tmp_path / "forward"
    forward.mkdir()
    reverse = tmp_path / "reverse"
    reverse.mkdir()
    qa_forward, srt_forward, glossary_forward, observed_forward = run_scenario(
        forward, reverse=False
    )
    qa_reverse, srt_reverse, glossary_reverse, observed_reverse = run_scenario(
        reverse, reverse=True
    )

    assert srt_forward == srt_reverse
    assert qa_forward == qa_reverse
    assert glossary_forward == glossary_reverse

    assert observed_forward["repair"] == 3
    assert observed_reverse["repair"] == 3
    assert observed_reverse["retranslate"] == 3
    assert observed_reverse["rescue"] == 2

    assert qa_forward["flagged"] == [
        {"id": 1, "reason": "loc 1", "term": "", "rendering": "", "repair": "back"},
        {"id": 2, "reason": "loc 2", "term": "", "rendering": "", "repair": "back"},
        {"id": 3, "reason": "loc 3", "term": "", "rendering": "", "repair": "back"},
    ]
    assert qa_forward["audit"] == [
        {"id": 1, "kind": "meaning", "reason": "wrong 1", "fix": "translated"},
        {"id": 2, "kind": "meaning", "reason": "wrong 2", "fix": "rescued"},
        {"id": 3, "kind": "meaning", "reason": "wrong 3", "fix": "rescued"},
    ]
    assert (
        srt_forward.index("Draft 1") < srt_forward.index("Final 2") < srt_forward.index("Final 3")
    )
    translated = read_json(forward / "job" / "translated.json")
    assert translated["translations"]["2"]["text"] == "Final 2"
    assert translated["translations"]["3"]["text"] == "Final 3"


class GateProbeRepairer:
    """Records how many `candidates` calls overlap; a missing gate would peak at two."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.calls = 0
        self.second_entered = threading.Event()

    def candidates(self, segment: Any, *, hotwords: Any = (), flag: Any = None) -> Any:
        with self.lock:
            self.calls += 1
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            if self.active > 1:
                self.second_entered.set()
        try:
            self.second_entered.wait(0.15)
            return (
                RepairCandidate(
                    text=segment.text,
                    language=segment.language or "ko",
                    start_ms=segment.start_ms,
                    end_ms=segment.end_ms,
                    words=segment.words,
                    origin="original",
                ),
            )
        finally:
            with self.lock:
                self.active -= 1


def test_one_whisper_decode_at_a_time(tmp_path: Path) -> None:
    job = make_job(tmp_path)
    repairer = GateProbeRepairer()
    localizer = ScenarioLocalizer(reverse=False)

    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=ScenarioTranslator(reverse=False),
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        localizer=localizer,
        repairer=repairer,
    )

    assert result.srt_path is not None
    assert repairer.calls == 3
    assert repairer.max_active == 1


class ListenProbeTools:
    """Records overlapping `listen` calls; a missing gate would peak at two."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.second_entered = threading.Event()

    def listen(self, segment: Any, *, language: str = "") -> str | None:
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            if self.active > 1:
                self.second_entered.set()
        try:
            self.second_entered.wait(0.15)
            return f"heard {segment.id}"
        finally:
            with self.lock:
                self.active -= 1

    def translate(self, segment: Any, text: str) -> str | None:
        return f"translated {segment.id}"


class ListenThenAcceptModel:
    """Chooses listen on the first step and accepts the heard text on the second."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.seen: dict[int, int] = {}

    def act(self, request: Any) -> RescueAction:
        with self.lock:
            count = self.seen.get(request.line_id, 0) + 1
            self.seen[request.line_id] = count
            observations = request.observations
        if count == 1:
            return RescueAction(kind="listen", language="ko")
        heard = observations[-1][1]
        return RescueAction(kind="accept", text=heard)


def test_rescue_listens_run_one_decode_at_a_time() -> None:
    tools = ListenProbeTools()
    flags = (AuditFlag(1, "meaning", "wrong"), AuditFlag(2, "meaning", "wrong"))
    with WorkPool(4) as pool:
        accepted, outcomes = rescue_lines(
            GOLDEN_SEGMENTS[:2],
            {1: "old one", 2: "old two"},
            flags,
            tools=tools,
            model=ListenThenAcceptModel(),
            pool=pool,
            decode_gate=DecodeGate(),
        )

    assert tools.max_active == 1
    assert accepted == {1: "heard 1", 2: "heard 2"}
    assert [outcome.line_id for outcome in outcomes] == [1, 2]


class FailingTranslator:
    """Line 3 fails first, line 2 waits for it and fails, line 1 succeeds."""

    def __init__(self) -> None:
        self.third_failed = threading.Event()

    def translate(self, request: Any) -> Mapping[str, object]:
        if len(request.units) == 1 and request.feedback.strip():
            line_id = request.units[0].id
            if line_id == 3:
                self.third_failed.set()
                raise RuntimeError("line three failed")
            if line_id == 2:
                assert self.third_failed.wait(5.0)
                raise RuntimeError("line two failed")
            return {"1": "Draft 1"}
        return {str(unit.id): f"Initial {unit.id}" for unit in request.units}


class CleanOneLineReviewer:
    """Flags all three lines in the first review, then clears every single-line recheck."""

    def review(
        self,
        lines: Sequence[Any],
        *,
        context: str = "",
        target_language: str = "",
        glossary: Sequence[Any] = (),
        earlier: Any = None,
    ) -> tuple[LineFlag, ...]:
        if earlier is None:
            return tuple(LineFlag(line.line_id, f"wrong {line.line_id}") for line in lines)
        return ()


def test_a_failing_worker_raises_the_error_the_serial_loop_would_have_raised(
    tmp_path: Path,
) -> None:
    job = make_job(tmp_path)
    translator = FailingTranslator()

    with pytest.raises(RuntimeError, match="line two failed"):
        run_job(
            job,
            transcriber=FakeTranscriber(),
            translator=translator,
            pair=load_pair("ko", "en"),
            runner=FakeMediaRunner(),
            reviewer=CleanOneLineReviewer(),
        )

    # The successful line's re-translation was not merged into the on-disk artifact.
    translated = read_json(job.job_dir / "translated.json")
    assert translated["translations"]["1"]["text"] == "Initial 1"


# --- the on-screen read overlaps translation and the reviewer --------------------------


class WaitingOcr:
    """Waits inside the first frame read until the reviewer has run."""

    def __init__(self, entered: threading.Event, release: threading.Event) -> None:
        self.entered = entered
        self.release = release
        self.provider = "cpu"
        self.lock = threading.Lock()
        self.waiting = False
        self.waited = False

    def read(self, frame: Any) -> tuple[Any, ...]:
        with self.lock:
            first = not self.waited
            if first:
                self.waited = True
                self.waiting = True
        try:
            if first:
                self.entered.set()
                self.release.wait(3.0)
            return (fragment("구독과 좋아요"),)
        finally:
            if first:
                with self.lock:
                    self.waiting = False


class OverlapReviewer:
    """Records whether the on-screen read was still waiting, then releases it."""

    def __init__(self, ocr: WaitingOcr, release: threading.Event) -> None:
        self.ocr = ocr
        self.release = release
        self.overlapped: list[bool] = []

    def review(
        self,
        lines: Sequence[Any],
        *,
        context: str = "",
        target_language: str = "",
        glossary: Sequence[Any] = (),
        earlier: Any = None,
    ) -> tuple[LineFlag, ...]:
        with self.ocr.lock:
            self.overlapped.append(self.ocr.waiting)
        self.release.set()
        return ()


def test_the_onscreen_read_runs_while_translation_runs(tmp_path: Path) -> None:
    job = make_job(tmp_path)
    entered = threading.Event()
    release = threading.Event()
    ocr = WaitingOcr(entered, release)
    reviewer = OverlapReviewer(ocr, release)
    translation_overlapped: list[bool] = []

    translator = FakeTranslator(dict(GOLDEN_TRANSLATIONS))

    def during_translation(inner: Any) -> None:
        assert entered.wait(3.0)
        with ocr.lock:
            translation_overlapped.append(ocr.waiting)
        assert not release.is_set()

    translator.on_request = during_translation
    stages: list[str] = []
    result = run_job(
        job,
        transcriber=FakeTranscriber(),
        translator=translator,
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
        reviewer=reviewer,
        onscreen=OnscreenStage(
            engine=EngineName.LOCAL,
            ocr=ocr,
            frames=FakeFrameSource(),
        ),
        on_stage=lambda stage, status: stages.append(stage),
    )

    assert result.srt_path is not None
    assert translation_overlapped and translation_overlapped[0] is True
    assert reviewer.overlapped and reviewer.overlapped[0] is True
    assert stages == [
        "probe",
        "extract",
        "transcribe",
        "glossary",
        "transcribe",
        "translate",
        "onscreen",
        "fit",
        "write",
    ]
    qa = read_json(result.qa_path)
    assert qa["onscreen"]["cards"] == 1
    cards = json.loads((job.job_dir / "onscreen.json").read_text(encoding="utf-8"))
    assert cards[0]["text"] == "구독과 좋아요"
    assert {path.name for path in job.job_dir.iterdir()} >= {
        "job.json",
        "probe.json",
        "audio.wav",
        "segments.json",
        "glossary.tsv",
        "translated.json",
        "cues.json",
        "qa.json",
        "onscreen.json",
    }


# --- timing spans under concurrent workers ----------------------------------------------


def test_concurrent_timing_spans_lose_no_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SUBSMITH_TIMING", "1")
    timing.reset()
    workers = 8
    rounds = 40
    barrier = threading.Barrier(workers)

    def worker() -> None:
        barrier.wait()
        for _ in range(rounds):
            with timing.timed("concurrent_span"):
                pass

    threads = [threading.Thread(target=worker) for _ in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5.0)

    span = timing.report()["concurrent_span"]
    assert span["calls"] == workers * rounds
    assert span["total_s"] >= 0
    assert span["max_s"] >= 0

    timing.reset()
    monkeypatch.delenv("SUBSMITH_TIMING", raising=False)
    with timing.timed("disabled_span"):
        pass
    assert timing.report() == {}
    assert timing.write(tmp_path) is None
    assert not (tmp_path / "timing.json").exists()


# --- the pipeline stays synchronous -----------------------------------------------------


def test_pipeline_stages_stay_synchronous() -> None:
    root = Path(__file__).resolve().parents[2]
    sources = [
        *sorted((root / "src" / "subsmith" / "pipeline").glob("*.py")),
        *sorted((root / "src" / "subsmith" / "onscreen").glob("*.py")),
        root / "src" / "subsmith" / "cli" / "run.py",
        root / "tests" / "fakes.py",
    ]
    found: list[str] = []
    for path in sources:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.AsyncFunctionDef | ast.AsyncFor | ast.AsyncWith | ast.Await):
                found.append(f"{path.relative_to(root)}:{node.lineno}")
    assert found == []
