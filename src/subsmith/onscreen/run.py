"""Drive on-screen text: sample, read, classify, group, and write `onscreen.json`.

The job-facing entry point is `run_onscreen`. It returns the cards and the QA block the
job merges into `qa.json`: the frames read, the fragments the classifier discarded, the
attribution texts it set aside, and any note that explains an empty file. With
`engine = "off"` nothing is read at all and the file is an empty list; an input with no
picture to sample (no video stream, or only an attached cover picture) reads nothing and
says so; a container reporting no duration samples no second, writes the empty list and
names the duration. A sampled second whose frame cannot be decoded is counted in the notes
rather than failing the job, but a picture that yields no frame at any sampled second is
refused by name instead of being written as an empty file.
"""

from __future__ import annotations

import json
import os
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from subsmith.languages.profile import LanguageProfile
from subsmith.onscreen.classify import is_dialogue_caption
from subsmith.onscreen.engine import OcrEngine
from subsmith.onscreen.grouping import FrameRead, group_cards
from subsmith.onscreen.sampling import FrameSource, sample_times
from subsmith.onscreen.types import ONSCREEN_FILENAME, Card, Fragment, Frame
from subsmith.pipeline.protocols import ProgressCallback
from subsmith.pipeline.types import EngineName, Probe, Segment

ENGINES: tuple[EngineName, ...] = tuple(EngineName)

# How many sampled seconds are read at once. The decoder streams stills in sample order
# and each still is independent once it arrives, so only the OCR work is pooled.
ONSCREEN_WORKERS = 4

ENGINE_OFF_NOTE = (
    "onscreen engine is off: no frame was read, so onscreen.json is an empty list "
    "and the picture's text is missing from this job"
)

CPU_PROVIDER_NOTE = (
    "onscreen ran on the CPU execution provider: no CUDA provider loaded, so every frame "
    "was read on the CPU"
)

NO_PICTURE_NOTE = (
    "the input has no video stream to sample: no frame was read, so onscreen.json is an "
    "empty list and the picture's text is missing from this job"
)

NO_SAMPLE_NOTE = (
    "the container reports a duration of 0 ms, so no second could be sampled: onscreen.json "
    "is an empty list and the picture's text is missing from this job"
)


def _missed_note(missed: Sequence[int], total: int) -> str:
    """One sentence naming the first hole and its count, never a multi-kilobyte list."""
    return (
        f"no frame could be decoded at {len(missed)} of {total} sampled seconds"
        f" (first at {missed[0]} ms); those seconds are missing from onscreen.json"
    )


# `llm` stays in the schema so a settings file written today survives a later build. This
# build sends no picture anywhere, so the value is refused wherever it is read, in the
# words below, and no frame is decoded first.
LLM_REFUSAL = (
    'onscreen engine "llm" is not in this build: it sends every sampled frame to a vision '
    'endpoint, and this build reads the picture locally or not at all; use "local" or "off"'
)


class OnscreenError(Exception):
    """The stage cannot produce cards it can stand behind, and says why."""


def resolve_engine(value: str) -> EngineName:
    """One engine name, checked once, with the refusal it earns.

    This is the only place the engine vocabulary is decided, so settings load, the job
    description and the stage itself cannot disagree about what this build runs.
    """
    if value == EngineName.LLM:
        raise OnscreenError(LLM_REFUSAL)
    if value not in ENGINES:
        raise OnscreenError(f"onscreen engine must be one of {', '.join(ENGINES)}, got {value!r}")
    return EngineName(value)


@dataclass(frozen=True, slots=True)
class OnscreenStage:
    """What one job reads the picture through: the engine, its OCR and its frames.

    `off` needs neither an engine nor a frame source, because it reads nothing; `local`
    refuses one that is missing at construction rather than at the first frame. `ocr_for`
    builds the engine once the routed speech names the profile the picture is read for,
    because the source language is detected after recognition and model choice depends on
    it; `ocr` is the engine a caller already built for a known profile.
    """

    engine: EngineName = EngineName.LOCAL
    ocr: OcrEngine | None = None
    frames: FrameSource | None = None
    ocr_for: Callable[[LanguageProfile], OcrEngine] | None = None

    def __post_init__(self) -> None:
        engine = resolve_engine(self.engine)
        object.__setattr__(self, "engine", engine)
        if engine != EngineName.OFF and (
            self.frames is None or (self.ocr is None and self.ocr_for is None)
        ):
            raise OnscreenError(
                f"engine {engine!r} needs an OcrEngine or an ocr_for factory and a FrameSource"
            )


@dataclass(frozen=True, slots=True)
class OnscreenQa:
    """What on-screen text contributes to `qa.json`."""

    engine: str
    provider: str
    frames_sampled: int
    fragments_read: int
    dialogue_discarded: int
    cards: int
    attribution: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "provider": self.provider,
            "frames_sampled": self.frames_sampled,
            "fragments_read": self.fragments_read,
            "dialogue_discarded": self.dialogue_discarded,
            "cards": self.cards,
            "attribution": list(self.attribution),
            "notes": list(self.notes),
        }


@dataclass(frozen=True, slots=True)
class OnscreenResult:
    """The cards, the QA block, and the file they were written to."""

    cards: tuple[Card, ...]
    qa: OnscreenQa
    path: Path


def translated_cards(cards: Sequence[Card]) -> tuple[Card, ...]:
    """The cards that go to translation: everything except an attribution."""
    return tuple(card for card in cards if card.kind != "attribution")


def attribution_cards(cards: Sequence[Card]) -> tuple[Card, ...]:
    """The cards kept on file but kept out of the translated set."""
    return tuple(card for card in cards if card.kind == "attribution")


def _write_onscreen(job_dir: Path, cards: Sequence[Card]) -> Path:
    path = job_dir / ONSCREEN_FILENAME
    job_dir.mkdir(parents=True, exist_ok=True)
    payload = [card.to_dict() for card in cards]
    partial = path.with_name(path.name + ".part")
    try:
        partial.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
    return path


@dataclass(frozen=True, slots=True)
class _SampleOutcome:
    """What one sampled second produced: its kept fragments, or the hole it is."""

    index: int
    time_ms: int
    fragments: tuple[Fragment, ...] = ()
    discarded: int = 0
    failure: str | None = None


def _ocr_sample(
    index: int,
    time_ms: int,
    frame: Frame,
    ocr: OcrEngine,
    segments: Sequence[Segment],
) -> _SampleOutcome:
    """Read one decoded still and classify its fragments against the speech.

    Anything the engine raises propagates out of the worker. Per-second work touches no
    shared state, so each call can run on its own thread.
    """
    found = tuple(ocr.read(frame))
    kept: list[Fragment] = []
    discarded = 0
    for fragment in found:
        if is_dialogue_caption(fragment, segments, time_ms):
            discarded += 1
        else:
            kept.append(fragment)
    return _SampleOutcome(
        index=index,
        time_ms=time_ms,
        fragments=tuple(kept),
        discarded=discarded,
    )


def run_onscreen(
    probe: Probe,
    segments: Sequence[Segment],
    job_dir: str | Path,
    *,
    profile: LanguageProfile,
    engine: EngineName = EngineName.LOCAL,
    ocr: OcrEngine | None = None,
    frames: FrameSource | None = None,
    workers: int = ONSCREEN_WORKERS,
    on_progress: ProgressCallback | None = None,
) -> OnscreenResult:
    """Read the picture's text into `onscreen.json` and return what it found.

    `segments` is speech recognition's output for the same video: it is what a caption
    fragment is compared against. `profile` is the source language profile, which
    supplies the attribution rule. `frames` is the seam the real extractor sits
    behind, and `ocr` the engine; the local engine needs both and `off` ignores them.
    `workers` bounds how many stills are read at once: the frame source streams them in
    sample order, the pool reads and classifies them, and the collector stitches results
    in sample order.
    `on_progress` is called once per sampled second with the finished count and the
    sample count, which is the onscreen stage's progress source.
    """
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    engine = resolve_engine(engine)
    directory = Path(job_dir)
    cards: tuple[Card, ...] = ()

    if engine == EngineName.OFF:
        path = _write_onscreen(directory, cards)
        qa = OnscreenQa(
            engine=EngineName.OFF,
            provider="none",
            frames_sampled=0,
            fragments_read=0,
            dialogue_discarded=0,
            cards=0,
            notes=(ENGINE_OFF_NOTE,),
        )
        return OnscreenResult(cards=cards, qa=qa, path=path)

    if ocr is None or frames is None:
        raise OnscreenError(f"engine {engine!r} needs an OcrEngine and a FrameSource")

    # A file with no picture has nothing to sample: ingest accepts such an input on
    # purpose, so the stage says it read nothing and the job keeps its subtitle.
    if not probe.video_streams:
        path = _write_onscreen(directory, cards)
        qa = OnscreenQa(
            engine=engine,
            provider=ocr.provider,
            frames_sampled=0,
            fragments_read=0,
            dialogue_discarded=0,
            cards=0,
            notes=(NO_PICTURE_NOTE,),
        )
        return OnscreenResult(cards=cards, qa=qa, path=path)

    times = sample_times(probe.duration_ms)
    outcomes: list[_SampleOutcome | None] = [None] * len(times)
    positions = {time_ms: index for index, time_ms in enumerate(times)}
    reported = 0
    reads: list[FrameRead] = []
    missed: list[int] = []
    first_failure = ""
    fragments_read = 0
    discarded = 0

    def report_ready() -> None:
        nonlocal reported
        while reported < len(times) and outcomes[reported] is not None:
            reported += 1
            if on_progress is not None:
                on_progress(reported, len(times))

    def record(outcome: _SampleOutcome) -> None:
        outcomes[outcome.index] = outcome
        report_ready()

    def hole(index: int, failure: str) -> None:
        record(_SampleOutcome(index=index, time_ms=times[index], failure=failure))

    stream_failure: str | None = None
    last_seen = -1
    window = 2 * workers
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="subsmith-onscreen-read")
    pending: deque[Future[_SampleOutcome]] = deque()
    stream = iter(frames.frames(times))
    try:
        while True:
            try:
                frame = next(stream)
            except StopIteration:
                break
            except OnscreenError as error:
                stream_failure = str(error)
                break
            index = positions.get(frame.time_ms)
            if index is None:
                raise OnscreenError(
                    f"frame source stamped a frame at {frame.time_ms} ms, "
                    "which is not one of the sampled seconds"
                )
            if index <= last_seen:
                raise OnscreenError(
                    f"frame source returned {frame.time_ms} ms after {times[last_seen]} ms"
                )
            for skipped in range(last_seen + 1, index):
                hole(skipped, f"no frame was decoded for the {times[skipped]} ms sample")
            pending.append(executor.submit(_ocr_sample, index, frame.time_ms, frame, ocr, segments))
            last_seen = index
            if len(pending) >= window:
                record(pending.popleft().result())
        while pending:
            record(pending.popleft().result())
    except BaseException:
        for future in pending:
            future.cancel()
        raise
    finally:
        close = getattr(stream, "close", None)
        if close is not None:
            close()
        executor.shutdown(wait=True, cancel_futures=True)

    stream_notes = tuple(getattr(frames, "notes", ()))
    for index in range(last_seen + 1, len(times)):
        hole(
            index,
            stream_failure or f"no frame was decoded for the {times[index]} ms sample",
        )

    filled = [outcome for outcome in outcomes if outcome is not None]
    if len(filled) != len(times):
        raise OnscreenError("the on-screen sample table lost a sampled second")
    for outcome in filled:
        if outcome.failure is not None:
            # A sample the picture could not supply is a hole, not a failed job: the
            # times are counted in the block's notes so a gap is stated rather than
            # silent.
            missed.append(outcome.time_ms)
            first_failure = first_failure or outcome.failure
        else:
            fragments_read += len(outcome.fragments) + outcome.discarded
            discarded += outcome.discarded
            reads.append(
                FrameRead(
                    index=outcome.index,
                    time_ms=outcome.time_ms,
                    fragments=outcome.fragments,
                )
            )

    if times and len(missed) == len(times):
        raise OnscreenError(
            f"the picture could not be read at any of the {len(times)} sampled seconds:"
            f" {first_failure}"
        )

    cards = group_cards(reads, profile.attribution)
    path = _write_onscreen(directory, cards)
    notes: list[str] = []
    if not times:
        # A container whose header duration is 0 has nothing to sample. There is no frame
        # to read and no hole to report, so the file is empty and the note says why.
        notes.append(NO_SAMPLE_NOTE)
    if missed:
        notes.append(_missed_note(missed, len(times)))
    notes.extend(str(note) for note in stream_notes)
    if engine == EngineName.LOCAL and ocr.provider == "cpu":
        notes.append(CPU_PROVIDER_NOTE)
    qa = OnscreenQa(
        engine=engine,
        provider=ocr.provider,
        frames_sampled=len(times),
        fragments_read=fragments_read,
        dialogue_discarded=discarded,
        cards=len(cards),
        attribution=tuple(card.text for card in attribution_cards(cards)),
        notes=tuple(notes),
    )
    return OnscreenResult(cards=cards, qa=qa, path=path)
