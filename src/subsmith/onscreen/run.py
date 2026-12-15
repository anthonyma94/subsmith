"""Drive on-screen text: sample, read, classify, group, and write `onscreen.json`.

The job-facing entry point is `run_onscreen`. It returns the cards and the QA block the
job merges into `qa.json`: the frames read, the fragments the classifier discarded, the
attribution texts it set aside, and any note that explains an empty file. With
`engine = "off"` nothing is read at all and the file is an empty list.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from subsmith.languages.profile import LanguageProfile
from subsmith.onscreen.classify import is_dialogue_caption
from subsmith.onscreen.engine import OcrEngine
from subsmith.onscreen.grouping import FrameRead, group_cards
from subsmith.onscreen.sampling import FrameSource, sample_times
from subsmith.onscreen.types import ONSCREEN_FILENAME, Card
from subsmith.pipeline.types import EngineName, Probe, Segment

ENGINES: tuple[EngineName, ...] = tuple(EngineName)

ENGINE_OFF_NOTE = (
    "onscreen engine is off: no frame was read, so onscreen.json is an empty list "
    "and the picture's text is missing from this job"
)

CPU_PROVIDER_NOTE = (
    "onscreen ran on the CPU execution provider: no CUDA provider loaded, so every frame "
    "was read on the CPU"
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
    refuses one that is missing at construction rather than at the first frame.
    """

    engine: EngineName = EngineName.LOCAL
    ocr: OcrEngine | None = None
    frames: FrameSource | None = None

    def __post_init__(self) -> None:
        engine = resolve_engine(self.engine)
        object.__setattr__(self, "engine", engine)
        if engine != EngineName.OFF and (self.ocr is None or self.frames is None):
            raise OnscreenError(f"engine {engine!r} needs an OcrEngine and a FrameSource")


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


def run_onscreen(
    probe: Probe,
    segments: Sequence[Segment],
    job_dir: str | Path,
    *,
    profile: LanguageProfile,
    engine: EngineName = EngineName.LOCAL,
    ocr: OcrEngine | None = None,
    frames: FrameSource | None = None,
) -> OnscreenResult:
    """Read the picture's text into `onscreen.json` and return what it found.

    `segments` is speech recognition's output for the same video: it is what a caption
    fragment is compared against. `profile` is the source language profile, which
    supplies the attribution rule. `frames` is the seam the real extractor sits
    behind, and `ocr` the engine; the local engine needs both and `off` ignores them.
    """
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

    times = sample_times(probe.duration_ms)
    reads: list[FrameRead] = []
    fragments_read = 0
    discarded = 0
    for index, time_ms in enumerate(times):
        frame = frames.frame_at(time_ms)
        if frame.time_ms != time_ms:
            raise OnscreenError(
                f"frame source answered {frame.time_ms} ms for the {time_ms} ms sample"
            )
        found = tuple(ocr.read(frame))
        fragments_read += len(found)
        kept = []
        for fragment in found:
            if is_dialogue_caption(fragment, segments, time_ms):
                discarded += 1
            else:
                kept.append(fragment)
        reads.append(FrameRead(index=index, time_ms=time_ms, fragments=tuple(kept)))

    cards = group_cards(reads, profile.attribution)
    path = _write_onscreen(directory, cards)
    notes: tuple[str, ...] = ()
    if engine == EngineName.LOCAL and ocr.provider == "cpu":
        notes = (CPU_PROVIDER_NOTE,)
    qa = OnscreenQa(
        engine=engine,
        provider=ocr.provider,
        frames_sampled=len(times),
        fragments_read=fragments_read,
        dialogue_discarded=discarded,
        cards=len(cards),
        attribution=tuple(card.text for card in attribution_cards(cards)),
        notes=notes,
    )
    return OnscreenResult(cards=cards, qa=qa, path=path)
