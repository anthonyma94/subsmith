"""On-screen text: what is on the picture but not in the audio.

Frames are sampled once a second, an `OcrEngine` reads each one,
fragments that only repeat what the recogniser already heard are discarded, and
the rest are grouped into cards with a 2200 ms hold and an 8000 ms cap.
Cards that credit someone are kept with `kind = attribution` and kept out of the
translated set. This package writes `onscreen.json` and returns the QA block the job
merges into `qa.json`; `engine = off` writes an empty list and says so.
"""

from subsmith.models import ModelError, ModelFiles
from subsmith.onscreen.classify import is_attribution, is_dialogue_caption, normalise
from subsmith.onscreen.engine import OcrEngine
from subsmith.onscreen.frames import FfmpegFrameSource, FrameError, SubprocessCapture, parse_ppm
from subsmith.onscreen.grouping import (
    COLLISION_GAP_MS,
    HOLD_MAX_MS,
    HOLD_MIN_MS,
    FrameRead,
    group_cards,
)
from subsmith.onscreen.onnx_engine import OnnxOcrEngine, plan_provider
from subsmith.onscreen.run import (
    CPU_PROVIDER_NOTE,
    ENGINE_OFF_NOTE,
    ENGINES,
    LLM_REFUSAL,
    EngineName,
    OnscreenError,
    OnscreenQa,
    OnscreenResult,
    OnscreenStage,
    attribution_cards,
    resolve_engine,
    run_onscreen,
    translated_cards,
)
from subsmith.onscreen.sampling import SAMPLE_INTERVAL_MS, FrameSource, sample_times
from subsmith.onscreen.types import (
    CARD_KINDS,
    ONSCREEN_FILENAME,
    Box,
    Card,
    CardKind,
    Fragment,
    Frame,
)

__all__ = [
    "CARD_KINDS",
    "COLLISION_GAP_MS",
    "CPU_PROVIDER_NOTE",
    "ENGINES",
    "ENGINE_OFF_NOTE",
    "HOLD_MAX_MS",
    "HOLD_MIN_MS",
    "LLM_REFUSAL",
    "ONSCREEN_FILENAME",
    "SAMPLE_INTERVAL_MS",
    "Box",
    "Card",
    "CardKind",
    "EngineName",
    "FfmpegFrameSource",
    "Fragment",
    "Frame",
    "FrameError",
    "FrameRead",
    "FrameSource",
    "ModelError",
    "ModelFiles",
    "OcrEngine",
    "OnnxOcrEngine",
    "OnscreenError",
    "OnscreenQa",
    "OnscreenResult",
    "OnscreenStage",
    "SubprocessCapture",
    "attribution_cards",
    "group_cards",
    "is_attribution",
    "is_dialogue_caption",
    "normalise",
    "parse_ppm",
    "plan_provider",
    "resolve_engine",
    "run_onscreen",
    "sample_times",
    "translated_cards",
]
