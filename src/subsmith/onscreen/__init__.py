"""On-screen text: what is on the picture but not in the audio.

Frames are sampled once a second (OS10.1), an `OcrEngine` reads each one (OS10.8),
fragments that only repeat what the recogniser already heard are discarded (OS10.3), and
the rest are grouped into cards with a 2200 ms hold and an 8000 ms cap (OS10.2, OS10.4).
Cards that credit someone are kept with `kind = attribution` and kept out of the
translated set (OS10.9). This package writes `onscreen.json` and returns the QA block the job
merges into `qa.json`; `engine = off` writes an empty list and says so (OS10.5).
"""

from subsmith.onscreen.classify import is_attribution, is_dialogue_caption, normalise
from subsmith.onscreen.engine import OcrEngine
from subsmith.onscreen.grouping import (
    COLLISION_GAP_MS,
    HOLD_MAX_MS,
    HOLD_MIN_MS,
    FrameRead,
    group_cards,
)
from subsmith.onscreen.models import ModelError, ModelFiles, models_dir
from subsmith.onscreen.onnx_engine import OnnxOcrEngine, plan_provider
from subsmith.onscreen.run import (
    CPU_PROVIDER_NOTE,
    ENGINE_OFF_NOTE,
    ENGINES,
    EngineName,
    OnscreenError,
    OnscreenQa,
    OnscreenResult,
    attribution_cards,
    run_onscreen,
    translated_cards,
)
from subsmith.onscreen.sampling import SAMPLE_INTERVAL_MS, FrameSource, sample_times
from subsmith.onscreen.types import (
    ATTRIBUTION_WORDS,
    CARD_KINDS,
    ONSCREEN_FILENAME,
    Box,
    Card,
    CardKind,
    Fragment,
    Frame,
)

__all__ = [
    "ATTRIBUTION_WORDS",
    "CARD_KINDS",
    "COLLISION_GAP_MS",
    "CPU_PROVIDER_NOTE",
    "ENGINES",
    "ENGINE_OFF_NOTE",
    "HOLD_MAX_MS",
    "HOLD_MIN_MS",
    "ONSCREEN_FILENAME",
    "SAMPLE_INTERVAL_MS",
    "Box",
    "Card",
    "CardKind",
    "EngineName",
    "Fragment",
    "Frame",
    "FrameRead",
    "FrameSource",
    "ModelError",
    "ModelFiles",
    "OcrEngine",
    "OnnxOcrEngine",
    "OnscreenError",
    "OnscreenQa",
    "OnscreenResult",
    "attribution_cards",
    "group_cards",
    "is_attribution",
    "is_dialogue_caption",
    "models_dir",
    "normalise",
    "plan_provider",
    "run_onscreen",
    "sample_times",
    "translated_cards",
]
