"""The two seams that keep a model, a GPU and a network out of the test suite.

Speech recognition and translation are the only parts of the pipeline that cannot run in
CI, so they sit behind these protocols and every test uses a fake from `tests/fakes.py`.
The pipeline talks to the protocol and never imports `faster_whisper` or `openai`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from subsmith.pipeline.glossary import NominatedTerm
from subsmith.pipeline.types import PASS_ONE, PASS_TWO, FieldError, Segment

# current, total. The worker turns these into JSON-line progress events (WK7.2).
ProgressCallback = Callable[[int, int], None]


@dataclass(frozen=True, slots=True)
class TranslationUnit:
    """One cue as the translator sees it: an id and its source text, and nothing else.

    No times are carried (XL4.4). A request that names a timestamp invites the model to
    answer with one, and the timing model treats model output as text only.
    """

    id: int
    text: str

    def __post_init__(self) -> None:
        if isinstance(self.id, bool) or not isinstance(self.id, int) or self.id < 0:
            raise FieldError(f"translation unit id must be a non-negative int, got {self.id!r}")
        if not isinstance(self.text, str) or not self.text.strip():
            raise FieldError(f"translation unit {self.id} has no text")


@dataclass(frozen=True, slots=True)
class TranslationRequest:
    """One chunk of cues plus everything the prompt composer supplies (XL4.1, XL4.2).

    `feedback` carries the validator's error on a retry, which is the only difference
    between the first attempt and the retry that follows it.
    """

    units: tuple[TranslationUnit, ...]
    source_lang: str
    target_lang: str
    context: str = ""
    glossary: tuple[tuple[str, str], ...] = ()
    previous_lines: tuple[str, ...] = ()
    feedback: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.units, tuple | list):
            raise FieldError("translation request units must be a sequence of TranslationUnit")
        units = tuple(self.units)
        if not units:
            raise FieldError("translation request has no units")
        for unit in units:
            if not isinstance(unit, TranslationUnit):
                raise FieldError(
                    f"translation request units must be TranslationUnit, got {type(unit).__name__}"
                )
        ids = [unit.id for unit in units]
        if len(set(ids)) != len(ids):
            raise FieldError(f"translation request repeats an id: {sorted(ids)}")
        object.__setattr__(self, "units", units)
        for name in ("source_lang", "target_lang"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise FieldError(f"translation request {name} must not be blank")
        for name in ("context", "feedback"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise FieldError(f"translation request {name} must be a str")
        glossary = tuple(tuple(pair) for pair in self.glossary)
        for pair in glossary:
            if len(pair) != 2 or not all(isinstance(part, str) for part in pair):
                raise FieldError("translation request glossary entries are (term, rendering) pairs")
        object.__setattr__(self, "glossary", glossary)
        previous = tuple(self.previous_lines)
        for line in previous:
            if not isinstance(line, str):
                raise FieldError("translation request previous_lines must be strings")
        object.__setattr__(self, "previous_lines", previous)

    @property
    def ids(self) -> tuple[int, ...]:
        """The exact id set the response has to cover (XL4.1, XL4.3)."""
        return tuple(unit.id for unit in self.units)


class Transcriber(Protocol):
    """Speech recognition, one pass at a time, behind a seam."""

    @property
    def device(self) -> str:
        """The device that actually ran: `cuda` or `cpu` (TR2.5)."""
        ...

    @property
    def model(self) -> str:
        """The model name that actually ran (TR2.5)."""
        ...

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str,
        hotwords: Sequence[str] = (),
        pass_index: int = PASS_ONE,
        on_progress: ProgressCallback | None = None,
    ) -> list[Segment]:
        """Recognize `audio_path` once and return segments carrying word times.

        `pass_index` labels which pass produced the output: `PASS_ONE` is raw,
        `PASS_TWO` runs with `hotwords` from the glossary (TR2.3, TR2.6).
        """
        ...


class Translator(Protocol):
    """One request to an OpenAI-compatible endpoint, behind a seam."""

    def translate(self, request: TranslationRequest) -> Mapping[str, object]:
        """Send one chunk and return the parsed JSON object the endpoint produced.

        The result is whatever the endpoint said, keyed by the string form of the id.
        It is not validated here: the id-set and value checks belong to the validator so
        that a bad response is retried rather than trusted (XL4.2, XL4.3).
        """
        ...


class TermNominator(Protocol):
    """Candidate extraction for the glossary, behind a seam.

    The result is what the endpoint proposed, not what the file accepts. The caller keeps
    only terms that occur literally in the pass-one text and applies the cap (GL3.1).
    """

    def nominate(
        self,
        segments: Sequence[Segment],
        *,
        context: str = "",
    ) -> Sequence[NominatedTerm]:
        """Return the terms the endpoint nominated for this transcript."""
        ...


# The two passes the transcriber may be asked for. Re-exported for callers that would
# otherwise import them from types.
__all__ = [
    "PASS_ONE",
    "PASS_TWO",
    "ProgressCallback",
    "TermNominator",
    "Transcriber",
    "TranslationRequest",
    "TranslationUnit",
    "Translator",
]
