"""The seams that keep a model, a GPU and a network out of the test suite.

Speech recognition, language labelling and translation are the parts of the pipeline that
cannot run in CI, so they sit behind these protocols and every test uses a fake from
`tests/fakes.py`. The pipeline talks to the protocol and never imports `faster_whisper`
or `openai`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from subsmith.pipeline.glossary import NominatedTerm
from subsmith.pipeline.interpretation import SpeechRun
from subsmith.pipeline.types import PASS_ONE, PASS_TWO, FieldError, Segment

# current, total. The worker turns these into JSON-line progress events.
ProgressCallback = Callable[[int, int], None]

# A named phase inside one stage: the model download, the model load, the recognition.
PhaseCallback = Callable[[str], None]

# The vocabulary the transcribe adapter reports through `on_phase`, in the order a pass
# that has to fetch the weights goes through them.
PHASE_DOWNLOADING = "downloading"
PHASE_LOADING = "loading"
PHASE_RECOGNIZING = "recognizing"
TRANSCRIBE_PHASES: tuple[str, ...] = (PHASE_DOWNLOADING, PHASE_LOADING, PHASE_RECOGNIZING)


@dataclass(frozen=True, slots=True)
class TranslationUnit:
    """One cue as the translator sees it: an id and its source text, and nothing else.

    No times are carried. A request that names a timestamp invites the model to
    answer with one, and the timing model treats model output as text only.
    """

    id: int
    text: str
    language: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.id, bool) or not isinstance(self.id, int) or self.id < 0:
            raise FieldError(f"translation unit id must be a non-negative int, got {self.id!r}")
        if not isinstance(self.text, str) or not self.text.strip():
            raise FieldError(f"translation unit {self.id} has no text")
        if self.language and (
            not isinstance(self.language, str) or any(ch.isspace() for ch in self.language)
        ):
            raise FieldError(f"translation unit {self.id} language must be a single token")


@dataclass(frozen=True, slots=True)
class TranslationRequest:
    """One chunk of cues plus everything the prompt composer supplies.

    `feedback` carries the validator's error on a retry, which is the only difference
    between the first attempt and the retry that follows it. `source_lang` is the chunk's
    source labels joined with `+` (one tag when the chunk is one language); a mixed chunk
    names every source language in its prompt and each unit carries its own `language`.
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
        """The exact id set the response has to cover."""
        return tuple(unit.id for unit in self.units)


class Transcriber(Protocol):
    """Speech recognition, one pass at a time, behind a seam.

    Recognition decodes without a forced language: the adapter runs the recogniser's
    multilingual mode over clips cut at voice-activity pauses and language switches, so
    each decode window detects its own language, and the language label used for routing
    comes from the labelling seam afterwards.
    """

    @property
    def device(self) -> str:
        """The device that actually ran: `cuda` or `cpu`."""
        ...

    @property
    def model(self) -> str:
        """The model name that actually ran."""
        ...

    def transcribe(
        self,
        audio_path: Path,
        *,
        hotwords: Sequence[str] = (),
        window_hotwords: Callable[[int, int], Sequence[str]] | None = None,
        pass_index: int = PASS_ONE,
        on_progress: ProgressCallback | None = None,
        on_phase: PhaseCallback | None = None,
    ) -> list[Segment]:
        """Recognize `audio_path` once and return segments carrying word times.

        `pass_index` labels which pass produced the output: `PASS_ONE` is raw,
        `PASS_TWO` runs with `hotwords` from the glossary; when `window_hotwords` is given
        it answers the hints for each decode window's span (the nominator's per-window
        list) and `hotwords` is used only for a window it does not cover. `on_phase` names
        each phase
        this pass enters (`downloading`, `loading`, `recognizing`), and `on_progress`
        reports samples inside the current phase.
        """
        ...


class LanguageDetector(Protocol):
    """Which language a speech run is spoken in, the fallback behind line labelling."""

    def speech_runs(self, audio_path: Path) -> Sequence[SpeechRun]:
        """The speech runs in `audio_path`, on the audio timeline, in time order."""
        ...

    def detect_language(
        self,
        audio_path: Path,
        run: SpeechRun,
        *,
        on_progress: ProgressCallback | None = None,
        on_phase: PhaseCallback | None = None,
    ) -> str | None:
        """The recognizer's language token for one speech run, or None when it cannot say.

        `on_progress` reports a model download's bytes against the model's size when this
        call is what loaded the model, so a first run can show that wait; `on_phase` names
        the download and load phases it enters.
        """
        ...


class LanguageLabeller(Protocol):
    """One language label per decoded line, from the decoded text behind a seam."""

    def label(
        self,
        segments: Sequence[Segment],
        *,
        context: str = "",
    ) -> Mapping[int, str]:
        """Return one label per segment id, from the shipped tags plus `other`."""
        ...


class Translator(Protocol):
    """One request to an OpenAI-compatible endpoint, behind a seam."""

    def translate(self, request: TranslationRequest) -> Mapping[str, object]:
        """Send one chunk and return the parsed JSON object the endpoint produced.

        The result is whatever the endpoint said, keyed by the string form of the id.
        It is not validated here: the id-set and value checks belong to the validator so
        that a bad response is retried rather than trusted.
        """
        ...


class LineLocalizer(Protocol):
    """Flag the recognised lines that are clearly wrong against the job's context.

    A checker only flags; it never rewrites a line. The answer maps flagged segment ids to
    a short reason, and an unavailable or unusable endpoint leaves the run unflagged.
    """

    def check(
        self,
        segments: Sequence[Segment],
        *,
        context: str = "",
        translations: Mapping[int, str] | None = None,
    ) -> Sequence[Any]:
        """Return one LineFlag per flagged line; empty when nothing is wrong."""
        ...


class TermNominator(Protocol):
    """Candidate extraction for the glossary, behind a seam.

    The result is what the endpoint proposed, not what the file accepts. The caller keeps
    only terms that occur literally in the pass-one text and applies the cap.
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
    "PHASE_DOWNLOADING",
    "PHASE_LOADING",
    "PHASE_RECOGNIZING",
    "TRANSCRIBE_PHASES",
    "LanguageDetector",
    "LanguageLabeller",
    "LineLocalizer",
    "PhaseCallback",
    "ProgressCallback",
    "TermNominator",
    "Transcriber",
    "TranslationRequest",
    "TranslationUnit",
    "Translator",
]
