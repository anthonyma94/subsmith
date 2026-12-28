"""The rescue tool: a bounded model loop over lines the audit flagged and left unfixed.

The audit (see `audit.py`) re-translates a flagged line once and re-decodes a mislabelled
one; what is still flagged after that needs a second look at the audio. This module is
that second look, and nothing more: the orchestrator model chooses one action per step
from a closed set (listen to the line in a language, translate a candidate, accept the
text it wants, or give up) and each action goes through a deterministic tool. Every line
gets at most `RESCUE_MAX_STEPS` actions; a line the loop gives up on, or a model or tool
that fails, leaves the line exactly as the audit left it and the flag unfixed. The rescue
never invents a line for a span that holds no speech: an empty listen is an observation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from subsmith.pipeline import timing
from subsmith.pipeline.audit import (
    AUDIT_MEANING,
    AUDIT_UNCOVERED,
    AuditFlag,
)
from subsmith.pipeline.concurrency import DecodeGate, WorkPool, decode_section
from subsmith.pipeline.types import Segment

# Actions one line may take before the loop stops and keeps what the line had.
RESCUE_MAX_STEPS = 4

# The closed action set the orchestrator may answer with.
ACTION_LISTEN = "listen"
ACTION_TRANSLATE = "translate"
ACTION_ACCEPT = "accept"
ACTION_GIVE_UP = "give_up"
ACTIONS: tuple[str, ...] = (ACTION_LISTEN, ACTION_TRANSLATE, ACTION_ACCEPT, ACTION_GIVE_UP)

# The fix value recorded beside a flag the rescue accepted a new text for.
FIX_RESCUED = "rescued"

# The flag kinds the rescue is allowed to work on: a wrong or missing subtitle text the
# audit could not fix. A language flag is already re-decoded by the audit; the coverage
# flags are bookkeeping over cues and have no subtitle text to work with.
RESCUABLE_KINDS: tuple[str, ...] = (AUDIT_MEANING, AUDIT_UNCOVERED)


class RescueError(Exception):
    """The rescue orchestrator could not return a usable action."""


class RescueRejected(RescueError):
    """The orchestrator answered with something outside the action set."""


class RescueUnavailable(RescueError):
    """The gateway endpoint could not be reached or returned nothing usable."""


@dataclass(frozen=True, slots=True)
class RescueAction:
    """One decision by the orchestrator: listen, translate, accept, or give up."""

    kind: str
    language: str = ""
    text: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ACTIONS:
            raise RescueError(f"action must be one of {', '.join(ACTIONS)}, got {self.kind!r}")


@dataclass(frozen=True, slots=True)
class RescueRequest:
    """What the orchestrator sees when it chooses an action for one flagged line."""

    line_id: int
    language: str
    source: str
    subtitle: str
    reason: str
    steps_left: int
    observations: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.line_id,
            "language": self.language,
            "source": self.source,
            "subtitle": self.subtitle,
            "reason": self.reason,
            "steps_left": self.steps_left,
            "observations": [f"{kind}: {result}" for kind, result in self.observations],
        }


@dataclass(frozen=True, slots=True)
class RescueOutcome:
    """What the rescue loop did for one flagged line: how many steps, and what it took."""

    line_id: int
    steps: int
    accepted: bool
    text: str
    observations: tuple[tuple[str, str], ...] = ()


class RescueTools(Protocol):
    """The acts the orchestrator chooses between, behind a seam."""

    def listen(self, segment: Segment, *, language: str = "") -> str | None:
        """Re-decode the line's own audio in `language` (or the label), text or None."""
        ...

    def translate(self, segment: Segment, text: str) -> str | None:
        """Translate `text` for the line into the target language, or None."""
        ...


class ListenAndTranslate:
    """The two real tools over a whisper listener and a translator, for one target.

    The translator is optional: a same-language target builds no translator, and its
    rescue loop still listens and accepts, while a translate action answers None.
    """

    def __init__(
        self,
        listener: Any,
        translator: Any = None,
        *,
        target_lang: str,
        context: str = "",
        glossary: Sequence[tuple[str, str]] = (),
    ) -> None:
        self._listener = listener
        self._translator = translator
        self._target_lang = target_lang
        self._context = context
        self._glossary = tuple(glossary)

    def listen(self, segment: Segment, *, language: str = "") -> str | None:
        return self._listener.listen(segment, language=language)

    def translate(self, segment: Segment, text: str) -> str | None:
        if self._translator is None:
            return None
        from subsmith.pipeline.translate import translate_text

        return translate_text(
            segment,
            text,
            self._translator,
            target_lang=self._target_lang,
            context=self._context,
            glossary=self._glossary,
        )


class RescueModel(Protocol):
    """The orchestrator: one action per step, given the line and the observations."""

    def act(self, request: RescueRequest) -> RescueAction:
        """The next action for the line the request describes."""
        ...


def rescuable(flags: Sequence[AuditFlag]) -> tuple[AuditFlag, ...]:
    """The flags the rescue may work on: unfixed meaning or uncovered flags."""
    return tuple(flag for flag in flags if flag.kind in RESCUABLE_KINDS and not flag.fix.strip())


def rescue_lines(
    segments: Sequence[Segment],
    texts: Mapping[int, str],
    flags: Sequence[AuditFlag],
    *,
    tools: RescueTools,
    model: RescueModel,
    max_steps: int = RESCUE_MAX_STEPS,
    pool: WorkPool | None = None,
    decode_gate: DecodeGate | None = None,
) -> tuple[dict[int, str], tuple[RescueOutcome, ...]]:
    """Run one bounded loop per rescuable flagged line; return accepted texts and outcomes.

    `texts` is the subtitle text per line id as the audit left it. For each rescuable
    flag the model chooses actions until it accepts a text that differs from the current
    one, gives up, exhausts `max_steps`, or fails; only accepted, differing, non-blank
    texts reach the returned map. Lines are independent: one line's failure never stops
    the next. A model or tool exception ends that line's loop and keeps the line as it
    was. With a `pool`, the loops run concurrently and results merge in input line order;
    `decode_gate` serialises their `listen` decodes on the shared model.
    """
    by_id = {segment.id: segment for segment in segments}
    accepted: dict[int, str] = {}
    outcomes: list[RescueOutcome] = []
    seen: set[int] = set()
    work: list[tuple[Segment, AuditFlag]] = []
    for flag in rescuable(flags):
        line_id = flag.line_id
        if line_id in seen:
            continue
        seen.add(line_id)
        segment = by_id.get(line_id)
        if segment is None:
            continue
        work.append((segment, flag))

    def run_line(item: tuple[Segment, AuditFlag]) -> RescueOutcome:
        segment, flag = item
        line_id = flag.line_id
        current = str(texts.get(line_id, "")).strip() or segment.text.strip()
        observations: list[tuple[str, str]] = []
        chosen: str | None = None
        steps = 0
        for step in range(max_steps):
            steps = step + 1
            request = RescueRequest(
                line_id=line_id,
                language=(segment.language or "").strip().lower(),
                source=segment.text,
                subtitle=current,
                reason=flag.reason,
                steps_left=max_steps - step,
                observations=tuple(observations),
            )
            try:
                with timing.timed("rescue_model_act"):
                    action = model.act(request)
            except Exception:
                break
            if action.kind == ACTION_GIVE_UP:
                break
            if action.kind == ACTION_LISTEN:
                try:
                    with timing.timed("rescue_listen"), decode_section(decode_gate):
                        heard = tools.listen(segment, language=action.language or "")
                except Exception:
                    heard = None
                observations.append((ACTION_LISTEN, heard.strip() if heard else "no speech"))
                continue
            if action.kind == ACTION_TRANSLATE:
                candidate = action.text.strip() or current
                try:
                    with timing.timed("rescue_translate"):
                        translated = tools.translate(segment, candidate)
                except Exception:
                    translated = None
                observations.append(
                    (ACTION_TRANSLATE, translated.strip() if translated else "no translation")
                )
                continue
            # ACTION_ACCEPT: only a non-blank text that differs from the current one fixes
            # the line; anything else is treated as giving up.
            candidate = action.text.strip()
            if candidate and candidate != current.strip():
                chosen = candidate
            break
        accepted_text = chosen
        return RescueOutcome(
            line_id=line_id,
            steps=steps,
            accepted=accepted_text is not None,
            text=accepted_text or current,
            observations=tuple(observations),
        )

    if pool is None:
        finished = [run_line(item) for item in work]
    else:
        finished = pool.map_ordered(work, run_line)
    for outcome in finished:
        outcomes.append(outcome)
        if outcome.accepted:
            accepted[outcome.line_id] = outcome.text
    return accepted, tuple(outcomes)


__all__ = [
    "ACTIONS",
    "ACTION_ACCEPT",
    "ACTION_GIVE_UP",
    "ACTION_LISTEN",
    "ACTION_TRANSLATE",
    "FIX_RESCUED",
    "RESCUABLE_KINDS",
    "RESCUE_MAX_STEPS",
    "ListenAndTranslate",
    "RescueAction",
    "RescueError",
    "RescueModel",
    "RescueOutcome",
    "RescueRejected",
    "RescueRequest",
    "RescueTools",
    "RescueUnavailable",
    "rescuable",
    "rescue_lines",
]
