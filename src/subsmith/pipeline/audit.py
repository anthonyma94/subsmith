"""Final-output audit: language re-decode, one model call over the final English, coverage.

The source-side localization check and repair run before translation; this stage looks at
what a viewer will actually read, in three parts:

- `audit_language` runs in the shared head, after the repair stage: each kept line's own
  audio slice is re-decoded in the other shipped languages and compared with its label's
  own decode. A line whose audio fits another language better by `LANGUAGE_MARGIN`, with
  text written in that language's script, is replaced by that decode and flagged
  `language`.
- `audit_text` runs per target after translation, before fit: a line with no subtitle
  text is flagged `uncovered`; one gateway call over the final subtitle text shown beside
  the recognised source line flags wrong meaning, dropped words, or a line left in its
  source language (`meaning`). Each flagged line is then asked of the translator again
  with the flag as feedback, and the answer replaces the line only when it differs and is
  not blank.
- `audit_cues` runs after fit: every kept line must overlap at least one cue
  (`uncovered`) and every cue must overlap at least one kept line (`invented`).

Automatic repair is re-translation and the language replacement only: nothing here
invents a line for speech that was never recognised, which is the rescue tool's job. A
line flagged and not fixed stays in `qa.json` under `audit`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Protocol

from subsmith.pipeline.concurrency import DecodeGate, decode_section
from subsmith.pipeline.localization import LineFlag
from subsmith.pipeline.repair import words_within
from subsmith.pipeline.types import Cue, Segment, Word

# A line's own audio fits another shipped language better than its label when the other
# language's forced decode beats the label's own forced decode by this much in
# avg_logprob. Measured on clip60 (2026-12-27, large-v3, temperature 0, beam 1): the one
# genuinely mislabelled line (the closing Japanese read as Korean) beat its label by 0.50
# and a mislabelled fragment of the mixed opener by 0.30; agreeing lines differed by at
# most 0.21. The candidate must also decode to text written in its own language's script.
LANGUAGE_MARGIN = 0.25

# The kinds an audit flag can have.
AUDIT_UNCOVERED = "uncovered"
AUDIT_INVENTED = "invented"
AUDIT_LANGUAGE = "language"
AUDIT_MEANING = "meaning"
AUDIT_KINDS: tuple[str, ...] = (AUDIT_UNCOVERED, AUDIT_INVENTED, AUDIT_LANGUAGE, AUDIT_MEANING)

# What the audit did about a flag, recorded beside it: nothing, re-translated, or
# re-decoded in the language its audio matches.
FIX_NONE = ""
FIX_TRANSLATED = "translated"
FIX_REDECODED = "redecoded"

# A flagged line's re-translation is sent back to the reviewer, and retried with the new
# reason, up to this many times. A line still flagged after the last retry stays unfixed
# and is what the rescue tool is offered.
AUDIT_RETRY_LIMIT = 3


class AuditError(Exception):
    """The final-output audit's model call could not return a usable answer."""


class AuditRejected(AuditError):
    """The reviewer's reply did not name a valid subset of the asked ids with reasons."""


class AuditUnavailable(AuditError):
    """The gateway endpoint could not be reached or returned nothing usable."""


@dataclass(frozen=True, slots=True)
class AuditFlag:
    """One line the final-output audit flagged, and whether the audit fixed it.

    `line_id` is the segment id for `uncovered`, `language` and `meaning` flags; for an
    `invented` flag it is the cue id, because no recognised line sits under that cue.
    """

    line_id: int
    kind: str
    reason: str
    fix: str = FIX_NONE

    def to_dict(self) -> dict[str, object]:
        return {"id": self.line_id, "kind": self.kind, "reason": self.reason, "fix": self.fix}


@dataclass(frozen=True, slots=True)
class OutputLine:
    """One recognised line as the reviewer sees it: the source and the final subtitle text."""

    line_id: int
    language: str
    source: str
    text: str


@dataclass(frozen=True, slots=True)
class LanguageFinding:
    """Another shipped language decodes a line's own audio better than the line's label."""

    line_id: int
    language: str
    text: str
    words: tuple[Word, ...] = ()
    margin: float = 0.0


class LanguageAuditor(Protocol):
    """Compares a line's own audio against its language label, behind a seam."""

    def better(self, segment: Segment) -> LanguageFinding | None:
        """The better-fitting language and its decode, or None when the label agrees."""
        ...


class OutputReviewer(Protocol):
    """One call over the final subtitle text beside the recognised source lines."""

    def review(self, lines: Sequence[OutputLine], *, context: str = "") -> Sequence[LineFlag]:
        """One flag per clearly wrong final line; empty when every line reads right."""
        ...


def _overlaps(first_start: int, first_end: int, second_start: int, second_end: int) -> bool:
    return first_start < second_end and first_end > second_start


def audit_language(
    segments: Sequence[Segment],
    auditor: LanguageAuditor | None,
    *,
    decode_gate: DecodeGate | None = None,
) -> tuple[tuple[AuditFlag, ...], tuple[Segment, ...]]:
    """Re-decode each line whose own audio fits another language better than its label.

    Returns the `language` flags and the replacement segments (same id and span, the new
    language, text and words clamped to the span). A failing auditor leaves the line as it
    is and records no flag. `decode_gate` serialises the decodes on the shared model.
    """
    if auditor is None:
        return (), ()
    flags: list[AuditFlag] = []
    replacements: list[Segment] = []
    for segment in segments:
        try:
            with decode_section(decode_gate):
                finding = auditor.better(segment)
        except Exception:
            finding = None
        if finding is None:
            continue
        language = finding.language.strip().lower()
        label = (segment.language or "").strip().lower()
        text = finding.text.strip()
        if not text or not language or language == label:
            continue
        words = words_within(finding.words, segment.start_ms, segment.end_ms)
        replacements.append(
            replace(
                segment,
                text=text,
                language=language or segment.language,
                words=words if words else segment.words,
            )
        )
        flags.append(
            AuditFlag(
                segment.id,
                AUDIT_LANGUAGE,
                f"its own audio matches {language} better than the label {label}",
                FIX_REDECODED if text != segment.text.strip() else FIX_NONE,
            )
        )
    return tuple(flags), tuple(replacements)


def audit_text(
    segments: Sequence[Segment],
    texts: Mapping[int, str],
    *,
    reviewer: OutputReviewer | None = None,
    context: str = "",
) -> tuple[tuple[AuditFlag, ...], tuple[tuple[int, str], ...]]:
    """Check the final subtitle text of every kept line; return flags and re-translation work.

    `texts` maps each recognised line's id to the subtitle text written for it (the
    translation, or the source text when the line is written as spoken). A blank text is
    flagged `uncovered` without a model call. The reviewer's flags are `meaning` flags,
    filtered to ids that were asked about. A failing reviewer leaves that check's flags
    out rather than failing the run. `retranslate` pairs each flagged id with the reason
    to give the translator when asking for that line again.
    """
    flags: list[AuditFlag] = []
    retranslate: list[tuple[int, str]] = []
    for segment in segments:
        if not str(texts.get(segment.id, "")).strip():
            reason = f"the line at {segment.start_ms}-{segment.end_ms} ms has no subtitle text"
            flags.append(AuditFlag(segment.id, AUDIT_UNCOVERED, reason))
            retranslate.append((segment.id, reason))
    if reviewer is not None:
        lines = [
            OutputLine(
                line_id=segment.id,
                language=(segment.language or "").strip().lower(),
                source=segment.text,
                text=str(texts.get(segment.id, "")).strip() or segment.text,
            )
            for segment in segments
        ]
        found: tuple[LineFlag, ...] = ()
        if lines:
            try:
                found = tuple(reviewer.review(lines, context=context))
            except Exception:
                found = ()
        known = {segment.id for segment in segments}
        for flag in found:
            if flag.line_id not in known:
                continue
            flags.append(AuditFlag(flag.line_id, AUDIT_MEANING, flag.reason))
            retranslate.append((flag.line_id, flag.reason))
    seen: set[int] = set()
    raised: list[tuple[int, str]] = []
    for line_id, reason in retranslate:
        if line_id in seen:
            continue
        seen.add(line_id)
        raised.append((line_id, reason))
    return tuple(flags), tuple(raised)


def audit_cues(
    segments: Sequence[Segment],
    cues: Sequence[Cue],
) -> tuple[AuditFlag, ...]:
    """The two coverage checks over the finished cues: every line shown, every cue sourced."""
    flags: list[AuditFlag] = []
    for segment in segments:
        if not any(
            _overlaps(cue.start_ms, cue.end_ms, segment.start_ms, segment.end_ms) for cue in cues
        ):
            flags.append(
                AuditFlag(
                    segment.id,
                    AUDIT_UNCOVERED,
                    f"the line at {segment.start_ms}-{segment.end_ms} ms reaches no subtitle cue",
                )
            )
    for cue in cues:
        if not any(
            _overlaps(cue.start_ms, cue.end_ms, segment.start_ms, segment.end_ms)
            for segment in segments
        ):
            flags.append(
                AuditFlag(
                    cue.id,
                    AUDIT_INVENTED,
                    f"cue {cue.id} at {cue.start_ms}-{cue.end_ms} ms sits over no recognised line",
                )
            )
    return tuple(flags)


def mark_fixed(flags: Sequence[AuditFlag], line_id: int, fix: str) -> tuple[AuditFlag, ...]:
    """The flags with `line_id`'s records marked `fix`; other lines are untouched.

    A line flagged `uncovered` or `meaning` records `translated` when its re-translation
    was accepted; a `language` flag already records `redecoded` from the re-decode.
    """
    out: list[AuditFlag] = []
    for flag in flags:
        if flag.line_id == line_id and flag.kind in (AUDIT_UNCOVERED, AUDIT_MEANING):
            out.append(replace(flag, fix=fix))
        else:
            out.append(flag)
    return tuple(out)


__all__ = [
    "AUDIT_INVENTED",
    "AUDIT_KINDS",
    "AUDIT_LANGUAGE",
    "AUDIT_MEANING",
    "AUDIT_RETRY_LIMIT",
    "AUDIT_UNCOVERED",
    "FIX_NONE",
    "FIX_REDECODED",
    "FIX_TRANSLATED",
    "LANGUAGE_MARGIN",
    "AuditError",
    "AuditFlag",
    "AuditRejected",
    "AuditUnavailable",
    "LanguageAuditor",
    "LanguageFinding",
    "OutputLine",
    "OutputReviewer",
    "audit_cues",
    "audit_language",
    "audit_text",
    "mark_fixed",
]
