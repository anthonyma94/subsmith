"""Glossary: the hidden working file that keeps names consistent across a job.

Lane 03. Generated after the first recognition pass, used as hotwords for the second
(GL3.1, TR2.6), injected into every translation prompt (GL3.3) and audited against the
finished cues (GL3.4). It is also loaded and extended rather than replaced, so a later
revision of the same series inherits the spellings a person already agreed to (GL3.2).

Candidate extraction is a heuristic, and the design leaves which heuristics work to the
builder: capitalized Latin tokens that are not sentence-initial, quoted strings, and
anything the caller supplies. A candidate with no target rendering stays in the file as
context only, which is why `pairs` and `hotwords` are not the same list.
"""

from __future__ import annotations

import os
import re
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from subsmith.pipeline.protocols import TranslationRequest, TranslationUnit, Translator
from subsmith.pipeline.types import Segment

GLOSSARY_FILENAME = "glossary.tsv"
HEADER: tuple[str, str, str] = ("source_term", "target_term", "note")

# GL3.3: one request per batch of candidates, and never more than a translation chunk.
RENDERING_BATCH = 20

# The design's three sources: quoted strings, then capitalized Latin tokens that cannot
# simply be a sentence opening.
QUOTED = re.compile(r'"([^"\n]{1,60})"')
SINGLE_QUOTED = re.compile(r"'([^'\n]{2,60})'")
CAPITALIZED = re.compile(r"[A-Z][A-Za-z'\u2019-]{1,}")
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
SENTENCE_ENDS: frozenset[str] = frozenset(".!?\u2026")
OPENERS = " \t\"'\u201c\u201d\u2018\u2019([{"


class GlossaryError(ValueError):
    """A glossary file or entry cannot be read or written as tab-separated rows."""


def _check_field(value: str, name: str) -> str:
    if not isinstance(value, str):
        raise GlossaryError(f"glossary {name} must be a str, got {type(value).__name__}")
    if any(character in value for character in "\t\r\n"):
        raise GlossaryError(f"glossary {name} must not contain a tab or a newline")
    return value


@dataclass(frozen=True, slots=True)
class GlossaryEntry:
    """One row: the source term, its agreed rendering (or empty), and a note."""

    source_term: str
    target_term: str = ""
    note: str = ""

    def __post_init__(self) -> None:
        _check_field(self.source_term, "source_term")
        _check_field(self.target_term, "target_term")
        _check_field(self.note, "note")
        if not self.source_term.strip():
            raise GlossaryError("glossary source_term must not be blank")
        object.__setattr__(self, "source_term", self.source_term.strip())
        object.__setattr__(self, "target_term", self.target_term.strip())
        object.__setattr__(self, "note", self.note.strip())


@dataclass(frozen=True, slots=True)
class Glossary:
    """The whole working file. Order is the order terms were first seen."""

    entries: tuple[GlossaryEntry, ...] = ()

    def __post_init__(self) -> None:
        entries = tuple(self.entries)
        seen: set[str] = set()
        for entry in entries:
            if not isinstance(entry, GlossaryEntry):
                raise GlossaryError(
                    f"glossary entries must be GlossaryEntry, got {type(entry).__name__}"
                )
            if entry.source_term in seen:
                raise GlossaryError(f"glossary repeats the source term {entry.source_term!r}")
            seen.add(entry.source_term)
        object.__setattr__(self, "entries", entries)

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def hotwords(self) -> tuple[str, ...]:
        """Every source term, whether or not it has a target (TR2.6)."""
        return tuple(entry.source_term for entry in self.entries)

    @property
    def pairs(self) -> tuple[tuple[str, str], ...]:
        """Only rows with a rendering: a context-only row is not an instruction (GL3.3)."""
        return tuple(
            (entry.source_term, entry.target_term) for entry in self.entries if entry.target_term
        )

    @property
    def targets(self) -> tuple[str, ...]:
        return tuple(target for _, target in self.pairs)


def _sentence_opening(text: str, position: int) -> bool:
    """True when the token at `position` opens a sentence rather than sitting inside one."""
    prefix = text[:position].rstrip(OPENERS)
    return not prefix or prefix[-1] in SENTENCE_ENDS


def extract_candidates(segments: Sequence[Segment]) -> tuple[str, ...]:
    """Terms worth tracking, in first-seen order, deduplicated.

    Three filters keep the file usable as hotwords: a token that also appears lowercase
    somewhere in the pass-one text is a sentence capital rather than a name; a sentence
    opening is taken only when the same spelling opens a sentence more than once, which
    is how a name said at the start of one line survives; and quoted strings are taken
    as written. The rules trade recall for precision deliberately: a wrong hotword is
    injected into every translation prompt, a missed one costs a consistent spelling.
    """
    joined = " ".join(segment.text for segment in segments)
    lowercase = {token.casefold() for token in WORD.findall(joined) if token[:1].islower()}
    openings = Counter(match.group(0) for match in CAPITALIZED.finditer(joined))
    found: dict[str, None] = {}
    for segment in segments:
        for pattern in (QUOTED, SINGLE_QUOTED):
            for match in pattern.finditer(segment.text):
                candidate = match.group(1).strip()
                if candidate:
                    found.setdefault(candidate, None)
        for match in CAPITALIZED.finditer(segment.text):
            token = match.group(0)
            if token.casefold() in lowercase:
                continue
            if _sentence_opening(segment.text, match.start()) and openings[token] < 2:
                continue
            found.setdefault(token, None)
    return tuple(found)


def merge_glossary(existing: Glossary, candidates: Sequence[str]) -> Glossary:
    """Append new terms without touching a row that already exists (GL3.2)."""
    known = {entry.source_term for entry in existing.entries}
    added: list[GlossaryEntry] = []
    for candidate in candidates:
        term = candidate.strip()
        if not term or term in known:
            continue
        known.add(term)
        added.append(GlossaryEntry(term))
    return Glossary(entries=(*existing.entries, *added))


def _rendering_text(answer: object, unit_id: int) -> str:
    """One rendering out of an answer, or empty when the answer does not carry a usable one.

    GL3.3 is deliberately lenient here, unlike the translation validator: the question
    asks for a rendering of each candidate, not for an exact id set, and a candidate the
    answer leaves out is context only rather than an error. A value that cannot be a
    tab-separated field is treated the same as an omission.
    """
    if not isinstance(answer, Mapping):
        return ""
    value = answer.get(str(unit_id), answer.get(unit_id))
    if not isinstance(value, str):
        return ""
    text = value.strip()
    if not text or any(character in text for character in "\t\r\n"):
        return ""
    return text


def request_renderings(
    glossary: Glossary,
    translator: Translator,
    *,
    source_lang: str,
    target_lang: str,
    context: str = "",
    batch_size: int = RENDERING_BATCH,
    terms: Sequence[str] | None = None,
) -> Glossary:
    """GL3.3: ask once per batch for a target rendering of each candidate.

    Only rows still without a target are asked about, and `terms` narrows that to the
    candidates this run extracted, so a row already in the file is never asked about
    again: a loaded glossary is extended, never rewritten (GL3.2). The answer is keyed
    by the unit id in the request, and a batch may answer part of its candidates: what
    it leaves out keeps an empty `target_term` and stays in the file as context only.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise GlossaryError(f"rendering batch size must be a positive int, got {batch_size!r}")
    wanted = None if terms is None else {term.strip() for term in terms}
    pending = [
        entry
        for entry in glossary.entries
        if not entry.target_term and (wanted is None or entry.source_term in wanted)
    ]
    if not pending:
        return glossary

    renderings: dict[str, str] = {}
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        units = tuple(
            TranslationUnit(id=index, text=entry.source_term) for index, entry in enumerate(batch)
        )
        request = TranslationRequest(
            units=units,
            source_lang=source_lang,
            target_lang=target_lang,
            context=context,
        )
        answer = translator.translate(request)
        for unit, entry in zip(units, batch, strict=True):
            text = _rendering_text(answer, unit.id)
            if text:
                renderings[entry.source_term] = text

    if not renderings:
        return glossary
    return Glossary(
        entries=tuple(
            entry
            if entry.target_term
            else replace(entry, target_term=renderings.get(entry.source_term, ""))
            for entry in glossary.entries
        )
    )


def write_glossary(path: Path, glossary: Glossary) -> Path:
    """Write the header and one row per term, atomically (GL3.1)."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = ["\t".join(HEADER)]
    rows.extend(
        "\t".join((entry.source_term, entry.target_term, entry.note)) for entry in glossary.entries
    )
    body = "\n".join(rows) + "\n"
    handle, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}-", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
    return destination


def load_glossary(path: Path) -> Glossary:
    """Read a glossary file, or return an empty one when it does not exist (GL3.6)."""
    source = Path(path)
    if not source.is_file():
        return Glossary()
    try:
        lines = source.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise GlossaryError(f"cannot read glossary {source}: {error}") from error
    entries: list[GlossaryEntry] = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        if number == 1 and tuple(line.split("\t")) == HEADER:
            continue
        parts = line.split("\t")
        if len(parts) != len(HEADER):
            raise GlossaryError(
                f"{source.name} line {number} has {len(parts)} columns, expected"
                f" {len(HEADER)} (source_term, target_term, note)"
            )
        entries.append(GlossaryEntry(source_term=parts[0], target_term=parts[1], note=parts[2]))
    return Glossary(entries=tuple(entries))


__all__ = [
    "GLOSSARY_FILENAME",
    "HEADER",
    "RENDERING_BATCH",
    "Glossary",
    "GlossaryEntry",
    "GlossaryError",
    "extract_candidates",
    "load_glossary",
    "merge_glossary",
    "request_renderings",
    "write_glossary",
]
