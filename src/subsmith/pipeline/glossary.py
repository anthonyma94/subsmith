"""Glossary: the hidden working file that keeps names consistent across a job.

Lane 03. Generated after the first recognition pass, used as hotwords for the second
(GL3.1, TR2.6), injected into every translation prompt (GL3.3) and audited against the
finished cues (GL3.4). It is also loaded and extended rather than replaced, so a later
revision of the same series inherits the spellings a person already agreed to (GL3.2).

Candidate extraction is a heuristic, and the design leaves which heuristics work to the
builder: capitalized Latin tokens that are not sentence-initial, quoted strings, and
anything the caller supplies. A candidate with no target rendering stays in the file as
context only, which is why `pairs` and `hotwords` are not the same list.

The file is UTF-8 with a BOM, because Excel on Windows reads BOM-less UTF-8 as ANSI and
would show a Korean target as mojibake to the person editing it. Fields escape backslash,
tab, newline and carriage return (`\\\\`, `\\t`, `\\n`, `\\r`), so a note can be a sentence
without breaking the one-row-per-line shape.
"""

from __future__ import annotations

import os
import re
import tempfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from subsmith.pipeline.types import Segment

GLOSSARY_FILENAME = "glossary.tsv"
HEADER: tuple[str, str, str] = ("source_term", "target_term", "note")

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
    if "\x00" in value:
        raise GlossaryError(f"glossary {name} must not contain a null character")
    return value


_ESCAPES = {"\\": "\\\\", "\t": "\\t", "\n": "\\n", "\r": "\\r"}
_UNESCAPES = {"\\": "\\", "t": "\t", "n": "\n", "r": "\r"}
_ESCAPE = re.compile(r"\\(.)")


def _escape(value: str) -> str:
    """One field on one physical line: backslash, tab, newline and CR are escaped."""
    return "".join(_ESCAPES.get(character, character) for character in value)


def _unescape(value: str) -> str:
    """Reverse `_escape`, leaving an unknown or trailing escape as written."""
    return _ESCAPE.sub(
        lambda match: _UNESCAPES.get(match.group(1), match.group(0)),
        value,
    )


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


def write_glossary(path: Path, glossary: Glossary) -> Path:
    """Write the BOM-prefixed header and one escaped row per term, atomically (GL3.1)."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = ["\t".join(HEADER)]
    rows.extend(
        "\t".join(_escape(field) for field in (entry.source_term, entry.target_term, entry.note))
        for entry in glossary.entries
    )
    body = "\n".join(rows) + "\n"
    handle, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}-", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8-sig", newline="\n") as stream:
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
        lines = source.read_text(encoding="utf-8-sig").splitlines()
    except OSError as error:
        raise GlossaryError(f"cannot read glossary {source}: {error}") from error
    entries: list[GlossaryEntry] = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        parts = line.split("\t")
        if number == 1 and tuple(parts) == HEADER:
            continue
        if len(parts) != len(HEADER):
            raise GlossaryError(
                f"{source.name} line {number} has {len(parts)} columns, expected"
                f" {len(HEADER)} (source_term, target_term, note)"
            )
        entries.append(
            GlossaryEntry(
                source_term=_unescape(parts[0]),
                target_term=_unescape(parts[1]),
                note=_unescape(parts[2]),
            )
        )
    return Glossary(entries=tuple(entries))


__all__ = [
    "GLOSSARY_FILENAME",
    "HEADER",
    "Glossary",
    "GlossaryEntry",
    "GlossaryError",
    "extract_candidates",
    "load_glossary",
    "merge_glossary",
    "write_glossary",
]
