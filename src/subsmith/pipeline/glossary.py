"""Glossary: the hidden working file that keeps names consistent across a job.

Generated after the first recognition pass, it feeds the second pass as hotwords, is
injected into every translation prompt, and is audited against the finished cues. It is
also loaded and extended rather than replaced, so a re-run of the same job inherits the
rows already in the file.

Candidate extraction is one endpoint call after pass one: it nominates the names, places,
works, dishes and recurring terms whose English rendering has to stay consistent, with a
headword and a rendering for each. The caller keeps only terms that occur literally in
the pass-one text, so a model cannot invent one. A term with no rendering stays in the
file as context only, which is why `pairs` and `hotwords` are not the same list.

The file is UTF-8 with a BOM, because Excel on Windows reads BOM-less UTF-8 as ANSI and
would show a Korean target as mojibake to the person editing it. Fields escape backslash,
tab, newline and carriage return (`\\\\`, `\\t`, `\\n`, `\\r`), so a note can be a sentence
without breaking the one-row-per-line shape.
"""

from __future__ import annotations

import os
import re
import tempfile
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

GLOSSARY_FILENAME = "glossary.tsv"
HEADER: tuple[str, str, str] = ("source_term", "target_term", "note")

# A bound on new rows per job, not a measured optimum: every row is injected into every
# translation chunk, so the list has to stay short enough to read.
MAX_TERMS = 40
MAX_TERM_CHARS = 40


class GlossaryError(ValueError):
    """A glossary file or entry cannot be read or written as tab-separated rows."""


class NominatorError(ValueError):
    """The endpoint could not produce a usable term list."""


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
    """The whole working file. Order is the order terms were first seen.

    `hints` holds, per nominated term, the transcript line ids where it is spoken and the
    spellings to hint a window with (term, rendering, and the rendering when the term is
    in another script). It is not written to the file and is empty for a glossary loaded
    from disk.
    """

    entries: tuple[GlossaryEntry, ...] = ()
    hints: tuple[tuple[tuple[int, ...], tuple[str, ...]], ...] = ()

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
        object.__setattr__(self, "hints", tuple(self.hints))

    def __len__(self) -> int:
        return len(self.entries)

    @property
    def hotwords(self) -> tuple[str, ...]:
        """Every source term, whether or not it has a target."""
        return tuple(entry.source_term for entry in self.entries)

    @property
    def pairs(self) -> tuple[tuple[str, str], ...]:
        """Only rows with a rendering: a context-only row is not an instruction."""
        return tuple(
            (entry.source_term, entry.target_term) for entry in self.entries if entry.target_term
        )

    @property
    def targets(self) -> tuple[str, ...]:
        return tuple(target for _, target in self.pairs)

    def hotwords_for_window(
        self,
        start_ms: int,
        end_ms: int,
        segments: Sequence[object],
    ) -> tuple[str, ...]:
        """The hotword spellings for one decode window, from the nominator's line ids.

        A window gets the terms whose `lines` include a segment starting inside
        [start_ms, end_ms), plus every term with no lines at all (a term the context names
        and the transcript never placed). Terms are expanded with their rendering
        spellings so the recogniser can write the name in its own script (ワンス and ONCE
        beside each other). A window with no term gets an empty tuple: no hints.
        """
        starts = {
            getattr(segment, "id", None): getattr(segment, "start_ms", None) for segment in segments
        }
        chosen: list[str] = []
        for line_ids, spellings in self.hints:
            if not line_ids:
                chosen.extend(spellings)
                continue
            if any(
                (position := starts.get(line_id)) is not None and start_ms <= position < end_ms
                for line_id in line_ids
            ):
                chosen.extend(spellings)
        return tuple(dict.fromkeys(chosen))


@dataclass(frozen=True, slots=True)
class NominatedTerm:
    """One term an endpoint proposed, with the rendering and where it is spoken.

    `term` is the correct spelling in the spoken language; `heard` is the wrong spelling
    the transcript shows for it (empty when the transcript wrote it right or never wrote
    it); `lines` are the transcript line ids where the term is spoken, heard right or
    wrong.
    """

    term: str
    rendering: str = ""
    kind: str = ""
    heard: str = ""
    lines: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        for name in ("term", "rendering", "kind", "heard"):
            _check_field(getattr(self, name), name)
        if not self.term.strip():
            raise GlossaryError("a nominated term must not be blank")
        ids = tuple(self.lines)
        for value in ids:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise GlossaryError(
                    f"nominated term lines must be non-negative ints, got {value!r}"
                )
        object.__setattr__(self, "term", self.term.strip())
        object.__setattr__(self, "rendering", self.rendering.strip())
        object.__setattr__(self, "kind", self.kind.strip())
        object.__setattr__(self, "heard", self.heard.strip())
        object.__setattr__(self, "lines", ids)


def hint_spellings(term: str, rendering: str) -> tuple[str, ...]:
    """The spellings a window hint carries for one term: the spoken form, the rendering,
    and the rendering when the term is written in another script (ワンス -> ONCE)."""
    values = [term, rendering]
    if rendering and term and rendering.casefold() != term.casefold():
        latin_term = all(ord(ch) < 0x2E80 for ch in term if ch.isalpha())
        latin_rendering = all(ord(ch) < 0x2E80 for ch in rendering if ch.isalpha())
        if latin_rendering and not latin_term:
            values.append(rendering)
    return tuple(dict.fromkeys(value for value in values if value))


def merge_glossary(
    existing: Glossary,
    nominated: Sequence[NominatedTerm],
    *,
    transcript: str,
    context: str = "",
) -> Glossary:
    """Append literal and context-named terms without touching a row that already exists.

    A term is normalised to NFC and deduplicated casefolded, so two spellings of one word
    do not become two rows. A term enters the file when it occurs literally in the
    transcript, or when the job context names it (so a venue or a person the recogniser
    mis-heard, or never spelled at all, can still get a row and a hotword); a term in
    neither is refused. Context terms come first so a token-bounded hotword list keeps
    them. A row whose rendering equals another row's source term is refused: the
    translator would then read one name as another. The cap keeps the prompt block
    readable, not because a longer list would be wrong.
    """
    joined = unicodedata.normalize("NFC", transcript).casefold()
    context_folded = unicodedata.normalize("NFC", context).casefold()
    known = {
        unicodedata.normalize("NFC", entry.source_term).casefold() for entry in existing.entries
    }
    named_entries: list[GlossaryEntry] = []
    literal_entries: list[GlossaryEntry] = []
    for item in nominated:
        if not isinstance(item, NominatedTerm):
            raise GlossaryError(f"nominated terms must be NominatedTerm, got {type(item).__name__}")
        term = unicodedata.normalize("NFC", item.term).strip()
        if not term or len(term) > MAX_TERM_CHARS:
            continue
        key = term.casefold()
        if key in known:
            continue
        heard = unicodedata.normalize("NFC", item.heard).strip().casefold()
        literal = key in joined or (bool(heard) and heard in joined)
        named = bool(context_folded) and key in context_folded
        if not literal and not named:
            continue
        known.add(key)
        entry = GlossaryEntry(
            source_term=term,
            target_term=unicodedata.normalize("NFC", item.rendering),
            note=item.kind,
        )
        if named and not literal:
            named_entries.append(entry)
        else:
            literal_entries.append(entry)
    ordered = [*named_entries, *literal_entries]
    sources = {e.source_term.casefold() for e in existing.entries} | {
        e.source_term.casefold() for e in ordered
    }
    guarded: list[GlossaryEntry] = []
    for entry in ordered:
        target = entry.target_term.casefold()
        if target and target in sources and target != entry.source_term.casefold():
            continue
        guarded.append(entry)
        if len(guarded) >= MAX_TERMS:
            break
    kept_terms = {entry.source_term.casefold() for entry in guarded}
    hints = tuple(
        (tuple(item.lines), hint_spellings(item.term, item.rendering))
        for item in nominated
        if isinstance(item, NominatedTerm) and item.term.casefold() in kept_terms
    )
    return Glossary(entries=(*existing.entries, *guarded), hints=hints)


def write_glossary(path: Path, glossary: Glossary) -> Path:
    """Write the BOM-prefixed header and one escaped row per term, atomically."""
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
    """Read a glossary file, or return an empty one when it does not exist."""
    source = Path(path)
    if not source.is_file():
        return Glossary()
    try:
        lines = source.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        # A file saved in a legacy encoding (the ANSI case the BOM exists for) is an
        # unreadable glossary, not a crash: callers rebuild it and record the reason.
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
    "MAX_TERMS",
    "MAX_TERM_CHARS",
    "Glossary",
    "GlossaryEntry",
    "GlossaryError",
    "NominatedTerm",
    "NominatorError",
    "load_glossary",
    "merge_glossary",
    "write_glossary",
]
