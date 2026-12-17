"""Glossary: the hidden working file, the nomination gate, and its two consumption forms.

Each test is named after the behaviour it protects: a header row and one row per term; an
existing file loaded and never overwritten by generation; the audit; and a job that runs
with no glossary at all.

The endpoint nominates terms; `merge_glossary` is the gate. These tests state that gate
(literal in the pass-one text, NFC, deduplicated, capped) rather than one recording's
outcome.
"""

from __future__ import annotations

import unicodedata
from pathlib import Path

import pytest

from subsmith.pipeline.glossary import (
    GLOSSARY_FILENAME,
    MAX_TERMS,
    Glossary,
    GlossaryEntry,
    GlossaryError,
    NominatedTerm,
    load_glossary,
    merge_glossary,
    write_glossary,
)

# --- The file -------------------------------------------------------------------------


def test_write_adds_a_header_and_one_row_per_term(tmp_path: Path) -> None:
    path = write_glossary(
        tmp_path / GLOSSARY_FILENAME,
        Glossary(entries=(GlossaryEntry("Minjun", "민준", "friend"), GlossaryEntry("Seoul"))),
    )
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    assert lines[0] == "source_term\ttarget_term\tnote"
    assert lines[1] == "Minjun\t민준\tfriend"
    assert lines[2] == "Seoul\t\t"
    assert path.read_text(encoding="utf-8-sig").endswith("\n")


def test_load_round_trips_what_write_produced(tmp_path: Path) -> None:
    glossary = Glossary(
        entries=(GlossaryEntry("Minjun", "민준"), GlossaryEntry("Seoul", "", "city"))
    )
    path = write_glossary(tmp_path / GLOSSARY_FILENAME, glossary)
    assert load_glossary(path) == glossary


def test_a_missing_glossary_is_empty_rather_than_an_error(tmp_path: Path) -> None:
    assert load_glossary(tmp_path / GLOSSARY_FILENAME) == Glossary()


def test_the_file_starts_with_a_utf8_bom(tmp_path: Path) -> None:
    path = write_glossary(
        tmp_path / GLOSSARY_FILENAME, Glossary(entries=(GlossaryEntry("Seoul", "서울"),))
    )
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")


def test_a_bomless_file_still_loads(tmp_path: Path) -> None:
    path = tmp_path / GLOSSARY_FILENAME
    path.write_text("source_term\ttarget_term\tnote\nSeoul\t서울\t\n", encoding="utf-8")
    assert load_glossary(path) == Glossary(entries=(GlossaryEntry("Seoul", "서울"),))


def test_a_note_with_a_tab_and_a_newline_round_trips(tmp_path: Path) -> None:
    glossary = Glossary(
        entries=(GlossaryEntry("Minjun", "민준", "from ep. 3\tthe friend\nkeep the spelling"),)
    )
    path = write_glossary(tmp_path / GLOSSARY_FILENAME, glossary)
    assert len(path.read_text(encoding="utf-8-sig").splitlines()) == 2
    assert load_glossary(path) == glossary


def test_a_backslash_in_a_note_round_trips(tmp_path: Path) -> None:
    glossary = Glossary(entries=(GlossaryEntry("Minjun", "민준", r"same as C:\video\notes"),))
    path = write_glossary(tmp_path / GLOSSARY_FILENAME, glossary)
    assert load_glossary(path) == glossary


def test_a_carriage_return_in_a_note_round_trips(tmp_path: Path) -> None:
    entry = GlossaryEntry("Minjun", "민준", "first line\rsecond line")
    path = write_glossary(tmp_path / GLOSSARY_FILENAME, Glossary(entries=(entry,)))

    assert path.read_text(encoding="utf-8-sig").splitlines() == [
        "source_term\ttarget_term\tnote",
        "Minjun\t민준\tfirst line\\rsecond line",
    ]
    assert load_glossary(path) == Glossary(entries=(entry,))


def test_a_row_without_three_columns_names_the_line(tmp_path: Path) -> None:
    path = tmp_path / GLOSSARY_FILENAME
    path.write_text("source_term\ttarget_term\tnote\nMinjun\t민준\n", encoding="utf-8")
    with pytest.raises(GlossaryError, match="line 2"):
        load_glossary(path)


def test_a_file_that_is_not_utf8_is_refused_as_a_glossary_error(tmp_path: Path) -> None:
    path = tmp_path / GLOSSARY_FILENAME
    path.write_bytes(b"term\trender\tnote\n\xff\xfe\tx\ty\n")
    with pytest.raises(GlossaryError, match="utf-8"):
        load_glossary(path)


def test_a_repeated_source_term_is_refused(tmp_path: Path) -> None:
    path = tmp_path / GLOSSARY_FILENAME
    path.write_text(
        "source_term\ttarget_term\tnote\nMinjun\t민준\t\nMinjun\t민준2\t\n", encoding="utf-8"
    )
    with pytest.raises(GlossaryError, match="Minjun"):
        load_glossary(path)


def test_a_file_with_only_a_header_is_empty(tmp_path: Path) -> None:
    path = tmp_path / GLOSSARY_FILENAME
    path.write_text("source_term\ttarget_term\tnote\n", encoding="utf-8")
    assert load_glossary(path) == Glossary()


# --- The nomination gate --------------------------------------------------------------


def test_a_nominated_term_is_added_with_its_rendering() -> None:
    merged = merge_glossary(
        Glossary(),
        (NominatedTerm("Minjun", "민준", "person"),),
        transcript="I met Minjun at the station.",
    )
    assert merged.entries == (GlossaryEntry("Minjun", "민준", "person"),)


def test_a_term_the_transcript_does_not_contain_is_dropped(tmp_path: Path) -> None:
    merged = merge_glossary(
        Glossary(),
        (NominatedTerm("Seoul", "서울"),),
        transcript="I met Minjun at the station.",
    )
    assert merged == Glossary()
    path = write_glossary(tmp_path / GLOSSARY_FILENAME, merged)
    assert path.read_text(encoding="utf-8-sig") == "source_term\ttarget_term\tnote\n"


def test_an_existing_row_is_never_touched() -> None:
    existing = Glossary(entries=(GlossaryEntry("Minjun", "민준", "kept"),))
    merged = merge_glossary(
        existing,
        (NominatedTerm("Minjun", "Min-jun", "person"), NominatedTerm("Seoul", "서울")),
        transcript="Minjun knows Seoul.",
    )
    assert merged.entries[0] == GlossaryEntry("Minjun", "민준", "kept")
    assert [entry.source_term for entry in merged.entries] == ["Minjun", "Seoul"]
    assert merged.entries[1].target_term == "서울"


def test_a_duplicate_is_skipped_case_insensitively() -> None:
    merged = merge_glossary(
        Glossary(),
        (NominatedTerm("JYP", "JYP"), NominatedTerm("jyp", "JYP Entertainment")),
        transcript="JYP was mentioned.",
    )
    assert [entry.source_term for entry in merged.entries] == ["JYP"]


def test_nfc_forms_are_merged() -> None:
    decomposed = unicodedata.normalize("NFD", "민준")
    merged = merge_glossary(
        Glossary(),
        (NominatedTerm(decomposed, "Minjun"),),
        transcript="민준 arrived.",
    )
    assert merged.entries[0].source_term == "민준"


def test_the_new_terms_are_capped() -> None:
    terms = tuple(NominatedTerm(f"term{number}", "x") for number in range(MAX_TERMS + 5))
    merged = merge_glossary(Glossary(), terms, transcript=" ".join(term.term for term in terms))
    assert len(merged) == MAX_TERMS


def test_a_blank_nominated_term_is_refused() -> None:
    with pytest.raises(GlossaryError, match="blank"):
        NominatedTerm("  ")


# --- Consumption: hotwords and prompt pairs -------------------------------------------


def test_every_source_term_is_a_hotword_even_without_a_target() -> None:
    glossary = Glossary(entries=(GlossaryEntry("Minjun", "민준"), GlossaryEntry("Seoul")))
    assert glossary.hotwords == ("Minjun", "Seoul")


def test_only_rows_with_a_target_reach_the_translation_prompt() -> None:
    glossary = Glossary(entries=(GlossaryEntry("Minjun", "민준"), GlossaryEntry("Seoul")))
    assert glossary.pairs == (("Minjun", "민준"),)
    assert glossary.targets == ("민준",)
