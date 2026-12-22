"""Glossary: the hidden working file, the nomination gate, and its two consumption forms.

Each test is named after the behaviour it protects: a header row and one row per term; the
UTF-8 BOM and bomless loading; control-character round trips; refusals naming the line or
cause; the audit; and a job that runs with no glossary at all.

The endpoint nominates terms; `merge_glossary` is the gate. These tests state that gate
(literal in the pass-one text, NFC, deduplicated, capped) rather than one recording's
outcome.
"""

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


def test_write_and_load_round_trip_the_file_format_with_and_without_bom(tmp_path: Path) -> None:
    glossary = Glossary(entries=(GlossaryEntry("Minjun", "민준", "friend"), GlossaryEntry("Seoul")))
    path = write_glossary(tmp_path / GLOSSARY_FILENAME, glossary)
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    text = path.read_text(encoding="utf-8-sig")
    assert text.splitlines() == [
        "source_term\ttarget_term\tnote",
        "Minjun\t민준\tfriend",
        "Seoul\t\t",
    ]
    assert text.endswith("\n")
    assert load_glossary(path) == glossary

    bomless = tmp_path / "bomless.tsv"
    bomless.write_text("source_term\ttarget_term\tnote\nSeoul\t서울\t\n", encoding="utf-8")
    assert load_glossary(bomless) == Glossary(entries=(GlossaryEntry("Seoul", "서울"),))


def test_a_missing_or_header_only_glossary_is_empty(tmp_path: Path) -> None:
    assert load_glossary(tmp_path / GLOSSARY_FILENAME) == Glossary()
    header = tmp_path / "header.tsv"
    header.write_text("source_term\ttarget_term\tnote\n", encoding="utf-8")
    assert load_glossary(header) == Glossary()


def test_notes_with_control_characters_and_backslashes_round_trip(tmp_path: Path) -> None:
    glossary = Glossary(
        entries=(
            GlossaryEntry("Minjun", "민준", "from ep. 3\tthe friend\nkeep the spelling"),
            GlossaryEntry("Backslash", "백슬래시", r"same as C:\video\notes"),
            GlossaryEntry("Carriage", "캐리지", "first line\rsecond line"),
        )
    )
    path = write_glossary(tmp_path / GLOSSARY_FILENAME, glossary)
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    assert len(lines) == 4
    assert lines[3] == "Carriage\t캐리지\tfirst line\\rsecond line"
    assert load_glossary(path) == glossary


def test_a_malformed_glossary_is_refused_naming_its_cause(tmp_path: Path) -> None:
    short = tmp_path / "short.tsv"
    short.write_text("source_term\ttarget_term\tnote\nMinjun\t민준\n", encoding="utf-8")
    with pytest.raises(GlossaryError, match="line 2"):
        load_glossary(short)

    not_utf8 = tmp_path / "not_utf8.tsv"
    not_utf8.write_bytes(b"term\trender\tnote\n\xff\xfe\tx\ty\n")
    with pytest.raises(GlossaryError, match="utf-8"):
        load_glossary(not_utf8)

    repeated = tmp_path / "repeated.tsv"
    repeated.write_text(
        "source_term\ttarget_term\tnote\nMinjun\t민준\t\nMinjun\t민준2\t\n", encoding="utf-8"
    )
    with pytest.raises(GlossaryError, match="Minjun"):
        load_glossary(repeated)


# --- The nomination gate --------------------------------------------------------------


def test_a_nominated_term_is_added_with_its_rendering() -> None:
    merged = merge_glossary(
        Glossary(),
        (NominatedTerm("Minjun", "민준", "person"),),
        transcript="I met Minjun at the station.",
    )
    assert merged.entries == (GlossaryEntry("Minjun", "민준", "person"),)


def test_a_term_the_transcript_does_not_contain_is_dropped() -> None:
    merged = merge_glossary(
        Glossary(),
        (NominatedTerm("Seoul", "서울"),),
        transcript="I met Minjun at the station.",
    )
    assert merged == Glossary()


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


def test_hotwords_and_prompt_pairs_use_only_the_consumable_terms() -> None:
    glossary = Glossary(entries=(GlossaryEntry("Minjun", "민준"), GlossaryEntry("Seoul")))
    assert glossary.hotwords == ("Minjun", "Seoul")
    assert glossary.pairs == (("Minjun", "민준"),)
    assert glossary.targets == ("민준",)
