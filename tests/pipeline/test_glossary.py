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


# --- finding 03: context-named terms and the rendering guard ---------------------------


def test_a_context_named_term_enters_the_glossary_even_when_the_transcript_misspells_it() -> None:
    context = "TWICE THIS IS FOR WORLD TOUR IN JAPAN MUFG; ジヒョ (Jihyo) introduces herself"
    merged = merge_glossary(
        Glossary(),
        (NominatedTerm("MUFG", "MUFG", "place"), NominatedTerm("ジヒョ", "Jihyo", "person")),
        transcript="はい、千代です。",
        context=context,
    )
    assert [entry.source_term for entry in merged.entries] == ["MUFG", "ジヒョ"]


def test_a_term_named_by_neither_transcript_nor_context_is_still_dropped() -> None:
    merged = merge_glossary(
        Glossary(),
        (NominatedTerm("Seoul", "서울"),),
        transcript="I met Minjun at the station.",
        context="a variety show in a studio",
    )
    assert merged == Glossary()


def test_context_terms_come_before_transcript_terms() -> None:
    merged = merge_glossary(
        Glossary(),
        (NominatedTerm("Minjun", "민준", "person"), NominatedTerm("MUFG", "MUFG", "place")),
        transcript="I met Minjun.",
        context="the MUFG stadium",
    )
    assert [entry.source_term for entry in merged.entries] == ["MUFG", "Minjun"]


def test_a_row_whose_rendering_equals_another_rows_source_term_is_refused() -> None:
    merged = merge_glossary(
        Glossary(),
        (NominatedTerm("千代", "Jihyo", "person"), NominatedTerm("Jihyo", "ジヒョ", "person")),
        transcript="千代です。",
    )
    assert [entry.source_term for entry in merged.entries] == ["千代"]
    assert merged.entries[0].target_term == "Jihyo"


# --- step A: nominator carries heard/lines; hints per window ---------------------------


def test_a_misheard_term_enters_when_its_heard_spelling_is_in_the_transcript() -> None:
    merged = merge_glossary(
        Glossary(),
        (NominatedTerm("ジヒョ", "Jihyo", "person", heard="千代", lines=(12,)),),
        transcript="みなさんこんにちは、TWICEの千代です",
    )
    assert [entry.source_term for entry in merged.entries] == ["ジヒョ"]
    assert merged.hints == (((12,), ("ジヒョ", "Jihyo")),)


def test_hints_carry_the_rendering_beside_a_foreign_script_term() -> None:
    from subsmith.pipeline.glossary import hint_spellings

    assert hint_spellings("ワンス", "ONCE") == ("ワンス", "ONCE")
    assert hint_spellings("MUFG", "MUFG") == ("MUFG",)
    assert hint_spellings("도쿄", "Tokyo") == ("도쿄", "Tokyo")


def test_each_window_gets_only_the_terms_spoken_in_it_plus_context_terms() -> None:
    from subsmith.pipeline.types import Segment

    merged = merge_glossary(
        Glossary(),
        (
            NominatedTerm("ジヒョ", "Jihyo", "person", heard="千代", lines=(3,)),
            NominatedTerm("ワンス", "ONCE", "term", heard="温州", lines=(2,)),
            NominatedTerm("MUFG", "MUFG", "org"),
        ),
        transcript="はい、温州のみなさん みなさんこんにちは、TWICEの千代です",
        context="TWICE at MUFG stadium",
    )
    segments = (
        Segment(1, 0, 1_000, "x", language="ja"),
        Segment(2, 5_000, 6_000, "y", language="ja"),
        Segment(3, 9_000, 10_000, "z", language="ja"),
    )
    assert merged.hotwords_for_window(4_000, 7_000, segments) == ("ワンス", "ONCE", "MUFG")
    assert merged.hotwords_for_window(8_000, 11_000, segments) == ("ジヒョ", "Jihyo", "MUFG")
    assert merged.hotwords_for_window(1_000, 2_000, segments) == ("MUFG",)
