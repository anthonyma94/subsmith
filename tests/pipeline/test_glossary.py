"""Glossary: the hidden working file, its candidates, and its two consumption forms.

Named after the lane assertions it protects: GL3.1 a header row and one row per term,
GL3.2 an existing file is loaded and never overwritten by generation, GL3.4 the audit,
and GL3.6 a job runs with no glossary at all.

The extraction rules are the design's three sources (capitalized Latin tokens, quoted
strings, transliterated names) applied to pass-one text. They are heuristics, so the
tests state the rule rather than one recording's outcome.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from subsmith.pipeline.glossary import (
    GLOSSARY_FILENAME,
    Glossary,
    GlossaryEntry,
    GlossaryError,
    extract_candidates,
    load_glossary,
    merge_glossary,
    write_glossary,
)
from subsmith.pipeline.types import Segment, Word


def segment(id: int, text: str, *, start_ms: int = 0) -> Segment:
    words = tuple(
        Word(text=token, start_ms=start_ms + index * 100, end_ms=start_ms + index * 100 + 90)
        for index, token in enumerate(text.split())
    )
    return Segment(
        id=id,
        start_ms=start_ms,
        end_ms=start_ms + len(words) * 100 + 1,
        text=text,
        words=words,
    )


# --- Candidates -----------------------------------------------------------------------


def test_a_capitalized_token_inside_a_sentence_is_a_candidate() -> None:
    candidates = extract_candidates([segment(1, "I met Minjun at the station.")])
    assert candidates == ("Minjun",)


def test_a_sentence_initial_capital_is_not_a_candidate() -> None:
    candidates = extract_candidates([segment(1, "Yesterday we left early.")])
    assert candidates == ()


def test_a_quoted_string_is_a_candidate_whole() -> None:
    candidates = extract_candidates([segment(1, 'He said "see you soon" twice.')])
    assert candidates == ("see you soon",)


def test_candidates_are_deduplicated_in_first_seen_order() -> None:
    candidates = extract_candidates(
        [
            segment(1, "I met Minjun."),
            segment(2, "Minjun knows Seoul.", start_ms=1000),
        ]
    )
    assert candidates == ("Minjun", "Seoul")


def test_a_segment_with_no_candidates_contributes_nothing() -> None:
    assert extract_candidates([segment(1, "we left early.")]) == ()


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


def test_a_row_without_three_columns_names_the_line(tmp_path: Path) -> None:
    path = tmp_path / GLOSSARY_FILENAME
    path.write_text("source_term\ttarget_term\tnote\nMinjun\t민준\n", encoding="utf-8")
    with pytest.raises(GlossaryError, match="line 2"):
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


# --- Merge: GL3.2 ---------------------------------------------------------------------


def test_generation_never_overwrites_an_existing_row() -> None:
    existing = Glossary(entries=(GlossaryEntry("Minjun", "민준", "kept"),))
    merged = merge_glossary(existing, ("Minjun", "Seoul"))
    assert merged.entries[0] == GlossaryEntry("Minjun", "민준", "kept")
    assert [entry.source_term for entry in merged.entries] == ["Minjun", "Seoul"]
    assert merged.entries[1].target_term == ""


def test_a_merged_glossary_keeps_the_existing_order() -> None:
    existing = Glossary(entries=(GlossaryEntry("Seoul"), GlossaryEntry("Minjun")))
    merged = merge_glossary(existing, ("Busan",))
    assert [entry.source_term for entry in merged.entries] == ["Seoul", "Minjun", "Busan"]


# --- Consumption: hotwords and prompt pairs -------------------------------------------


def test_every_source_term_is_a_hotword_even_without_a_target() -> None:
    glossary = Glossary(entries=(GlossaryEntry("Minjun", "민준"), GlossaryEntry("Seoul")))
    assert glossary.hotwords == ("Minjun", "Seoul")


def test_only_rows_with_a_target_reach_the_translation_prompt() -> None:
    glossary = Glossary(entries=(GlossaryEntry("Minjun", "민준"), GlossaryEntry("Seoul")))
    assert glossary.pairs == (("Minjun", "민준"),)
    assert glossary.targets == ("민준",)


def test_a_word_that_is_also_lowercase_elsewhere_is_not_a_name() -> None:
    candidates = extract_candidates(
        [segment(1, "We left early. We waited."), segment(2, "we are tired.", start_ms=2000)]
    )
    assert candidates == ()


def test_a_name_repeated_at_sentence_starts_is_kept() -> None:
    candidates = extract_candidates([segment(1, "Minjun left early. Minjun waited.")])
    assert candidates == ("Minjun",)
