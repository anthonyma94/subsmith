"""Markers: the language word, the qualifiers and the element each was read from.

The marker rule is a table over the strings real files carry, driven here through a small
lookup of its own so the resolver is proven to hold no language of its own.
"""

from __future__ import annotations

import pytest

from subsmith.pipeline.markers import (
    QUALIFIER_TOKENS,
    language_words,
    read_stream_marker,
)
from subsmith.pipeline.types import Stream

TABLE = {
    "ko": ("ko",),
    "kor": ("ko",),
    "korean": ("ko",),
    "en": ("en",),
    "eng": ("en",),
    "english": ("en",),
}


def lookup(token: str) -> tuple[str, ...]:
    return TABLE.get(token, ())


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Korean", ("korean",)),
        ("Korean (Forced)", ("korean",)),
        ("Korean Commentary", ("korean", "commentary")),
        ("English SDH", ("english",)),
        ("en.forced", ("en",)),
        ("eng.sdh", ("eng",)),
        ("[Korean] SDH", ()),
        ("Korean - Full", ("korean",)),
        ("", ()),
    ],
)
def test_a_marker_text_keeps_the_language_word_and_drops_qualifiers(
    text: str, expected: tuple[str, ...]
) -> None:
    """Parenthesised text and qualifiers are dropped; the words left are the candidates."""
    assert language_words(text) == expected


def test_the_qualifier_vocabulary_is_the_rules_own() -> None:
    assert QUALIFIER_TOKENS == ("sdh", "cc", "forced", "default", "full", "sub", "subs")


def test_a_bare_name_resolves_through_the_lookup() -> None:
    marker = read_stream_marker(
        Stream(index=2, codec_type="subtitle", codec_name="subrip", title="Korean"),
        tags_for_marker=lookup,
    )
    assert marker.element == "title"
    assert marker.raw == "Korean"
    assert marker.token == "korean"
    assert marker.tags == ("ko",)
    assert marker.resolves_to("ko")
    assert not marker.resolves_to("en")


def test_an_und_tag_falls_through_to_the_title() -> None:
    marker = read_stream_marker(
        Stream(index=2, codec_type="subtitle", codec_name="subrip", language="und", title="Korean"),
        tags_for_marker=lookup,
    )
    assert marker.element == "title"
    assert marker.tags == ("ko",)


def test_the_ietf_element_outranks_the_language_element() -> None:
    marker = read_stream_marker(
        Stream(
            index=2,
            codec_type="subtitle",
            codec_name="subrip",
            language="eng",
            language_ietf="ko",
            title="Korean",
        ),
        tags_for_marker=lookup,
    )
    assert marker.element == "language-ietf"
    assert marker.token == "ko"
    assert marker.tags == ("ko",)


def test_a_qualifier_in_the_title_is_found_when_the_language_came_from_a_tag() -> None:
    marker = read_stream_marker(
        Stream(
            index=2,
            codec_type="subtitle",
            codec_name="subrip",
            language="kor",
            title="Korean (Forced)",
        ),
        tags_for_marker=lookup,
    )
    assert marker.element == "language"
    assert marker.carries("forced")
    assert marker.qualifiers() == ("forced",)
    assert marker.label_for("forced") == 'title "Korean (Forced)"'


def test_a_commentary_title_is_carried_but_is_not_a_dropped_qualifier() -> None:
    marker = read_stream_marker(
        Stream(
            index=2,
            codec_type="subtitle",
            codec_name="subrip",
            language="kor",
            title="Korean Commentary",
        ),
        tags_for_marker=lookup,
    )
    assert marker.tags == ("ko",)
    assert marker.carries("commentary")
    assert marker.qualifiers() == ()
    assert marker.label_for("commentary") == 'title "Korean Commentary"'


def test_an_sdh_title_still_resolves_and_is_not_forced() -> None:
    marker = read_stream_marker(
        Stream(index=2, codec_type="subtitle", codec_name="subrip", title="English SDH"),
        tags_for_marker=lookup,
    )
    assert marker.tags == ("en",)
    assert marker.qualifiers() == ("sdh",)
    assert not marker.carries("forced")
    assert not marker.carries("commentary")


def test_a_track_with_no_marker_resolves_to_nothing() -> None:
    marker = read_stream_marker(
        Stream(index=2, codec_type="subtitle", codec_name="subrip"), tags_for_marker=lookup
    )
    assert marker.element is None
    assert marker.raw is None
    assert marker.token is None
    assert marker.tags == ()
    assert not marker.resolves_to("ko")


def test_an_unknown_word_is_not_a_match() -> None:
    marker = read_stream_marker(
        Stream(index=2, codec_type="subtitle", codec_name="subrip", title="Unknown Language"),
        tags_for_marker=lookup,
    )
    assert marker.element is None
    assert marker.tags == ()
