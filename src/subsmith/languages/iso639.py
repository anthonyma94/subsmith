"""ISO 639-2/B codes: the bibliographic three-letter codes the `iso` naming writes.

The profile stores no ISO code. The two-letter code every media server reads is the tag's
primary subtag, but the three-letter bibliographic code cannot be derived from it, so the
table lives here beside the profiles, keyed by that subtag. A tag with no entry is refused
by name rather than guessed.
"""

from subsmith.languages.tags import Tag

ISO_639_2B: dict[str, str] = {
    "en": "eng",
    "ko": "kor",
}


class IsoCodeError(ValueError):
    """A language has no three-letter bibliographic code in the table."""


def iso_639_2b(tag: Tag) -> str:
    """The ISO 639-2/B code for a validated tag."""
    if not isinstance(tag, Tag):
        raise IsoCodeError(f"an ISO 639-2/B code needs a validated Tag, got {type(tag).__name__}")
    code = ISO_639_2B.get(tag.language)
    if code is None:
        raise IsoCodeError(f"no ISO 639-2/B code is declared for {tag}")
    return code


__all__ = ["ISO_639_2B", "IsoCodeError", "iso_639_2b"]
