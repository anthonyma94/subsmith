"""ISO 639-2/B codes: the bibliographic three-letter codes the `iso` naming writes.

Each profile stores its own code as `codes.iso_639_2b`; the map here is generated at
import from the shipped profiles, keyed by the tag's language subtag, and holds no table
of its own. A tag with no declared code is refused by name rather than guessed.
"""

from collections.abc import Iterable

from subsmith.languages.profile import LanguageProfile
from subsmith.languages.profiles import REGISTRY
from subsmith.languages.tags import Tag


class IsoCodeError(ValueError):
    """A language has no three-letter bibliographic code declared."""


def iso_639_2b_map(profiles: Iterable[LanguageProfile]) -> dict[str, str]:
    """The outbound map, generated from the codes the profiles declare."""
    return {
        str(profile.tag.language): profile.codes.iso_639_2b
        for profile in profiles
        if profile.codes.iso_639_2b is not None
    }


ISO_639_2B: dict[str, str] = iso_639_2b_map(REGISTRY.profiles.values())


def iso_639_2b(tag: Tag) -> str:
    """The ISO 639-2/B code for a validated tag."""
    if not isinstance(tag, Tag):
        raise IsoCodeError(f"an ISO 639-2/B code needs a validated Tag, got {type(tag).__name__}")
    code = ISO_639_2B.get(tag.language)
    if code is None:
        raise IsoCodeError(f"no ISO 639-2/B code is declared for {tag}")
    return code


__all__ = ["ISO_639_2B", "IsoCodeError", "iso_639_2b", "iso_639_2b_map"]
