"""Deliverable names and placement: the two `[output]` settings that shape a filename.

`output.name` picks the code between the source stem and the extension: `plex` and
`jellyfin` write the two-letter primary subtag, `iso` the three-letter ISO 639-2/B code and
`plain` the whole BCP 47 tag, lowercase and hyphenated. `output.location` picks the video's
own directory or the `Subs` folder beside it.

No language table lives here: each code comes from the validated tag or from the languages
package, and every naming function takes a `Tag` rather than a string, because a bare
string has never been checked to be well formed.
"""

from enum import StrEnum
from pathlib import Path

from subsmith.languages.iso639 import IsoCodeError, iso_639_2b
from subsmith.languages.tags import Tag

SUBS_FOLDER = "Subs"


class NamingError(ValueError):
    """A deliverable name or directory cannot be built from the values given."""


class NameStyle(StrEnum):
    """The filename shape `output.name` selects."""

    PLEX = "plex"
    JELLYFIN = "jellyfin"
    ISO = "iso"
    PLAIN = "plain"


class Location(StrEnum):
    """Where deliverables go: beside the video, or in its `Subs` folder."""

    SAME_DIR = "same_dir"
    SUBS_FOLDER = "subs_folder"


def code_for(tag: Tag, style: NameStyle) -> str:
    """The language code the naming style writes into a deliverable's filename."""
    if not isinstance(tag, Tag):
        raise NamingError(f"a deliverable is named from a validated Tag, got {type(tag).__name__}")
    if not isinstance(style, NameStyle):
        raise NamingError(f"a naming style must be a NameStyle, got {style!r}")
    if style is NameStyle.PLAIN:
        return str(tag)
    if style in (NameStyle.PLEX, NameStyle.JELLYFIN):
        return tag.language
    try:
        return iso_639_2b(tag)
    except IsoCodeError as error:
        raise NamingError(str(error)) from error


def deliverable_stem(video: Path, tag: Tag, style: NameStyle) -> str:
    """`<source stem>.<code>`, without the extension."""
    return f"{video.stem}.{code_for(tag, style)}"


def deliverable_directory(video: Path, location: Location) -> Path:
    """The directory deliverables go in for one video; the caller creates it."""
    if not isinstance(location, Location):
        raise NamingError(f"an output location must be a Location, got {location!r}")
    if location is Location.SUBS_FOLDER:
        return video.parent / SUBS_FOLDER
    return video.parent


__all__ = [
    "SUBS_FOLDER",
    "Location",
    "NameStyle",
    "NamingError",
    "code_for",
    "deliverable_directory",
    "deliverable_stem",
]
