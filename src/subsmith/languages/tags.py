"""BCP 47 tags: one validated type, built once at every entry point.

The tag is the language's identity: it names the profile file, keys the user's settings
overrides and labels the deliverable. Three other vocabularies exist outside this module
(the ISO codes containers write, the Whisper token, the player-facing suffix), and none
of them is the tag, so every string that enters the app passes through `Tag` first.

`Tag` is a validated string: constructing one is the only place `TagError` is raised.
Every function that receives a `Tag` may rely on it already being lowercase, well formed
and not deprecated, so the rest of the app never re-checks or re-parses a string.

Canonicalization is syntax plus a short table of deprecated subtags. It is not a copy of
the IANA registry: a syntactically valid tag with no shipped profile is refused by the
registry that loads the files, which is a different and cheaper check.
"""

from __future__ import annotations

import re
from typing import Any, final

from pydantic import GetCoreSchemaHandler
from pydantic_core import core_schema

# RFC 5646 section 2.1: language ["-" script] ["-" region] *("-" variant), lowercased
# before matching. Extensions and private use are refused on purpose: they cannot name a
# shipped profile, and accepting them would only move the failure further down.
TAG = re.compile(
    r"^(?P<language>[a-z]{2,3})"
    r"(?:-[a-z]{4})?"
    r"(?:-(?:[a-z]{2}|[0-9]{3}))?"
    r"(?:-(?:[a-z0-9]{5,8}|[0-9][a-z0-9]{3}))*$"
)

# Tags the registry replaced, mapped to the value its Preferred-Value field names. A
# deprecated tag is refused with the replacement in the message, so the fix is in the
# error rather than in a comment nobody reads.
DEPRECATED: dict[str, str] = {
    "iw": "he",
    "in": "id",
    "ji": "yi",
    "jw": "jv",
    "mo": "ro",
    "sh": "sr-latn",
    "zh-yue": "yue",
}


class TagError(ValueError):
    """A string is not a usable BCP 47 tag. Raised only when a `Tag` is constructed."""


@final
class Tag(str):
    """A canonical BCP 47 tag, validated once when it is constructed.

    `Tag("KO")` is `Tag("ko")`. Deprecated tags are refused here, with the replacement
    named, so no other layer has to know the deprecation table.
    """

    __slots__ = ()

    def __new__(cls, raw: str) -> Tag:
        if not isinstance(raw, str):
            raise TagError(f"a language tag must be a string, got {type(raw).__name__}")
        tag = raw.strip().lower()
        if not tag:
            raise TagError("a language tag must not be blank")
        # Deprecation is checked before syntax: a deprecated tag gets the replacement in
        # the message even when its spelling no longer parses cleanly.
        replacement = DEPRECATED.get(tag)
        if replacement is not None:
            raise TagError(f"{raw!r} is deprecated; use {replacement!r}")
        if not TAG.match(tag):
            raise TagError(f"{raw!r} is not a BCP 47 tag (expected language[-script][-region])")
        return super().__new__(cls, tag)

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        """Validate any string as a `Tag`, so a model field can be typed `Tag`."""
        return core_schema.no_info_after_validator_function(cls, handler(str))

    @property
    def language(self) -> str:
        """The primary subtag, which is also the ISO 639 code containers and ISO use."""
        return self.split("-", 1)[0]

    @property
    def subtags(self) -> tuple[str, ...]:
        """Everything after the language, as written: script, region, variants."""
        return tuple(self.split("-")[1:])

    @property
    def script(self) -> str | None:
        """The four-letter script subtag, when the tag carries one."""
        return next((part for part in self.subtags if _is_script(part)), None)

    @property
    def region(self) -> str | None:
        """The two-letter or three-digit region subtag, when the tag carries one."""
        return next((part for part in self.subtags if _is_region(part)), None)

    @property
    def display(self) -> str:
        """The registry's case convention, for the screen and the prompt, never a file."""
        parts = self.split("-")
        rendered = [parts[0]]
        for part in parts[1:]:
            if _is_script(part):
                rendered.append(part.title())
            elif _is_region(part):
                rendered.append(part.upper())
            else:
                rendered.append(part)
        return "-".join(rendered)


def _is_script(part: str) -> bool:
    """RFC 5646: a script subtag is four letters."""
    return len(part) == 4 and part.isalpha()


def _is_region(part: str) -> bool:
    """RFC 5646: a region is two letters or three digits."""
    return (len(part) == 2 and part.isalpha()) or (len(part) == 3 and part.isdigit())


__all__ = ["DEPRECATED", "TAG", "Tag", "TagError"]
