"""What counts as a credit line, as data a language profile carries.

The vocabulary is language data, so it lives with the profile that supplies it and never
in a core module. `WordAttribution` is the default evaluator every language shares: a
language
that behaves like English writes no code at all. One whose shape genuinely differs
subclasses `Attribution` and overrides `check_attribution`.
"""

import re
from functools import cache
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Product-wide: the punctuation between a credit label and the credited party.
SEPARATORS = r"[:\uff1a-]"

# Bullets, dashes, quotes and spaces a real card carries before its first word.
_DECORATION = re.compile(r"^[\W_]+", re.UNICODE)


class Attribution(BaseModel):
    """The credit rule for one language: a vocabulary and how it hooks onto a party.

    A label is one to three of `words` in sequence (`Photo Credit`, `자료 출처`). It marks a
    credit only when the credited party follows it: after punctuation, after a `connectors`
    word, at the end of the card, or, for the scripts that write no separator, after a space
    and a `space_separated` label tail (`출처 MBC 뉴스`).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    words: tuple[str, ...] = Field(min_length=1)
    # Words that may stand between the label and the party, with or without punctuation.
    connectors: tuple[str, ...] = ("by",)
    # Label tails that take a bare space instead of a separator; Korean credit lines omit
    # the colon. Each entry must also be one of `words`, or it could never match.
    space_separated: tuple[str, ...] = ()
    # A Latin label takes a plural s (`Photos:`); a script that has no plural takes none.
    plural_suffix: str = "s"

    @model_validator(mode="after")
    def _tails_are_words(self) -> Self:
        missing = sorted(set(self.space_separated) - set(self.words))
        if missing:
            raise ValueError(f"space_separated entries are not in words: {missing}")
        return self

    def check_attribution(self, text: str) -> bool:
        """True when the card opens with a credit label, not when it contains one."""
        card = _DECORATION.sub("", text)
        label = _label(self.words, self.plural_suffix).match(card)
        if label is None:
            return False
        rest = card[label.end() :]
        if not rest.strip():
            return True
        if _separator(self.connectors).match(rest):
            return True
        return bool(rest[:1].isspace()) and label.group().casefold().endswith(
            _tails(self.space_separated)
        )


class WordAttribution(Attribution):
    """The default rule: a word list and its connectors are the whole definition."""


def _credit_word(word: str, plural_suffix: str) -> str:
    """A credit word as a regex: a Latin label takes a plural, another script takes none."""
    plural = f"{re.escape(plural_suffix)}?" if word.isascii() and plural_suffix else ""
    return re.escape(word) + plural


@cache
def _label(words: tuple[str, ...], plural_suffix: str) -> re.Pattern[str]:
    """The label pattern for one vocabulary: up to three credit words in sequence."""
    chain = "|".join(
        _credit_word(word, plural_suffix) for word in sorted(words, key=len, reverse=True)
    )
    return re.compile(rf"(?:{chain})(?:\s*(?:{chain})){{0,2}}", re.IGNORECASE)


@cache
def _separator(connectors: tuple[str, ...]) -> re.Pattern[str]:
    joined = "|".join((SEPARATORS, *(rf"{re.escape(word)}\b" for word in connectors)))
    return re.compile(rf"^\s*(?:{joined})", re.IGNORECASE)


@cache
def _tails(space_separated: tuple[str, ...]) -> tuple[str, ...]:
    """The label tails folded once, so the comparison ignores the case the card was read in."""
    return tuple(tail.casefold() for tail in space_separated)


__all__ = ["SEPARATORS", "Attribution", "WordAttribution"]
