"""Writing systems a language profile declares, and the test that a line is written in one.

A stage that needs to know whether text is in a language's script reads the `script` slot
off the profile rather than holding script ranges or language names of its own. Two
profiles whose scripts are equal cannot be told apart by script, which is what the burned-in
caption check reports as ambiguous.

`covers` looks at letters only: digits, spaces and punctuation are neither evidence for nor
against the script, and a line with no letter at all is not in any script.
"""

from pydantic import BaseModel, ConfigDict, field_validator


class Script(BaseModel):
    """One writing system as inclusive code point ranges, checked for membership."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    ranges: tuple[tuple[int, int], ...]

    @field_validator("name")
    @classmethod
    def _name_is_present(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("must not be blank")
        return text

    @field_validator("ranges")
    @classmethod
    def _ranges_are_ordered(cls, value: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
        if not value:
            raise ValueError("a script needs at least one code point range")
        for low, high in value:
            if low < 0 or high < low or high > 0x10FFFF:
                raise ValueError(f"range ({low}, {high}) is not inside the Unicode code space")
        return value

    def covers(self, text: str) -> bool:
        """True when `text` has at least one letter and every letter is in this script."""
        letters = [character for character in text if character.isalpha()]
        if not letters:
            return False
        return all(self._contains(character) for character in letters)

    def _contains(self, character: str) -> bool:
        point = ord(character)
        return any(low <= point <= high for low, high in self.ranges)


# Basic Latin, Latin-1 Supplement letters and Latin Extended-A/B.
LATIN = Script(
    name="Latin",
    ranges=(
        (0x0041, 0x005A),
        (0x0061, 0x007A),
        (0x00C0, 0x00D6),
        (0x00D8, 0x00F6),
        (0x00F8, 0x024F),
    ),
)

# Hangul Jamo, Compatibility Jamo, Jamo Extended-A, Syllables and Jamo Extended-B.
HANGUL = Script(
    name="Hangul",
    ranges=(
        (0x1100, 0x11FF),
        (0x3130, 0x318F),
        (0xA960, 0xA97F),
        (0xAC00, 0xD7A3),
        (0xD7B0, 0xD7FF),
    ),
)

# Hiragana, katakana with the prolonged sound mark, katakana phonetic extensions,
# halfwidth katakana, CJK Unified Ideographs, Extension A and compatibility ideographs,
# and the iteration, closing and ideographic zero marks.
JAPANESE = Script(
    name="Japanese",
    ranges=(
        (0x3005, 0x3007),
        (0x3040, 0x309F),
        (0x30A0, 0x30FF),
        (0x31F0, 0x31FF),
        (0x3400, 0x4DBF),
        (0x4E00, 0x9FFF),
        (0xF900, 0xFAFF),
        (0xFF65, 0xFF9F),
    ),
)

__all__ = ["HANGUL", "JAPANESE", "LATIN", "Script"]
