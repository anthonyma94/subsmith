"""Values every profile starts from: the cue numbers and the Latin credit words.

The cue numbers are app-wide seeds, not language data: a profile overrides one only when
its language reads differently. Line counts are deliberately absent, because how many lines
a subtitle may occupy is a screen rule that lives in the pipeline, not here.
"""

from subsmith.languages.profile import CueSettings

CUE_DEFAULTS = CueSettings(
    max_chars_per_line=42,
    max_cps=21.0,
    min_duration_ms=800,
    max_duration_ms=7000,
)

# A Latin credit label: the agency words an English card uses, and the ones a broadcast in
# another language also carries when the footage comes from an international agency.
LATIN_CREDIT_WORDS: tuple[str, ...] = ("Photo", "Video", "Credit", "Source", "Image")

__all__ = ["CUE_DEFAULTS", "LATIN_CREDIT_WORDS"]
