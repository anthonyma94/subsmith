"""The languages lane: TOML profiles, the tag canonicalizer and the registry."""

from __future__ import annotations

from subsmith.languages.profile import (
    DEFAULTS_FILE,
    PROFILE_DIR,
    Codes,
    CueSettings,
    LanguagePair,
    LanguageProfile,
    ProfileError,
    PromptRules,
    load_cue_defaults,
    load_pair,
    load_profile,
)
from subsmith.languages.registry import LanguageRegistry
from subsmith.languages.tags import (
    TagError,
    display_tag,
    language_subtag,
    normalize_tag,
    parse_tag,
)

__all__ = [
    "DEFAULTS_FILE",
    "PROFILE_DIR",
    "Codes",
    "CueSettings",
    "LanguagePair",
    "LanguageProfile",
    "LanguageRegistry",
    "ProfileError",
    "PromptRules",
    "TagError",
    "display_tag",
    "language_subtag",
    "load_cue_defaults",
    "load_pair",
    "load_profile",
    "normalize_tag",
    "parse_tag",
]
