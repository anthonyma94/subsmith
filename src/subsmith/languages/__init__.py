"""The languages package: profile models, the shipped profiles and the registry."""

from subsmith.languages.attribution import Attribution, WordAttribution
from subsmith.languages.marker import MarkerSource, MarkerVerdict, resolve_marker
from subsmith.languages.profile import (
    Codes,
    CueSettings,
    LanguagePair,
    LanguageProfile,
    ProfileError,
    PromptRules,
    require_profile_fragments,
    require_role_fragments,
)
from subsmith.languages.profiles import REGISTRY, LanguageRegistry, load_pair
from subsmith.languages.tags import Tag, TagError

__all__ = [
    "REGISTRY",
    "Attribution",
    "Codes",
    "CueSettings",
    "LanguagePair",
    "LanguageProfile",
    "LanguageRegistry",
    "MarkerSource",
    "MarkerVerdict",
    "ProfileError",
    "PromptRules",
    "Tag",
    "TagError",
    "WordAttribution",
    "load_pair",
    "require_profile_fragments",
    "require_role_fragments",
    "resolve_marker",
]
