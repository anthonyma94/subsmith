"""The languages package: profile models, the shipped profiles and the registry."""

from subsmith.languages.attribution import Attribution, WordAttribution
from subsmith.languages.profile import (
    Codes,
    CueSettings,
    LanguagePair,
    LanguageProfile,
    ProfileError,
    PromptRules,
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
    "ProfileError",
    "PromptRules",
    "Tag",
    "TagError",
    "WordAttribution",
    "load_pair",
    "require_role_fragments",
]
