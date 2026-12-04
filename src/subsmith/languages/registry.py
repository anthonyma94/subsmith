"""The language registry: every profile loaded once, and the alias map built from them.

Loading happens once, at startup, because the app needs the supported-language list for
the settings screen anyway. The same pass builds the map from the spellings containers
write (`kor`, `chi`, `zho`) to the tags that claim them, so no separate alias file
exists and adding a language stays a single file.

Two profiles claiming one string is allowed and makes that string ambiguous, which is
honest: `chi` really can mean Mandarin or Cantonese. A test pins the intended set, so an
accidental duplicate fails the gate instead of quietly widening a match.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from subsmith.languages.profile import (
    DEFAULTS_FILE,
    PROFILE_DIR,
    LanguageProfile,
    ProfileError,
    load_cue_defaults,
    load_profile,
)
from subsmith.languages.tags import TagError, normalize_tag


@dataclass(frozen=True, slots=True)
class LanguageRegistry:
    """The loaded languages and the inbound alias map, both immutable once built."""

    profiles: Mapping[str, LanguageProfile]
    aliases: Mapping[str, tuple[str, ...]]

    @classmethod
    def load(cls, directory: Path | None = None) -> LanguageRegistry:
        base = PROFILE_DIR if directory is None else Path(directory)
        defaults = load_cue_defaults(base)
        profiles: dict[str, LanguageProfile] = {}
        for path in sorted(base.glob("*.toml")):
            if path.name == DEFAULTS_FILE:
                continue
            profile = load_profile(path.stem, directory=base, defaults=defaults)
            if profile.tag in profiles:
                raise ProfileError(
                    f"{path.name} and {profile.tag}.toml resolve to the same language"
                )
            profiles[profile.tag] = profile
        claims: dict[str, set[str]] = {}
        for profile in profiles.values():
            for alias in profile.codes.aliases:
                claims.setdefault(alias, set()).add(profile.tag)
        aliases = {alias: tuple(sorted(tags)) for alias, tags in sorted(claims.items())}
        return cls(profiles=dict(sorted(profiles.items())), aliases=aliases)

    def supported(self) -> tuple[str, ...]:
        """The tags a user may choose, in a stable order."""
        return tuple(self.profiles)

    def profile(self, tag: str) -> LanguageProfile:
        """One profile by tag, case-insensitively, or `ProfileError`."""
        try:
            normalized = normalize_tag(tag)
        except TagError as error:
            raise ProfileError(str(error)) from error
        try:
            return self.profiles[normalized]
        except KeyError as error:
            raise ProfileError(f"no language profile for {normalized!r}") from error

    def tags_for_alias(self, alias: str) -> tuple[str, ...]:
        """The tags a container's language string could mean, possibly none or several."""
        return self.aliases.get(alias.strip().lower(), ())


__all__ = ["LanguageRegistry"]
