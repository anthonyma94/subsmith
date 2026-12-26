"""The profile registry: this package's namespace is the list of shipped languages.

Each module here builds one `PROFILE`. The registry names them explicitly, so the shipped
set is reviewable in one place, and builds the alias map from their claims. Adding a
language is a module in this directory and one line in `MODULES`.

The module name is the identity: it is the canonical BCP 47 tag with `-` written as `_`,
and `load` refuses a module whose declared tag disagrees with it.
"""

from collections.abc import Iterable, Mapping

from subsmith.languages.profile import (
    LanguagePair,
    LanguageProfile,
    ProfileError,
    require_profile_fragments,
    require_role_fragments,
)
from subsmith.languages.profiles import en, ja, ko
from subsmith.languages.tags import Tag, TagError

MODULES = (en, ja, ko)


class LanguageRegistry:
    """The loaded languages and the inbound alias map, both immutable once built."""

    def __init__(self, profiles: Mapping[Tag, LanguageProfile]) -> None:
        self._profiles: dict[Tag, LanguageProfile] = dict(sorted(profiles.items()))
        claims: dict[str, set[str]] = {}
        for profile in self._profiles.values():
            for alias in profile.codes.aliases:
                claims.setdefault(alias, set()).add(str(profile.tag))
        self._aliases: dict[str, tuple[str, ...]] = {
            alias: tuple(sorted(tags)) for alias, tags in sorted(claims.items())
        }

    @classmethod
    def from_profiles(cls, profiles: Iterable[LanguageProfile]) -> LanguageRegistry:
        """Build a registry from profiles, refusing two that resolve to one language.

        Every profile that ships carries both prompt fragments: any shipped language can
        be a source and a target, so a missing fragment fails at load naming the tag and
        field.
        """
        by_tag: dict[Tag, LanguageProfile] = {}
        for profile in profiles:
            require_profile_fragments(profile)
            if profile.tag in by_tag:
                raise ProfileError(f"two profiles resolve to the same language: {profile.tag}")
            by_tag[profile.tag] = profile
        return cls(by_tag)

    @classmethod
    def load(cls) -> LanguageRegistry:
        """Load the shipped package, refusing a module named for a different tag."""
        profiles: list[LanguageProfile] = []
        for module in MODULES:
            profile = module.PROFILE
            stem = module.__name__.rsplit(".", 1)[-1]
            if str(profile.tag).replace("-", "_") != stem:
                raise ProfileError(
                    f"{stem}.py declares {profile.tag}; the module name is the identity"
                )
            profiles.append(profile)
        return cls.from_profiles(profiles)

    @property
    def profiles(self) -> Mapping[Tag, LanguageProfile]:
        """Every shipped profile, keyed by tag."""
        return self._profiles

    @property
    def aliases(self) -> Mapping[str, tuple[str, ...]]:
        """Every container spelling, mapped to the tags that claim it."""
        return self._aliases

    def supported(self) -> tuple[str, ...]:
        """The tags a user may choose, in a stable order."""
        return tuple(str(tag) for tag in self._profiles)

    def profile(self, tag: str) -> LanguageProfile:
        """One profile by tag, case-insensitively, or `ProfileError`."""
        try:
            normalized = Tag(tag)
        except TagError as error:
            raise ProfileError(str(error)) from error
        try:
            return self._profiles[normalized]
        except KeyError as error:
            raise ProfileError(f"no language profile for {normalized!r}") from error

    def tags_for_alias(self, alias: str) -> tuple[str, ...]:
        """The tags a container's language string could mean, possibly none or several."""
        return self._aliases.get(alias.strip().lower(), ())

    def tag_for_whisper(self, token: str) -> str | None:
        """The shipped tag whose recognition token `token` is, or None when none is.

        The recognizer reports a language token, which is the profile's declared
        `codes.whisper` or its language subtag; this maps it back to the tag a report
        names, never to an alias.
        """
        lowered = token.strip().lower()
        for tag in self._profiles:
            if str(tag).lower() == lowered:
                return str(tag)
        for tag, profile in self._profiles.items():
            if profile.whisper == lowered:
                return str(tag)
        return None


REGISTRY = LanguageRegistry.load()


def load_pair(source_tag: str, target_tag: str) -> LanguagePair:
    """Resolve both profiles of a pair and check the roles a prompt needs."""
    pair = LanguagePair(source=REGISTRY.profile(source_tag), target=REGISTRY.profile(target_tag))
    require_role_fragments(pair)
    return pair


__all__ = ["MODULES", "REGISTRY", "LanguageRegistry", "load_pair"]
