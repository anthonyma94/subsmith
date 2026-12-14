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
    require_role_fragments,
)
from subsmith.languages.profiles import en, ko
from subsmith.languages.tags import Tag, TagError

MODULES = (en, ko)


class LanguageRegistry:
    """The loaded languages and the inbound alias map, both immutable once built."""

    def __init__(self, profiles: Mapping[Tag, LanguageProfile]) -> None:
        self._profiles: dict[Tag, LanguageProfile] = dict(sorted(profiles.items()))
        claims: dict[str, set[str]] = {}
        names: dict[str, set[str]] = {}
        for profile in self._profiles.values():
            for alias in profile.codes.aliases:
                claims.setdefault(alias, set()).add(str(profile.tag))
            names.setdefault(profile.name.strip().lower(), set()).add(str(profile.tag))
        self._aliases: dict[str, tuple[str, ...]] = {
            alias: tuple(sorted(tags)) for alias, tags in sorted(claims.items())
        }
        self._names: dict[str, tuple[str, ...]] = {
            name: tuple(sorted(tags)) for name, tags in sorted(names.items())
        }
        self._tags: frozenset[str] = frozenset(str(tag) for tag in self._profiles)

    @classmethod
    def from_profiles(cls, profiles: Iterable[LanguageProfile]) -> LanguageRegistry:
        """Build a registry from profiles, refusing two that resolve to one language."""
        by_tag: dict[Tag, LanguageProfile] = {}
        for profile in profiles:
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

    def tags_for_marker(self, token: str) -> tuple[str, ...]:
        """The tags one normalised marker token names, possibly none or several.

        A marker token arrives as free text, so the table it is looked up in is every
        spelling the shipped profiles declare: the tag itself (`ko`), the English name a
        profile gives itself (`Korean`), and each alias a container writes (`kor`). The
        match is on the whole token, so `en` never means `enm`, and a token two profiles
        answer is reported as ambiguous rather than guessed.
        """
        wanted = token.strip().lower()
        if not wanted:
            return ()
        claimed = set(self._aliases.get(wanted, ())) | set(self._names.get(wanted, ()))
        if wanted in self._tags:
            claimed.add(wanted)
        return tuple(sorted(claimed))


REGISTRY = LanguageRegistry.load()


def load_pair(source_tag: str, target_tag: str) -> LanguagePair:
    """Resolve both profiles of a pair, refusing one that lacks its role's fragment."""
    pair = LanguagePair(source=REGISTRY.profile(source_tag), target=REGISTRY.profile(target_tag))
    require_role_fragments(pair)
    return pair


__all__ = ["MODULES", "REGISTRY", "LanguageRegistry", "load_pair"]
