"""Language profiles: rules and cue numbers live in TOML, validation lives here.

One file per language under `src/subsmith/languages/<tag>.toml`, named by its canonical
BCP 47 tag in lowercase (`en.toml`, `zh-hant.toml`). The tag is the identity: it selects
the file, keys the user's settings overrides and labels the deliverable, so the file
does not repeat it.

Cue numbers come from `_defaults.toml` beside the profiles, and a profile overrides any
of them. Line counts are deliberately absent: two dialogue lines and three lines on
screen are product rules in `pipeline/types.py`, not properties of a language.

Nothing in this module names a language or one of its numbers: the loader reads what the
file says. Reading a file is the only I/O in the languages lane, which is why the loader
sits beside the data instead of in `pipeline/`.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from subsmith.languages.tags import TagError, display_tag, language_subtag, normalize_tag

# The shipped profiles live next to this module. Tests pass a directory to prove that
# every value comes from the file rather than from code.
PROFILE_DIR = Path(__file__).resolve().parent
DEFAULTS_FILE = "_defaults.toml"

PositiveInt = Annotated[int, Field(gt=0, strict=True)]
PositiveFloat = Annotated[float, Field(gt=0)]

# A Whisper token is two or three lowercase letters; the model rejects anything else.
WHISPER_CODE = re.compile(r"^[a-z]{2,3}$")
# Container language strings: 639-2/B, 639-2/T, lowercase, optionally region-qualified.
ALIAS_CODE = re.compile(r"^[a-z]{2,3}(?:-[a-z]{2})?$")


class ProfileError(ValueError):
    """A profile file is missing, unreadable, malformed or not usable in its role."""


class CueSettings(BaseModel):
    """The four numbers that describe how a language reads.

    The line counts are not here on purpose: how many lines a subtitle may occupy is a
    screen rule the whole app shares (FT5.9), not a property of a language.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_chars_per_line: PositiveInt
    max_cps: PositiveFloat
    min_duration_ms: PositiveInt
    max_duration_ms: PositiveInt

    @model_validator(mode="after")
    def _durations_are_ordered(self) -> Self:
        if self.min_duration_ms > self.max_duration_ms:
            raise ValueError(
                f"min_duration_ms {self.min_duration_ms} is longer than"
                f" max_duration_ms {self.max_duration_ms}"
            )
        return self


class PromptRules(BaseModel):
    """The two role-specific prompt fragments. A file may fill either or both."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_rules: str = ""
    target_rules: str = ""


class Codes(BaseModel):
    """The two vocabularies where a language is not written as its tag.

    `whisper` is the model's own token: faster-whisper accepts a fixed set of 100 and
    rejects tags, so the profile carries the token only when it differs from the language
    subtag. `aliases` are the spellings containers write (ISO 639-2 and deprecated
    forms), inbound only: they match a track to this profile and never reach a file we
    write.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    whisper: str | None = None
    aliases: tuple[str, ...] = ()

    @field_validator("whisper")
    @classmethod
    def _whisper_token(cls, value: str | None) -> str | None:
        if value is None:
            return None
        token = value.strip().lower()
        if not WHISPER_CODE.match(token):
            raise ValueError(f"{value!r} is not a Whisper language token (two or three letters)")
        return token

    @field_validator("aliases")
    @classmethod
    def _alias_codes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        seen: set[str] = set()
        for entry in value:
            code = entry.strip().lower()
            if not ALIAS_CODE.match(code):
                raise ValueError(f"{entry!r} is not an ISO 639 language code")
            if code in seen:
                raise ValueError(f"{code!r} is listed twice")
            seen.add(code)
        return tuple(sorted(seen))


class LanguageProfile(BaseModel):
    """One language file, validated. Frozen: a loaded profile is not edited in place."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tag: str
    name: str
    prompt: PromptRules
    cue: CueSettings
    codes: Codes

    @field_validator("tag")
    @classmethod
    def _tag_is_canonical(cls, value: str) -> str:
        try:
            return normalize_tag(value)
        except TagError as error:
            raise ValueError(str(error)) from error

    @field_validator("name")
    @classmethod
    def _name_is_present(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("must not be blank")
        return text

    @property
    def whisper(self) -> str:
        """The token faster-whisper needs, defaulting to the language subtag."""
        return self.codes.whisper or language_subtag(self.tag)

    @property
    def display(self) -> str:
        """The tag in the registry's case convention, for the screen and the prompt."""
        return display_tag(self.tag)


@dataclass(frozen=True, slots=True)
class LanguagePair:
    """A source and a target that the pipeline may translate between."""

    source: LanguageProfile
    target: LanguageProfile


class _ProfileFile(BaseModel):
    """The file as written: the cue table is merged with the defaults before checking."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    prompt: PromptRules = Field(default_factory=PromptRules)
    cue: dict[str, Any] = Field(default_factory=dict)
    codes: Codes = Field(default_factory=Codes)

    @field_validator("name")
    @classmethod
    def _name_is_present(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("must not be blank")
        return text


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ProfileError(f"cannot read language profile {path.name}: {error}") from error
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ProfileError(f"{path.name} is not valid TOML: {error}") from error
    if not isinstance(data, dict):
        raise ProfileError(f"{path.name} must hold a TOML table")
    return data


def load_cue_defaults(directory: Path | None = None) -> CueSettings | None:
    """The shipped `_defaults.toml`, or `None` when a directory carries no defaults."""
    base = PROFILE_DIR if directory is None else Path(directory)
    path = base / DEFAULTS_FILE
    if not path.is_file():
        return None
    data = _read_toml(path)
    unknown = set(data) - {"cue"}
    if unknown:
        raise ProfileError(f"{DEFAULTS_FILE} has unknown keys {sorted(unknown)}")
    table = data.get("cue")
    if not isinstance(table, dict):
        raise ProfileError(f"{DEFAULTS_FILE} needs a [cue] table")
    try:
        return CueSettings(**table)
    except ValidationError as error:
        raise ProfileError(f"{DEFAULTS_FILE}: {error}") from error


def load_profile(
    tag: str,
    *,
    directory: Path | None = None,
    defaults: CueSettings | None = None,
) -> LanguageProfile:
    """Load one profile by tag. A missing or malformed file is a `ProfileError`."""
    try:
        normalized = normalize_tag(tag)
    except TagError as error:
        raise ProfileError(str(error)) from error
    base = PROFILE_DIR if directory is None else Path(directory)
    path = base / f"{normalized}.toml"
    if not path.is_file():
        raise ProfileError(f"no language profile for {normalized!r} at {path}")
    if defaults is None:
        defaults = load_cue_defaults(base)
    data = _read_toml(path)
    if "tag" in data:
        raise ProfileError(f"{path.name}: the tag is the filename, remove the `tag` key")
    try:
        parsed = _ProfileFile.model_validate(data)
    except ValidationError as error:
        raise ProfileError(f"{path.name}: {error}") from error
    merged: dict[str, Any] = defaults.model_dump() if defaults is not None else {}
    merged.update(parsed.cue)
    try:
        cue = CueSettings(**merged)
    except ValidationError as error:
        raise ProfileError(f"{path.name}: {error}") from error
    return LanguageProfile(
        tag=normalized,
        name=parsed.name,
        prompt=parsed.prompt,
        cue=cue,
        codes=parsed.codes,
    )


def _require_fragment(profile: LanguageProfile, field: str, role: str) -> None:
    if not getattr(profile.prompt, field).strip():
        raise ProfileError(
            f"{profile.tag}.toml has no prompt.{field}, so it cannot be the {role} of a pair"
        )


def load_pair(
    source_tag: str,
    target_tag: str,
    *,
    directory: Path | None = None,
) -> LanguagePair:
    """Load both files of a pair, refusing a pair that lacks either or its fragment.

    The app refuses a pair without both files (design); it also refuses a source file
    with no source fragment or a target file with no target fragment, because an empty
    fragment would silently drop the language's rules from every prompt.
    """
    defaults = load_cue_defaults(directory)
    source = load_profile(source_tag, directory=directory, defaults=defaults)
    target = load_profile(target_tag, directory=directory, defaults=defaults)
    _require_fragment(source, "source_rules", "source")
    _require_fragment(target, "target_rules", "target")
    return LanguagePair(source=source, target=target)


__all__ = [
    "DEFAULTS_FILE",
    "PROFILE_DIR",
    "Codes",
    "CueSettings",
    "LanguagePair",
    "LanguageProfile",
    "ProfileError",
    "PromptRules",
    "load_cue_defaults",
    "load_pair",
    "load_profile",
]
