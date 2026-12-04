"""Language profiles: rules and cue numbers live in TOML, validation lives here.

One file per language under `src/subsmith/languages/<code>.toml`. A profile carries its
identity, an optional source fragment, an optional target fragment and the five cue
numbers the fit lane needs. The fragments are role-specific, so a pair is refused unless
the source file has `prompt.source_rules` and the target file has
`prompt.target_rules` (design, "Languages as data").

Nothing in this module names a language or one of its numbers: the loader reads what the
file says. Reading a file is the only I/O in the languages lane, which is why the loader
sits beside the data instead of in `pipeline/`.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

# The shipped profiles live next to this module. Tests pass a directory to prove that
# every value comes from the file rather than from code.
PROFILE_DIR = Path(__file__).resolve().parent

PositiveInt = Annotated[int, Field(gt=0, strict=True)]
PositiveFloat = Annotated[float, Field(gt=0)]


class ProfileError(ValueError):
    """A profile file is missing, unreadable, malformed or not usable in its role."""


class CueSettings(BaseModel):
    """The target language's cue policy, exactly as the design lists it.

    All five numbers are required: the fit lane supplies no language defaults, so a
    profile that omits one is incomplete rather than quietly filled in.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_chars_per_line: PositiveInt
    max_lines: PositiveInt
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


class LanguageProfile(BaseModel):
    """One language file, validated. Frozen: a loaded profile is not edited in place."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: str
    name: str
    whisper_language: str
    prompt: PromptRules
    cue: CueSettings

    @field_validator("code", "name", "whisper_language")
    @classmethod
    def _identity_is_present(cls, value: str, info: ValidationInfo) -> str:
        text = value.strip()
        if not text:
            raise ValueError("must not be blank")
        if info.field_name == "code" and any(character.isspace() for character in text):
            raise ValueError("must be a single token")
        return text


@dataclass(frozen=True, slots=True)
class LanguagePair:
    """A source and a target that the pipeline may translate between."""

    source: LanguageProfile
    target: LanguageProfile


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


def load_profile(code: str, *, directory: Path | None = None) -> LanguageProfile:
    """Load one profile by code. A missing or malformed file is a `ProfileError`."""
    if (
        not isinstance(code, str)
        or not code.strip()
        or any(character.isspace() for character in code.strip())
    ):
        raise ProfileError(f"language code must be a single token, got {code!r}")
    base = PROFILE_DIR if directory is None else Path(directory)
    path = base / f"{code.strip()}.toml"
    if not path.is_file():
        raise ProfileError(f"no language profile for {code!r} at {path}")
    data = _read_toml(path)
    try:
        profile = LanguageProfile.model_validate(data)
    except ValidationError as error:
        raise ProfileError(f"{path.name}: {error}") from error
    if profile.code != code.strip():
        raise ProfileError(f"{path.name} declares code {profile.code!r}, not {code.strip()!r}")
    return profile


def _require_fragment(profile: LanguageProfile, field: str, role: str) -> None:
    if not getattr(profile.prompt, field).strip():
        raise ProfileError(
            f"{profile.code}.toml has no prompt.{field}, so it cannot be the {role} of a pair"
        )


def load_pair(source_code: str, target_code: str, *, directory: Path | None = None) -> LanguagePair:
    """Load both files of a pair, refusing a pair that lacks either or its fragment.

    The app refuses a pair without both files (design); it also refuses a source file
    with no source fragment or a target file with no target fragment, because an empty
    fragment would silently drop the language's rules from every prompt.
    """
    source = load_profile(source_code, directory=directory)
    target = load_profile(target_code, directory=directory)
    _require_fragment(source, "source_rules", "source")
    _require_fragment(target, "target_rules", "target")
    return LanguagePair(source=source, target=target)


__all__ = [
    "PROFILE_DIR",
    "CueSettings",
    "LanguagePair",
    "LanguageProfile",
    "ProfileError",
    "PromptRules",
    "load_pair",
    "load_profile",
]
