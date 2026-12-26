"""Language profiles: the validated object a module builds, and the pair a job runs with.

One module per language under `profiles/`, named by its canonical BCP 47 tag with `-`
written as `_` (`zh_hant.py`). A module builds a `LanguageProfile` through this model, so a
hand-written profile is checked by the same rules a loaded one was: cue numbers ordered, a
prompt fragment that cannot be blank in the role the pair needs it for, unknown fields
refused.

Nothing in this module names a language or one of its numbers: the model reads what the
module says. Behaviour whose rules differ per language is a slot on the profile, and the
stage that needs it reads it from there rather than holding a vocabulary of its own.
"""

import re
from dataclasses import dataclass
from typing import Annotated, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from subsmith.languages.attribution import Attribution
from subsmith.languages.script import Script
from subsmith.languages.tags import Tag
from subsmith.pipeline.cues import CLAUSE_MARKS

PositiveInt = Annotated[int, Field(gt=0, strict=True)]
PositiveFloat = Annotated[float, Field(gt=0)]

# A Whisper token is two or three lowercase letters; the model rejects anything else.
WHISPER_CODE = re.compile(r"^[a-z]{2,3}$")
# Container language strings: 639-2/B, 639-2/T, lowercase, optionally region-qualified.
ALIAS_CODE = re.compile(r"^[a-z]{2,3}(?:-[a-z]{2})?$")
# The outbound ISO 639-2/B code: three lowercase letters, the bibliographic form.
ISO_639_2B_CODE = re.compile(r"^[a-z]{3}$")
# A catalogue model id, the same grammar `subsmith.models` enforces on the manifest.
MODEL_ID = re.compile(r"^[a-z][a-z0-9_]*$")


class ProfileError(ValueError):
    """A profile is missing, malformed or not usable in the role a job asks for."""


class CueSettings(BaseModel):
    """The cue values that describe how a language reads: four numbers and its clause marks.

    `clause_marks` defaults to the script-neutral set; a script whose clause punctuation
    differs declares its own marks here. The line counts are not here on purpose: how many
    lines a subtitle may occupy is a screen rule the whole app shares, not a property of a
    language.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_chars_per_line: PositiveInt
    max_cps: PositiveFloat
    min_duration_ms: PositiveInt
    max_duration_ms: PositiveInt
    clause_marks: tuple[str, ...] = CLAUSE_MARKS

    @field_validator("clause_marks")
    @classmethod
    def _clause_marks_are_characters(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("must list at least one clause mark")
        for mark in value:
            if len(mark) != 1 or not mark.strip():
                raise ValueError(f"{mark!r} is not a single non-blank character")
        return value

    @model_validator(mode="after")
    def _durations_are_ordered(self) -> Self:
        if self.min_duration_ms > self.max_duration_ms:
            raise ValueError(
                f"min_duration_ms {self.min_duration_ms} is longer than"
                f" max_duration_ms {self.max_duration_ms}"
            )
        return self


class PromptRules(BaseModel):
    """The two role-specific prompt fragments. A language may fill either or both."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_rules: str = ""
    target_rules: str = ""


class Codes(BaseModel):
    """The codes a profile stores where a language is not written as its tag.

    `whisper` is the model's own token: faster-whisper accepts a fixed set of 100 and
    rejects tags, so the profile carries the token only when it differs from the language
    subtag. `aliases` are the spellings containers write (ISO 639-2 and deprecated
    forms), inbound only: they match a track to this profile and never reach a file we
    write. `iso_639_2b` is the outbound three-letter ISO 639-2/B code `iso` naming
    writes; it is stored because a two-letter subtag does not determine it (`de` is
    `ger`), while the two-letter code is the tag's language subtag and needs no field.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    whisper: str | None = None
    aliases: tuple[str, ...] = ()
    iso_639_2b: str | None = None

    @field_validator("iso_639_2b")
    @classmethod
    def _bibliographic_code(cls, value: str | None) -> str | None:
        if value is None:
            return None
        code = value.strip().lower()
        if not ISO_639_2B_CODE.match(code):
            raise ValueError(f"{value!r} is not an ISO 639-2/B code (three letters)")
        return code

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


class OnscreenOcr(BaseModel):
    """The local recognisers this language may use, in preference order.

    Names refer to the pins in `models.toml`. A language lists every build it can use and
    the machine picks the variant: the server sized recogniser when an accelerator is
    present, the mobile one otherwise. An empty list is a statement that the language has no
    local recogniser, which the engine refuses by name instead of guessing.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    recognisers: tuple[str, ...]

    @field_validator("recognisers")
    @classmethod
    def _model_ids(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        seen: set[str] = set()
        for entry in value:
            if not MODEL_ID.match(entry):
                raise ValueError(f"{entry!r} is not a model id (lowercase letters, digits, _)")
            if entry in seen:
                raise ValueError(f"{entry!r} is listed twice")
            seen.add(entry)
        return value


class LanguageProfile(BaseModel):
    """One language, validated. Frozen: a loaded profile is not edited in place."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tag: Tag
    name: str
    prompt: PromptRules
    cue: CueSettings
    codes: Codes
    # The writing system the language is written in, so a stage that classifies text by
    # script reads it here instead of holding script ranges of its own.
    script: Script
    # Behaviour slots. A stage whose rules differ per language reads its slot here, and the
    # slot is required: a language states its rule, or states that it has none. A default
    # would let a new language forget the slot and silently lose the rule.
    attribution: Attribution | None
    onscreen: OnscreenOcr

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
        return self.codes.whisper or self.tag.language

    @property
    def display(self) -> str:
        """The tag in the registry's case convention, for the screen and the prompt."""
        return self.tag.display


@dataclass(frozen=True, slots=True)
class LanguagePair:
    """A source and a target the pipeline runs between."""

    source: LanguageProfile
    target: LanguageProfile

    @property
    def translates(self) -> bool:
        """Whether the target differs from the source, so a prompt is composed for it."""
        return self.source.tag != self.target.tag


def require_profile_fragments(profile: LanguageProfile) -> None:
    """Refuse a shipped profile that lacks a prompt fragment either role needs.

    Every shipped language can be a source and a target, so both fragments are required
    at load; the error names the tag and each field it lacks.
    """
    missing = [
        f"{profile.tag} has no prompt.{field}"
        for field in ("source_rules", "target_rules")
        if not getattr(profile.prompt, field).strip()
    ]
    if missing:
        raise ProfileError("; ".join(missing))


def require_role_fragments(pair: LanguagePair) -> None:
    """Refuse a pair whose role fragment is blank, when that role composes a prompt.

    A same-language pair composes no prompt at all: the recognised text is already in the
    target language, so neither role asks for a fragment. A cross-language pair still
    needs the source's source fragment and the target's target fragment, which is what
    keeps a source-only profile from serving as the target of another language. Every
    missing fragment is named, so a pair with neither role says which of the two profiles
    lacks what.
    """
    if not pair.translates:
        return
    missing = [
        f"{profile.tag} has no prompt.{field}, so it cannot be the {role}"
        for profile, field, role in (
            (pair.source, "source_rules", "source"),
            (pair.target, "target_rules", "target"),
        )
        if not getattr(profile.prompt, field).strip()
    ]
    if missing:
        raise ProfileError("; ".join(missing))


__all__ = [
    "ALIAS_CODE",
    "ISO_639_2B_CODE",
    "WHISPER_CODE",
    "Codes",
    "CueSettings",
    "LanguagePair",
    "LanguageProfile",
    "OnscreenOcr",
    "ProfileError",
    "PromptRules",
    "require_profile_fragments",
    "require_role_fragments",
]
