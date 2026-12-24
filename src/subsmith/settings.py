"""`settings.toml`: one validated object, read once, with references expanded at load.

The file names the stage each table configures, and only the six connection strings may be
a reference. A reference is the whole value (``{env:NAME}`` or ``{file:PATH}``), so a brace
inside a prompt fragment or a path stays text. Secrets are `SecretStr`, so a dump masks
them and only `--reveal` asks for the value; `hide_input_in_errors` keeps a bad value out
of a validation message.

The environment is never a settings source. `pydantic-settings` loads the TOML file alone,
through `TomlConfigSettingsSource`, because an exported variable that happens to match a
field must not override the file a person edited.
"""

import contextlib
import copy
import json
import os
import re
import tomllib
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

from subsmith.languages.profile import CueSettings, LanguageProfile, ProfileError
from subsmith.languages.profiles import REGISTRY
from subsmith.languages.profiles._defaults import CUE_DEFAULTS
from subsmith.languages.tags import Tag, TagError
from subsmith.onscreen.run import OnscreenError, resolve_engine
from subsmith.paths import AppPaths, ensure_layout
from subsmith.pipeline.types import EngineName

MASK = "**********"
REFERENCE = re.compile(r"^\{(?P<kind>env|file):(?P<target>[^{}]*)\}$")
BARE_KEY = re.compile(r"^[A-Za-z0-9_-]+$")
_KEY = r"""(?:[A-Za-z0-9_-]+|"[^"]+"|'[^']*')"""
KEY_ASSIGNMENT = re.compile(rf"^\s*(?P<key>{_KEY}(?:\.{_KEY})*)\s*=")
TABLE_HEADER = re.compile(rf"^\[\[?(?P<header>{_KEY}(?:\.{_KEY})*)\]\]?\s*(?:#.*)?$")
CONNECTION_TABLES: tuple[tuple[str, ...], ...] = (("translate",), ("onscreen", "llm"))
CONNECTION_KEYS = ("base_url", "model", "api_key")
DEFAULT_EXCLUDES = ["**/.*", "**/*.sample*", "**/Subs/**"]


class ReferenceKind(StrEnum):
    """Which source a whole-value reference reads: an environment variable or a file."""

    ENV = "env"
    FILE = "file"


class _Duplicate(NamedTuple):
    """One spelling of a table or key that another spelling matches only in case."""

    location: tuple[str, ...]
    key: str
    message: str


class _Removed(NamedTuple):
    """A key a later settings version dropped, refused where the file still sets it."""

    location: tuple[str, ...]
    key: str
    message: str


REMOVED_KEYS: dict[tuple[str, ...], str] = {
    ("paths", "job_root"): (
        "job directories now live under the app data directory (<data>/jobs);"
        " delete the [paths] line"
    ),
}


DEFAULT_SETTINGS = """\
# subsmith settings. Written once by `subsmith-cli settings init`; edit it by hand.
# A connection string may be a whole-value reference: {env:NAME} or {file:PATH}.
# Only base_url, model and api_key take a reference; any other value is literal text.

[translate]
# Any OpenAI-compatible endpoint; required before a job runs.
base_url = "https://gateway.example.com/v1"
model = "your-model-name"
api_key = ""
timeout_s = 120

[transcribe]
model = "large-v3"
device = "auto"

[display]
offset_ms = 0

[onscreen]
engine = "local"
sample_fps = 1

[output]
format = "both"
name = "plex"
location = "same_dir"
target_languages = ["en"]

[watch]
source_lang = "ko"
include = []
exclude = ["**/.*", "**/*.sample*", "**/Subs/**"]
events = "auto"
reconcile_interval_s = 900
settle_s = 60
max_attempts = 3
job_timeout_s = 0

[watch.burned_in]
detect = true
band = 0.4
sample_interval_s = 10
max_samples = 400
min_coverage = 0.25
"""


class SettingsError(Exception):
    """A settings file that cannot be read, or that names a key with a bad value."""


class ReferenceError(ValueError):
    """A whole-value reference names a variable or file that cannot be used.

    The table and key that hold the reference travel with the error, so a refusal can name
    the line of the assignment even though the load happens before the model is built.
    """

    def __init__(self, message: str, *, table: tuple[str, ...] = (), key: str = "") -> None:
        super().__init__(message)
        self.table = table
        self.key = key


class _Strict(BaseModel):
    """A settings table: every key is known, so a typo is named instead of ignored."""

    model_config = ConfigDict(extra="forbid")


class TranslateSettings(_Strict):
    base_url: str = Field(min_length=1, pattern=r"^https?://")
    model: str = Field(min_length=1)
    api_key: SecretStr = SecretStr("")
    timeout_s: float = Field(default=120, gt=0)


class TranscribeSettings(_Strict):
    model: str = Field(default="large-v3", min_length=1)
    device: Literal["auto", "cpu", "cuda"] = "auto"


class DisplaySettings(_Strict):
    offset_ms: int = 0


class OnscreenLlmSettings(_Strict):
    base_url: str | None = None
    model: str | None = None
    api_key: SecretStr = SecretStr("")


class OnscreenSettings(_Strict):
    engine: EngineName = EngineName.LOCAL
    sample_fps: float = Field(default=1, gt=0, le=5)
    llm: OnscreenLlmSettings | None = None

    @field_validator("engine")
    @classmethod
    def _llm_is_not_in_this_build(cls, value: EngineName) -> EngineName:
        try:
            return resolve_engine(value)
        except OnscreenError as error:
            raise ValueError(str(error)) from error


def _profile_or_refusal(tag: Tag, *, note: str = "") -> LanguageProfile:
    """The shipped profile for ``tag``, or a refusal naming the tag and what is shipped."""
    try:
        return REGISTRY.profile(str(tag))
    except ProfileError as error:
        shipped = ", ".join(REGISTRY.supported())
        suffix = f"; {note}" if note else ""
        raise ProfileError(
            f"no shipped profile for {str(tag)!r} (shipped: {shipped}){suffix}"
        ) from error


def _shipped_setting_key(tag: Tag) -> Tag:
    """Refuse a `[language.<key>]` table that names no shipped profile.

    One table names one shipped language tag, which may hold both the source and the
    target rules; a pair spelling (`ko-en`) lands here too, and a source-target pair is
    never a setting key.
    """
    _profile_or_refusal(
        tag,
        note="a language table is keyed by one shipped language tag, never by a source-target pair",
    )
    return tag


ShippedTag = Annotated[Tag, AfterValidator(_shipped_setting_key)]


class PromptSettings(_Strict):
    source_rules: str = ""
    target_rules: str = ""


class LanguageSettings(_Strict):
    """One language's settings: its prompt fragments and cue values.

    The cue values are seeded from the shipped profile when the settings load, so a table
    names only the values it overrides.
    """

    prompt: PromptSettings = Field(default_factory=PromptSettings)
    cue: CueSettings = CUE_DEFAULTS


class OutputSettings(_Strict):
    format: Literal["both", "srt", "ass"] = "both"
    name: Literal["plex", "jellyfin", "iso", "plain"] = "plex"
    location: Literal["same_dir", "subs_folder"] = "same_dir"
    target_languages: list[Tag] = Field(default_factory=lambda: [Tag("en")])

    @field_validator("target_languages")
    @classmethod
    def _targets_are_shipped(cls, value: list[Tag]) -> list[Tag]:
        if not value:
            raise ProfileError("a job needs at least one target language")
        for tag in value:
            _profile_or_refusal(tag, note="a target must be one shipped language")
        return value


class BurnedInSettings(_Strict):
    detect: bool = True
    band: float = Field(default=0.4, gt=0, le=1)
    sample_interval_s: float = Field(default=10, gt=0)
    max_samples: int = Field(default=400, ge=1)
    min_coverage: float = Field(default=0.25, ge=0, le=1)


class WatchSettings(_Strict):
    source_lang: Tag = Field(default=Tag("ko"))
    include: list[str] = Field(default_factory=list)
    exclude: list[str] = Field(default_factory=lambda: list(DEFAULT_EXCLUDES))
    events: Literal["auto", "scan"] = "auto"
    reconcile_interval_s: int = Field(default=900, gt=0)
    settle_s: int = Field(default=60, ge=0)
    max_attempts: int = Field(default=3, ge=1)
    job_timeout_s: int = Field(default=0, ge=0)
    burned_in: BurnedInSettings = Field(default_factory=BurnedInSettings)

    @field_validator("source_lang")
    @classmethod
    def _source_is_shipped(cls, value: Tag) -> Tag:
        _profile_or_refusal(value, note="watch uses one shipped source language tag")
        return value


class Settings(BaseSettings):
    """The whole file, with the TOML source as its only source."""

    model_config = SettingsConfigDict(
        extra="forbid",
        hide_input_in_errors=True,
        # TOML keeps `[watch]` and `[Watch]` as two tables, so a case-sensitive read is
        # what makes the second one an unknown table instead of a silent override.
        case_sensitive=True,
    )

    translate: TranslateSettings
    transcribe: TranscribeSettings = Field(default_factory=TranscribeSettings)
    display: DisplaySettings = Field(default_factory=DisplaySettings)
    onscreen: OnscreenSettings = Field(default_factory=OnscreenSettings)
    output: OutputSettings = Field(default_factory=OutputSettings)
    watch: WatchSettings = Field(default_factory=WatchSettings)
    language: dict[ShippedTag, LanguageSettings] = Field(default_factory=dict)

    @field_validator("language", mode="before")
    @classmethod
    def _seed_cue_from_profile(cls, value: Any) -> Any:
        """Start each language table's cue values from its shipped profile, then its keys."""
        if not isinstance(value, Mapping):
            return value
        seeded: dict[Any, Any] = {}
        for raw_tag, table in value.items():
            entry = dict(table) if isinstance(table, Mapping) else table
            if isinstance(entry, dict):
                with contextlib.suppress(TagError, ProfileError):
                    profile = REGISTRY.profile(Tag(str(raw_tag)))
                    cue = entry.get("cue")
                    if isinstance(cue, Mapping):
                        entry["cue"] = {**profile.cue.model_dump(), **cue}
                    elif "cue" not in entry:
                        entry["cue"] = profile.cue.model_dump()
            seeded[raw_tag] = entry
        return seeded

    def cue_for(self, tag: str | Tag) -> CueSettings:
        """The cue values a run into ``tag`` fits against.

        The language table's values when the file has one, otherwise the shipped profile's;
        the table was seeded from that profile at load, so it differs only in the keys the
        file named.
        """
        normalized = Tag(str(tag))
        entry = self.language.get(normalized)
        if entry is not None:
            return entry.cue
        return _profile_or_refusal(normalized).cue

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Read the TOML file and nothing else: no environment, dotenv or secrets source."""
        return (TomlConfigSettingsSource(settings_cls),)


def settings_warnings(settings: Settings) -> tuple[str, ...]:
    """Accepted combinations worth one warning; the settings are still written as asked."""
    warnings: list[str] = []
    if settings.output.name == "jellyfin" and settings.output.location == "subs_folder":
        warnings.append(
            'output.name = "jellyfin" with output.location = "subs_folder": Jellyfin\'s'
            " documentation reads subtitles from the video's folder, not a Subs folder;"
            " the files are written as asked"
        )
    return tuple(warnings)


def load_settings(
    path: str | os.PathLike[str],
    *,
    environ: Mapping[str, str] | None = None,
    read_text: Callable[[Path], str] | None = None,
) -> Settings:
    """Read one settings file, expand its references, and refuse a bad value by name."""
    settings_path = Path(path)
    if not settings_path.is_file():
        raise SettingsError(f"{settings_path}: settings file not found")
    environment = os.environ if environ is None else environ
    reader = _read_file_text if read_text is None else read_text
    failures: list[ReferenceError] = []

    class Loaded(Settings):
        model_config = SettingsConfigDict(toml_file=settings_path)

        @model_validator(mode="before")
        @classmethod
        def _expand_references(cls, data: Any) -> Any:
            if not isinstance(data, dict):
                return data
            # A bad reference is collected, not raised: raising from the before-validator
            # would give the error an empty location and hide every other bad value.
            return resolve_references(data, environment, reader, failures=failures)

    text = _settings_text(settings_path)
    duplicates = _duplicate_errors(text)
    removed = _removed_key_errors(text)
    try:
        # Fields come from the TOML source, not constructor arguments.
        settings = Loaded()  # type: ignore[call-arg]
    except ValidationError as error:
        raise SettingsError(
            _format_error(settings_path, error, failures, duplicates, removed)
        ) from error
    except UnicodeDecodeError as error:
        raise SettingsError(f"{settings_path}: not valid UTF-8: {error}") from error
    except tomllib.TOMLDecodeError as error:
        raise SettingsError(f"{settings_path}: {error}") from error
    except OSError as error:
        raise SettingsError(f"{settings_path}: {error}") from error
    if failures or duplicates or removed:
        raise SettingsError(_format_error(settings_path, None, failures, duplicates, removed))
    return settings


def resolve_references(
    payload: Mapping[str, Any],
    environ: Mapping[str, str],
    read_text: Callable[[Path], str],
    *,
    failures: list[ReferenceError] | None = None,
) -> dict[str, Any]:
    """Expand the six whole-value connection strings, leaving every other value alone.

    With ``failures`` given, an unusable reference is appended there with the table and key
    holding it and the rest of the file is still expanded; without it the first one raises.
    """
    resolved: dict[str, Any] = copy.deepcopy(dict(payload))
    for table_path in CONNECTION_TABLES:
        table = _table(resolved, table_path)
        if table is None:
            continue
        for key in CONNECTION_KEYS:
            value = table.get(key)
            if not isinstance(value, str):
                continue
            match = REFERENCE.fullmatch(value)
            if match is None:
                continue
            kind = ReferenceKind(match.group("kind"))
            target = match.group("target")
            try:
                if kind is ReferenceKind.ENV:
                    table[key] = _expand_env(target, environ)
                else:
                    table[key] = _expand_file(target, read_text)
            except ReferenceError as error:
                failure = ReferenceError(str(error), table=table_path, key=key)
                if failures is None:
                    raise failure from error
                failures.append(failure)
    return resolved


def write_default(paths: AppPaths) -> Path:
    """Write the commented default file, refusing to replace one a person has edited."""
    target = paths.settings
    if target.exists():
        raise SettingsError(f"{target} already exists; edit it by hand")
    try:
        ensure_layout(paths)
        target.write_text(DEFAULT_SETTINGS, encoding="utf-8")
    except OSError as error:
        raise SettingsError(f"cannot write {target}: {error}") from error
    return target


def _expand_env(target: str, environ: Mapping[str, str]) -> str:
    if target not in environ:
        raise ReferenceError(f"environment variable {target} is not set")
    return environ[target]


def _expand_file(target: str, read_text: Callable[[Path], str]) -> str:
    try:
        text = read_text(Path(target))
    except UnicodeDecodeError as error:
        raise ReferenceError(f"reference file {target} is not valid UTF-8: {error}") from error
    except OSError as error:
        raise ReferenceError(f"cannot read reference file {target}: {error}") from error
    if text.endswith("\r\n"):
        text = text[:-2]
    elif text.endswith("\n"):
        text = text[:-1]
    if not text:
        raise ReferenceError(f"reference file {target} is empty")
    return text


def _table(payload: dict[str, Any], path: tuple[str, ...]) -> dict[str, Any] | None:
    current: Any = payload
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current if isinstance(current, dict) else None


def _read_file_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _format_error(
    path: Path,
    error: ValidationError | None,
    failures: Sequence[ReferenceError] = (),
    duplicates: Sequence[_Duplicate] = (),
    removed: Sequence[_Removed] = (),
) -> str:
    """One line naming each duplicate, removed key, failed reference and bad value.

    Each line carries its key and the line the file spells it on.
    """
    text = _settings_text(path)
    messages: list[str] = []
    reported_keys: set[str] = set()
    for duplicate in duplicates:
        reported_keys.add(duplicate.key)
        messages.append(_message(path, text, duplicate.location, duplicate.key, duplicate.message))
    for entry in removed:
        reported_keys.add(entry.key)
        messages.append(_message(path, text, entry.location, entry.key, entry.message))
    for failure in failures:
        location = (*failure.table, failure.key)
        key = _print_key(location)
        reported_keys.add(key)
        messages.append(_message(path, text, location, key, str(failure)))
    if error is not None:
        for item in error.errors():
            reported: tuple[Any, ...] = tuple(item.get("loc", ()))
            message = str(item.get("msg", "invalid value"))
            if message.startswith("Value error, "):
                message = message[len("Value error, ") :]
            key = _print_key(reported)
            if key in reported_keys:
                # The duplicate, removed key or failed reference is the cause; its field
                # error names the same key and line.
                continue
            segments = tuple(_location_segments(reported))
            if _removed_covers(segments, removed):
                # The removed key's enclosing table is also unknown; the removed-key line
                # is the one the person has to delete, so it is the only one reported.
                continue
            messages.append(_message(path, text, reported, key, message))
    return "; ".join(messages)


def _message(
    path: Path,
    text: str,
    location: tuple[Any, ...],
    key: str,
    message: str,
) -> str:
    line = _key_line(text, location)
    where = str(path) if line is None else f"{path}:{line}"
    return f"{where}: {key}: {message}" if key else f"{where}: {message}"


def _location_segments(location: tuple[Any, ...]) -> list[str]:
    """The string parts of a validation location: no list indices and no dict key marker.

    pydantic spells a dict key as ``"[key]"``; it is a position, never a TOML segment.
    """
    return [str(part) for part in location if not isinstance(part, int) and str(part) != "[key]"]


def _print_key(location: tuple[Any, ...]) -> str:
    """A key spelled as a TOML file spells it, quoting a segment a bare key cannot hold."""
    return ".".join(_quote_segment(part) for part in _location_segments(location))


def _quote_segment(segment: str) -> str:
    return segment if BARE_KEY.match(segment) else json.dumps(segment, ensure_ascii=False)


def _duplicate_errors(text: str) -> list[_Duplicate]:
    """Every table and key whose spelling matches a sibling only in case.

    A case-variant of a known table or key is already an unknown one to a case-sensitive
    model read, but two spellings that both name something the model reads (a language tag
    in a dict field) would be folded together with one silently kept, so the file's own
    text is checked for both.
    """
    if not text:
        return []
    try:
        payload = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return []
    duplicates: list[_Duplicate] = []
    for prefix, spellings in _case_variant_groups(payload):
        first = spellings[0]
        for later in spellings[1:]:
            location = (*prefix, later)
            earlier = _key_line(text, (*prefix, first))
            table = not prefix
            noun = "table" if table else "key"
            verb = "defined" if table else "set"
            where = f"at line {earlier}" if earlier is not None else "elsewhere in the file"
            duplicates.append(
                _Duplicate(
                    location=location,
                    key=_print_key(location),
                    message=(
                        f"duplicate {noun}: {_print_key((*prefix, first))} is also {verb} {where}"
                    ),
                )
            )
    return duplicates


def _removed_key_errors(text: str) -> list[_Removed]:
    """Every key a later version dropped that the file still sets, with its line."""
    if not text:
        return []
    try:
        payload = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return []
    found: list[_Removed] = []
    for location, message in REMOVED_KEYS.items():
        table = _table(payload, location[:-1])
        if table is None or location[-1] not in table:
            continue
        found.append(_Removed(location=location, key=_print_key(location), message=message))
    return found


def _removed_covers(location: tuple[str, ...], removed: Sequence[_Removed]) -> bool:
    """Whether a validation error is the removed key's own table reported as unknown."""
    return any(location == entry.location[: len(location)] for entry in removed)


def _case_variant_groups(
    payload: Mapping[str, Any], prefix: tuple[str, ...] = ()
) -> list[tuple[tuple[str, ...], list[str]]]:
    """Sibling keys grouped by case fold, in the file's order, for groups of two or more."""
    groups: list[tuple[tuple[str, ...], list[str]]] = []
    folded: dict[str, list[str]] = {}
    for key in payload:
        if isinstance(key, str):
            folded.setdefault(key.casefold(), []).append(key)
    for spellings in folded.values():
        if len(spellings) > 1:
            groups.append((prefix, spellings))
    for key, value in payload.items():
        if isinstance(value, Mapping):
            groups.extend(_case_variant_groups(value, (*prefix, str(key))))
    return groups


def _settings_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError, UnicodeDecodeError:
        return ""


def _fold(path: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(part.casefold() for part in path)


def _key_line(text: str, location: tuple[Any, ...]) -> int | None:
    """The line that defines the key a validation error names, or the nearest table holding it.

    A path spelled exactly as the file spells it wins over one that matches only in case, so
    a key that collides with a sibling's case is named at its own line and never at the
    sibling's. A location may name a key the file never spells out as its own assignment: an
    inline table's member, the member of a table the file names with a typo, or a location
    one segment above the offending text. The exact spelling answers first (the key or
    header, then a recorded path below the location), the case-folded spelling repeats that
    search next, and only when neither spelling records the path does the deepest enclosing
    assignment or header answer. The enclosing fallback belongs after both spellings: a file
    that spells a key in the wrong case inside its own table has an exact enclosing header,
    and answering from it would name the table instead of the line the key sits on.
    """
    if not text:
        return None
    segments = _location_segments(location)
    if not segments:
        return None
    raw_key_lines: dict[tuple[str, ...], int] = {}
    raw_header_lines: dict[tuple[str, ...], int] = {}
    folded_key_lines: dict[tuple[str, ...], int] = {}
    folded_header_lines: dict[tuple[str, ...], int] = {}
    current: tuple[str, ...] = ()
    for number, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        header = TABLE_HEADER.match(stripped)
        if header is not None:
            current = tuple(_split_table(header.group("header")))
            raw_header_lines.setdefault(current, number)
            folded_header_lines.setdefault(_fold(current), number)
            continue
        match = KEY_ASSIGNMENT.match(raw)
        if match is None:
            continue
        key_path = (*current, *_split_table(match.group("key")))
        raw_key_lines.setdefault(key_path, number)
        folded_key_lines.setdefault(_fold(key_path), number)
    path = tuple(segments)
    folded = _fold(path)
    spellings = (
        (path, raw_key_lines, raw_header_lines),
        (folded, folded_key_lines, folded_header_lines),
    )
    for candidate, key_lines, header_lines in spellings:
        line = _recorded_line(candidate, key_lines, header_lines)
        if line is not None:
            return line
    for candidate, key_lines, header_lines in spellings:
        line = _enclosing_line(candidate, key_lines, header_lines)
        if line is not None:
            return line
    return None


def _recorded_line(
    path: tuple[str, ...],
    key_lines: Mapping[tuple[str, ...], int],
    header_lines: Mapping[tuple[str, ...], int],
) -> int | None:
    """The line that records ``path`` itself inside one spelling table.

    A key or header the file spells exactly as the location names it answers first. When the
    location is a prefix of a recorded path (an error one segment above a dotted key or a
    nested table), the shortest recorded path below it is the text the error is about and
    wins over any enclosing header.
    """
    if path in key_lines:
        return key_lines[path]
    if path in header_lines:
        return header_lines[path]
    return _descendant_line(path, key_lines, header_lines)


def _enclosing_line(
    path: tuple[str, ...],
    key_lines: Mapping[tuple[str, ...], int],
    header_lines: Mapping[tuple[str, ...], int],
) -> int | None:
    """The line of the deepest recorded assignment or header that encloses ``path``."""
    for depth in range(len(path) - 1, 0, -1):
        prefix = path[:depth]
        if prefix in key_lines:
            return key_lines[prefix]
        if prefix in header_lines:
            return header_lines[prefix]
    return None


def _descendant_line(
    path: tuple[str, ...],
    key_lines: Mapping[tuple[str, ...], int],
    header_lines: Mapping[tuple[str, ...], int],
) -> int | None:
    """The line of the shortest recorded path that extends ``path``."""
    recorded = [*key_lines.items(), *header_lines.items()]
    below = [
        (len(entry), line)
        for entry, line in recorded
        if len(entry) > len(path) and entry[: len(path)] == path
    ]
    return min(below)[1] if below else None


def _split_table(header: str) -> list[str]:
    """The parts of a dotted key or table path, with quotes and escapes resolved."""
    parts: list[str] = []
    current: list[str] = []
    quote: str | None = None
    escaped = False
    for character in header:
        if quote is not None:
            current.append(character)
            if escaped:
                escaped = False
            elif quote == '"' and character == "\\":
                escaped = True
            elif character == quote:
                quote = None
        elif character in "\"'":
            quote = character
            current.append(character)
        elif character == ".":
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(character)
    parts.append("".join(current).strip())
    return [_unquote(part) for part in parts if part]


def _unquote(token: str) -> str:
    """The key a TOML key token spells; a quoted token's escapes are resolved by tomllib."""
    if len(token) < 2 or token[0] not in "\"'" or token[-1] != token[0]:
        return token
    try:
        parsed: Any = tomllib.loads(f"k = {token}")
    except tomllib.TOMLDecodeError:
        return token[1:-1]
    value = parsed.get("k") if isinstance(parsed, dict) else None
    return value if isinstance(value, str) else token[1:-1]


__all__ = [
    "BARE_KEY",
    "DEFAULT_SETTINGS",
    "MASK",
    "ReferenceError",
    "ReferenceKind",
    "Settings",
    "SettingsError",
    "load_settings",
    "resolve_references",
    "settings_warnings",
    "write_default",
]
