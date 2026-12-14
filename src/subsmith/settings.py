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

import copy
import os
import re
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import (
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

from subsmith.languages.tags import Tag
from subsmith.paths import AppPaths, ensure_layout

MASK = "**********"
REFERENCE = re.compile(r"^\{(?P<kind>env|file):(?P<target>[^{}]*)\}$")
_KEY = r'(?:[A-Za-z0-9_-]+|"[^"]+")'
KEY_ASSIGNMENT = re.compile(rf"^\s*(?P<key>{_KEY}(?:\.{_KEY})*)\s*=")
TABLE_HEADER = re.compile(rf"^\[\[?(?P<header>{_KEY}(?:\.{_KEY})*)\]\]?\s*(?:#.*)?$")
CONNECTION_TABLES: tuple[tuple[str, ...], ...] = (("translate",), ("onscreen", "llm"))
CONNECTION_KEYS = ("base_url", "model", "api_key")
DEFAULT_EXCLUDES = ["**/.*", "**/*.sample*", "**/Subs/**"]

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

[paths]
job_root = "~/subsmith"

[onscreen]
engine = "local"
sample_fps = 1

[output]
format = "both"
name = "plex"
location = "same_dir"
target_languages = ["en"]

[watch]
include = []
exclude = ["**/.*", "**/*.sample*", "**/Subs/**"]
events = "auto"
reconcile_interval_s = 900
settle_s = 60
max_attempts = 3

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
    """A whole-value reference names a variable or file that cannot be used."""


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


class PathsSettings(_Strict):
    job_root: str = Field(default="~/subsmith", min_length=1)


class OnscreenLlmSettings(_Strict):
    base_url: str | None = None
    model: str | None = None
    api_key: SecretStr = SecretStr("")


class OnscreenSettings(_Strict):
    engine: Literal["local", "llm", "off"] = "local"
    sample_fps: float = Field(default=1, gt=0, le=5)
    llm: OnscreenLlmSettings | None = None

    @field_validator("engine")
    @classmethod
    def _llm_is_not_in_this_build(cls, value: str) -> str:
        if value == "llm":
            raise ValueError("onscreen.engine = 'llm' is not in this build")
        return value


class PromptSettings(_Strict):
    source_rules: str = ""
    target_rules: str = ""


class LanguageSettings(_Strict):
    prompt: PromptSettings = Field(default_factory=PromptSettings)


class OutputSettings(_Strict):
    format: Literal["both", "srt", "ass"] = "both"
    name: Literal["plex", "jellyfin", "iso", "plain"] = "plex"
    location: Literal["same_dir", "subs_folder"] = "same_dir"
    target_languages: list[Tag] = Field(default_factory=lambda: [Tag("en")])


class BurnedInSettings(_Strict):
    detect: bool = True
    band: float = Field(default=0.4, gt=0, le=1)
    sample_interval_s: float = Field(default=10, gt=0)
    max_samples: int = Field(default=400, ge=1)
    min_coverage: float = Field(default=0.25, ge=0, le=1)


class WatchSettings(_Strict):
    include: list[str] = Field(default_factory=list)
    exclude: list[str] = Field(default_factory=lambda: list(DEFAULT_EXCLUDES))
    events: Literal["auto", "scan"] = "auto"
    reconcile_interval_s: int = Field(default=900, gt=0)
    settle_s: int = Field(default=60, ge=0)
    max_attempts: int = Field(default=3, ge=1)
    burned_in: BurnedInSettings = Field(default_factory=BurnedInSettings)


class Settings(BaseSettings):
    """The whole file, with the TOML source as its only source."""

    model_config = SettingsConfigDict(extra="forbid", hide_input_in_errors=True)

    translate: TranslateSettings
    transcribe: TranscribeSettings = Field(default_factory=TranscribeSettings)
    display: DisplaySettings = Field(default_factory=DisplaySettings)
    paths: PathsSettings = Field(default_factory=PathsSettings)
    onscreen: OnscreenSettings = Field(default_factory=OnscreenSettings)
    output: OutputSettings = Field(default_factory=OutputSettings)
    watch: WatchSettings = Field(default_factory=WatchSettings)
    language: dict[Tag, LanguageSettings] = Field(default_factory=dict)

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

    class Loaded(Settings):
        model_config = SettingsConfigDict(toml_file=settings_path)

        @model_validator(mode="before")
        @classmethod
        def _expand_references(cls, data: Any) -> Any:
            if not isinstance(data, dict):
                return data
            return resolve_references(data, environment, reader)

    try:
        # Fields come from the TOML source, not constructor arguments.
        return Loaded()  # type: ignore[call-arg]
    except ValidationError as error:
        raise SettingsError(_format_error(settings_path, error)) from error
    except UnicodeDecodeError as error:
        raise SettingsError(f"{settings_path}: not valid UTF-8: {error}") from error
    except tomllib.TOMLDecodeError as error:
        raise SettingsError(f"{settings_path}: {error}") from error
    except OSError as error:
        raise SettingsError(f"{settings_path}: {error}") from error


def resolve_references(
    payload: Mapping[str, Any],
    environ: Mapping[str, str],
    read_text: Callable[[Path], str],
) -> dict[str, Any]:
    """Expand the six whole-value connection strings, leaving every other value alone."""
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
            table[key] = _expand(match.group("kind"), match.group("target"), environ, read_text)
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


def _expand(
    kind: str,
    target: str,
    environ: Mapping[str, str],
    read_text: Callable[[Path], str],
) -> str:
    if kind == "env":
        if target not in environ:
            raise ReferenceError(f"environment variable {target} is not set")
        return environ[target]
    try:
        text = read_text(Path(target))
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


def _format_error(path: Path, error: ValidationError) -> str:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError, UnicodeDecodeError:
        text = ""
    messages: list[str] = []
    for item in error.errors():
        location = tuple(item.get("loc", ()))
        message = str(item.get("msg", "invalid value"))
        if message.startswith("Value error, "):
            message = message[len("Value error, ") :]
        key = ".".join(str(part) for part in location if not isinstance(part, int))
        line = _key_line(text, location)
        where = str(path) if line is None else f"{path}:{line}"
        messages.append(f"{where}: {key}: {message}" if key else f"{where}: {message}")
    return "; ".join(messages)


def _key_line(text: str, location: tuple[Any, ...]) -> int | None:
    """The line that defines the key a validation error names, or the nearest table holding it.

    A location drops integer indices (a list element is the key's line) and may name a key
    the file never spells out as its own assignment: an inline table's member, or the member
    of a table the file names with a typo. The deepest known prefix is then the line to name.
    """
    if not text or not location:
        return None
    path = tuple(str(part).casefold() for part in location if not isinstance(part, int))
    if not path:
        return None
    key_lines: dict[tuple[str, ...], int] = {}
    header_lines: dict[tuple[str, ...], int] = {}
    current: tuple[str, ...] = ()
    for number, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        header = TABLE_HEADER.match(stripped)
        if header is not None:
            current = tuple(part.casefold() for part in _split_table(header.group("header")))
            header_lines.setdefault(current, number)
            continue
        match = KEY_ASSIGNMENT.match(raw)
        if match is None:
            continue
        key_path = current + tuple(part.casefold() for part in _split_table(match.group("key")))
        key_lines.setdefault(key_path, number)
    for depth in range(len(path), 0, -1):
        prefix = path[:depth]
        if prefix in key_lines:
            return key_lines[prefix]
        if prefix in header_lines:
            return header_lines[prefix]
    return None


def _split_table(header: str) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    quoted = False
    for character in header:
        if character == '"':
            quoted = not quoted
        elif character == "." and not quoted:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(character)
    parts.append("".join(current).strip())
    return [part for part in parts if part]


__all__ = [
    "DEFAULT_SETTINGS",
    "MASK",
    "ReferenceError",
    "Settings",
    "SettingsError",
    "load_settings",
    "resolve_references",
    "write_default",
]
