"""Where the on-screen recognition models live, and what the manifest pins.

The app data directory is the one place a model may sit: `scripts/fetch_models.sh` writes
there, this module reads there, and the repository never holds a model file (OS10.7). The
manifest beside that script is the single source of what is pinned; the filenames here are
the installed names, and a test keeps the two in step.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path

from subsmith.paths import app_paths

MODELS_DIR_ENV = "SUBSMITH_MODELS_DIR"

DET_FILENAME = "det_ppocrv5_mobile.onnx"
REC_FILENAME = "korean_ppocrv5_mobile_rec.onnx"
REC_CONFIG_FILENAME = "korean_ppocrv5_mobile_rec.yml"

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_PATH = REPO_ROOT / "scripts" / "models.manifest"

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_DICT_HEADER = "character_dict:"


class ModelError(Exception):
    """A model, a manifest or a recognition config is missing or cannot be trusted."""


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """One pinned file: its bytes, its installed name and where it comes from."""

    sha256: str
    size: int
    filename: str
    url: str

    def matches(self, path: Path) -> bool:
        """True when the file at `path` is exactly the bytes this line pins."""
        if not path.is_file() or path.stat().st_size != self.size:
            return False
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest() == self.sha256


def models_dir() -> Path:
    """The app data directory the fetch script installs into and the engine reads from.

    It is `AppPaths.models`, the same expression the rest of the app uses, so the Windows
    path cannot pick up a vendor segment the fetch script never writes to (OS10.7).
    """
    override = os.environ.get(MODELS_DIR_ENV)
    if override:
        return Path(override).expanduser()
    return app_paths().models


def load_manifest(path: Path | None = None) -> tuple[ModelSpec, ...]:
    """Parse the pinned manifest. A malformed line is refused, never skipped."""
    manifest = Path(path) if path is not None else MANIFEST_PATH
    try:
        text = manifest.read_text(encoding="utf-8")
    except OSError as exc:
        raise ModelError(f"cannot read the model manifest at {manifest}: {exc}") from exc

    specs: list[ModelSpec] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 4:
            raise ModelError(
                f"{manifest}:{number} has {len(fields)} fields; a manifest line is "
                "sha256, size, filename, url"
            )
        sha256, raw_size, filename, url = fields
        if not _SHA256.match(sha256):
            raise ModelError(f"{manifest}:{number} sha256 {sha256!r} is not 64 lowercase hex")
        try:
            size = int(raw_size)
        except ValueError as exc:
            raise ModelError(f"{manifest}:{number} size {raw_size!r} is not an integer") from exc
        if size <= 0:
            raise ModelError(f"{manifest}:{number} size {size} is not positive")
        if not filename or "/" in filename or "\\" in filename:
            raise ModelError(f"{manifest}:{number} filename {filename!r} is not a bare name")
        if not (url.startswith("https://") or url.startswith("file://")):
            raise ModelError(f"{manifest}:{number} url {url!r} is not https or file")
        specs.append(ModelSpec(sha256=sha256, size=size, filename=filename, url=url))

    if not specs:
        raise ModelError(f"the model manifest at {manifest} pins no files")
    return tuple(specs)


@dataclass(frozen=True, slots=True)
class ModelFiles:
    """The three installed files the local engine needs, resolved on this machine."""

    directory: Path

    @classmethod
    def resolve(cls, directory: Path | None = None) -> ModelFiles:
        return cls(directory=Path(directory) if directory is not None else models_dir())

    @property
    def det(self) -> Path:
        return self.directory / DET_FILENAME

    @property
    def rec(self) -> Path:
        return self.directory / REC_FILENAME

    @property
    def config(self) -> Path:
        return self.directory / REC_CONFIG_FILENAME

    def missing(self) -> tuple[str, ...]:
        """Installed filenames that are absent or empty, in manifest order."""
        missing: list[str] = []
        for name, path in (
            (DET_FILENAME, self.det),
            (REC_FILENAME, self.rec),
            (REC_CONFIG_FILENAME, self.config),
        ):
            if not path.is_file() or path.stat().st_size == 0:
                missing.append(name)
        return tuple(missing)


def parse_character_dict(text: str) -> tuple[str, ...]:
    """Read `PostProcess.character_dict` out of a Paddle recognition config.

    The list is the model's class order with the blank class omitted: the CTC decoder adds
    `blank` at index 0 and a space after the last entry. Only the YAML subset Paddle writes
    is supported (a block list of single scalars, optionally single or double quoted).
    """
    lines = text.splitlines()
    header = None
    header_indent = 0
    for index, line in enumerate(lines):
        if line.strip() == _DICT_HEADER:
            header = index
            header_indent = len(line) - len(line.lstrip())
            break
    if header is None:
        raise ModelError("the recognition config has no PostProcess.character_dict")

    entries: list[str] = []
    for raw in lines[header + 1 :]:
        stripped = raw.strip()
        if not stripped:
            continue
        indent = len(raw) - len(raw.lstrip())
        if not stripped.startswith("- ") or indent < header_indent:
            break
        entries.append(_unquote(stripped[2:]))

    if not entries:
        raise ModelError("the recognition config has an empty PostProcess.character_dict")
    return tuple(entries)


def read_dictionary(config_path: Path) -> tuple[str, ...]:
    """The character order of a recognition model, read from its config file."""
    try:
        text = Path(config_path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ModelError(f"cannot read the recognition config at {config_path}: {exc}") from exc
    return parse_character_dict(text)


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == "'":
        return value[1:-1].replace("''", "'")
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    return value
