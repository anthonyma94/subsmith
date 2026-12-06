"""Resolve the model pins in `models.toml` into the lock the app reads.

`[models]` names an artifact by `owner/repo@revision`, and `[detectors]` points at the two
detector models by variant. This module resolves each pin against the Hugging Face API and
writes `models.lock`, which is package data and the only file the app reads (OS10.7). A pin
a person edits is one line; the lock carries the full commit, the size, the sha256, the
installed filename and the URL.

The Hub publishes the sha256 of a large file as `lfs.oid` in its tree listing, so resolving a
pin costs no model download; only the small non-LFS files (a recogniser's YAML config) are
fetched and hashed. `lock_text` is deterministic, so `--check` compares bytes.
"""

import hashlib
import json
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Protocol
from urllib.request import urlopen

from subsmith.models import ModelError, ModelSpec

SOURCE_FILENAME = "models.toml"
LOCK_FILENAME = "models.lock"
MODEL_ROLES: tuple[str, ...] = ("det", "rec")
FILE_ROLES: dict[str, str] = {".onnx": "onnx", ".yml": "rec-config", ".yaml": "rec-config"}

DEFAULT_PATHS: dict[str, tuple[str, ...]] = {
    "det": ("inference.onnx",),
    "rec": ("inference.onnx", "inference.yml"),
}
VARIANTS_IN_REPO = (("_server_", "server"), ("_mobile_", "mobile"))

# owner/repo@revision, where the revision is a commit prefix or a full sha.
PIN = re.compile(r"^(?P<repo>[\w.-]+/[\w.-]+)@(?P<revision>[0-9a-f]{7,40})$")
MODEL_ID = re.compile(r"^[a-z][a-z0-9_]*$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
COMMIT = re.compile(r"^[0-9a-f]{40}$")
TIMEOUT_S = 60


class Fetcher(Protocol):
    """The two reads the resolver needs, so a test can answer without a network."""

    def json(self, url: str) -> Any: ...

    def read(self, url: str) -> BinaryIO: ...


@dataclass(frozen=True, slots=True)
class SourceModel:
    """One authored pin: which artifact, at which commit, and what it is."""

    model: str
    repo: str
    revision: str
    role: str
    variant: str
    paths: tuple[str, ...]


class HttpFetcher:
    """The default fetcher: the public Hugging Face API and file URLs."""

    def json(self, url: str) -> Any:
        with urlopen(url, timeout=TIMEOUT_S) as response:
            return json.loads(response.read())

    def read(self, url: str) -> BinaryIO:
        return urlopen(url, timeout=TIMEOUT_S)


def load_source(path: Path | None = None) -> tuple[SourceModel, ...]:
    """Read `models.toml` and validate it without touching the network."""
    project = Path(path) if path is not None else Path(SOURCE_FILENAME)
    try:
        data = tomllib.loads(project.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ModelError(f"cannot read {project}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ModelError(f"{project} is not valid TOML: {exc}") from exc

    unknown = sorted(set(data) - {"models", "detectors"})
    if unknown:
        raise ModelError(f"{project}: unknown table {', '.join(unknown)}")

    authored = data.get("models", {})
    if not isinstance(authored, dict) or not authored:
        raise ModelError(f"{project} has no [models] entries")
    detectors = data.get("detectors", {})
    if not isinstance(detectors, dict) or not detectors:
        raise ModelError(f"{project} has no [detectors] entries")

    models: list[SourceModel] = []
    for model, entry in sorted(authored.items()):
        models.append(_source_model(project, model, entry))

    known = {model.model: model for model in models}
    for variant, model in sorted(detectors.items()):
        if variant not in ("mobile", "server"):
            raise ModelError(f"{project}: detectors.{variant} is not a variant")
        if model not in known:
            raise ModelError(f"{project}: detectors.{variant} names unknown model {model!r}")
        if known[model].role != "det":
            raise ModelError(f"{project}: detector {model!r} has role {known[model].role!r}")
        if known[model].variant != variant:
            raise ModelError(
                f"{project}: detector {model!r} is a {known[model].variant} build, not {variant}"
            )
    return tuple(models)


def _source_model(project: Path, model: str, entry: object) -> SourceModel:
    if not MODEL_ID.match(model):
        raise ModelError(f"{project}: {model!r} is not a model id")
    if not isinstance(entry, dict):
        raise ModelError(f"{project}: {model} is not a table")
    unknown = sorted(set(entry) - {"repo", "role", "variant", "paths"})
    if unknown:
        raise ModelError(f"{project}: {model} has unknown key {', '.join(unknown)}")
    pin = entry.get("repo")
    if not isinstance(pin, str):
        raise ModelError(f"{project}: {model}.repo must be 'owner/repo@revision'")
    matched = PIN.match(pin)
    if matched is None:
        raise ModelError(f"{project}: {model}.repo {pin!r} is not 'owner/repo@revision'")
    repo, revision = matched.group("repo"), matched.group("revision")

    role = entry.get("role")
    if role not in MODEL_ROLES:
        raise ModelError(f"{project}: {model}.role must be one of {MODEL_ROLES}")
    variant = entry.get("variant") or _variant_of(repo)
    if variant not in ("mobile", "server"):
        raise ModelError(
            f"{project}: {model} has no variant in its repo name; add variant = 'mobile' "
            "or 'server'"
        )
    if _variant_of(repo) not in (None, variant):
        raise ModelError(f"{project}: {model}.variant {variant} contradicts its repo name")

    raw_paths = entry.get("paths", DEFAULT_PATHS[role])
    if isinstance(raw_paths, str) or not isinstance(raw_paths, (list, tuple)):
        raise ModelError(f"{project}: {model}.paths must be a list of file paths")
    paths = tuple(str(item) for item in raw_paths)
    if not paths or len(set(paths)) != len(paths):
        raise ModelError(f"{project}: {model}.paths is empty or repeats a file")
    return SourceModel(
        model=model, repo=repo, revision=revision, role=role, variant=variant, paths=paths
    )


def _variant_of(repo: str) -> str | None:
    for marker, variant in VARIANTS_IN_REPO:
        if marker in repo.lower():
            return variant
    return None


def resolve(model: SourceModel, fetcher: Fetcher) -> tuple[ModelSpec, ...]:
    """Resolve one pin into a lock row per file, verifying the remote metadata agrees."""
    api = f"https://huggingface.co/api/models/{model.repo}"
    info = fetcher.json(f"{api}/revision/{model.revision}")
    if not isinstance(info, dict) or not isinstance(info.get("sha"), str):
        raise ModelError(f"{model.repo}@{model.revision} did not resolve to a commit")
    revision = info["sha"]
    if not COMMIT.match(revision):
        raise ModelError(f"{model.repo}@{model.revision} resolved to {revision!r}")
    if not revision.startswith(model.revision.lower()):
        raise ModelError(
            f"{model.repo}@{model.revision} resolved to {revision}, which it is not a prefix of"
        )

    tree = fetcher.json(f"{api}/tree/{revision}")
    if not isinstance(tree, list):
        raise ModelError(f"{model.repo}@{revision} has no file listing")
    entries = {
        str(item.get("path")): item
        for item in tree
        if isinstance(item, dict) and item.get("path") is not None
    }

    specs: list[ModelSpec] = []
    for path in model.paths:
        role = _file_role(model, path)
        url = f"https://huggingface.co/{model.repo}/resolve/{revision}/{path}"
        entry = entries.get(path)
        if entry is None:
            raise ModelError(f"{model.repo}@{revision} has no {path!r}")
        lfs = entry.get("lfs")
        if isinstance(lfs, dict) and lfs.get("oid") and lfs.get("size") is not None:
            sha256, size = str(lfs["oid"]), int(lfs["size"])
        else:
            sha256, size = _hash_download(fetcher, url)
        if not SHA256.match(sha256):
            raise ModelError(f"{url} has no sha256 the resolver can trust")
        specs.append(
            ModelSpec(
                sha256=sha256,
                size=size,
                filename=f"{model.model}{Path(path).suffix}",
                url=url,
                model=model.model,
                variant=model.variant,
                role=role,
                revision=revision,
            )
        )
    return tuple(specs)


def _file_role(model: SourceModel, path: str) -> str:
    suffix = Path(path).suffix.lower()
    kind = FILE_ROLES.get(suffix)
    if kind is None:
        raise ModelError(f"{model.model}: {path!r} is not an .onnx, .yml or .yaml file")
    if kind == "rec-config" and model.role != "rec":
        raise ModelError(f"{model.model}: a {model.role} model has no recogniser config")
    return model.role if kind == "onnx" else kind


def _hash_download(fetcher: Fetcher, url: str) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with fetcher.read(url) as response:
        for chunk in iter(lambda: response.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def build_lock(
    models: Sequence[SourceModel],
    *,
    fetcher: Fetcher | None = None,
    progress: dict[str, str] | None = None,
) -> tuple[ModelSpec, ...]:
    """Resolve every pin, in a stable order, with progress reported by model id."""
    resolved = fetcher if fetcher is not None else HttpFetcher()
    rows: list[ModelSpec] = []
    for model in sorted(models, key=lambda item: item.model):
        if progress is not None:
            progress[model.model] = f"{model.repo}@{model.revision}"
        rows.extend(resolve(model, resolved))
    return tuple(sorted(rows, key=lambda row: (row.model, row.role, row.filename)))


def lock_text(rows: Sequence[ModelSpec]) -> str:
    """Render the lock deterministically, so `--check` is a byte comparison."""
    lines = [
        "# Generated by `subsmith-cli models install` from models.toml. Do not edit by hand:",
        "# edit the pin in models.toml and run the command. The app reads this file (OS10.7),",
        "# and every byte is verified against it before a model is used.",
        "",
    ]
    for row in rows:
        lines.extend(
            [
                "[[file]]",
                f'model = "{row.model}"',
                f'variant = "{row.variant}"',
                f'role = "{row.role}"',
                f'filename = "{row.filename}"',
                f'revision = "{row.revision}"',
                f'sha256 = "{row.sha256}"',
                f"size = {row.size}",
                f'url = "{row.url}"',
                "",
            ]
        )
    return "\n".join(lines)


def write_lock(path: Path, rows: Sequence[ModelSpec]) -> Path:
    """Write the lock atomically, so an interrupted run leaves the previous one intact."""
    target = Path(path)
    partial = target.with_name(target.name + ".part")
    try:
        partial.write_text(lock_text(rows), encoding="utf-8")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def check_lock(path: Path, rows: Sequence[ModelSpec]) -> None:
    """Refuse a lock file that is not exactly what the pins resolve to."""
    expected = lock_text(rows)
    try:
        found = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ModelError(f"cannot read {path}: {exc}") from exc
    if found != expected:
        raise ModelError(f"{path} is stale; run `subsmith-cli models lock`")


def detector_ids(path: Path | None = None) -> tuple[str, ...]:
    """The model ids `[detectors]` names, so a caller can check every pin is used."""
    source = Path(path) if path is not None else Path(SOURCE_FILENAME)
    data = tomllib.loads(source.read_text(encoding="utf-8"))
    return tuple(sorted(str(value) for value in data.get("detectors", {}).values()))


def referenced_models(profiles: Mapping[str, Sequence[str]], detectors: Sequence[str]) -> set[str]:
    """Every model the app can name: the detectors plus every profile's recognisers."""
    named = set(detectors)
    for models in profiles.values():
        named.update(models)
    return named
