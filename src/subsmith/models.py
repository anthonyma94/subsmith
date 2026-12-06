"""The model catalogue: what the app downloads, verifies and reads from disk.

Both model families land under `AppPaths.models`: the on-screen recognisers here, and the
whisper weights in `models/hf`, which `configure_model_cache` points `HF_HOME` at. Nothing
is fetched by hand. A run that needs a model downloads it once, verifies every byte against
the pinned manifest and installs it atomically, and every later run serves it from disk.

The manifest is package data beside this module, so an installed wheel carries it even
though the repository holds no model file (OS10.7). Each line pins one file:

    sha256  size  filename  url  model  variant  role

`model` names a model rather than a language, `variant` is `mobile` or `server`, and a
language profile lists the recognisers it may use. Nothing here names a language: the
caller passes the list it was given, the machine decides `mobile` or `server`, and a model
the catalogue does not pin is refused by name rather than served another language's
weights.
"""

import hashlib
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from typing import BinaryIO
from urllib.request import urlopen

from subsmith.paths import app_paths, configure_model_cache

MANIFEST_FILENAME = "models.manifest"
MANIFEST_PATH = Path(__file__).with_name(MANIFEST_FILENAME)

ROLES: tuple[str, ...] = ("det", "rec", "rec-config")
VARIANTS: tuple[str, ...] = ("mobile", "server")

# The execution providers that mean this machine can carry the larger model. ONNX Runtime
# names them; the engine keeps its own CUDA and CPU constants for the provider decision.
ACCELERATOR_PROVIDERS: tuple[str, ...] = (
    "CUDAExecutionProvider",
    "CoreMLExecutionProvider",
    "DmlExecutionProvider",
    "TensorrtExecutionProvider",
)

CHUNK_BYTES = 1024 * 1024
DOWNLOAD_TIMEOUT_S = 60

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_MODEL_ID = re.compile(r"^[a-z][a-z0-9_]*$")
Progress = Callable[[str, int, int], None]
Opener = Callable[[str], BinaryIO]


class ModelError(Exception):
    """A model, a manifest or a download cannot be trusted, and says why."""


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """One pinned file: its bytes, its installed name and where it comes from."""

    sha256: str
    size: int
    filename: str
    url: str
    model: str
    variant: str
    role: str

    @property
    def stem(self) -> str:
        """The installed name without its extension, which a rec and its config share."""
        return Path(self.filename).stem

    def matches(self, path: Path) -> bool:
        """True when the file at `path` is exactly the bytes this line pins."""
        if not path.is_file() or path.stat().st_size != self.size:
            return False
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
                digest.update(chunk)
        return digest.hexdigest() == self.sha256


@dataclass(frozen=True, slots=True)
class ModelFiles:
    """The three installed files a local recogniser needs, resolved on this machine."""

    directory: Path
    det: ModelSpec
    rec: ModelSpec
    config: ModelSpec

    @property
    def det_path(self) -> Path:
        return self.directory / self.det.filename

    @property
    def rec_path(self) -> Path:
        return self.directory / self.rec.filename

    @property
    def config_path(self) -> Path:
        return self.directory / self.config.filename

    @property
    def paths(self) -> tuple[Path, Path, Path]:
        return (self.det_path, self.rec_path, self.config_path)

    @property
    def specs(self) -> tuple[ModelSpec, ModelSpec, ModelSpec]:
        return (self.det, self.rec, self.config)

    def missing(self) -> tuple[ModelSpec, ...]:
        """The pinned files that are absent or the wrong size, in det, rec, config order.

        A size that differs from the pin can never be the pinned file, so it is treated as
        missing and replaced without a flag. A right-size file still needs its hash checked.
        """
        return tuple(
            spec for spec in self.specs if not _size_matches(self.directory / spec.filename, spec)
        )


def _size_matches(path: Path, spec: ModelSpec) -> bool:
    return path.is_file() and path.stat().st_size == spec.size


def load_manifest(path: Path | None = None) -> tuple[ModelSpec, ...]:
    """Parse and cross-check the pinned catalogue. A malformed line is refused, not skipped."""
    manifest = Path(path) if path is not None else MANIFEST_PATH
    try:
        text = manifest.read_text(encoding="utf-8")
    except OSError as exc:
        raise ModelError(f"cannot read the model manifest at {manifest}: {exc}") from exc

    specs: list[ModelSpec] = []
    seen: dict[str, int] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 7:
            raise ModelError(
                f"{manifest}:{number} has {len(fields)} fields; a manifest line is "
                "sha256 size filename url model variant role"
            )
        sha256, raw_size, filename, url, model, variant, role = fields
        if not _SHA256.match(sha256):
            raise ModelError(f"{manifest}:{number} sha256 {sha256!r} is not 64 lowercase hex")
        try:
            size = int(raw_size)
        except ValueError as exc:
            raise ModelError(f"{manifest}:{number} size {raw_size!r} is not an integer") from exc
        if size <= 0:
            raise ModelError(f"{manifest}:{number} size {size} is not positive")
        if not filename or "/" in filename or "\\" in filename or filename.startswith("."):
            raise ModelError(f"{manifest}:{number} filename {filename!r} is not a bare name")
        if filename in seen:
            pinned_on = seen[filename]
            raise ModelError(
                f"{manifest}:{number} installs {filename!r}, already pinned on line {pinned_on}"
            )
        if not (url.startswith("https://") or url.startswith("file://")):
            raise ModelError(f"{manifest}:{number} url {url!r} is not https or file")
        if not _MODEL_ID.match(model):
            raise ModelError(f"{manifest}:{number} model {model!r} is not a lowercase id")
        if variant not in VARIANTS:
            raise ModelError(f"{manifest}:{number} variant {variant!r} is not one of {VARIANTS}")
        if role not in ROLES:
            raise ModelError(f"{manifest}:{number} role {role!r} is not one of {ROLES}")
        seen[filename] = number
        specs.append(
            ModelSpec(
                sha256=sha256,
                size=size,
                filename=filename,
                url=url,
                model=model,
                variant=variant,
                role=role,
            )
        )

    if not specs:
        raise ModelError(f"the model manifest at {manifest} pins no files")
    _check_models(specs, manifest)
    _check_pairs(specs, manifest)
    return tuple(specs)


def _check_models(specs: Sequence[ModelSpec], manifest: Path) -> None:
    """A model is either a detector or a recogniser, and a detector is one file."""
    for model in dict.fromkeys(spec.model for spec in specs):
        rows = [spec for spec in specs if spec.model == model]
        detectors = [spec for spec in rows if spec.role == "det"]
        if len(detectors) > 1:
            raise ModelError(
                f"{manifest} pins {len(detectors)} detector files for {model}; "
                "a detector is one file"
            )
        if detectors and len(rows) > 1:
            raise ModelError(
                f"{manifest} pins {model} as a detector and as something else; "
                "a model is one or the other"
            )


def _check_pairs(specs: Sequence[ModelSpec], manifest: Path) -> None:
    """Every recogniser has exactly one config with its model, variant and stem."""
    for spec in specs:
        if spec.role != "rec":
            continue
        configs = [
            other
            for other in specs
            if other.role == "rec-config"
            and other.stem == spec.stem
            and other.model == spec.model
            and other.variant == spec.variant
        ]
        if len(configs) != 1:
            raise ModelError(
                f"{manifest} pins {spec.filename} with {len(configs)} matching configs; "
                "a recogniser needs exactly one rec-config of the same stem"
            )
    for spec in specs:
        if spec.role == "rec-config" and not any(
            other.role == "rec"
            and other.stem == spec.stem
            and other.model == spec.model
            and other.variant == spec.variant
            for other in specs
        ):
            raise ModelError(f"{manifest} pins {spec.filename} with no recogniser beside it")


def ocr_models(specs: Sequence[ModelSpec] | None = None) -> tuple[str, ...]:
    """Every recogniser the catalogue pins, in manifest order."""
    catalogue = load_manifest() if specs is None else specs
    return tuple(dict.fromkeys(spec.model for spec in catalogue if spec.role == "rec"))


def ocr_files(
    models: Sequence[str],
    directory: Path | None = None,
    *,
    server: bool = False,
    manifest: Path | None = None,
) -> ModelFiles:
    """The installed files for the recognisers a language names (OS10.6, OS10.7).

    `models` is the profile's list, most preferred first. The machine decides the variant:
    with an accelerator the first recogniser that has a `server` build wins, otherwise the
    first `mobile` one. A language whose listed models have only mobile builds, which is
    Korean, runs mobile on every machine.
    """
    specs = load_manifest(manifest)
    target = Path(directory) if directory is not None else app_paths().models
    wanted = "server" if server else "mobile"
    wanted_models = tuple(dict.fromkeys(models))
    if not wanted_models:
        raise ModelError(
            "no on-screen recogniser is pinned for this language; "
            f"the catalogue carries {', '.join(ocr_models(specs))}"
        )

    candidates: list[ModelSpec] = []
    for model in wanted_models:
        rows = [spec for spec in specs if spec.model == model and spec.role == "rec"]
        if not rows:
            raise ModelError(
                f"the catalogue pins no recogniser named {model!r}; "
                f"it carries {', '.join(ocr_models(specs))}"
            )
        candidates.append(rows[0])
    rec = _preferred(candidates, wanted)
    config = next(
        spec
        for spec in specs
        if spec.role == "rec-config"
        and spec.stem == rec.stem
        and spec.model == rec.model
        and spec.variant == rec.variant
    )

    detectors = [spec for spec in specs if spec.role == "det"]
    if not detectors:
        raise ModelError("the model manifest pins no detection model")
    det = _preferred(detectors, wanted)
    return ModelFiles(directory=target, det=det, rec=rec, config=config)


def _preferred(candidates: Sequence[ModelSpec], wanted: str) -> ModelSpec:
    """The `wanted` variant when it exists, else the first candidate, which keeps order."""
    for spec in candidates:
        if spec.variant == wanted:
            return spec
    return candidates[0]


def prefer_server(available_providers: Sequence[str] | None = None) -> bool:
    """True when this machine lists an execution provider that can carry the larger model."""
    providers = (
        tuple(available_providers) if available_providers is not None else _runtime_providers()
    )
    return any(name in providers for name in ACCELERATOR_PROVIDERS)


def _runtime_providers() -> tuple[str, ...]:
    try:
        import onnxruntime as ort
    except ImportError:  # pragma: no cover - onnxruntime is a declared dependency
        return ()
    return tuple(ort.get_available_providers())


def install(
    specs: Sequence[ModelSpec],
    directory: Path,
    *,
    opener: Opener | None = None,
    progress: Progress | None = None,
    force: bool = False,
) -> tuple[Path, ...]:
    """Download what is missing, verify every byte, and move it into place (OS10.7).

    A file already installed and matching its pin downloads nothing. A file that is empty
    or the wrong size is replaced without a flag, because it can never be the pinned file.
    A right-size file whose bytes differ is refused unless `force` is set, and nothing is
    left behind on a refusal.
    """
    target = Path(directory)
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ModelError(f"cannot create the model directory {target}: {exc}") from exc
    written: list[Path] = []
    for spec in specs:
        destination = target / spec.filename
        if spec.matches(destination) and not force:
            continue
        if destination.is_file() and not force and _size_matches(destination, spec):
            raise ModelError(
                f"{destination} does not match the pinned {spec.filename}: "
                f"expected {spec.sha256} ({spec.size} bytes); delete it or pass --force"
            )
        _download(spec, target, opener=opener, progress=progress)
        written.append(destination)
    return tuple(written)


def _download(
    spec: ModelSpec,
    directory: Path,
    *,
    opener: Opener | None,
    progress: Progress | None,
) -> None:
    open_url = opener if opener is not None else _open_url
    partial = directory / f".{spec.filename}.part"
    digest = hashlib.sha256()
    written = 0
    try:
        with open_url(spec.url) as response, partial.open("wb") as handle:
            for chunk in iter(lambda: response.read(CHUNK_BYTES), b""):
                handle.write(chunk)
                digest.update(chunk)
                written += len(chunk)
                if progress is not None:
                    progress(spec.filename, written, spec.size)
        if written != spec.size or digest.hexdigest() != spec.sha256:
            raise ModelError(
                f"{spec.url} is not the pinned {spec.filename}: expected "
                f"{spec.sha256} ({spec.size} bytes), got {digest.hexdigest()} ({written} bytes)"
            )
        os.replace(partial, directory / spec.filename)
    except (OSError, HTTPException) as exc:
        raise ModelError(f"cannot download {spec.url}: {exc}") from exc
    finally:
        partial.unlink(missing_ok=True)


def _open_url(url: str) -> BinaryIO:
    return urlopen(url, timeout=DOWNLOAD_TIMEOUT_S)


def ensure_ocr(
    models: Sequence[str],
    *,
    language: str,
    directory: Path | None = None,
    server: bool | None = None,
    allow_download: bool = True,
    manifest: Path | None = None,
    opener: Opener | None = None,
    progress: Progress | None = None,
) -> ModelFiles:
    """The files for a language's recognisers, downloading what is missing (OS10.7).

    `server=None` asks this machine: an accelerator takes the server sized recogniser where
    the language has one, and a CPU only machine does not. A run never needs a fetch by
    hand; the only way this raises is a machine that cannot download, and then it names
    what is missing and the command that installs it.
    """
    advanced = prefer_server() if server is None else server
    files = ocr_files(models, directory, server=advanced, manifest=manifest)
    missing = files.missing()
    if missing and allow_download:
        install(missing, files.directory, opener=opener, progress=progress)
        missing = files.missing()
    if missing:
        names = ", ".join(spec.filename for spec in missing)
        raise ModelError(
            f"on-screen models for {language!r} are not installed in {files.directory}: "
            f"missing {names}; run `subsmith-cli models fetch --lang {language}` "
            "or allow the download"
        )
    return files


@dataclass(frozen=True, slots=True)
class FileStatus:
    """One pinned file: where it would live, whether it is there, and whether it is right."""

    filename: str
    path: Path
    size: int
    present: bool
    size_matches: bool
    verified: bool


def ocr_status(
    models: Sequence[str],
    *,
    directory: Path | None = None,
    server: bool | None = None,
    manifest: Path | None = None,
    verify: bool = False,
) -> tuple[FileStatus, ...]:
    """What this machine has for a language's recognisers, without downloading anything."""
    advanced = prefer_server() if server is None else server
    files = ocr_files(models, directory, server=advanced, manifest=manifest)
    statuses: list[FileStatus] = []
    for spec in files.specs:
        path = files.directory / spec.filename
        present = path.is_file()
        statuses.append(
            FileStatus(
                filename=spec.filename,
                path=path,
                size=spec.size,
                present=present,
                size_matches=present and path.stat().st_size == spec.size,
                verified=spec.matches(path) if verify else False,
            )
        )
    return tuple(statuses)


def whisper_status(model: str) -> Path | None:
    """The cached whisper model directory, or None when it is not on this machine yet."""
    from faster_whisper.utils import download_model

    try:
        return Path(download_model(model, local_files_only=True))
    except OSError, ValueError:
        return None


def fetch_whisper(model: str) -> Path:
    """Download the whisper model into `HF_HOME`, which is `models/hf` (OS10.7)."""
    from faster_whisper.utils import download_model

    configure_model_cache(app_paths())
    try:
        return Path(download_model(model))
    except (OSError, ValueError) as exc:
        raise ModelError(f"cannot download the whisper model {model!r}: {exc}") from exc


__all__ = [
    "ACCELERATOR_PROVIDERS",
    "MANIFEST_FILENAME",
    "MANIFEST_PATH",
    "ROLES",
    "VARIANTS",
    "FileStatus",
    "ModelError",
    "ModelFiles",
    "ModelSpec",
    "Opener",
    "Progress",
    "ensure_ocr",
    "fetch_whisper",
    "install",
    "load_manifest",
    "ocr_files",
    "ocr_models",
    "ocr_status",
    "prefer_server",
    "whisper_status",
]
