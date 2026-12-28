"""The model catalogue: what the app downloads, verifies and reads from disk.

Both model families land under `AppPaths.models`: the on-screen recognisers here, and the
whisper weights in `models/hf`, which `configure_model_cache` points `HF_HOME` at. Nothing
is fetched by hand. A run that needs a model downloads it once, verifies every byte against
the generated lock and installs it atomically, and every later run serves it from disk.

The lock is package data beside this module, generated from `models.toml` by
`subsmith-cli models install`, and it is the only file the app reads. Each table
pins one file with its model, variant, role, filename, sha256, size, revision and URL.

`model` names a model rather than a language, `variant` is `mobile` or `server`, and a
language profile lists the recognisers it may use. Nothing here names a language: the
caller passes the list it was given, the machine decides `mobile` or `server`, and a model
the catalogue does not pin is refused by name rather than served another language's
weights.
"""

import hashlib
import os
import re
import threading
import time
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from typing import Any, BinaryIO
from urllib.request import urlopen

from subsmith.languages.profile import LanguagePair
from subsmith.paths import app_paths, configure_model_cache

LOCK_FILENAME = "models.lock"
SOURCE_FILENAME = "models.toml"
LOCK_PATH = Path(__file__).with_name(LOCK_FILENAME)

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
    """A model, a lock or a download cannot be trusted, and says why."""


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
    revision: str = ""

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


def lock_path() -> Path:
    """The lock this process reads.

    The packaged copy when installed, the repository root in a checkout, so one file author
    location serves both and the build maps it into the package.
    """
    packaged = Path(__file__).with_name(LOCK_FILENAME)
    if packaged.is_file():
        return packaged
    checkout = Path(__file__).resolve().parents[2] / LOCK_FILENAME
    if checkout.is_file():
        return checkout
    raise ModelError(
        f"no model lock at {packaged} or {checkout}; run `subsmith-cli models install`"
    )


def source_path() -> Path | None:
    """`models.toml` when this installation is a source checkout, else None.

    The same question `lock_path()` answers for the lock, and answered the same way: from
    the installed module, not the working directory. A wheel ships no source, so a stray
    `models.toml` in whatever directory a user happens to be in can never make the install
    regenerate one, and a maintainer editing the checkout's pins is found from any cwd.
    """
    checkout = Path(__file__).resolve().parents[2] / SOURCE_FILENAME
    return checkout if checkout.is_file() else None


LOCK_FIELDS = frozenset(
    {"model", "variant", "role", "filename", "sha256", "size", "url", "revision"}
)


def load_lock(path: Path | None = None) -> tuple[ModelSpec, ...]:
    """Parse and cross-check the generated lock. A malformed table is refused, not skipped."""
    lock = Path(path) if path is not None else lock_path()
    try:
        data = tomllib.loads(lock.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ModelError(f"cannot read the model lock at {lock}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ModelError(f"{lock} is not valid TOML: {exc}") from exc

    rows = data.get("file")
    if not isinstance(rows, list) or not rows:
        raise ModelError(f"{lock} pins no files")

    specs: list[ModelSpec] = []
    seen: dict[str, str] = {}
    for number, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ModelError(f"{lock}: file {number} is not a table")
        unknown = sorted(set(row) - LOCK_FIELDS)
        if unknown:
            raise ModelError(f"{lock}:{number} has unknown field(s): {', '.join(unknown)}")
        try:
            model = row["model"]
            variant = row["variant"]
            role = row["role"]
            filename = row["filename"]
            sha256 = row["sha256"]
            size = row["size"]
            url = row["url"]
            revision = row.get("revision", "")
        except KeyError as exc:
            raise ModelError(f"{lock}:{number} is missing {exc.args[0]!r}") from exc
        where = f"{lock}:{number}"
        for name, value in (
            ("model", model),
            ("variant", variant),
            ("role", role),
            ("filename", filename),
            ("sha256", sha256),
            ("url", url),
            ("revision", revision),
        ):
            if not isinstance(value, str):
                raise ModelError(f"{where} {name} must be a string")
        if not isinstance(size, int) or isinstance(size, bool):
            raise ModelError(f"{where} size must be an integer")
        if not _MODEL_ID.match(model):
            raise ModelError(f"{where} model {model!r} is not a lowercase id")
        if not _SHA256.match(sha256):
            raise ModelError(f"{where} sha256 {sha256!r} is not 64 lowercase hex")
        if size <= 0:
            raise ModelError(f"{where} size {size} is not positive")
        if not filename or "/" in filename or "\\" in filename or filename.startswith("."):
            raise ModelError(f"{where} filename {filename!r} is not a bare name")
        if filename in seen:
            raise ModelError(f"{where} installs {filename!r}, already pinned as {seen[filename]!r}")
        if not (url.startswith("https://") or url.startswith("file://")):
            raise ModelError(f"{where} url {url!r} is not https or file")
        if variant not in VARIANTS:
            raise ModelError(f"{where} variant {variant!r} is not one of {VARIANTS}")
        if role not in ROLES:
            raise ModelError(f"{where} role {role!r} is not one of {ROLES}")
        seen[filename] = model
        specs.append(
            ModelSpec(
                sha256=sha256,
                size=size,
                filename=filename,
                url=url,
                model=model,
                variant=variant,
                role=role,
                revision=revision,
            )
        )

    _check_models(specs, lock)
    _check_pairs(specs, lock)
    return tuple(specs)


def _check_models(specs: Sequence[ModelSpec], lock: Path) -> None:
    """A model is either a detector or a recogniser, and a detector is one file."""
    for model in dict.fromkeys(spec.model for spec in specs):
        rows = [spec for spec in specs if spec.model == model]
        detectors = [spec for spec in rows if spec.role == "det"]
        if len(detectors) > 1:
            raise ModelError(
                f"{lock} pins {len(detectors)} detector files for {model}; a detector is one file"
            )
        if detectors and len(rows) > 1:
            raise ModelError(
                f"{lock} pins {model} as a detector and as something else; "
                "a model is one or the other"
            )


def _check_pairs(specs: Sequence[ModelSpec], lock: Path) -> None:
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
                f"{lock} pins {spec.filename} with {len(configs)} matching configs; "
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
            raise ModelError(f"{lock} pins {spec.filename} with no recogniser beside it")


def ocr_models(specs: Sequence[ModelSpec] | None = None) -> tuple[str, ...]:
    """Every recogniser the lock pins, in lock order."""
    catalogue = load_lock() if specs is None else specs
    return tuple(dict.fromkeys(spec.model for spec in catalogue if spec.role == "rec"))


def ocr_files(
    models: Sequence[str],
    directory: Path | None = None,
    *,
    server: bool = False,
    lock: Path | None = None,
) -> ModelFiles:
    """The installed files for the recognisers a language names.

    `models` is the profile's list, most preferred first. The machine decides the variant:
    with an accelerator the first recogniser that has a `server` build wins, otherwise the
    first `mobile` one. A language whose listed models have only mobile builds, which is
    Korean, runs mobile on every machine.
    """
    specs = load_lock(lock)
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
        # A model pinned in both variants contributes both rows; pick the one this machine
        # can run instead of trusting the file order (PR-005).
        candidates.append(_preferred(rows, wanted))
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
        raise ModelError("the model lock pins no detection model")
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
    """Download what is missing, verify every byte, and move it into place.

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
    lock: Path | None = None,
    opener: Opener | None = None,
    progress: Progress | None = None,
) -> ModelFiles:
    """The files for a language's recognisers, downloading what is missing.

    `server=None` asks this machine: an accelerator takes the server sized recogniser where
    the language has one, and a CPU only machine does not. A run never needs a fetch by
    hand; the only way this raises is a machine that cannot download, and then it names
    what is missing and the command that installs it.
    """
    advanced = prefer_server() if server is None else server
    files = ocr_files(models, directory, server=advanced, lock=lock)
    _install_missing(
        files,
        language=language,
        allow_download=allow_download,
        opener=opener,
        progress=progress,
    )
    return files


def _install_missing(
    files: ModelFiles,
    *,
    language: str,
    allow_download: bool,
    opener: Opener | None,
    progress: Progress | None,
) -> tuple[ModelSpec, ...]:
    """Install what `files` is missing or has damaged, and return the specs it replaced."""
    installed: list[ModelSpec] = []
    missing = files.missing()
    if missing and allow_download:
        install(missing, files.directory, opener=opener, progress=progress)
        installed.extend(missing)
        missing = files.missing()
    install_command = (
        f"subsmith-cli models install --lang {language} --server"
        if files.rec.variant == "server"
        else f"subsmith-cli models install --lang {language}"
    )
    if missing:
        names = ", ".join(spec.filename for spec in missing)
        raise ModelError(
            f"on-screen models for {language!r} are not installed in {files.directory}: "
            f"missing {names}; run `{install_command}` or allow the download"
        )
    # A file of the right size can still be wrong bytes, and the app owns this directory, so
    # verify and replace it rather than opening a damaged model (PR-003).
    damaged = tuple(
        spec for spec in files.specs if not spec.matches(files.directory / spec.filename)
    )
    if damaged and allow_download:
        install(damaged, files.directory, opener=opener, progress=progress, force=True)
        installed.extend(spec for spec in damaged if spec not in installed)
        damaged = tuple(
            spec for spec in files.specs if not spec.matches(files.directory / spec.filename)
        )
    if damaged:
        names = ", ".join(spec.filename for spec in damaged)
        raise ModelError(
            f"the pinned models in {files.directory} do not match the lock: {names}; "
            f"run `{install_command}` or allow the download"
        )
    return tuple(installed)


@dataclass(frozen=True, slots=True)
class ModelInstall:
    """The pinned files a language pair resolves to, and which of them this run wrote.

    `installed` is empty when every file was already in place, which is the normal state of
    a second run. `lines()` is the report the caller prints, one line per file, so what a
    run installed is stated rather than implied.
    """

    files: ModelFiles
    installed: tuple[ModelSpec, ...] = ()

    @property
    def variant(self) -> str:
        """The recogniser build this machine carries: `mobile` or `server`."""
        return self.files.rec.variant

    def lines(self) -> tuple[str, ...]:
        written = {spec.filename for spec in self.installed}
        return tuple(
            f"{'installed' if spec.filename in written else 'already installed'} {spec.filename}"
            for spec in self.files.specs
        )


def plan_for_pair(
    pair: LanguagePair,
    *,
    directory: Path | None = None,
    server: bool | None = None,
    lock: Path | None = None,
) -> ModelFiles:
    """The on-screen files a job for `pair` reads, resolved but not downloaded.

    The source language names the recognisers and the target names none, because
    translation reads no picture; the machine decides the variant, exactly as
    `ensure_ocr` does. Nothing here asks a user which file to get.
    """
    advanced = prefer_server() if server is None else server
    return ocr_files(pair.source.onscreen.recognisers, directory, server=advanced, lock=lock)


def resolve_for_pair(
    pair: LanguagePair,
    *,
    directory: Path | None = None,
    server: bool | None = None,
    allow_download: bool = True,
    lock: Path | None = None,
    opener: Opener | None = None,
    progress: Progress | None = None,
) -> ModelInstall:
    """Resolve a job's on-screen models from its pair and this machine, then install them.

    This is the whole provisioning rule the app runs before the stage that needs a model:
    the pair decides which files, the machine decides the variant, and the result says in
    words which files were written.
    """
    files = plan_for_pair(pair, directory=directory, server=server, lock=lock)
    installed = _install_missing(
        files,
        language=str(pair.source.tag),
        allow_download=allow_download,
        opener=opener,
        progress=progress,
    )
    return ModelInstall(files=files, installed=installed)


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
    lock: Path | None = None,
    verify: bool = False,
) -> tuple[FileStatus, ...]:
    """What this machine has for a language's recognisers, without downloading anything."""
    advanced = prefer_server() if server is None else server
    files = ocr_files(models, directory, server=advanced, lock=lock)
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


# The files CTranslate2 reads from a whisper repository. faster-whisper's own download
# fetches exactly these, so fetching them ourselves with a progress meter changes nothing
# about what lands on disk.
WHISPER_ALLOW_PATTERNS: tuple[str, ...] = (
    "config.json",
    "preprocessor_config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.*",
)

SnapshotDownload = Callable[..., str]


def whisper_repo(model: str) -> str:
    """The Hugging Face repository a whisper model name or id names, or ValueError."""
    if re.match(r".*/.*", model):
        return model
    from faster_whisper.utils import _MODELS

    repo_id = _MODELS.get(model)
    if repo_id is None:
        raise ValueError(f"invalid whisper model {model!r}")
    return str(repo_id)


WHISPER_PROGRESS_NAME = "whisper model"


def _is_transfer_desc(desc: str) -> bool:
    """Whether a Hub byte bar's description names the network-transfer counter."""
    return desc == "Downloading bytes" or desc.endswith(": downloading bytes")


def _progress_meter(progress: Progress | None) -> type:
    """A tqdm-class stand-in that reports one fetch's bytes written against its size.

    huggingface_hub passes a tqdm class into `snapshot_download`; a class that is not its
    own `tqdm` subclass is called directly, so this one receives `update` calls for the
    byte counters (`unit == "B"`) and reports `(name, done, total)` while rendering
    nothing. The outer `Fetching N files` counter is counted in files and is ignored.

    `snapshot_download` opens two byte bars over the same files: one for bytes received
    from the network ("Downloading bytes") and one for bytes written to disk
    ("Reconstructing ..."), and each adds every file's size to its own total. Summing the
    two bars would count each byte and each total twice, so the meter follows the bar that
    counts bytes written to disk: its bytes run against the combined file size once. A
    network bar only drives the meter when no written-byte bar exists, and
    `update_transfer` never advances the counter, because the Hub routes transfer bytes
    through the same bar in the Xet path and those bytes are already in the written count.

    The hub's snapshot aggregator and Xet reporter read `bar.format_dict` and call the
    `set_postfix_str` / `set_transfer_postfix_str` methods on those bars; the rate postfix
    helper derives a shared throughput from `format_dict["rate"]`, so the meter exposes
    that mapping. Without it the hub raised AttributeError on every progress update.
    """
    byte_meters: list[Any] = []
    lock = threading.Lock()

    class Meter:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.n = int(kwargs.get("initial") or 0)
            self.total = int(kwargs.get("total") or 0)
            self.unit = kwargs.get("unit")
            self.desc = str(kwargs.get("desc") or "")
            self.disable = True
            self._started = time.monotonic()
            self.transfer = self.unit == "B" and _is_transfer_desc(self.desc)
            if self.unit == "B":
                with lock:
                    byte_meters.append(self)

        @property
        def format_dict(self) -> dict[str, Any]:
            """The bar fields a tqdm bar exposes, which the hub's rate postfix reads."""
            elapsed = max(0.0, time.monotonic() - self._started)
            rate = self.n / elapsed if elapsed > 0 else None
            return {
                "n": self.n,
                "total": self.total,
                "elapsed": elapsed,
                "rate": rate,
                "unit": self.unit,
                "desc": self.desc,
            }

        def __enter__(self) -> Meter:
            return self

        def __exit__(self, *exc_info: object) -> None:
            return None

        def _report(self) -> None:
            if self.unit != "B" or progress is None:
                return
            with lock:
                written = [bar for bar in byte_meters if not bar.transfer]
                bars = written if written else byte_meters
                if self not in bars:
                    return
                total = sum(int(bar.total or 0) for bar in bars)
                done = sum(int(bar.n or 0) for bar in bars)
            if total > 0:
                progress(WHISPER_PROGRESS_NAME, min(done, total), total)

        def update(self, n: Any = 1) -> None:
            self.n += int(n or 0)
            self._report()

        def update_transfer(self, n: Any = 1) -> None:
            # Network bytes are not the written-byte count: the Xet reporter sends them
            # through the same bar that already counts bytes written, and transfer alone
            # overstates completion. The Hub adjusts the network bar with `update`.
            return None

        def close(self) -> None:
            return None

        def refresh(self) -> None:
            return None

        def set_description(self, desc: str | None = None, refresh: bool = True) -> None:
            self.desc = str(desc or self.desc)

        def set_description_str(self, desc: str = "", refresh: bool = True) -> None:
            self.set_description(desc, refresh)

        def set_postfix_str(self, postfix: str, refresh: bool = False) -> None:
            return None

        def set_transfer_postfix_str(self, postfix: str, refresh: bool = False) -> None:
            return None

    return Meter


def _snapshot_download(repo_id: str, **kwargs: Any) -> str:
    from huggingface_hub import snapshot_download

    return str(snapshot_download(repo_id, **kwargs))


def fetch_whisper(
    model: str,
    *,
    progress: Progress | None = None,
    snapshot: SnapshotDownload | None = None,
) -> Path:
    """Download the whisper model into `HF_HOME`, which is `models/hf`.

    With a `progress` callback the files are fetched through `snapshot_download` with a
    byte meter, so a first run can show bytes against the file's size; without one the
    library's own download is used unchanged. `snapshot` is the seam a test replaces so no
    test reaches the network.
    """
    from faster_whisper.utils import download_model

    configure_model_cache(app_paths())
    try:
        if progress is None and snapshot is None:
            return Path(download_model(model))
        repo_id = whisper_repo(model)
        download = snapshot if snapshot is not None else _snapshot_download
        location = download(
            repo_id,
            allow_patterns=list(WHISPER_ALLOW_PATTERNS),
            tqdm_class=_progress_meter(progress),
        )
        return Path(str(location))
    except (OSError, ValueError) as exc:
        raise ModelError(f"cannot download the whisper model {model!r}: {exc}") from exc


__all__ = [
    "ACCELERATOR_PROVIDERS",
    "LOCK_FILENAME",
    "LOCK_PATH",
    "ROLES",
    "VARIANTS",
    "WHISPER_ALLOW_PATTERNS",
    "WHISPER_PROGRESS_NAME",
    "FileStatus",
    "ModelError",
    "ModelFiles",
    "ModelInstall",
    "ModelSpec",
    "Opener",
    "Progress",
    "SnapshotDownload",
    "ensure_ocr",
    "fetch_whisper",
    "install",
    "load_lock",
    "lock_path",
    "ocr_files",
    "ocr_models",
    "ocr_status",
    "plan_for_pair",
    "prefer_server",
    "resolve_for_pair",
    "whisper_status",
]
