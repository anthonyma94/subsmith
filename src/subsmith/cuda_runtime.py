"""The CUDA 12 runtime a GPU run provisions, verifies, extracts and preloads.

CTranslate2's Linux and Windows wheels are built with CUDA support but carry neither
cuBLAS nor cuDNN: the library opens them at run time, so a machine whose NVIDIA driver is
present but whose CUDA libraries are absent reports zero devices. A run that selects the
GPU therefore fetches the two pinned NVIDIA wheels from PyPI on first use, verifies them
against `cuda.lock`, unpacks only their shared libraries under
`<data>/runtime/cuda12/<platform>`, and preloads them with RTLD_GLOBAL before CTranslate2
loads a model. `device = "cpu"` never downloads, a machine whose libraries are already
installed skips the fetch, and no CUDA library is bundled in the distribution.
"""

import ctypes
import hashlib
import os
import platform
import re
import shutil
import sys
import tomllib
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from typing import Any, BinaryIO, cast
from urllib.request import urlopen

from subsmith.models import ModelError
from subsmith.paths import AppPaths

CUDA_LOCK_FILENAME = "cuda.lock"
PLATFORMS: tuple[str, ...] = ("linux-x86_64", "windows-x86_64")
WHEEL_PACKAGES: tuple[str, ...] = ("nvidia-cublas-cu12", "nvidia-cudnn-cu12")
CHUNK_BYTES = 1024 * 1024
DOWNLOAD_TIMEOUT_S = 60

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_PACKAGE = re.compile(r"^[a-z][a-z0-9.-]*$")
_LINUX_LIBRARY = re.compile(r"^lib[^\s/]+\.so(\.[0-9]+)*$")

_REQUIRED_LIBRARIES: dict[str, dict[str, tuple[str, ...]]] = {
    "linux-x86_64": {
        "nvidia-cublas-cu12": ("libcublas.so.12", "libcublasLt.so.12"),
        "nvidia-cudnn-cu12": (
            "libcudnn.so.9",
            "libcudnn_ops.so.9",
            "libcudnn_cnn.so.9",
            "libcudnn_adv.so.9",
            "libcudnn_graph.so.9",
            "libcudnn_heuristic.so.9",
            "libcudnn_engines_runtime_compiled.so.9",
            "libcudnn_engines_precompiled.so.9",
            "libcudnn_engines_tensor_ir.so.9",
            "libcudnn_ext.so.9",
        ),
    },
    "windows-x86_64": {
        "nvidia-cublas-cu12": ("cublas64_12.dll", "cublasLt64_12.dll"),
        "nvidia-cudnn-cu12": (
            "cudnn64_9.dll",
            "cudnn_ops64_9.dll",
            "cudnn_cnn64_9.dll",
            "cudnn_adv64_9.dll",
            "cudnn_graph64_9.dll",
            "cudnn_heuristic64_9.dll",
            "cudnn_engines_runtime_compiled64_9.dll",
            "cudnn_engines_precompiled64_9.dll",
            "cudnn_engines_tensor_ir64_9.dll",
            "cudnn_ext64_9.dll",
        ),
    },
}

_MEMBER_DIRECTORIES: dict[str, dict[str, str]] = {
    "linux-x86_64": {
        "nvidia-cublas-cu12": "nvidia/cublas/lib",
        "nvidia-cudnn-cu12": "nvidia/cudnn/lib",
    },
    "windows-x86_64": {
        "nvidia-cublas-cu12": "nvidia/cublas/bin",
        "nvidia-cudnn-cu12": "nvidia/cudnn/bin",
    },
}

LOCK_FIELDS = frozenset({"package", "platform", "filename", "sha256", "size", "url"})
Progress = Callable[[str, int, int], None]
Opener = Callable[[str], BinaryIO]
Loader = Callable[[Path], Any]


class CudaError(ModelError):
    """The pinned CUDA runtime cannot be read, fetched, verified, extracted or loaded."""


@dataclass(frozen=True, slots=True)
class CudaWheel:
    """One pinned CUDA runtime wheel: its bytes, its package and where it comes from."""

    package: str
    platform: str
    filename: str
    sha256: str
    size: int
    url: str

    def matches(self, path: Path) -> bool:
        """True when the file at `path` is exactly the bytes this row pins."""
        if not path.is_file() or path.stat().st_size != self.size:
            return False
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
                digest.update(chunk)
        return digest.hexdigest() == self.sha256


@dataclass(frozen=True, slots=True)
class CudaInstallation:
    """The wheels and libraries a platform's runtime directory holds, and what was written."""

    platform: str
    directory: Path
    wheels: tuple[CudaWheel, ...]
    installed_wheels: tuple[str, ...] = ()
    installed_libraries: tuple[str, ...] = ()

    def lines(self) -> tuple[str, ...]:
        """The report a CLI prints: one line per wheel and library, then the verification."""
        written_wheels = set(self.installed_wheels)
        written_libraries = set(self.installed_libraries)
        report: list[str] = []
        for wheel in self.wheels:
            state = "installed" if wheel.filename in written_wheels else "cached"
            report.append(f"{state} {wheel.filename} ({wheel.size} bytes, sha256 verified)")
        required = platform_libraries(self.platform)
        names = list(required)
        names.extend(name for name in self.installed_libraries if name not in set(required))
        for name in names:
            size = _file_size(self.directory / name)
            state = "installed" if name in written_libraries else "cached"
            report.append(f"{state} {name} ({size} bytes)")
        total = sum(wheel.size for wheel in self.wheels)
        report.append(
            f"verified {len(self.wheels)} CUDA runtime wheels ({total} bytes) in {self.directory}"
        )
        return tuple(report)


@dataclass(frozen=True, slots=True)
class CudaProvision:
    """What a GPU-selected run did to make the CUDA libraries available and loaded."""

    platform: str
    directory: Path
    provided: bool
    libraries: tuple[str, ...]
    installation: CudaInstallation | None = None


def platform_key(machine: str | None = None, system: str | None = None) -> str:
    """The pinned platform name for this machine, refusing a platform with no pins."""
    machine_name = platform.machine() if machine is None else machine
    system_name = sys.platform if system is None else system
    if machine_name.lower() not in ("x86_64", "amd64"):
        raise CudaError(
            f"no pinned CUDA runtime for {system_name}/{machine_name}; it needs "
            f"{_declared_library('linux-x86_64', 'nvidia-cublas-cu12')} and cuDNN 9"
        )
    if system_name.startswith("linux"):
        return "linux-x86_64"
    if system_name in ("win32", "cygwin"):
        return "windows-x86_64"
    raise CudaError(
        f"no pinned CUDA runtime for {system_name}/{machine_name}; it needs "
        f"{_declared_library('linux-x86_64', 'nvidia-cublas-cu12')} and cuDNN 9"
    )


def cuda_lock_path() -> Path:
    """The lock this process reads: the packaged copy when installed, else the checkout."""
    packaged = Path(__file__).with_name(CUDA_LOCK_FILENAME)
    if packaged.is_file():
        return packaged
    checkout = Path(__file__).resolve().parents[2] / CUDA_LOCK_FILENAME
    if checkout.is_file():
        return checkout
    raise CudaError(
        f"no CUDA lock at {packaged} or {checkout}; run `subsmith-cli models install --cuda`"
    )


def load_cuda_lock(path: Path | None = None) -> tuple[CudaWheel, ...]:
    """Parse and cross-check the CUDA wheel lock. A malformed table is refused, not skipped."""
    lock = Path(path) if path is not None else cuda_lock_path()
    try:
        data = tomllib.loads(lock.read_text(encoding="utf-8"))
    except OSError as exc:
        raise CudaError(f"cannot read the CUDA lock at {lock}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise CudaError(f"{lock} is not valid TOML: {exc}") from exc

    unknown_tables = sorted(set(data) - {"wheel"})
    if unknown_tables:
        raise CudaError(f"{lock}: unknown table {', '.join(unknown_tables)}")
    rows = data.get("wheel")
    if not isinstance(rows, list) or not rows:
        raise CudaError(f"{lock} pins no CUDA wheels")

    wheels: list[CudaWheel] = []
    seen: set[tuple[str, str]] = set()
    for number, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise CudaError(f"{lock}: wheel {number} is not a table")
        unknown = sorted(set(row) - LOCK_FIELDS)
        if unknown:
            raise CudaError(f"{lock}:{number} has unknown field(s): {', '.join(unknown)}")
        try:
            package = row["package"]
            platform_name = row["platform"]
            filename = row["filename"]
            sha256 = row["sha256"]
            size = row["size"]
            url = row["url"]
        except KeyError as exc:
            raise CudaError(f"{lock}:{number} is missing {exc.args[0]!r}") from exc
        where = f"{lock}:{number}"
        for name, value in (
            ("package", package),
            ("platform", platform_name),
            ("filename", filename),
            ("sha256", sha256),
            ("url", url),
        ):
            if not isinstance(value, str):
                raise CudaError(f"{where} {name} must be a string")
        if not isinstance(size, int) or isinstance(size, bool):
            raise CudaError(f"{where} size must be an integer")
        if not _PACKAGE.match(package) or package not in WHEEL_PACKAGES:
            raise CudaError(f"{where} package {package!r} is not one of {WHEEL_PACKAGES}")
        if platform_name not in PLATFORMS:
            raise CudaError(f"{where} platform {platform_name!r} is not one of {PLATFORMS}")
        if not _SHA256.match(sha256):
            raise CudaError(f"{where} sha256 {sha256!r} is not 64 lowercase hex")
        if size <= 0:
            raise CudaError(f"{where} size {size} is not positive")
        if (
            not filename
            or "/" in filename
            or "\\" in filename
            or filename.startswith(".")
            or not filename.endswith(".whl")
        ):
            raise CudaError(f"{where} filename {filename!r} is not a bare wheel name")
        if not (url.startswith("https://") or url.startswith("file://")):
            raise CudaError(f"{where} url {url!r} is not https or file")
        key = (platform_name, package)
        if key in seen:
            raise CudaError(f"{where} repeats the {platform_name} {package} pin")
        seen.add(key)
        wheels.append(
            CudaWheel(
                package=package,
                platform=platform_name,
                filename=filename,
                sha256=sha256,
                size=size,
                url=url,
            )
        )
    return tuple(wheels)


def wheels_for_platform(rows: Sequence[CudaWheel], platform_name: str) -> tuple[CudaWheel, ...]:
    """The pinned cuBLAS and cuDNN wheels for one platform, in fixed package order."""
    if platform_name not in PLATFORMS:
        raise CudaError(f"no CUDA runtime is pinned for platform {platform_name!r}")
    selected = {wheel.package: wheel for wheel in rows if wheel.platform == platform_name}
    missing = [package for package in WHEEL_PACKAGES if package not in selected]
    if missing:
        raise CudaError(f"{platform_name} has no pinned CUDA wheel for {', '.join(missing)}")
    return tuple(selected[package] for package in WHEEL_PACKAGES)


def platform_libraries(platform_name: str, package: str | None = None) -> tuple[str, ...]:
    """The required shared libraries of one platform, one package's or all in preload order."""
    if platform_name not in PLATFORMS:
        raise CudaError(f"no CUDA runtime is pinned for platform {platform_name!r}")
    by_package = _REQUIRED_LIBRARIES[platform_name]
    if package is None:
        return tuple(name for package_id in WHEEL_PACKAGES for name in by_package[package_id])
    if package not in by_package:
        raise CudaError(f"{platform_name} has no pinned CUDA wheel for {package!r}")
    return by_package[package]


def runtime_directory(data: Path, platform_name: str) -> Path:
    """Where one platform's CUDA 12 runtime lives under the app's data root."""
    return Path(data) / "runtime" / "cuda12" / platform_name


def libraries_present(directory: Path, platform_name: str) -> bool:
    """True when every required shared library of this platform is in `directory`."""
    base = Path(directory)
    return all(_present(base / name) for name in platform_libraries(platform_name))


def nvidia_card_present() -> bool:
    """Whether this machine has an NVIDIA card, apart from what CTranslate2 can use.

    A failed driver load or a card without usable CUDA libraries still reports the card
    here, so a run can tell "no card" from "a broken driver" from "missing libraries".
    """
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libcuda.so.1")
        except OSError:
            pass
        else:
            return True
        return any(Path("/dev").glob("nvidia[0-9]*"))
    if sys.platform in ("win32", "cygwin"):
        try:
            _win_dll("nvcuda.dll")
        except OSError:
            return False
        return True
    return False


def install_cuda_runtime(
    data: Path,
    *,
    platform_name: str | None = None,
    lock: Path | None = None,
    opener: Opener | None = None,
    progress: Progress | None = None,
    force: bool = False,
) -> CudaInstallation:
    """Verify or download the pinned wheels, then extract their libraries for this platform.

    A wheel already present with the pinned size and sha256 is not downloaded again; one
    of the right size with wrong bytes is refused unless `force` is set, because it can
    never be the pinned wheel. Extraction happens only when a required library is missing
    or `force` is set, and leaves nothing behind when a wheel is not what the lock pins.
    """
    resolved_platform = platform_key() if platform_name is None else platform_name
    if resolved_platform not in PLATFORMS:
        raise CudaError(
            f"no pinned CUDA runtime for platform {resolved_platform!r}; it needs "
            f"{_declared_library('linux-x86_64', 'nvidia-cublas-cu12')} and cuDNN 9"
        )
    directory = runtime_directory(data, resolved_platform)
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise CudaError(f"cannot create the CUDA runtime directory {directory}: {exc}") from exc

    wheels = wheels_for_platform(load_cuda_lock(lock), resolved_platform)
    installed_wheels: list[str] = []
    for wheel in wheels:
        destination = directory / wheel.filename
        label = _declared_library(resolved_platform, wheel.package)
        if wheel.matches(destination) and not force:
            continue
        if destination.is_file() and not force and destination.stat().st_size == wheel.size:
            raise CudaError(
                f"{label}: {destination} does not match the pinned {wheel.filename}: "
                f"expected {wheel.sha256} ({wheel.size} bytes); delete it or pass --force"
            )
        _download_wheel(wheel, directory, opener=opener, progress=progress)
        installed_wheels.append(wheel.filename)
    installed_libraries = _extract_libraries(wheels, directory, resolved_platform, force=force)
    return CudaInstallation(
        platform=resolved_platform,
        directory=directory,
        wheels=wheels,
        installed_wheels=tuple(installed_wheels),
        installed_libraries=installed_libraries,
    )


def system_libraries_present(platform_name: str) -> bool:
    """True when every required library already loads by name from the system search path."""
    if platform_name not in PLATFORMS:
        return False
    try:
        for name in platform_libraries(platform_name):
            if platform_name == "windows-x86_64":
                _win_dll(name)
            else:
                ctypes.CDLL(name, mode=getattr(ctypes, "RTLD_GLOBAL", 0))
    except OSError:
        return False
    return True


def preload_runtime(
    directory: Path,
    platform_name: str,
    *,
    loader: Loader | None = None,
) -> tuple[Path, ...]:
    """Load every required library from `directory` with global symbol visibility.

    CTranslate2 opens cuBLAS and cuDNN by soname when it loads a model; loading the
    absolute paths first, dependencies in order and RTLD_GLOBAL on Linux, makes those
    sonames resolve to the verified files under the data root.
    """
    if platform_name not in PLATFORMS:
        raise CudaError(f"no CUDA runtime is pinned for platform {platform_name!r}")
    base = Path(directory).resolve()
    if platform_name == "windows-x86_64" and loader is None:
        add_dll_directory = getattr(os, "add_dll_directory", None)
        if add_dll_directory is not None:
            add_dll_directory(str(base))
    load = loader if loader is not None else (lambda path: _load_library(path, platform_name))
    loaded: list[Path] = []
    for name in platform_libraries(platform_name):
        path = base / name
        if not _present(path):
            raise CudaError(f"cannot load {name}: it is missing from {base}")
        try:
            load(path)
        except OSError as exc:
            raise CudaError(f"cannot load {name} from {base}: {exc}") from exc
        loaded.append(path)
    return tuple(loaded)


def prepare_cuda_runtime(
    requested: str,
    paths: AppPaths,
    *,
    card_present: Callable[[], bool] | None = None,
    system_present: Callable[[], bool] | None = None,
    platform_name: str | None = None,
    lock: Path | None = None,
    opener: Opener | None = None,
    progress: Progress | None = None,
    loader: Loader | None = None,
) -> CudaProvision | None:
    """Provisions and preloads the CUDA runtime according to the device rule.

    Returns None when the device rule selects no GPU work: `cpu` never touches the disk or
    the network, and `auto` with no NVIDIA card leaves CTranslate2 to report zero devices.
    `cuda` requests the GPU path explicitly, so it provisions even when card detection
    cannot see one. An already installed runtime directory or system libraries skip the
    download; anything else downloads, verifies, extracts and preloads before returning.
    """
    if requested == "cpu":
        return None
    if requested not in ("auto", "cuda"):
        raise CudaError(f"device must be one of auto, cpu, cuda, got {requested!r}")
    if requested == "auto":
        present = nvidia_card_present() if card_present is None else card_present()
        if not present:
            return None

    resolved_platform = platform_key() if platform_name is None else platform_name
    if resolved_platform not in PLATFORMS:
        raise CudaError(
            f"no pinned CUDA runtime for platform {resolved_platform!r}; it needs "
            f"{_declared_library('linux-x86_64', 'nvidia-cublas-cu12')} and cuDNN 9"
        )
    directory = runtime_directory(paths.data, resolved_platform)
    if libraries_present(directory, resolved_platform):
        loaded = preload_runtime(directory, resolved_platform, loader=loader)
        return CudaProvision(
            platform=resolved_platform,
            directory=directory,
            provided=False,
            libraries=tuple(path.name for path in loaded),
        )

    available = (
        system_libraries_present(resolved_platform) if system_present is None else system_present()
    )
    if available:
        return CudaProvision(
            platform=resolved_platform,
            directory=directory,
            provided=False,
            libraries=platform_libraries(resolved_platform),
        )

    installation = install_cuda_runtime(
        paths.data,
        platform_name=resolved_platform,
        lock=lock,
        opener=opener,
        progress=progress,
    )
    loaded = preload_runtime(directory, resolved_platform, loader=loader)
    return CudaProvision(
        platform=resolved_platform,
        directory=directory,
        provided=True,
        libraries=tuple(path.name for path in loaded),
        installation=installation,
    )


def _win_dll(name: str) -> Any:
    """ctypes.WinDLL exists only on Windows; the stubs hide it on other platforms."""
    loader: Any = cast(Any, ctypes).WinDLL
    return loader(name)


def _declared_library(platform_name: str, package: str) -> str:
    return platform_libraries(platform_name, package)[0]


def _present(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _download_wheel(
    wheel: CudaWheel,
    directory: Path,
    *,
    opener: Opener | None,
    progress: Progress | None,
) -> None:
    open_url = opener if opener is not None else _open_url
    label = _declared_library(wheel.platform, wheel.package)
    partial = directory / f".{wheel.filename}.part"
    digest = hashlib.sha256()
    written = 0
    try:
        with open_url(wheel.url) as response, partial.open("wb") as handle:
            for chunk in iter(lambda: response.read(CHUNK_BYTES), b""):
                handle.write(chunk)
                digest.update(chunk)
                written += len(chunk)
                if progress is not None:
                    progress(wheel.filename, written, wheel.size)
        if written != wheel.size or digest.hexdigest() != wheel.sha256:
            raise CudaError(
                f"{label}: {wheel.url} is not the pinned {wheel.filename}: expected "
                f"{wheel.sha256} ({wheel.size} bytes), "
                f"got {digest.hexdigest()} ({written} bytes)"
            )
        os.replace(partial, directory / wheel.filename)
    except (OSError, HTTPException) as exc:
        raise CudaError(f"cannot provide {label}: cannot download {wheel.url}: {exc}") from exc
    finally:
        partial.unlink(missing_ok=True)


def _open_url(url: str) -> BinaryIO:
    return urlopen(url, timeout=DOWNLOAD_TIMEOUT_S)


def _extract_libraries(
    wheels: Sequence[CudaWheel],
    directory: Path,
    platform_name: str,
    *,
    force: bool,
) -> tuple[str, ...]:
    required = platform_libraries(platform_name)
    if not force and all(_present(directory / name) for name in required):
        return ()
    partials: dict[str, Path] = {}
    extracted: list[str] = []
    try:
        for wheel in wheels:
            label = _declared_library(platform_name, wheel.package)
            try:
                archive = zipfile.ZipFile(directory / wheel.filename)
            except (OSError, zipfile.BadZipFile) as exc:
                raise CudaError(f"cannot read {label} from {wheel.filename}: {exc}") from exc
            with archive:
                for member in archive.infolist():
                    if member.is_dir():
                        continue
                    name = _shared_library_name(platform_name, wheel.package, member.filename)
                    if name is None:
                        continue
                    if name in partials:
                        raise CudaError(f"{wheel.filename} carries {name} more than once")
                    partial = directory / f".{name}.part"
                    with archive.open(member) as source, partial.open("wb") as sink:
                        shutil.copyfileobj(source, sink, CHUNK_BYTES)
                    partials[name] = partial
                    extracted.append(name)
        absent = tuple(name for name in required if name not in partials)
        if absent:
            raise CudaError(
                f"the pinned CUDA wheels for {platform_name} do not carry {', '.join(absent)}"
            )
        for name, partial in partials.items():
            os.replace(partial, directory / name)
    except (OSError, zipfile.BadZipFile) as exc:
        raise CudaError(f"cannot extract CUDA libraries into {directory}: {exc}") from exc
    finally:
        for partial in partials.values():
            partial.unlink(missing_ok=True)
    return tuple(extracted)


def _shared_library_name(platform_name: str, package: str, member: str) -> str | None:
    prefix = _MEMBER_DIRECTORIES[platform_name][package] + "/"
    if not member.startswith(prefix):
        return None
    name = member[len(prefix) :]
    if not name or "/" in name or "\\" in name or name.startswith("."):
        return None
    if platform_name == "windows-x86_64":
        return name if name.lower().endswith(".dll") else None
    return name if _LINUX_LIBRARY.match(name) else None


def _load_library(path: Path, platform_name: str) -> Any:
    if platform_name == "windows-x86_64":
        return _win_dll(str(path))
    return ctypes.CDLL(str(path), mode=getattr(ctypes, "RTLD_GLOBAL", 0))


__all__ = [
    "CHUNK_BYTES",
    "CUDA_LOCK_FILENAME",
    "PLATFORMS",
    "WHEEL_PACKAGES",
    "CudaError",
    "CudaInstallation",
    "CudaProvision",
    "CudaWheel",
    "Loader",
    "Opener",
    "Progress",
    "cuda_lock_path",
    "install_cuda_runtime",
    "libraries_present",
    "load_cuda_lock",
    "nvidia_card_present",
    "platform_key",
    "platform_libraries",
    "preload_runtime",
    "prepare_cuda_runtime",
    "runtime_directory",
    "system_libraries_present",
    "wheels_for_platform",
]
