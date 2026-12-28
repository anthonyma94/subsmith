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
# The CUDA 12 wheels the ONNX Runtime CUDA provider needs beyond cuBLAS and cuDNN 9.
# They live in the same <data>/runtime/cuda12/<platform> directory and are fetched only
# by a GPU on-screen run.
OCR_LIBRARY_PACKAGES: tuple[str, ...] = (
    "nvidia-cuda-runtime-cu12",
    "nvidia-curand-cu12",
    "nvidia-cufft-cu12",
    "nvidia-cuda-nvrtc-cu12",
    "nvidia-nvjitlink-cu12",
)
ONNX_GPU_PACKAGE = "onnxruntime-gpu"
WHEEL_TABLE = "wheel"
OCR_WHEEL_TABLE = "ocr-wheel"
ONNX_RUNTIME_TABLE = "onnx-runtime"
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
        "nvidia-cuda-runtime-cu12": ("libcudart.so.12",),
        "nvidia-curand-cu12": ("libcurand.so.10",),
        "nvidia-cufft-cu12": ("libcufft.so.11",),
        "nvidia-cuda-nvrtc-cu12": ("libnvrtc.so.12",),
        "nvidia-nvjitlink-cu12": ("libnvJitLink.so.12",),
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
        "nvidia-cuda-runtime-cu12": ("cudart64_12.dll",),
        "nvidia-curand-cu12": ("curand64_10.dll",),
        "nvidia-cufft-cu12": ("cufft64_11.dll",),
        "nvidia-cuda-nvrtc-cu12": ("nvrtc64_120_0.dll",),
        "nvidia-nvjitlink-cu12": ("nvJitLink_120_0.dll",),
    },
}

_MEMBER_DIRECTORIES: dict[str, dict[str, str]] = {
    "linux-x86_64": {
        "nvidia-cublas-cu12": "nvidia/cublas/lib",
        "nvidia-cudnn-cu12": "nvidia/cudnn/lib",
        "nvidia-cuda-runtime-cu12": "nvidia/cuda_runtime/lib",
        "nvidia-curand-cu12": "nvidia/curand/lib",
        "nvidia-cufft-cu12": "nvidia/cufft/lib",
        "nvidia-cuda-nvrtc-cu12": "nvidia/cuda_nvrtc/lib",
        "nvidia-nvjitlink-cu12": "nvidia/nvjitlink/lib",
    },
    "windows-x86_64": {
        "nvidia-cublas-cu12": "nvidia/cublas/bin",
        "nvidia-cudnn-cu12": "nvidia/cudnn/bin",
        "nvidia-cuda-runtime-cu12": "nvidia/cuda_runtime/bin",
        "nvidia-curand-cu12": "nvidia/curand/bin",
        "nvidia-cufft-cu12": "nvidia/cufft/bin",
        "nvidia-cuda-nvrtc-cu12": "nvidia/cuda_nvrtc/bin",
        "nvidia-nvjitlink-cu12": "nvidia/nvjitlink/bin",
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


@dataclass(frozen=True, slots=True)
class OcrLibraryInstallation:
    """The CUDA 12 helper wheels installed for the ONNX Runtime CUDA provider."""

    platform: str
    directory: Path
    wheels: tuple[CudaWheel, ...]
    installed_wheels: tuple[str, ...] = ()
    installed_libraries: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class OnnxGpuInstallation:
    """The verified onnxruntime-gpu wheel and the site directory it was extracted to."""

    platform: str
    directory: Path
    site: Path
    wheel: CudaWheel
    installed: bool

    def lines(self) -> tuple[str, ...]:
        state = "installed" if self.installed else "cached"
        return (
            f"{state} {self.wheel.filename} ({self.wheel.size} bytes, sha256 verified)",
            f"onnxruntime-gpu: {self.site}",
        )


@dataclass(frozen=True, slots=True)
class OcrProvision:
    """Everything a GPU on-screen run provisioned and preloaded before its sessions open."""

    platform: str
    directory: Path
    site: Path
    libraries: tuple[str, ...]
    base: CudaProvision
    ocr_installation: OcrLibraryInstallation
    onnx_installation: OnnxGpuInstallation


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


def _read_lock(lock: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(lock.read_text(encoding="utf-8"))
    except OSError as exc:
        raise CudaError(f"cannot read the CUDA lock at {lock}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise CudaError(f"{lock} is not valid TOML: {exc}") from exc


def _parse_wheel_rows(
    data: dict[str, Any],
    lock: Path,
    table: str,
    allowed_packages: tuple[str, ...],
    noun: str,
) -> tuple[CudaWheel, ...]:
    """Parse and cross-check one wheel table of the lock; a malformed row is refused."""
    rows = data.get(table)
    if not isinstance(rows, list) or not rows:
        raise CudaError(f"{lock} pins no {noun}")

    wheels: list[CudaWheel] = []
    seen: set[tuple[str, str]] = set()
    for number, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise CudaError(f"{lock}: {table} {number} is not a table")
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
        if not _PACKAGE.match(package) or package not in allowed_packages:
            raise CudaError(f"{where} package {package!r} is not one of {allowed_packages}")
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


def load_cuda_lock(path: Path | None = None) -> tuple[CudaWheel, ...]:
    """Parse and cross-check the CUDA wheel lock. A malformed table is refused, not skipped."""
    lock = Path(path) if path is not None else cuda_lock_path()
    data = _read_lock(lock)
    unknown_tables = sorted(set(data) - {WHEEL_TABLE, OCR_WHEEL_TABLE, ONNX_RUNTIME_TABLE})
    if unknown_tables:
        raise CudaError(f"{lock}: unknown table {', '.join(unknown_tables)}")
    return _parse_wheel_rows(data, lock, WHEEL_TABLE, WHEEL_PACKAGES, "CUDA wheels")


def load_ocr_wheels(path: Path | None = None) -> tuple[CudaWheel, ...]:
    """The pinned CUDA 12 helper wheels the ONNX Runtime CUDA provider needs."""
    lock = Path(path) if path is not None else cuda_lock_path()
    data = _read_lock(lock)
    return _parse_wheel_rows(
        data, lock, OCR_WHEEL_TABLE, OCR_LIBRARY_PACKAGES, "OCR runtime wheels"
    )


def load_onnx_gpu_wheels(path: Path | None = None) -> tuple[CudaWheel, ...]:
    """The pinned onnxruntime-gpu wheels a GPU on-screen run fetches and verifies."""
    lock = Path(path) if path is not None else cuda_lock_path()
    data = _read_lock(lock)
    return _parse_wheel_rows(
        data, lock, ONNX_RUNTIME_TABLE, (ONNX_GPU_PACKAGE,), "ONNX Runtime wheels"
    )


def _wheels_for_platform(
    rows: Sequence[CudaWheel], platform_name: str, packages: tuple[str, ...]
) -> tuple[CudaWheel, ...]:
    if platform_name not in PLATFORMS:
        raise CudaError(f"no CUDA runtime is pinned for platform {platform_name!r}")
    selected = {wheel.package: wheel for wheel in rows if wheel.platform == platform_name}
    missing = [package for package in packages if package not in selected]
    if missing:
        raise CudaError(f"{platform_name} has no pinned CUDA wheel for {', '.join(missing)}")
    return tuple(selected[package] for package in packages)


def wheels_for_platform(rows: Sequence[CudaWheel], platform_name: str) -> tuple[CudaWheel, ...]:
    """The pinned cuBLAS and cuDNN wheels for one platform, in fixed package order."""
    return _wheels_for_platform(rows, platform_name, WHEEL_PACKAGES)


def ocr_wheels_for_platform(rows: Sequence[CudaWheel], platform_name: str) -> tuple[CudaWheel, ...]:
    """The pinned ONNX Runtime helper wheels for one platform, in fixed package order."""
    return _wheels_for_platform(rows, platform_name, OCR_LIBRARY_PACKAGES)


def onnx_wheel_for(rows: Sequence[CudaWheel], platform_name: str) -> CudaWheel:
    """The pinned onnxruntime-gpu wheel for one platform."""
    if platform_name not in PLATFORMS:
        raise CudaError(f"no CUDA runtime is pinned for platform {platform_name!r}")
    for wheel in rows:
        if wheel.platform == platform_name and wheel.package == ONNX_GPU_PACKAGE:
            return wheel
    raise CudaError(f"{platform_name} has no pinned ONNX Runtime wheel")


def _libraries_for(platform_name: str, packages: Sequence[str]) -> tuple[str, ...]:
    by_package = _REQUIRED_LIBRARIES[platform_name]
    return tuple(name for package_id in packages for name in by_package[package_id])


def platform_libraries(platform_name: str, package: str | None = None) -> tuple[str, ...]:
    """The required shared libraries of one platform, one package's or all in preload order."""
    if platform_name not in PLATFORMS:
        raise CudaError(f"no CUDA runtime is pinned for platform {platform_name!r}")
    by_package = _REQUIRED_LIBRARIES[platform_name]
    if package is None:
        return _libraries_for(platform_name, WHEEL_PACKAGES)
    if package not in by_package:
        raise CudaError(f"{platform_name} has no pinned CUDA wheel for {package!r}")
    return by_package[package]


def ocr_platform_libraries(platform_name: str) -> tuple[str, ...]:
    """The ONNX Runtime helper libraries for one platform, in preload order."""
    if platform_name not in PLATFORMS:
        raise CudaError(f"no CUDA runtime is pinned for platform {platform_name!r}")
    return _libraries_for(platform_name, OCR_LIBRARY_PACKAGES)


def runtime_directory(data: Path, platform_name: str) -> Path:
    """Where one platform's CUDA 12 runtime lives under the app's data root."""
    return Path(data) / "runtime" / "cuda12" / platform_name


def libraries_present(
    directory: Path, platform_name: str, *, packages: Sequence[str] = WHEEL_PACKAGES
) -> bool:
    """True when every required shared library of this platform is in `directory`."""
    base = Path(directory)
    return all(_present(base / name) for name in _libraries_for(platform_name, packages))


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


def _install_library_wheels(
    directory: Path,
    wheels: Sequence[CudaWheel],
    platform_name: str,
    required: Sequence[str],
    *,
    opener: Opener | None,
    progress: Progress | None,
    force: bool,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Download what is missing, verify every wheel, and extract its required libraries."""
    installed_wheels: list[str] = []
    for wheel in wheels:
        destination = directory / wheel.filename
        label = _declared_library(platform_name, wheel.package)
        if wheel.matches(destination) and not force:
            continue
        if destination.is_file() and not force and destination.stat().st_size == wheel.size:
            raise CudaError(
                f"{label}: {destination} does not match the pinned {wheel.filename}: "
                f"expected {wheel.sha256} ({wheel.size} bytes); delete it or pass --force"
            )
        _download_wheel(wheel, directory, opener=opener, progress=progress)
        installed_wheels.append(wheel.filename)
    installed_libraries = _extract_libraries(
        wheels, directory, platform_name, force=force, required=required
    )
    return tuple(installed_wheels), installed_libraries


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
    installed_wheels, installed_libraries = _install_library_wheels(
        directory,
        wheels,
        resolved_platform,
        platform_libraries(resolved_platform),
        opener=opener,
        progress=progress,
        force=force,
    )
    return CudaInstallation(
        platform=resolved_platform,
        directory=directory,
        wheels=wheels,
        installed_wheels=installed_wheels,
        installed_libraries=installed_libraries,
    )


def install_ocr_libraries(
    data: Path,
    *,
    platform_name: str | None = None,
    lock: Path | None = None,
    opener: Opener | None = None,
    progress: Progress | None = None,
    force: bool = False,
) -> OcrLibraryInstallation:
    """Install the CUDA 12 helper wheels ONNX Runtime's CUDA provider needs beside it."""
    resolved_platform = platform_key() if platform_name is None else platform_name
    if resolved_platform not in PLATFORMS:
        raise CudaError(
            f"no pinned CUDA runtime for platform {resolved_platform!r}; ONNX Runtime needs "
            f"{_declared_library('linux-x86_64', 'nvidia-cuda-runtime-cu12')} "
            "and its CUDA 12 helpers"
        )
    directory = runtime_directory(data, resolved_platform)
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise CudaError(f"cannot create the CUDA runtime directory {directory}: {exc}") from exc

    wheels = ocr_wheels_for_platform(load_ocr_wheels(lock), resolved_platform)
    required = ocr_platform_libraries(resolved_platform)
    installed_wheels, installed_libraries = _install_library_wheels(
        directory,
        wheels,
        resolved_platform,
        required,
        opener=opener,
        progress=progress,
        force=force,
    )
    return OcrLibraryInstallation(
        platform=resolved_platform,
        directory=directory,
        wheels=wheels,
        installed_wheels=installed_wheels,
        installed_libraries=installed_libraries,
    )


def onnx_gpu_directory(data: Path, platform_name: str) -> Path:
    """Where the verified onnxruntime-gpu wheel and its extracted package live."""
    return Path(data) / "runtime" / "onnxruntime-gpu" / platform_name


def _site_present(directory: Path) -> bool:
    return (directory / "site" / "onnxruntime" / "__init__.py").is_file()


def _extract_gpu_site(archive_path: Path, partial: Path, site: Path) -> None:
    """Extract the verified wheel into a staging directory and move it into place atomically."""
    if partial.exists():
        shutil.rmtree(partial)
    try:
        partial.mkdir(parents=True)
        try:
            with zipfile.ZipFile(archive_path) as wheel:
                for member in wheel.infolist():
                    if member.is_dir():
                        continue
                    name = member.filename
                    parts = name.split("/")
                    if (
                        not name
                        or name.startswith("/")
                        or "\\" in name
                        or any(part in ("", ".", "..") for part in parts)
                    ):
                        raise CudaError(
                            f"cannot extract {archive_path.name}: unsafe member {name!r}"
                        )
                    target = partial.joinpath(*parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with wheel.open(member) as source, target.open("wb") as sink:
                        shutil.copyfileobj(source, sink, CHUNK_BYTES)
        except (OSError, zipfile.BadZipFile) as exc:
            raise CudaError(f"cannot extract {archive_path.name}: {exc}") from exc
        if not (partial / "onnxruntime" / "__init__.py").is_file():
            raise CudaError(f"{archive_path.name} does not carry the onnxruntime package")
        if site.exists():
            shutil.rmtree(site)
        os.replace(partial, site)
    except OSError as exc:
        raise CudaError(f"cannot extract {archive_path.name} into {site}: {exc}") from exc
    finally:
        if partial.exists():
            shutil.rmtree(partial, ignore_errors=True)


def install_onnx_gpu_runtime(
    data: Path,
    *,
    platform_name: str | None = None,
    lock: Path | None = None,
    opener: Opener | None = None,
    progress: Progress | None = None,
    force: bool = False,
) -> OnnxGpuInstallation:
    """Verify or download the pinned onnxruntime-gpu wheel and extract it beside the data root."""
    resolved_platform = platform_key() if platform_name is None else platform_name
    if resolved_platform not in PLATFORMS:
        raise CudaError(
            f"no pinned ONNX Runtime wheel for platform {resolved_platform!r}; "
            f"it needs {', '.join(PLATFORMS)}"
        )
    wheel = onnx_wheel_for(load_onnx_gpu_wheels(lock), resolved_platform)
    directory = onnx_gpu_directory(data, resolved_platform)
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise CudaError(f"cannot create the ONNX Runtime directory {directory}: {exc}") from exc

    destination = directory / wheel.filename
    installed = False
    if force or not wheel.matches(destination):
        if destination.is_file() and not force and destination.stat().st_size == wheel.size:
            raise CudaError(
                f"onnxruntime-gpu: {destination} does not match the pinned {wheel.filename}: "
                f"expected {wheel.sha256} ({wheel.size} bytes); delete it or pass --force"
            )
        _download_wheel(wheel, directory, opener=opener, progress=progress, label="onnxruntime-gpu")
        installed = True
    site = directory / "site"
    if force or not _site_present(directory):
        _extract_gpu_site(destination, directory / ".site.part", site)
        installed = True
    return OnnxGpuInstallation(
        platform=resolved_platform,
        directory=directory,
        site=site,
        wheel=wheel,
        installed=installed,
    )


def activate_onnx_gpu(site: Path) -> None:
    """Put the verified GPU onnxruntime package first on the import path for this run.

    The installed CPU package stays untouched in site-packages; the verified wheel's
    extracted directory goes ahead of it, and an onnxruntime module already imported from
    elsewhere is dropped so the next import reads the GPU build. A run that does not use
    the GPU never reaches this function, so the CPU package remains the default.
    """
    entry = str(Path(site).resolve())
    sys.path[:] = [entry, *(item for item in sys.path if item != entry)]
    _evict_onnx_modules_outside(entry)


def deactivate_onnx_gpu(site: Path) -> None:
    """Take the GPU onnxruntime package back off the import path for a CPU fallback.

    An `auto` run that activated the GPU site but whose runtime lists no CUDA provider
    continues on the installed CPU package. Leaving a GPU build that cannot be imported
    first on `sys.path` would shadow that package, so the entry and the modules loaded
    from it are removed; the extracted files on disk stay.
    """
    entry = str(Path(site).resolve())
    sys.path[:] = [item for item in sys.path if item != entry]
    prefix = entry + os.sep
    for name in _onnx_module_names():
        module = sys.modules.get(name)
        origin = getattr(module, "__file__", None)
        if not isinstance(origin, str) or origin == entry or origin.startswith(prefix):
            sys.modules.pop(name, None)


def _onnx_module_names() -> list[str]:
    return [
        name for name in sys.modules if name == "onnxruntime" or name.startswith("onnxruntime.")
    ]


def _evict_onnx_modules_outside(entry: str) -> None:
    prefix = entry + os.sep
    for name in _onnx_module_names():
        module = sys.modules.get(name)
        origin = getattr(module, "__file__", None)
        if not isinstance(origin, str) or not (origin == entry or origin.startswith(prefix)):
            sys.modules.pop(name, None)


def provision_ocr_runtime(
    paths: AppPaths,
    *,
    platform_name: str | None = None,
    lock: Path | None = None,
    opener: Opener | None = None,
    progress: Progress | None = None,
    loader: Loader | None = None,
    system_present: Callable[[], bool] | None = None,
    activate: Callable[[Path], None] | None = None,
) -> OcrProvision:
    """Provision and preload the CUDA 12 runtime and the ONNX Runtime CUDA provider.

    The lane-20 preload runs first so cuBLAS and cuDNN 9 are global before either OCR
    session opens; the CUDA 12 helper wheels and the verified onnxruntime-gpu wheel are
    fetched only when missing, extracted into the same runtime directory and its own
    onnxruntime-gpu directory, and the extracted GPU package is put ahead of the installed
    CPU package on the import path for this run.
    """
    resolved_platform = platform_key() if platform_name is None else platform_name
    base = prepare_cuda_runtime(
        "cuda",
        paths,
        system_present=system_present,
        platform_name=resolved_platform,
        lock=lock,
        opener=opener,
        progress=progress,
        loader=loader,
    )
    if base is None:  # pragma: no cover - explicit cuda never selects no GPU path
        raise CudaError(f"no CUDA runtime is pinned for platform {resolved_platform!r}")
    ocr_installation = install_ocr_libraries(
        paths.data,
        platform_name=resolved_platform,
        lock=lock,
        opener=opener,
        progress=progress,
    )
    directory = runtime_directory(paths.data, resolved_platform)
    loaded = preload_runtime(
        directory,
        resolved_platform,
        loader=loader,
        libraries=ocr_platform_libraries(resolved_platform),
    )
    onnx_installation = install_onnx_gpu_runtime(
        paths.data,
        platform_name=resolved_platform,
        lock=lock,
        opener=opener,
        progress=progress,
    )
    (activate or activate_onnx_gpu)(onnx_installation.site)
    return OcrProvision(
        platform=resolved_platform,
        directory=directory,
        site=onnx_installation.site,
        libraries=tuple(base.libraries) + tuple(path.name for path in loaded),
        base=base,
        ocr_installation=ocr_installation,
        onnx_installation=onnx_installation,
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
    libraries: Sequence[str] | None = None,
) -> tuple[Path, ...]:
    """Load every required library from `directory` with global symbol visibility.

    CTranslate2 opens cuBLAS and cuDNN by soname when it loads a model, and ONNX Runtime
    opens its CUDA helper libraries the same way; loading the absolute paths first,
    dependencies in order and RTLD_GLOBAL on Linux, makes those sonames resolve to the
    verified files under the data root. `libraries` narrows the load to the helper set
    while `directory` keeps the same shared CUDA 12 runtime.
    """
    if platform_name not in PLATFORMS:
        raise CudaError(f"no CUDA runtime is pinned for platform {platform_name!r}")
    base = Path(directory).resolve()
    if platform_name == "windows-x86_64" and loader is None:
        add_dll_directory = getattr(os, "add_dll_directory", None)
        if add_dll_directory is not None:
            add_dll_directory(str(base))
    load = loader if loader is not None else (lambda path: _load_library(path, platform_name))
    names = platform_libraries(platform_name) if libraries is None else tuple(libraries)
    loaded: list[Path] = []
    for name in names:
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
    label: str | None = None,
) -> None:
    open_url = opener if opener is not None else _open_url
    name = _declared_library(wheel.platform, wheel.package) if label is None else label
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
                f"{name}: {wheel.url} is not the pinned {wheel.filename}: expected "
                f"{wheel.sha256} ({wheel.size} bytes), "
                f"got {digest.hexdigest()} ({written} bytes)"
            )
        os.replace(partial, directory / wheel.filename)
    except (OSError, HTTPException) as exc:
        raise CudaError(f"cannot provide {name}: cannot download {wheel.url}: {exc}") from exc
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
    required: Sequence[str] | None = None,
) -> tuple[str, ...]:
    expected = platform_libraries(platform_name) if required is None else tuple(required)
    if not force and all(_present(directory / name) for name in expected):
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
        absent = tuple(name for name in expected if name not in partials)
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
    "OCR_LIBRARY_PACKAGES",
    "ONNX_GPU_PACKAGE",
    "PLATFORMS",
    "WHEEL_PACKAGES",
    "CudaError",
    "CudaInstallation",
    "CudaProvision",
    "CudaWheel",
    "Loader",
    "OcrLibraryInstallation",
    "OcrProvision",
    "OnnxGpuInstallation",
    "Opener",
    "Progress",
    "activate_onnx_gpu",
    "cuda_lock_path",
    "deactivate_onnx_gpu",
    "install_cuda_runtime",
    "install_ocr_libraries",
    "install_onnx_gpu_runtime",
    "libraries_present",
    "load_cuda_lock",
    "load_ocr_wheels",
    "load_onnx_gpu_wheels",
    "nvidia_card_present",
    "ocr_platform_libraries",
    "ocr_wheels_for_platform",
    "onnx_gpu_directory",
    "onnx_wheel_for",
    "platform_key",
    "platform_libraries",
    "preload_runtime",
    "prepare_cuda_runtime",
    "provision_ocr_runtime",
    "runtime_directory",
    "system_libraries_present",
    "wheels_for_platform",
]
