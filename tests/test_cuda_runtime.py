"""CUDA runtime provisioning: lock pins, verified download, extraction, preload and trigger.

Every wheel here is a small zip built in the test and served from a file:// URL or an
in-memory opener; preload uses a recording loader instead of ctypes. No test touches the
network, a GPU, or a real NVIDIA library, and the trigger matrix covers cpu, auto with and
without a card, explicit cuda, libraries already present and system libraries present.
"""

import hashlib
import io
import sys
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

import subsmith.cli.run as cli_run
from subsmith import cuda_runtime
from subsmith.cli import main
from subsmith.cuda_runtime import (
    OCR_LIBRARY_PACKAGES,
    ONNX_GPU_PACKAGE,
    PLATFORMS,
    WHEEL_PACKAGES,
    CudaError,
    cuda_lock_path,
    install_cuda_runtime,
    install_ocr_libraries,
    install_onnx_gpu_runtime,
    libraries_present,
    load_cuda_lock,
    load_ocr_wheels,
    load_onnx_gpu_wheels,
    ocr_platform_libraries,
    ocr_wheels_for_platform,
    onnx_gpu_directory,
    onnx_wheel_for,
    platform_key,
    platform_libraries,
    preload_runtime,
    prepare_cuda_runtime,
    provision_ocr_runtime,
    runtime_directory,
    wheels_for_platform,
)
from subsmith.onscreen import OnscreenStage
from subsmith.paths import AppPaths, app_paths
from subsmith.pipeline.interpretation import SpeechRun
from subsmith.pipeline.types import EngineName, JobConfig
from tests.fakes import (
    FakeLanguageDetector,
    FakeMediaRunner,
    FakeNominator,
    FakeReviewer,
    FakeTranscriber,
    FakeTranslator,
    RunDetection,
)

ROOT = Path(__file__).resolve().parents[1]
LINUX = "linux-x86_64"
WINDOWS = "windows-x86_64"
CUBLAS = "nvidia-cublas-cu12"
CUDNN = "nvidia-cudnn-cu12"
MEMBER_DIRECTORIES = {
    (LINUX, CUBLAS): "nvidia/cublas/lib",
    (LINUX, CUDNN): "nvidia/cudnn/lib",
    (WINDOWS, CUBLAS): "nvidia/cublas/bin",
    (WINDOWS, CUDNN): "nvidia/cudnn/bin",
    (LINUX, "nvidia-cuda-runtime-cu12"): "nvidia/cuda_runtime/lib",
    (WINDOWS, "nvidia-cuda-runtime-cu12"): "nvidia/cuda_runtime/bin",
    (LINUX, "nvidia-curand-cu12"): "nvidia/curand/lib",
    (WINDOWS, "nvidia-curand-cu12"): "nvidia/curand/bin",
    (LINUX, "nvidia-cufft-cu12"): "nvidia/cufft/lib",
    (WINDOWS, "nvidia-cufft-cu12"): "nvidia/cufft/bin",
    (LINUX, "nvidia-cuda-nvrtc-cu12"): "nvidia/cuda_nvrtc/lib",
    (WINDOWS, "nvidia-cuda-nvrtc-cu12"): "nvidia/cuda_nvrtc/bin",
    (LINUX, "nvidia-nvjitlink-cu12"): "nvidia/nvjitlink/lib",
    (WINDOWS, "nvidia-nvjitlink-cu12"): "nvidia/nvjitlink/bin",
}
EXTRA_LIBRARIES = {LINUX: "libnvblas.so.12", WINDOWS: "nvblas64_12.dll"}

GPU_SETTINGS = """\
[translate]
base_url = "https://example.test/v1"
model = "test-model"
api_key = "sk-test"

[transcribe]
model = "tiny"
device = "auto"

[output]
format = "srt"
name = "plex"
location = "same_dir"
target_languages = ["en"]

[onscreen]
engine = "off"
"""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def library_bytes(package: str, name: str) -> bytes:
    return f"{package}:{name}".encode()


def wheel_payload(
    platform_name: str,
    package: str,
    *,
    names: Sequence[str] | None = None,
    extra_libraries: Sequence[str] = (),
    extra_members: dict[str, bytes] | None = None,
) -> bytes:
    """A small wheel carrying only the layout the locked NVIDIA wheel has."""
    folder = MEMBER_DIRECTORIES[(platform_name, package)]
    wanted = platform_libraries(platform_name, package) if names is None else tuple(names)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"{folder.rsplit('/', 1)[0]}/include/header.h", b"header")
        archive.writestr("dist-info/RECORD", b"record")
        for name in wanted:
            archive.writestr(f"{folder}/{name}", library_bytes(package, name))
        for name in extra_libraries:
            archive.writestr(f"{folder}/{name}", library_bytes(package, name))
        for member, data in (extra_members or {}).items():
            archive.writestr(member, data)
    return buffer.getvalue()


def write_staged_lock(
    directory: Path,
    platform_name: str,
    *,
    payloads: dict[str, bytes] | None = None,
    file_urls: bool = False,
    omit_members: dict[str, Sequence[str]] | None = None,
) -> tuple[Path, dict[str, bytes], dict[str, str]]:
    """Write a two-wheel lock and return its path, the wheel bytes and each URL."""
    data: dict[str, bytes] = {}
    for package in WHEEL_PACKAGES:
        if payloads is not None and package in payloads:
            data[package] = payloads[package]
        else:
            names = None if omit_members is None else omit_members.get(package)
            data[package] = wheel_payload(platform_name, package, names=names)
    rows: list[str] = []
    urls: dict[str, str] = {}
    wheels_dir = directory / "wheels"
    if file_urls:
        wheels_dir.mkdir(parents=True, exist_ok=True)
    for package in WHEEL_PACKAGES:
        wheel = data[package]
        filename = f"{package.replace('-', '_')}-staged-py3-none.whl"
        if file_urls:
            source = wheels_dir / filename
            source.write_bytes(wheel)
            url = source.as_uri()
        else:
            url = f"https://example.test/{filename}"
        urls[package] = url
        rows.append(
            "[[wheel]]\n"
            f'package = "{package}"\n'
            f'platform = "{platform_name}"\n'
            f'filename = "{filename}"\n'
            f'sha256 = "{sha256(wheel)}"\n'
            f"size = {len(wheel)}\n"
            f'url = "{url}"\n\n'
        )
    lock = directory / f"{platform_name}.lock"
    lock.write_text("# staged CUDA lock\n" + "".join(rows), encoding="utf-8")
    return lock, data, urls


class FakeWheels:
    """Answers wheel downloads in memory and records every URL it was asked for."""

    def __init__(
        self,
        payloads: dict[str, bytes],
        *,
        broken: bool = False,
        fail: bool = False,
    ) -> None:
        self.payloads = payloads
        self.calls: list[str] = []
        self.broken = broken
        self.fail = fail

    def __call__(self, url: str) -> io.BytesIO:
        self.calls.append(url)
        if self.fail:
            raise OSError("network unreachable")
        if self.broken:
            return io.BytesIO(b"not the pinned wheel")
        filename = url.rsplit("/", 1)[1]
        for package, data in self.payloads.items():
            if filename.startswith(package.replace("-", "_")):
                return io.BytesIO(data)
        raise AssertionError(f"unexpected wheel URL {url}")


class RefusingLoader:
    """A loader that fails loudly if anything tries to preload a library."""

    def __init__(self) -> None:
        self.calls: list[Path] = []

    def __call__(self, path: Path) -> None:
        self.calls.append(path)
        raise AssertionError(f"unexpected preload of {path}")


class RefusingDownload:
    """An opener that fails loudly if a cached wheel is downloaded again."""

    def __call__(self, url: str) -> io.BytesIO:
        raise AssertionError(f"unexpected download of {url}")


def recording_loader() -> tuple[list[Path], Callable[[Path], None]]:
    calls: list[Path] = []

    def load(path: Path) -> None:
        calls.append(path)

    return calls, load


# --- lock pins and parsing -------------------------------------------------------------


def test_cuda_lock_pins_cublas_and_cudnn_for_linux_and_windows() -> None:
    rows = load_cuda_lock(ROOT / "cuda.lock")

    assert {row.platform for row in rows} == set(PLATFORMS)
    assert {row.package for row in rows} == set(WHEEL_PACKAGES)
    assert {(row.platform, row.package) for row in rows} == {
        (platform_name, package) for platform_name in PLATFORMS for package in WHEEL_PACKAGES
    }
    for row in rows:
        assert row.filename.startswith(row.package.replace("-", "_"))
        assert row.filename.endswith(".whl")
        assert row.url.startswith("https://files.pythonhosted.org/")
        assert len(row.sha256) == 64
        assert row.size > 0
    assert cuda_lock_path() == ROOT / "cuda.lock"


def base_wheel_row(**overrides: str | int) -> str:
    values: dict[str, str | int] = {
        "package": CUBLAS,
        "platform": LINUX,
        "filename": "staged.whl",
        "sha256": "a" * 64,
        "size": 10,
        "url": "https://example.test/staged.whl",
    }
    values.update(overrides)
    fields = [
        f'{key} = "{value}"' if isinstance(value, str) else f"{key} = {value}"
        for key, value in values.items()
    ]
    return "[[wheel]]\n" + "\n".join(fields) + "\n"


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ('[extra]\nx = "y"\n', "unknown table"),
        ("# no wheels\n", "pins no CUDA wheels"),
        (base_wheel_row() + 'note = "x"\n', "unknown field"),
        (base_wheel_row().replace('sha256 = "' + "a" * 64 + '"', 'sha256 = "abc"'), "sha256"),
        (base_wheel_row(size=0), "size"),
        (base_wheel_row(url="http://example.test/staged.whl"), "url"),
        (base_wheel_row(filename="dir/staged.whl"), "filename"),
        (base_wheel_row(package="numpy"), "package"),
        (base_wheel_row(platform="linux-aarch64"), "platform"),
        (base_wheel_row() + base_wheel_row(), "repeats"),
        ('[[wheel]]\npackage = "nvidia-cublas-cu12"\n', "missing"),
    ],
)
def test_cuda_lock_refuses_malformed_rows(tmp_path: Path, body: str, match: str) -> None:
    lock = tmp_path / "cuda.lock"
    lock.write_text(body, encoding="utf-8")

    with pytest.raises(CudaError, match=match):
        load_cuda_lock(lock)


def test_wheels_for_platform_refuses_a_lock_missing_one_package(tmp_path: Path) -> None:
    lock = tmp_path / "cuda.lock"
    lock.write_text(base_wheel_row(), encoding="utf-8")
    rows = load_cuda_lock(lock)

    with pytest.raises(CudaError, match=CUDNN):
        wheels_for_platform(rows, LINUX)


# --- verified download and extraction --------------------------------------------------


def test_a_wrong_download_is_refused_and_leaves_nothing_in_the_runtime_directory(
    tmp_path: Path,
) -> None:
    lock, payloads, _urls = write_staged_lock(tmp_path, LINUX)
    for bad in (b"short", payloads[CUBLAS][:-1] + bytes([payloads[CUBLAS][-1] ^ 1])):
        data = tmp_path / f"data-{len(bad)}"
        opener = FakeWheels({CUBLAS: bad, CUDNN: payloads[CUDNN]})
        with pytest.raises(CudaError, match="is not the pinned"):
            install_cuda_runtime(data, platform_name=LINUX, lock=lock, opener=opener)
        directory = runtime_directory(data, LINUX)
        assert list(directory.iterdir()) == []
        assert len(opener.calls) == 1


@pytest.mark.parametrize("platform_name", PLATFORMS)
def test_install_verifies_wheels_and_extracts_only_shared_libraries(
    tmp_path: Path, platform_name: str
) -> None:
    extra = EXTRA_LIBRARIES[platform_name]
    folder = MEMBER_DIRECTORIES[(platform_name, CUBLAS)]
    payloads = {
        CUBLAS: wheel_payload(
            platform_name,
            CUBLAS,
            extra_libraries=(extra,),
            extra_members={f"{folder}/../evil.so.1": b"traversal"},
        ),
        CUDNN: wheel_payload(platform_name, CUDNN),
    }
    lock, staged, _urls = write_staged_lock(
        tmp_path, platform_name, payloads=payloads, file_urls=True
    )

    installation = install_cuda_runtime(tmp_path / "data", platform_name=platform_name, lock=lock)

    directory = runtime_directory(tmp_path / "data", platform_name)
    assert installation.directory == directory
    for wheel in installation.wheels:
        assert (directory / wheel.filename).read_bytes() == staged[wheel.package]
    for package in WHEEL_PACKAGES:
        for name in platform_libraries(platform_name, package):
            assert (directory / name).read_bytes() == library_bytes(package, name)
    assert (directory / extra).read_bytes() == library_bytes(CUBLAS, extra)
    assert not (directory / ".." / "evil.so.1").exists()
    assert not any(path.name.endswith((".h", ".txt", "RECORD")) for path in directory.iterdir())
    lines = installation.lines()
    assert lines[0].startswith("installed ")
    assert "sha256 verified" in lines[0]
    assert lines[-1].startswith("verified 2 CUDA runtime wheels")
    assert str(directory) in lines[-1]

    second = install_cuda_runtime(
        tmp_path / "data",
        platform_name=platform_name,
        lock=lock,
        opener=RefusingDownload(),
    )
    assert second.installed_wheels == ()
    assert second.installed_libraries == ()
    assert "cached" in second.lines()[0]
    assert "installed" not in second.lines()[0]

    restored_name = platform_libraries(platform_name)[0]
    (directory / restored_name).unlink()
    restored = install_cuda_runtime(
        tmp_path / "data",
        platform_name=platform_name,
        lock=lock,
        opener=RefusingDownload(),
    )
    assert restored.installed_wheels == ()
    assert restored_name in restored.installed_libraries
    assert (directory / restored_name).read_bytes() == library_bytes(
        next(
            package
            for package in WHEEL_PACKAGES
            if restored_name in platform_libraries(platform_name, package)
        ),
        restored_name,
    )


def test_a_right_size_wrong_hash_wheel_is_refused_until_replaced_with_force(
    tmp_path: Path,
) -> None:
    lock, payloads, _urls = write_staged_lock(tmp_path, LINUX)
    data = tmp_path / "data"
    directory = runtime_directory(data, LINUX)
    directory.mkdir(parents=True)
    rows = load_cuda_lock(lock)
    cublas = next(wheel for wheel in rows if wheel.package == CUBLAS)
    target = directory / cublas.filename
    target.write_bytes(b"x" * len(payloads[CUBLAS]))

    with pytest.raises(CudaError, match="does not match the pinned"):
        install_cuda_runtime(data, platform_name=LINUX, lock=lock)
    assert target.read_bytes() == b"x" * len(payloads[CUBLAS])

    target.write_bytes(b"short")
    opener = FakeWheels(payloads)
    install_cuda_runtime(data, platform_name=LINUX, lock=lock, opener=opener)
    assert cublas.matches(target)
    assert sorted(opener.calls) == sorted(_urls.values())

    target.write_bytes(b"x" * len(payloads[CUBLAS]))
    forced = install_cuda_runtime(
        data, platform_name=LINUX, lock=lock, opener=FakeWheels(payloads), force=True
    )
    assert cublas.matches(target)
    assert CUBLAS in {wheel.package for wheel in forced.wheels}


def test_extraction_refuses_a_wheel_missing_a_required_library_and_leaves_no_partials(
    tmp_path: Path,
) -> None:
    required = platform_libraries(LINUX, CUDNN)
    missing = required[-1]
    lock, payloads, _urls = write_staged_lock(tmp_path, LINUX, omit_members={CUDNN: required[:-1]})
    data = tmp_path / "data"

    with pytest.raises(CudaError, match=missing.replace(".", r"\.")):
        install_cuda_runtime(data, platform_name=LINUX, lock=lock, opener=FakeWheels(payloads))
    directory = runtime_directory(data, LINUX)
    assert len(list(directory.iterdir())) == 2
    assert all(path.name.endswith(".whl") for path in directory.iterdir())
    assert list(directory.glob(".*.part")) == []


# --- preload order and platform selection ----------------------------------------------


@pytest.mark.parametrize("platform_name", PLATFORMS)
def test_preload_loads_every_required_library_in_order_from_the_runtime_directory(
    tmp_path: Path, platform_name: str
) -> None:
    directory = runtime_directory(tmp_path / "data", platform_name)
    directory.mkdir(parents=True)
    for package in WHEEL_PACKAGES:
        for name in platform_libraries(platform_name, package):
            (directory / name).write_bytes(library_bytes(package, name))
    calls, load = recording_loader()

    loaded = preload_runtime(directory, platform_name, loader=load)

    expected = platform_libraries(platform_name)
    assert [path.name for path in loaded] == list(expected)
    assert [path.name for path in calls] == list(expected)
    assert calls[0].parent == directory.resolve()
    assert all(path.is_absolute() for path in calls)
    cublas = platform_libraries(platform_name, CUBLAS)
    assert [path.name for path in calls[: len(cublas)]] == list(cublas)
    assert calls[len(cublas)].name == platform_libraries(platform_name, CUDNN)[0]


def test_preload_refuses_a_missing_library_by_name(tmp_path: Path) -> None:
    directory = runtime_directory(tmp_path / "data", LINUX)
    directory.mkdir(parents=True)
    cublas = platform_libraries(LINUX, CUBLAS)
    (directory / cublas[0]).write_bytes(library_bytes(CUBLAS, cublas[0]))
    calls, load = recording_loader()

    with pytest.raises(CudaError, match=cublas[1].replace(".", r"\.")):
        preload_runtime(directory, LINUX, loader=load)
    assert [path.name for path in calls] == [cublas[0]]


def test_platform_key_accepts_x86_64_linux_and_windows_and_refuses_other_systems() -> None:
    assert platform_key("x86_64", "linux") == LINUX
    assert platform_key("AMD64", "win32") == WINDOWS
    with pytest.raises(CudaError, match=r"libcublas\.so\.12"):
        platform_key("aarch64", "linux")
    with pytest.raises(CudaError, match=r"libcublas\.so\.12"):
        platform_key("x86_64", "darwin")


# --- trigger matrix --------------------------------------------------------------------


def test_cpu_and_no_card_auto_never_download_or_preload(tmp_path: Path) -> None:
    lock, _payloads, _urls = write_staged_lock(tmp_path, LINUX)
    paths = app_paths(home=str(tmp_path / "home"))

    def refuses() -> bool:
        raise AssertionError("the card or system probe must not run")

    opener = FakeWheels({})
    loader = RefusingLoader()
    assert (
        prepare_cuda_runtime(
            "cpu",
            paths,
            card_present=refuses,
            system_present=refuses,
            platform_name=LINUX,
            lock=lock,
            opener=opener,
            loader=loader,
        )
        is None
    )
    assert (
        prepare_cuda_runtime(
            "auto",
            paths,
            card_present=lambda: False,
            system_present=refuses,
            platform_name=LINUX,
            lock=lock,
            opener=opener,
            loader=loader,
        )
        is None
    )
    assert opener.calls == []
    assert loader.calls == []
    assert not runtime_directory(paths.data, LINUX).exists()


def test_auto_with_a_card_downloads_extracts_and_preloads(tmp_path: Path) -> None:
    lock, payloads, urls = write_staged_lock(tmp_path, LINUX)
    paths = app_paths(home=str(tmp_path / "home"))
    opener = FakeWheels(payloads)
    calls, load = recording_loader()

    provision = prepare_cuda_runtime(
        "auto",
        paths,
        card_present=lambda: True,
        system_present=lambda: False,
        platform_name=LINUX,
        lock=lock,
        opener=opener,
        loader=load,
    )

    assert provision is not None
    assert provision.provided is True
    assert provision.installation is not None
    assert provision.libraries == platform_libraries(LINUX)
    assert sorted(opener.calls) == sorted(urls.values())
    assert [path.name for path in calls] == list(platform_libraries(LINUX))
    directory = runtime_directory(paths.data, LINUX)
    assert libraries_present(directory, LINUX)
    assert all(path.parent == directory.resolve() for path in calls)


def test_explicit_cuda_provisions_without_asking_card_detection(tmp_path: Path) -> None:
    lock, payloads, _urls = write_staged_lock(tmp_path, LINUX)
    paths = app_paths(home=str(tmp_path / "home"))
    opener = FakeWheels(payloads)
    calls, load = recording_loader()

    def refuses() -> bool:
        raise AssertionError("explicit cuda must not depend on card detection")

    provision = prepare_cuda_runtime(
        "cuda",
        paths,
        card_present=refuses,
        system_present=lambda: False,
        platform_name=LINUX,
        lock=lock,
        opener=opener,
        loader=load,
    )

    assert provision is not None
    assert provision.provided is True
    assert provision.libraries == platform_libraries(LINUX)
    assert len(opener.calls) == 2
    assert [path.name for path in calls] == list(platform_libraries(LINUX))


def test_libraries_already_present_preload_without_downloading(tmp_path: Path) -> None:
    paths = app_paths(home=str(tmp_path / "home"))
    directory = runtime_directory(paths.data, LINUX)
    directory.mkdir(parents=True)
    for package in WHEEL_PACKAGES:
        for name in platform_libraries(LINUX, package):
            (directory / name).write_bytes(library_bytes(package, name))
    opener = FakeWheels({})
    calls, load = recording_loader()

    def refuses() -> bool:
        raise AssertionError("system libraries must not be probed when the runtime is present")

    provision = prepare_cuda_runtime(
        "auto",
        paths,
        card_present=lambda: True,
        system_present=refuses,
        platform_name=LINUX,
        lock=tmp_path / "missing.lock",
        opener=opener,
        loader=load,
    )

    assert provision is not None
    assert provision.provided is False
    assert provision.installation is None
    assert [path.name for path in calls] == list(platform_libraries(LINUX))
    assert opener.calls == []


def test_system_libraries_present_skip_download_and_runtime_preload(tmp_path: Path) -> None:
    paths = app_paths(home=str(tmp_path / "home"))
    loader = RefusingLoader()
    opener = FakeWheels({})

    provision = prepare_cuda_runtime(
        "auto",
        paths,
        card_present=lambda: True,
        system_present=lambda: True,
        platform_name=LINUX,
        lock=tmp_path / "missing.lock",
        opener=opener,
        loader=loader,
    )

    assert provision is not None
    assert provision.provided is False
    assert provision.installation is None
    assert provision.libraries == platform_libraries(LINUX)
    assert opener.calls == []
    assert loader.calls == []


def test_a_provisioning_failure_names_the_missing_library_and_keeps_cpu_going(
    tmp_path: Path,
) -> None:
    lock, payloads, _urls = write_staged_lock(tmp_path, LINUX)
    paths = app_paths(home=str(tmp_path / "home"))
    opener = FakeWheels(payloads, fail=True)

    with pytest.raises(CudaError, match=r"cannot provide libcublas\.so\.12"):
        prepare_cuda_runtime(
            "auto",
            paths,
            card_present=lambda: True,
            system_present=lambda: False,
            platform_name=LINUX,
            lock=lock,
            opener=opener,
        )
    assert not libraries_present(runtime_directory(paths.data, LINUX), LINUX)


# --- the GPU on-screen runtime: pins, verified fetch and the shared preload ------------


def onnx_wheel_payload() -> bytes:
    """A tiny wheel carrying the onnxruntime package the installer looks for."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("onnxruntime/__init__.py", b"# gpu build for the test\n")
        archive.writestr("onnxruntime/capi/onnxruntime_pybind11_state.so", b"bindings")
        archive.writestr("onnxruntime_gpu-1.26.0.dist-info/METADATA", b"Name: onnxruntime-gpu\n")
    return buffer.getvalue()


def wheel_name(package: str) -> str:
    return f"{package.replace('-', '_')}-staged-py3-none.whl"


def write_gpu_staged_lock(
    directory: Path, platform_name: str
) -> tuple[Path, dict[str, bytes], dict[str, str]]:
    """A staged lock with the CUDA 12 wheels, the OCR helper wheels and the GPU ORT wheel."""
    payloads: dict[str, bytes] = {}
    for package in (*WHEEL_PACKAGES, *OCR_LIBRARY_PACKAGES):
        payloads[package] = wheel_payload(platform_name, package)
    payloads[ONNX_GPU_PACKAGE] = onnx_wheel_payload()
    rows: list[str] = []
    urls: dict[str, str] = {}
    tables = (
        ("wheel", WHEEL_PACKAGES),
        ("ocr-wheel", OCR_LIBRARY_PACKAGES),
        ("onnx-runtime", (ONNX_GPU_PACKAGE,)),
    )
    for table, packages in tables:
        for package in packages:
            wheel = payloads[package]
            filename = wheel_name(package)
            url = f"https://example.test/{filename}"
            urls[package] = url
            rows.append(
                f"[[{table}]]\n"
                f'package = "{package}"\n'
                f'platform = "{platform_name}"\n'
                f'filename = "{filename}"\n'
                f'sha256 = "{sha256(wheel)}"\n'
                f"size = {len(wheel)}\n"
                f'url = "{url}"\n\n'
            )
    lock = directory / f"{platform_name}-gpu.lock"
    lock.write_text("# staged GPU runtime lock\n" + "".join(rows), encoding="utf-8")
    return lock, payloads, urls


def test_cuda_lock_pins_the_ocr_helper_wheels_and_the_gpu_onnx_runtime() -> None:
    """OGC29.5 / OGC29.7: every file the GPU OCR path fetches is pinned by size and sha256."""
    lock = ROOT / "cuda.lock"
    ocr_rows = load_ocr_wheels(lock)
    onnx_rows = load_onnx_gpu_wheels(lock)

    assert {row.package for row in ocr_rows} == set(OCR_LIBRARY_PACKAGES)
    assert {(row.platform, row.package) for row in ocr_rows} == {
        (platform_name, package) for platform_name in PLATFORMS for package in OCR_LIBRARY_PACKAGES
    }
    assert len(ocr_wheels_for_platform(ocr_rows, LINUX)) == len(OCR_LIBRARY_PACKAGES)
    for row in ocr_rows:
        assert row.filename.startswith(row.package.replace("-", "_"))
        assert row.filename.endswith(".whl")
        assert row.url.startswith("https://files.pythonhosted.org/")
        assert len(row.sha256) == 64
        assert row.size > 0

    assert {(row.platform, row.package) for row in onnx_rows} == {
        (platform_name, ONNX_GPU_PACKAGE) for platform_name in PLATFORMS
    }
    for row in onnx_rows:
        assert row.filename.startswith("onnxruntime_gpu-")
        assert "cp314" in row.filename
        assert row.url.startswith("https://files.pythonhosted.org/")
        assert len(row.sha256) == 64
        assert row.size > 0
    assert onnx_wheel_for(onnx_rows, LINUX) == next(
        row for row in onnx_rows if row.platform == LINUX
    )


def test_a_wrong_onnx_gpu_wheel_download_is_refused_leaving_nothing_in_place(
    tmp_path: Path,
) -> None:
    lock, payloads, _urls = write_gpu_staged_lock(tmp_path, LINUX)
    data = tmp_path / "data"

    with pytest.raises(CudaError, match="is not the pinned"):
        install_onnx_gpu_runtime(
            data,
            platform_name=LINUX,
            lock=lock,
            opener=FakeWheels({ONNX_GPU_PACKAGE: payloads[ONNX_GPU_PACKAGE]}, broken=True),
        )

    directory = onnx_gpu_directory(data, LINUX)
    assert list(directory.iterdir()) == []
    assert not (directory / "site").exists()


def test_a_wrong_ocr_helper_wheel_download_is_refused_leaving_nothing_in_place(
    tmp_path: Path,
) -> None:
    lock, payloads, _urls = write_gpu_staged_lock(tmp_path, LINUX)
    data = tmp_path / "data"

    with pytest.raises(CudaError, match="is not the pinned"):
        install_ocr_libraries(
            data,
            platform_name=LINUX,
            lock=lock,
            opener=FakeWheels(payloads, broken=True),
        )

    directory = runtime_directory(data, LINUX)
    assert list(directory.iterdir()) == []


def test_a_right_size_wrong_hash_onnx_gpu_wheel_is_refused_and_left_untouched(
    tmp_path: Path,
) -> None:
    lock, payloads, _urls = write_gpu_staged_lock(tmp_path, LINUX)
    data = tmp_path / "data"
    wheel = onnx_wheel_for(load_onnx_gpu_wheels(lock), LINUX)
    directory = onnx_gpu_directory(data, LINUX)
    directory.mkdir(parents=True)
    target = directory / wheel.filename
    target.write_bytes(b"x" * len(payloads[ONNX_GPU_PACKAGE]))

    with pytest.raises(CudaError, match="does not match the pinned"):
        install_onnx_gpu_runtime(data, platform_name=LINUX, lock=lock, opener=RefusingDownload())
    assert target.read_bytes() == b"x" * len(payloads[ONNX_GPU_PACKAGE])
    assert not (directory / "site").exists()


def test_ocr_helper_wheels_verify_extract_and_a_second_run_downloads_nothing(
    tmp_path: Path,
) -> None:
    lock, payloads, urls = write_gpu_staged_lock(tmp_path, LINUX)
    data = tmp_path / "data"
    opener = FakeWheels(payloads)

    installation = install_ocr_libraries(data, platform_name=LINUX, lock=lock, opener=opener)

    directory = runtime_directory(data, LINUX)
    assert sorted(opener.calls) == sorted(urls[p] for p in OCR_LIBRARY_PACKAGES)
    assert installation.installed_wheels == tuple(wheel_name(p) for p in OCR_LIBRARY_PACKAGES)
    for package in OCR_LIBRARY_PACKAGES:
        for name in platform_libraries(LINUX, package):
            assert (directory / name).read_bytes() == library_bytes(package, name)
    assert libraries_present(directory, LINUX, packages=OCR_LIBRARY_PACKAGES)

    second = install_ocr_libraries(data, platform_name=LINUX, lock=lock, opener=RefusingDownload())
    assert second.installed_wheels == ()
    assert second.installed_libraries == ()

    missing = "libcurand.so.10"
    (directory / missing).unlink()
    restored = install_ocr_libraries(
        data, platform_name=LINUX, lock=lock, opener=RefusingDownload()
    )
    assert missing in restored.installed_libraries
    assert restored.installed_wheels == ()
    assert (directory / missing).read_bytes() == library_bytes("nvidia-curand-cu12", missing)


def test_provisioning_the_gpu_ocr_runtime_preloads_shares_the_runtime_and_downloads_once(
    tmp_path: Path,
) -> None:
    """OGC29.5: one shared CUDA 12 runtime, preload before use, a second run fetches nothing."""
    lock, payloads, urls = write_gpu_staged_lock(tmp_path, LINUX)
    paths = app_paths(home=str(tmp_path / "home"))
    opener = FakeWheels(payloads)
    events: list[str] = []

    def load(path: Path) -> None:
        events.append(f"load:{path.name}")

    def activate(site: Path) -> None:
        events.append(f"activate:{site.name}")

    provision = provision_ocr_runtime(
        paths,
        platform_name=LINUX,
        lock=lock,
        opener=opener,
        loader=load,
        system_present=lambda: False,
        activate=activate,
    )

    expected_urls = [urls[p] for p in (*WHEEL_PACKAGES, *OCR_LIBRARY_PACKAGES, ONNX_GPU_PACKAGE)]
    assert sorted(opener.calls) == sorted(expected_urls)
    expected_libraries = list(platform_libraries(LINUX)) + list(ocr_platform_libraries(LINUX))
    assert [event.removeprefix("load:") for event in events[:-1]] == expected_libraries
    assert events[-1].startswith("activate:")
    assert provision.libraries == tuple(expected_libraries)
    assert provision.base.directory == provision.directory
    assert provision.base.provided is True
    assert provision.onnx_installation.installed is True
    assert (provision.site / "onnxruntime" / "__init__.py").is_file()
    assert provision.site == onnx_gpu_directory(paths.data, LINUX) / "site"
    runtime = runtime_directory(paths.data, LINUX)
    for package in OCR_LIBRARY_PACKAGES:
        for name in platform_libraries(LINUX, package):
            assert (runtime / name).is_file()

    second_events: list[str] = []
    second = provision_ocr_runtime(
        paths,
        platform_name=LINUX,
        lock=lock,
        opener=RefusingDownload(),
        loader=lambda path: second_events.append(f"load:{path.name}"),
        system_present=lambda: False,
        activate=lambda site: second_events.append(f"activate:{site.name}"),
    )
    assert second.base.provided is False
    assert second.ocr_installation.installed_wheels == ()
    assert second.onnx_installation.installed is False
    assert second_events[-1].startswith("activate:")
    assert "load:libcublas.so.12" in second_events
    assert "load:libcurand.so.10" in second_events


def test_activate_puts_the_gpu_site_first_and_drops_an_already_imported_cpu_onnxruntime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The verified GPU package wins the import for this run without touching site-packages."""
    site = tmp_path / "site"
    (site / "onnxruntime").mkdir(parents=True)
    (site / "onnxruntime" / "__init__.py").write_text("GPU = True\n", encoding="utf-8")
    cpu = ModuleType("onnxruntime")
    cpu.__file__ = "/elsewhere/site-packages/onnxruntime/__init__.py"
    monkeypatch.setitem(sys.modules, "onnxruntime", cpu)
    monkeypatch.setitem(sys.modules, "onnxruntime.capi", ModuleType("onnxruntime.capi"))
    monkeypatch.setattr(sys, "path", ["/elsewhere", *sys.path])

    cuda_runtime.activate_onnx_gpu(site)

    assert sys.path[0] == str(site.resolve())
    assert "onnxruntime" not in sys.modules
    assert "onnxruntime.capi" not in sys.modules


def test_deactivate_takes_the_gpu_site_off_the_path_and_evicts_its_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR-004: a CPU fallback removes the activated GPU site and its loaded modules."""
    site = tmp_path / "site"
    (site / "onnxruntime").mkdir(parents=True)
    (site / "onnxruntime" / "__init__.py").write_text("GPU = True\n", encoding="utf-8")
    gpu = ModuleType("onnxruntime")
    gpu.__file__ = str((site / "onnxruntime" / "__init__.py").resolve())
    monkeypatch.setitem(sys.modules, "onnxruntime", gpu)
    monkeypatch.setitem(sys.modules, "onnxruntime.capi", ModuleType("onnxruntime.capi"))
    monkeypatch.setattr(sys, "path", ["/elsewhere", *sys.path])

    cuda_runtime.activate_onnx_gpu(site)
    cuda_runtime.deactivate_onnx_gpu(site)

    assert str(site.resolve()) not in sys.path
    assert "/elsewhere" in sys.path
    assert "onnxruntime" not in sys.modules
    assert "onnxruntime.capi" not in sys.modules


# --- CLI wiring ------------------------------------------------------------------------


def write_gpu_home(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    settings = home / "config" / "settings.toml"
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(GPU_SETTINGS, encoding="utf-8")
    return home


def test_a_provisioning_failure_runs_on_cpu_with_a_warning_naming_the_library(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home = write_gpu_home(tmp_path)
    video = tmp_path / "clip.mkv"
    video.write_bytes(b"not really media")

    def failing(device: str, paths: AppPaths, **kwargs: Any) -> Any:
        raise CudaError("cannot provide libcublas.so.12: network unreachable")

    monkeypatch.setattr(cli_run, "prepare_cuda_runtime", failing)
    monkeypatch.setattr(
        cli_run,
        "FasterWhisperTranscriber",
        lambda model, device="auto": FakeTranscriber(device="cpu", model=model),
    )

    code = main(
        ["--home", str(home), "run", str(video), "--source", "ko"],
        runner=FakeMediaRunner(),
        translator_for=lambda target: FakeTranslator(),
        nominator=FakeNominator(),
        reviewer=FakeReviewer(),
        onscreen=OnscreenStage(engine=EngineName.OFF),
        detector=FakeLanguageDetector((RunDetection(SpeechRun(0, 60_000), "ko"),)),
    )
    captured = capsys.readouterr()

    assert code == 0, captured.err
    assert captured.err.splitlines() == [
        "subsmith-cli: warning: no usable CUDA runtime "
        "(cannot provide libcublas.so.12: network unreachable); transcribing on the CPU"
    ]


def test_the_fallback_warning_separates_no_card_missing_library_and_broken_driver() -> None:
    assert cli_run._cpu_fallback_line(None, False) == cli_run.CPU_FALLBACK_WARNING
    broken = cli_run._cpu_fallback_line(None, True)
    assert "CUDA driver reports no device" in broken
    named = cli_run._cpu_fallback_line("cannot provide libcublas.so.12: offline", True)
    assert "cannot provide libcublas.so.12: offline" in named
    assert cli_run.CPU_FALLBACK_WARNING not in named


def test_preload_runs_before_the_transcriber_is_constructed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []

    def preparing(device: str, paths: AppPaths, **kwargs: Any) -> cuda_runtime.CudaProvision:
        events.append(f"prepare:{device}")
        return cuda_runtime.CudaProvision(
            platform=LINUX,
            directory=runtime_directory(paths.data, LINUX),
            provided=False,
            libraries=(),
        )

    class FakeWhisper:
        def __init__(self, model: str, *, device: str = "auto") -> None:
            events.append(f"transcriber:{device}")
            self.device = "cpu"
            self.model = model

    monkeypatch.setattr(cli_run, "prepare_cuda_runtime", preparing)
    monkeypatch.setattr(cli_run, "FasterWhisperTranscriber", FakeWhisper)
    job = JobConfig(
        input_path=Path("clip.mkv"),
        job_dir=tmp_path / "job",
        source_lang="ko",
        target_lang="en",
        model="tiny",
        device="auto",
    )

    prepared = cli_run._build_transcriber(job, app_paths(home=str(tmp_path / "home")))

    assert events == ["prepare:auto", "transcriber:auto"]
    assert prepared.cuda_attempted is True
    assert prepared.cuda_failure is None


def test_explicit_cuda_refuses_a_failed_provision_naming_the_missing_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []

    def failing(device: str, paths: AppPaths, **kwargs: Any) -> Any:
        events.append(f"prepare:{device}")
        raise CudaError("cannot provide libcudnn.so.9: no pinned CUDA runtime")

    def never(model: str, *, device: str = "auto") -> Any:
        events.append("transcriber")
        raise AssertionError("the transcriber must not be built after a refused provision")

    monkeypatch.setattr(cli_run, "prepare_cuda_runtime", failing)
    monkeypatch.setattr(cli_run, "FasterWhisperTranscriber", never)
    job = JobConfig(
        input_path=Path("clip.mkv"),
        job_dir=tmp_path / "job",
        source_lang="ko",
        target_lang="en",
        model="tiny",
        device="cuda",
    )

    with pytest.raises(cli_run.ConfigurationError, match=r"cannot provide libcudnn\.so\.9"):
        cli_run._build_transcriber(job, app_paths(home=str(tmp_path / "home")))
    assert events == ["prepare:cuda"]


def test_models_install_cuda_verifies_wheels_and_a_second_run_downloads_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    lock, _payloads, _urls = write_staged_lock(tmp_path, LINUX, file_urls=True)
    monkeypatch.setattr(cuda_runtime, "platform_key", lambda: LINUX)
    monkeypatch.setattr(cuda_runtime, "cuda_lock_path", lambda: lock)
    home = tmp_path / "home"

    code = main(["--home", str(home), "models", "install", "--cuda"])
    first = capsys.readouterr()

    assert code == 0, first.err
    assert "cuda12:" in first.out
    assert "sha256 verified" in first.out
    assert first.out.count("installed") == 2 + len(platform_libraries(LINUX))
    assert "verified 2 CUDA runtime wheels" in first.out
    directory = runtime_directory(home / "data", LINUX)
    for package in WHEEL_PACKAGES:
        for name in platform_libraries(LINUX, package):
            assert (directory / name).read_bytes() == library_bytes(package, name)
    assert not list((home / "data" / "models").glob("**/*.onnx"))

    for source in (tmp_path / "wheels").iterdir():
        source.unlink()
    second_code = main(["--home", str(home), "models", "install", "--cuda"])
    second = capsys.readouterr()

    assert second_code == 0, second.err
    assert "downloading" not in second.err
    assert second.out.count("cached") == 2 + len(platform_libraries(LINUX))
    assert "installed " not in second.out
    assert "verified 2 CUDA runtime wheels" in second.out
