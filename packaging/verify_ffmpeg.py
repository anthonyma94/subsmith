"""Check that a bundled ffmpeg is decode-only and the bundle adds no GPL-only library.

The desktop archive decodes video stills and audio, so the ffmpeg this project builds
and bundles is an LGPL build with no x264, x265 or other GPL-only component. Software AV1
decoding is required for on-screen text: FFmpeg's in-tree `av1` decoder is hardware-only,
so the build links the static dav1d (BSD-2-Clause) through `--enable-libdav1d`. This check
reads the binary's own configure line, refuses a GPL or non-free flag, and refuses a build
without `--enable-libdav1d`.

The bundle also carries PyAV, the `av` wheel faster-whisper imports to decode audio. That
wheel ships its own libavcodec with libx264 and libx265 as dependencies in its av.libs
directory, and `import av` fails when those two files are removed, so the archive
redistributes them under the hashed names the PyPI wheel uses. The Linux and Windows
wheels of the pinned av 18.1.1 release name those files differently, and both pairs are
pinned below. They are the only GPL-only libraries the bundle walk allows: the walk accepts
them inside an av.libs directory and as the duplicate PyInstaller places beside it when
that duplicate matches the wheel's file. Every other GPL-prefixed library is refused,
hashed or not.
"""

import hashlib
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

# Flags that turn an LGPL ffmpeg into a GPL or non-free build, or enable an encoder this
# tool never calls.
FORBIDDEN_FLAGS: tuple[str, ...] = (
    "--enable-gpl",
    "--enable-version3",
    "--enable-nonfree",
    "--enable-libx264",
    "--enable-libx265",
)
# Software AV1 decoding for sampled stills depends on this configure flag.
REQUIRED_FLAGS: tuple[str, ...] = ("--enable-libdav1d",)
FORBIDDEN_LIBRARY_PREFIXES: tuple[str, ...] = (
    "libx264",
    "libx265",
    "libxvid",
    "libxavs",
    "libxavs2",
    "libdavs2",
)
# Auditwheel renames the shared libraries inside the Linux wheel with an eight-hex-digit
# hash, and the Windows wheel builder names its DLLs with a different hash, so these are
# the exact files the pinned av 18.1.1 wheels install on each platform. A new av release
# makes the walk refuse the renamed files until the names are verified and updated here.
PYAV_WHEEL_GPL_LIBRARIES: tuple[str, ...] = (
    "libx264-3d1f6fe9.so.165",
    "libx265-8033038c.so.217",
    "libx264-165-fa4704cd96c1cfad651b35f85fcc2ee4.dll",
    "libx265-02d87303439643618a5478d59627aaf7.dll",
)
PYAV_WHEEL_LIBRARY_DIRECTORY = "av.libs"
Runner = Callable[[Sequence[str]], tuple[int, str, str]]


class FfmpegViolation(Exception):
    """The bundled ffmpeg is not the decode-only LGPL build the archive promises."""


def _run(argv: Sequence[str]) -> tuple[int, str, str]:
    result = subprocess.run(argv, capture_output=True, text=True, check=False)
    return result.returncode, result.stdout, result.stderr


def build_configuration(ffmpeg: Path, runner: Runner | None = None) -> str:
    """The configure line ffmpeg reports for itself, or a violation naming the failure."""
    run = _run if runner is None else runner
    code, out, err = run([str(ffmpeg), "-buildconf"])
    if code != 0:
        detail = err.strip() or out.strip() or "no output"
        raise FfmpegViolation(f"{ffmpeg}: -buildconf exited {code}: {detail}")
    return out


def _wheel_library_copies(bundle: Path) -> dict[str, Path]:
    """The PyAV wheel's own copy of each allowed codec library inside the bundle."""
    copies: dict[str, Path] = {}
    for name in PYAV_WHEEL_GPL_LIBRARIES:
        for path in sorted(bundle.rglob(name)):
            if path.is_file() and path.parent.name == PYAV_WHEEL_LIBRARY_DIRECTORY:
                copies[name] = path
                break
    return copies


def _matches_wheel_file(path: Path, wheel_copy: Path) -> bool:
    """Whether ``path`` is the wheel's file: the same inode, or the same bytes as a copy."""
    if os.path.samefile(path, wheel_copy):
        return True
    if path.stat().st_size != wheel_copy.stat().st_size:
        return False
    return hashlib.sha256(path.read_bytes()).digest() == hashlib.sha256(
        wheel_copy.read_bytes()
    ).digest()


def verify_bundle(
    bundle: Path,
    ffmpeg: Path,
    *,
    configuration: str | None = None,
    runner: Runner | None = None,
) -> tuple[str, ...]:
    """Refuse GPL-only libraries outside PyAV's codecs; return the exempted file names."""
    config = build_configuration(ffmpeg, runner) if configuration is None else configuration
    enabled = [flag for flag in FORBIDDEN_FLAGS if flag in config]
    if enabled:
        raise FfmpegViolation(f"bundled ffmpeg was built with {', '.join(enabled)}")
    missing = [flag for flag in REQUIRED_FLAGS if flag not in config]
    if missing:
        raise FfmpegViolation(
            f"bundled ffmpeg is missing {', '.join(missing)}; AV1 stills would not decode"
        )
    wheel_copies = _wheel_library_copies(bundle)
    exempted: set[str] = set()
    for path in sorted(bundle.rglob("*")):
        if not path.is_file():
            continue
        if not path.name.startswith(FORBIDDEN_LIBRARY_PREFIXES):
            continue
        if (
            path.name in PYAV_WHEEL_GPL_LIBRARIES
            and path.parent.name == PYAV_WHEEL_LIBRARY_DIRECTORY
        ):
            exempted.add(path.name)
            continue
        wheel_copy = wheel_copies.get(path.name)
        if wheel_copy is not None and _matches_wheel_file(path, wheel_copy):
            continue
        raise FfmpegViolation(f"GPL-only ffmpeg component in the bundle: {path.name}")
    return tuple(sorted(exempted))


def main(argv: Sequence[str] | None = None) -> int:
    """Check a bundle directory against the ffmpeg binary it ships."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) != 2:
        print("usage: verify_ffmpeg.py <bundle-dir> <ffmpeg-binary>", file=sys.stderr)
        return 2
    bundle, ffmpeg = Path(arguments[0]), Path(arguments[1])
    try:
        exempted = verify_bundle(bundle, ffmpeg)
    except FfmpegViolation as error:
        print(f"verify_ffmpeg: {error}", file=sys.stderr)
        return 1
    accepted = (
        f"; GPL-only libraries accepted from PyAV's wheel: {', '.join(exempted)}"
        if exempted
        else ""
    )
    print(f"verify_ffmpeg: {ffmpeg} is decode-only{accepted}")
    return 0


if __name__ == "__main__":  # pragma: no cover - the build script calls main
    raise SystemExit(main())
