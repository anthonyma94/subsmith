"""Reject a bundled ffmpeg that carries a GPL-only component.

The desktop archive only decodes and resamples audio, so the ffmpeg built into it must be
an LGPL build with no x264, x265 or other GPL-only library. This check reads the binary's
own configure line and walks the bundle for a GPL-only shared library, so a build that
configured one in fails before the archive is written.

A dependency wheel can bring its own shared libraries with an auditwheel hash in the name
(PyAV's libx264-<hash>.so.165, for example). Those are the wheel's codecs, not the ffmpeg
this project built and linked statically, so the bundle walk skips hash-mangled names and
still rejects an unmangled library a GPL ffmpeg build would place beside its binary.
"""

import re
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
FORBIDDEN_LIBRARY_PREFIXES: tuple[str, ...] = (
    "libx264",
    "libx265",
    "libxvid",
    "libxavs",
    "libxavs2",
    "libdavs2",
)
MANGLED_WHEEL_LIBRARY = re.compile(r"^lib[^/]+-[0-9a-f]{8}\.so(?:\.|$)")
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


def verify_bundle(
    bundle: Path,
    ffmpeg: Path,
    *,
    configuration: str | None = None,
    runner: Runner | None = None,
) -> None:
    """Raise ``FfmpegViolation`` when the build flags or a bundled library are GPL-only."""
    config = build_configuration(ffmpeg, runner) if configuration is None else configuration
    enabled = [flag for flag in FORBIDDEN_FLAGS if flag in config]
    if enabled:
        raise FfmpegViolation(f"bundled ffmpeg was built with {', '.join(enabled)}")
    for path in sorted(bundle.rglob("*")):
        if not path.is_file():
            continue
        if not path.name.startswith(FORBIDDEN_LIBRARY_PREFIXES):
            continue
        if MANGLED_WHEEL_LIBRARY.match(path.name):
            continue
        raise FfmpegViolation(f"GPL-only ffmpeg component in the bundle: {path.name}")


def main(argv: Sequence[str] | None = None) -> int:
    """Check a bundle directory against the ffmpeg binary it ships."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) != 2:
        print("usage: verify_ffmpeg.py <bundle-dir> <ffmpeg-binary>", file=sys.stderr)
        return 2
    bundle, ffmpeg = Path(arguments[0]), Path(arguments[1])
    try:
        verify_bundle(bundle, ffmpeg)
    except FfmpegViolation as error:
        print(f"verify_ffmpeg: {error}", file=sys.stderr)
        return 1
    print(f"verify_ffmpeg: {ffmpeg} is decode-only and carries no GPL-only library")
    return 0


if __name__ == "__main__":  # pragma: no cover - the build script calls main
    raise SystemExit(main())
