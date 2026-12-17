"""Build the desktop archives from the PyInstaller spec.

PyInstaller produces a onedir tree; this script checks the bundled ffmpeg before packaging
the tree, then writes the named archive for the host platform into ``dist``. CI calls this
per runner; the archive names are part of the release contract.
"""

import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

from bundle_layout import CONTENTS_DIRECTORY
from verify_ffmpeg import FfmpegViolation, verify_bundle

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "packaging" / "subsmith.spec"
WINDOWS_ARCHIVE = "subsmith-windows-x64.zip"
LINUX_ARCHIVE = "subsmith-linux-x64.tar.gz"


def archive_name(platform: str) -> str:
    """The release archive name for ``windows`` or ``linux``."""
    if platform == "windows":
        return WINDOWS_ARCHIVE
    if platform == "linux":
        return LINUX_ARCHIVE
    raise ValueError(f"unsupported platform {platform!r}; expected 'windows' or 'linux'")


def build(dist: Path, *, work: Path | None = None, ffmpeg_dir: Path | None = None) -> Path:
    """Run PyInstaller onedir, verify the bundle, and write the platform archive."""
    platform = "windows" if sys.platform == "win32" else sys.platform
    archive = dist / archive_name(platform)
    build_dir = dist / "subsmith-cli"
    if build_dir.exists():
        shutil.rmtree(build_dir)
    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--distpath",
        str(dist),
        "--workpath",
        str(work or ROOT / "build" / "pyinstaller"),
        str(SPEC),
    ]
    subprocess.run(command, check=True, cwd=ROOT)
    binary = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
    ffmpeg = build_dir / CONTENTS_DIRECTORY / binary
    verify_bundle(build_dir, ffmpeg)
    if archive.exists():
        archive.unlink()
    if sys.platform == "win32":
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipped:
            for path in sorted(build_dir.rglob("*")):
                zipped.write(path, Path("subsmith-cli") / path.relative_to(build_dir))
    else:
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(build_dir, arcname="subsmith-cli")
    return archive


def main(argv: list[str] | None = None) -> int:
    """Build into ``--dist`` (default dist/), returning 2 on a bad usage and 1 on refusal."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    dist = ROOT / "dist"
    usage = "usage: build.py [--dist <dir>]"
    if arguments:
        if len(arguments) != 2 or arguments[0] != "--dist":
            print(usage, file=sys.stderr)
            return 2
        dist = Path(arguments[1]).resolve()
    try:
        archive = build(dist)
    except ValueError as error:
        print(f"packaging.build: {error}", file=sys.stderr)
        print(usage, file=sys.stderr)
        return 2
    except (FfmpegViolation, subprocess.CalledProcessError, FileNotFoundError) as error:
        print(f"packaging.build: {error}", file=sys.stderr)
        return 1
    print(f"built {archive}")
    return 0


if __name__ == "__main__":  # pragma: no cover - called from CI
    raise SystemExit(main())
