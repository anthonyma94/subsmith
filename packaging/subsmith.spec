# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the desktop CLI archives.

Built onedir, never onefile: onefile unpacks to a temporary directory on every launch, and
watch spawns one child per job, so that cost would be paid per file. The bundle carries
ffmpeg and ffprobe from SUBSMITH_FFMPEG_DIR (default packaging/ffmpeg/bin), excludes
every Qt module, because v1 has no window, and bundles both lock files and the package's
`__init__.py`: the wheel installs `cuda.lock` and `models.lock` beside the module, the
frozen CLI reads them from there, and the Nix flake reads the release's version from the
archive.
"""

import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent
sys.path.insert(0, str(ROOT / "packaging"))
from bundle_layout import CONTENTS_DIRECTORY

FFMPEG_DIR = Path(os.environ.get("SUBSMITH_FFMPEG_DIR", str(ROOT / "packaging" / "ffmpeg" / "bin")))

# faster-whisper loads its Silero VAD model from the `assets` directory beside its modules
# (`faster_whisper.utils.get_assets_path`), so the packaged CLI needs that data inside the
# bundle or voice-activity detection fails with NO_SUCHFILE on the first fresh job.
FASTER_WHISPER = importlib.util.find_spec("faster_whisper")
if FASTER_WHISPER is None or FASTER_WHISPER.origin is None:
    raise RuntimeError("faster_whisper is not installed; install the project before building")
FASTER_WHISPER_ASSETS = Path(FASTER_WHISPER.origin).resolve().parent / "assets"

ffmpeg_binaries = [
    (str(path), ".") for path in sorted(FFMPEG_DIR.glob("*")) if path.is_file()
]

a = Analysis(
    [str(ROOT / "packaging" / "entry.py")],
    pathex=[str(ROOT / "src")],
    binaries=ffmpeg_binaries,
    datas=[
        (str(ROOT / "models.lock"), "subsmith"),
        (str(ROOT / "cuda.lock"), "subsmith"),
        (str(ROOT / "src" / "subsmith" / "__init__.py"), "subsmith"),
        (str(FASTER_WHISPER_ASSETS), "faster_whisper/assets"),
    ],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["PySide6", "shiboken6", "PyQt5", "PyQt6", "tkinter"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="subsmith-cli",
    contents_directory=CONTENTS_DIRECTORY,
    debug=False,
    strip=False,
    upx=False,
    console=True,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="subsmith-cli",
)
