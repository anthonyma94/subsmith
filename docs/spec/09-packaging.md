# Lane 09: packaging

One downloadable artifact per platform with no Python required, plus a Nix package for
the maintainer's own machine.

## Inputs

A tagged commit.

## Outputs

`subsmith-windows-x64.zip`, `subsmith-linux-x64.tar.gz`, a nix flake with a
`packages.default`, and release notes.

## Design notes

PyInstaller in `onedir` mode. `--onefile` is not used: it unpacks to a temp directory on
every launch. The Windows build bundles ffmpeg and excludes `x264`, `x265`, and other
GPL-only components, since the app only decodes and resamples audio.

faster-whisper wheels ship CTranslate2, which needs the CUDA runtime and cuDNN for GPU
execution. The Windows build lists them as an optional download, and the app reports a
clear message when GPU libraries are missing and falls back to CPU. Models are never
bundled; they download on first use into the app data directory.

App data lives under one `subsmith` directory per platform. `platformdirs` is called with
`appname="subsmith"` and `appauthor=False`, so Windows gets `%LOCALAPPDATA%\subsmith`
rather than a vendor level or a repeated app name, and Linux gets the XDG data, config
and state roots (`~/.local/share/subsmith`, `~/.config/subsmith`,
`~/.local/state/subsmith`). The leaves are `settings.toml`, `jobs/`, `models/` and
`logs/`; job directories are generated 32 character hex ids and carry a lock. Models
download under `models/`, never a separate cache root. Nothing is written beside the
executable, which on Windows is read-only under `Program Files`.

CI matrix: `windows-latest` and `ubuntu-latest`, each running `make check` and then the
build. macOS is absent until asked for.

The Nix flake wraps the same package with `wrapQtAppsHook` and takes ffmpeg from
nixpkgs. `python3Packages.pyside6` is available in nixpkgs.

## Acceptance assertions

- PK9.1 CI builds both artifacts from a tag and attaches them to a GitHub release.
- PK9.2 The Windows artifact runs on a machine with no Python installed and opens the
  job screen.
- PK9.3 The bundled ffmpeg reports no `--enable-libx264` or `--enable-libx265`, and the
  build contains no GPL-only binary from ffmpeg.
- PK9.4 `nix build` produces a binary that starts and reports its version.
- PK9.5 A missing GPU runtime produces a warning and a CPU run, not a crash.
- PK9.6 `make check` runs in CI on both runners and its exit code gates the build.
- PK9.7 The Linux artifact declares its webkit or Qt dependency set in the release notes,
  or bundles it; the choice is stated, not implied.
- PK9.8 The app writes only under one `subsmith` directory per platform
  (`%LOCALAPPDATA%\subsmith` on Windows; the XDG data, config and state roots on Linux),
  with no vendor level and no state beside the executable.
