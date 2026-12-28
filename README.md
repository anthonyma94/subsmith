# subsmith

## What it is

subsmith is a command line tool that turns a video file, or a directory of them, into
timed and translated subtitle files. Speech recognition and on-screen text recognition
run on your machine; translation goes to an OpenAI-compatible endpoint you configure.

### Features

- **Every operation has a verb.** `run`, `watch`, `settings`, `models`, `languages`,
  `probe`, `inspect` and `status` are the whole surface, and every verb exits with named
  exit codes. `run`, `languages`, `probe`, `inspect` and `status` accept `--json` for
  machine-readable output.
- **A list of targets, no source language.** Probing and speech recognition run once per
  video; every decoded line is labelled with its language and routed, and translation,
  fitting and writing run once per target language.
- **Output naming and placement you choose.** `output.name` selects `plex`, `jellyfin`,
  `iso` or `plain` naming, and `output.location` writes beside the video or into a
  `Subs` folder. A deliverable is an `.srt` and a styled `.ass` file, selected by
  `output.format`.
- **Watch mode with a skip rule.** `watch` follows configured glob patterns and generates
  a subtitle only for a target language that is genuinely missing: no sidecar, no
  embedded subtitle track in that language, and no burned-in captions in its script.
- **On-screen text.** Local OCR reads text in the picture, discards dialogue captions,
  and translates what remains as timed text above the dialogue.
- **Pinned models, verified on install.** `models install` downloads the on-screen
  models from pinned locks and verifies every byte; `--whisper` also fetches a speech
  model, and `--cuda` provisions the pinned CUDA 12 runtime (cuBLAS and cuDNN 9) for this
  platform.
- **Packaged for Windows, Linux and containers.** Windows and Linux archives
  (`subsmith-windows-x64.zip`, `subsmith-linux-x64.tar.gz`), a CPU container image and a
  CUDA container image built from `Dockerfile.cpu` and `Dockerfile.cuda`, and a Nix flake
  with a NixOS module.

## Installation

subsmith ships as Windows and Linux archives, two container images and a Nix flake, and
installs from source on Python 3.14.

### Windows and Linux archives

Each tagged release attaches `subsmith-windows-x64.zip` for Windows x64 and
`subsmith-linux-x64.tar.gz` for Linux x64. Both carry the `subsmith-cli` executable and a
decode-only ffmpeg with software AV1 decoding, so no Python installation is needed.

Extract the archive and run the executable inside its `subsmith-cli` directory:

```bash
# Linux
tar -xzf subsmith-linux-x64.tar.gz
./subsmith-cli/subsmith-cli --version

# Windows PowerShell
Expand-Archive subsmith-windows-x64.zip -DestinationPath .
.\subsmith-cli\subsmith-cli.exe --version
```

### Container images

Each tagged release publishes two images to the GitHub container registry,
`ghcr.io/anthonyma94/subsmith:vX.Y.Z-cpu` and `ghcr.io/anthonyma94/subsmith:vX.Y.Z-cuda`,
and `ghcr.io/anthonyma94/subsmith:cpu` / `:cuda` for the latest release. Both images share
one base stage and the same installed package: `Dockerfile.cpu` and `Dockerfile.cuda`
differ only in comments, and neither bakes in the CUDA runtime. Both run `subsmith-cli
--home /app`, keep runtime state under `/app/config`, `/app/data` and `/app/state`, and
keep the installed code read-only under `/opt/app`. The default command is `watch`.

Pull either image:

```bash
docker pull ghcr.io/anthonyma94/subsmith:cpu
docker pull ghcr.io/anthonyma94/subsmith:cuda
```

To build them yourself from the repository root instead:

```bash
docker build -f Dockerfile.cpu -t subsmith:cpu .
docker build -f Dockerfile.cuda -t subsmith:cuda .
```

Keep application state in a host directory mounted at `/app`, and the media library as
its own mount:

```bash
mkdir -p /srv/subsmith
docker run --rm -v /srv/subsmith:/app subsmith:cpu settings init
# edit /srv/subsmith/config/settings.toml, then start the watcher
docker run --rm -v /srv/subsmith:/app -v /srv/media:/media subsmith:cpu watch
```

The CUDA image takes the same arguments as `subsmith:cpu` above, with the tag replaced
by `subsmith:cuda` and `--gpus all` added. Neither image carries the cuBLAS and cuDNN
wheels: the first GPU run fetches the pinned CUDA 12 runtime from PyPI, verifies it
against `cuda.lock` and keeps it under `/app/data`, and `subsmith-cli --home /app models
install --cuda` provisions it ahead of time. On a machine without a usable CUDA runtime,
recognition runs on the CPU with one warning.

### Nix flake

The flake exposes the package as `packages.default` and a NixOS module
`nixosModules.default`. The package installs the Linux archive pinned by
`packaging/release-archive.json` (the release version, its tag URL and the archive sha256),
so it carries the same bundled decoder and Python runtime as the download. Follow the
system's nixpkgs:

```nix
{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    subsmith = {
      url = "github:anthonyma94/subsmith";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = { self, nixpkgs, subsmith, ... }: {
    nixosConfigurations.forge = nixpkgs.lib.nixosSystem {
      system = "x86_64-linux";
      modules = [
        ./configuration.nix
        subsmith.nixosModules.default
        { programs.subsmith.enable = true; }
      ];
    };
  };
}
```

`programs.subsmith.package` overrides the package, for example to use a build from another
flake input. The release workflow records each published Linux archive in
`packaging/release-archive.json` on `main`, so `nix flake update` moves the package to the
latest recorded release. `nix build github:anthonyma94/subsmith` builds the package for
`x86_64-linux`, whose `bin/subsmith-cli` starts and prints its version. The package puts
`/run/opengl-driver/lib` on the RUNPATH of its executables and bundled shared libraries so
a GPU run finds the driver's `libcuda.so.1` on NixOS without `LD_LIBRARY_PATH`; the CUDA
runtime libraries it also needs are fetched on the first GPU run.

The release workflow creates the `v<version>` tag on the commit that pins that release, so
pinning the flake input to a tag installs that release:

```nix
subsmith.url = "github:anthonyma94/subsmith/v0.3.0";
```

Tags made before the pin flow (`v0.1.0` and `v0.2.0`) do not carry a pin and fetch the
latest release instead.

### From source

Python 3.14 and ffmpeg on `PATH` are required:

```bash
git clone https://github.com/anthonyma94/subsmith
cd subsmith
uv sync --frozen --python 3.14 --no-editable
.venv/bin/subsmith-cli --version
```

On Windows, the installed executable is `.venv\Scripts\subsmith-cli.exe`. `uv.lock` is
the lockfile for the Python environment, used by CI, contributors and the Nix flake.

### Development shell (Nix)

The flake also exposes a development shell with Python 3.14, ffmpeg, espeak-ng, the Qt
libraries, the runtime dependencies and the test tools (`ruff`, `mypy`, `pytest`,
`pytest-qt`, `hatchling`, `pyinstaller`):

```bash
nix develop
make check
make test-integration
```

The shell's Python environment is derived from `pyproject.toml` and `uv.lock` by
uv2nix, with `subsmith-cli` installed editable from the working tree. Qt falls back to
the offscreen platform when no display is present. `make check` runs the fast in-process
suite; `make test-integration` needs real subprocesses and repository tools, and
`make test-slow` needs ffmpeg, espeak-ng and the cached speech models.

For editors, the repository carries an `.envrc` with `use flake`; with direnv and
nix-direnv installed, entering the directory loads the same shell automatically, which
is what the VS Code direnv extension uses to find the interpreter and tools.

## Usage

Every command is a verb after `subsmith-cli`. `subsmith-cli help` and `subsmith-cli --help`
(or `-h`) print one top-level page with every verb, the global flags, an example per common
workflow and the exit codes; `subsmith-cli help <verb>` prints that verb's help. `--home
<dir>` before the verb moves config, data and state under one directory; `--verbose` adds
third-party logs and per-step timings; `--quiet` keeps errors and final paths only;
`--version` prints the version.

### Write and check the settings file

`subsmith-cli settings init` writes a commented default `settings.toml` at the platform
config location (`~/.config/subsmith/settings.toml` on Linux,
`%LOCALAPPDATA%\subsmith\settings.toml` on Windows, or `<home>/config/settings.toml` with
`--home`) without replacing an existing file. `subsmith-cli settings show` prints the
resolved values with secrets masked, and `--reveal` prints them. `subsmith-cli settings
check` validates the file and names any offending key and line:

```bash
subsmith-cli settings init
subsmith-cli settings check
```

The file holds one `[translate]` table for your OpenAI-compatible endpoint: `base_url`,
`model` and `api_key`. The `api_key` may be a whole-value reference `{env:NAME}` or
`{file:PATH}`, so no secret has to be written into the file.

### Transcribe and translate a video

```bash
subsmith-cli run --target en /media/drama/holiday.mkv
```

`--target` may be repeated for several target languages; without it the run uses
`output.target_languages` from the settings file. With the default `[output]` values
(`format = "both"`, `name = "plex"`, `location = "same_dir"`) that run writes
`/media/drama/holiday.en.srt` and `/media/drama/holiday.en.ass` beside the video.

The job keeps its working files in a job directory under the app data `jobs` directory
(`$XDG_DATA_HOME/subsmith/jobs` on Linux, `%LOCALAPPDATA%\subsmith\jobs` on Windows,
`<home>/data/jobs` with `--home`), named by a generated 32 character hex id; `--job-dir`
names the directory for one video instead. It holds `probe.json` and `audio.wav`,
`segments.json` and `glossary.tsv`, `translated.json`, `cues.json`, and the report
`qa.json`. These are job state; only the `.srt` and `.ass` files are deliverables.

A run shows step progress: every step line opens with the step count and a plain caption of
what the program is doing (`subsmith-cli: 3/9 transcribing the speech: ...`), with the
percent and per-phase ETA once that phase has two samples spanning at least one second, and
`estimating` before that. The transcribe steps name their phases (`downloading model`,
`loading model`, `recognizing`); a phase change resets the line instead of holding the
previous phase at 100%. Before step 1
one prelude line covers device setup and on-screen model preparation. On a terminal one line
updates in place; when stdout is piped or `--json` is set, it prints one line per finished
step, phase change and throttled running line. A step with no measured source (such as the
single-call glossary step) shows elapsed and `estimating` instead of a percent. `--json`
stage events carry `stage`, `stage_id`, `pass`, `caption`, `phase`, `step`, `total`,
`fraction`, `eta_ms` and `elapsed_ms`. A successful run ends with one line after its last
`wrote` line, `subsmith-cli: finished in 2m14s`, giving the wall time of the whole
invocation; `--quiet` drops that line, and `--json` emits a `finished` event with
`elapsed_ms` on stdout while the human line goes to stderr.

### GPU transcription and on-screen text

`transcribe.device` decides whether a run fetches the CUDA runtime. With `device = "auto"`
(the default), a run downloads the pinned cuBLAS and cuDNN 9 wheels from PyPI on first use
when an NVIDIA card is present and the libraries are missing, verifies every byte against
`cuda.lock`, unpacks the shared libraries under `<data>/runtime/cuda12/<platform>`, and
preloads them before CTranslate2 loads a model, so the run transcribes on the GPU. An
explicit `device = "cuda"` takes the same GPU path even when card detection cannot see a
card, and refuses when the libraries cannot be provided. `device = "cpu"` never downloads
the runtime, and a machine that already carries the libraries needs no download. The
libraries are NVIDIA's, fetched from PyPI, and are bundled in neither the archives nor the
container images; `subsmith-cli models install --cuda` provisions them ahead of time.

`onscreen.device` applies the same three values to on-screen text reading, and defaults to
`auto`. On a machine with an NVIDIA card, `auto` provisions the same CUDA 12 runtime plus
the pinned CUDA 12 helper wheels ONNX Runtime needs and the verified `onnxruntime-gpu`
wheel, preloads the libraries before either OCR session opens, and reads on the GPU when
ONNX Runtime lists the CUDA provider; when the card is absent, provisioning fails, or a
CUDA session falls back to CPU, the stage reads on the CPU and prints one warning naming
the cause. `cpu` opens the CPU provider only and fetches no CUDA library and no GPU package,
also on a machine with a card. An explicit `cuda` with no usable CUDA refuses before a frame
is read, naming the missing library or driver, and writes no deliverable. Every fetched
wheel is pinned by size and sha256 in `cuda.lock`; the GPU `onnxruntime` package is
extracted under `<data>/runtime/onnxruntime-gpu/<platform>` and placed ahead of the installed
CPU package on the import path for that run only, so a CPU install carries no GPU package
and a second run downloads nothing. A GPU on-screen run picks the server-sized recogniser
where the source language profile names one and the mobile build otherwise; a CPU or
fallback run always uses mobile.

Flags that change one run:

- `--job <file>` runs from a `job.json` instead of a video, and `--job-dir <dir>` names
  the job directory.
- `--context` supplies scene context for the translator.
- `--overwrite` replaces an existing deliverable, keeping the previous file as `.bak`.
- `--regenerate` generates even when the video already carries an embedded subtitle track
  for a target language. On a terminal `run` asks first; without a terminal or under
  `--json` it does not generate by default and the event names `--regenerate`.
- `--json` emits one JSON object per event on stdout and moves human lines to stderr.

### Watch a directory

```bash
subsmith-cli watch /media/drama
```

`watch.include` in the settings file holds absolute glob patterns to watch; a path given
on the command line joins them for that run only and is never written back. `watch` uses
`output.target_languages` and generates only for a target language the skip rule finds
missing; the language of each spoken line is detected automatically. `--force` processes a
video the skip rule would skip, and `--once` reconciles one pass and exits.

### Models and other verbs

| command | what it does |
|---|---|
| `subsmith-cli models install` | Resolves the model pins in a source checkout and downloads the on-screen models for the shipped language profiles, verifying every file. `--lang <tag>` narrows it to one profile, `--whisper <name>` also fetches a speech model, and `--cuda` provisions the pinned CUDA 12 runtime (cuBLAS and cuDNN 9) for this platform; with no other selector it installs only that runtime. Without `--server` or `--mobile` the variant follows the machine: an NVIDIA card or an accelerator ONNX Runtime provider installs the server recogniser where the language has one, and anything else installs the mobile build. |
| `subsmith-cli models status` | Lists the models already installed, without downloading; `models dir` prints the model directory. |
| `subsmith-cli languages` | Lists the shipped languages with their tags and names. Pass a language tag to filter to that one language, or `--json` for one object per language with `tag` and `name`. |
| `subsmith-cli probe <video> --target en` | Prints a video's streams and the skip rule's verdict for each target without creating a job directory or extracting audio. |
| `subsmith-cli inspect <job_dir>` | Reports each artifact of a job directory as valid, missing or invalid, and prints the fields of each target's `qa.json`. |
| `subsmith-cli status` | Reports whether every watched root reconciled within two intervals, and exits non-zero when one is stale. |
