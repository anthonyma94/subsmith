# subsmith: design

2026-12-03. Status: draft for review.

## Intent

Turning a video into usable subtitles is a five stage job, and every stage has a way to
go quietly wrong: the container carries a start offset, the recognizer respells the same
name four ways, the translation no longer fits the cue it belongs to, and the shaping
drifts against the audio. Done once, carefully, a person gets it right. Done fifty times,
nobody does.

subsmith is that pipeline as a desktop application. A user picks a video, picks a source
and a target language, optionally describes what the video is, presses start, and gets an
SRT and a styled ASS they can watch with; the working files stay in the job directory
rather than being offered as outputs. Speech recognition runs locally.
Translation is a request to whichever OpenAI-compatible endpoint they configure.

The design is shaped by two failures an earlier run of the same pipeline produced, and
both are requirements rather than footnotes:

1. **Sync drift.** Subtitles arrived slightly out of time. The causes are known (container
   start offsets, pre-trimmed audio, coarse segment timestamps) and are handled in the
   timing model below.
2. **Truncation.** Translation lost detail because text was chopped to a width. The fix
   is to fit text by restructuring rather than deleting, and to log any deletion.

## Who it is for

- **Someone subtitling media they own**, on Windows or Linux, with an NVIDIA GPU when
  they have one. Their source is Korean today because that is the first language pair
  shipped, not because the application is Korean.
- **A contributor adding a language, a backend or a packaging target.** The profile
  files, the protocols and the lane specs exist so that does not require reading the
  whole pipeline first.
- **Anyone who clones the repo**, on either platform, pointing it at their own endpoint
  and key.

Those second and third users are why v1 ships a settings screen, a configurable endpoint,
language rules as data rather than code, and a Windows artifact that does not need Python
installed.

## Goals

- One job from file to SRT without a terminal.
- Timestamps that are right, and a QA report that proves it.
- Translation that keeps detail, and a log of any place it did not.
- Language support that is data, not code: a new pair is a TOML file and a golden test.
- Installable on Windows by download, on NixOS by flake.
- A codebase an outside contributor can run with one command.

## Non-goals

- In-app playback, subtitle editing, keyframes, waveform. The cue table plus the system
  player covers v1 review.
- Burned-in subtitle OCR. A working recipe exists; it needs a vision model and belongs in
  a later lane.
- Diarization and speaker labels.
- macOS.
- URL or streaming input, and any bundled downloader. Site extractors break weekly and
  would turn every release into a chase.
- A user-facing glossary editor.
- Any hosted service. No server component, no account.

## Anti-goals

Things that make the project a failure even if it runs:

- A subtitle file with silently dropped content.
- Drift above 200 ms that the user has to find by eye.
- A Windows user who has to install Python.
- A pipeline that only works with one provider's API shape.
- A UI that freezes while the GPU works.
- Language rules buried in Python string literals.

## Constraints

- Python 3.14 is the implementation language. The pipeline's dependencies already live
  there (faster-whisper, PySide6, PyInstaller), and a compiled language would mean porting
  their semantics before writing the app.
- Qt widgets is the shell. Playback is likely to be wanted later and Qt makes it a
  widget, whereas a webview makes it a transcode pipeline or a rewrite.
- faster-whisper is the recognizer, so CTranslate2 is the engine. NVIDIA only on
  Linux and Windows; CPU fallback everywhere.
- GitHub for the repo, MIT license, public. FFmpeg must be packaged decode-only so no
  GPL obligation reaches users.
- CI has no GPU and no display, so everything must be testable headless and the CPU path
  is the one CI exercises.

## Approaches considered

**Language and shell.**

- *Rust plus Tauri, whisper-rs linked, ffmpeg sidecar.* Smallest install, tightest
  integration. Rejected: it means learning a new language while porting a pipeline whose
  semantics must be preserved, and the port would cost more than the app.
- *Go plus Wails, whisper.cpp through cgo.* Go is the easier language of the two, but
  cgo removes its cross-compile advantage and the Whisper bindings are thinner.
  Rejected for the same reason as Rust, with less upside.
- *Python plus pywebview plus React.* Best UI iteration speed for a team already fluent
  in TypeScript. Rejected:
  a webview cannot decode MKV, H.265, or AC3, so playback would mean a proxy transcode
  or a shell rewrite exactly when the feature is wanted.
- *Python plus PySide6 Qt widgets.* Chosen. Playback later is `QMediaPlayer` plus
  `QVideoWidget` in a layout, Qt 6's FFmpeg multimedia backend handles MKV and H.265
  without system plugins, and PyInstaller turns it into a Windows artifact.

**Process model.**

- *In-process threads.* Simplest, but a CUDA or CTranslate2 fault takes the window with
  it, cancel is cooperative, and the GIL complicates progress reporting. Rejected.
- *Worker subprocess with JSON lines.* Chosen. Cancel is a kill, resume is per stage,
  and the UI process never imports the heavy libraries.

**Packaging.**

- *Electron-shaped tooling.* Rejected with the webview.
- *PyInstaller onedir.* Chosen. One folder plus an installer, no Python for the user,
  and the same build works on both CI runners.
- *Nuitka.* Faster startup, much slower builds and a harder CI story. Not worth it at
  this size.

## Architecture

```
       +-----------------------------+
       |  Qt UI (ui/)                |
       |  job screen, cue table,     |
       |  settings, QProcess         |
       +--------------+--------------+
                      | argv + job.json, stdout JSON lines
       +--------------v--------------+
       |  worker (worker/)           |
       |  stage runner, resume,      |
       |  atomic writes              |
       +--------------+--------------+
                      |
   +------------------+------------------+-------------+
   |                  |                  |             |
 ingest            transcribe         translate      fit + write
 probe, extract    faster-whisper    OpenAI-compat   shaping, SRT, QA
 (ffmpeg)          (CTranslate2)     (openai sdk)    (pure functions)
```

Layering rule: `pipeline/` holds pure functions and protocols with no Qt and no network
construction; `worker/` owns the process and the stages; `ui/` owns widgets and knows
only the job description and the event stream.

Job directory, one per job, named by timestamp and source stem:

```
<jobs>/20261203-1730-title/
  job.json          input path, profiles, context, settings snapshot
  probe.json        container, streams, offsets, device, model
  audio.wav         16 kHz mono
  segments.json     ASR output with word times
  glossary.tsv      hidden working file
  translated.json   id to text, chunk and attempt
  cues.json         final cues plus adjustment log
  qa.json           metrics and warnings, shown in the UI
  title.en.srt      deliverable
  title.en.ass      deliverable
```

The two subtitle files are the deliverables. Every other file is job state that resume and
the cue table read; none is offered as an output.

## Decisions

### Timing: four places it can drift

1. **Container offset.** `format.start_time` and the audio stream's `start_time` are
   recorded at probe and added to every cue at write time. A fixture with a known
   offset is a test.
2. **Pre-trimmed audio.** Never trimmed. Whisper's own VAD trims internally and maps
   back to the input timeline; anything we trim ourselves loses that mapping.
3. **Segment boundaries.** `word_timestamps=True`, cue edges from word times. Segment
   times are too coarse and drift on long files.
4. **Shaping.** Merges recompute both ends, splits divide at word boundaries inside a
   gap, shortening moves only the end, display offset applies only at write.

QA measures it: max cue-to-word delta, overlap count, cues under the minimum duration,
and first speech onset from an energy VAD compared against the first cue start.

### Fitting: restructure, then condense, then trim

The translation prompt carries the cue duration and character budget, so most output
fits by construction. When it does not: split at a clause boundary if a gap allows,
extend into following silence up to the next cue minus 40 ms, condense with a dedicated
single-cue request, and only then trim, always logged with the cue id. A condense is
rejected if it loses a digit or a glossary term.

### Languages as data

`src/subsmith/languages/<code>.toml`:

```toml
code = "ko"
name = "Korean"
whisper_language = "ko"

[prompt]
source_rules = """
Keep -ssi, -nim, sunbae, oppa, unnie, noona, hyung, maknae, won romanized and attached.
Speech level is content: banmal and jondaemal change word choice and contractions.
Never add "sir" or "ma'am" to convey politeness.
"""

[cue]
max_chars_per_line = 42
max_lines = 2
max_cps = 21.0
min_duration_ms = 800
max_duration_ms = 7000
```

The target profile carries its own cue policy and its own prompt fragment, which is
where the no-em-dash rule lives for English. Composition order: base rules, source
fragment, target fragment, context, glossary, previous lines. A pair is valid when both
files exist; the app refuses a pair without both.

Korean to English is the first pair and the example above, not the product's identity.
The file shape carries any language, the pipeline never names one, and milestone M5
exists to prove that with a second pair.

### Translation protocol

Twenty cues per request, JSON object keyed by segment id, `json_object` response format,
pydantic validation against the exact id set, one retry with the validation error
appended, then per-id fallback. No timestamps in either direction. Chunks append to
`translated.json` as they finish. Provider portability comes from using the OpenAI
client against a configurable base URL, not from provider-specific features.

### Context

One free-text field per job. Prefilled from the filename and its folder, editable before
start, snapshotted into `job.json`. It goes in the
prompt as a scene-context block. It is the cheapest quality lever in the whole pipeline:
genre, expected audience, and known names all change register and terminology.

### Glossary

Hidden working file, no UI. Generated after the first recognition pass, extended into
the second as hotwords, injected into every translation prompt, audited against the
final SRT. Kept in the job directory so a later revision reuses it.

### Settings

A TOML file in the OS app-data directory, with environment overrides for CI and
scripting. Not QSettings, whose Windows registry storage makes the app hostile to
scripted use. The API key is stored plain with a visible warning in v1; a keyring is a
later improvement, not a v1 requirement.

### Queue

Sequential, one job at a time. Two jobs on one GPU are slower than one after the other,
and a queue of one keeps cancel, resume, and disk usage comprehensible.

## Screens

Job screen:

```
+------------------------------------------------------------+
| File: [ /home/me/show.mkv            ] [ Browse ] [ Drop   ]|
| From: [ Korean v ]   To: [ English v ]   Device: [ Auto v ] |
| Context:                                                    |
| +--------------------------------------------------------+ |
| | 2024 variety show. Cast: ... Audience: international    | |
| | viewers who do not know Korean TV conventions.          | |
| +--------------------------------------------------------+ |
| [ Start ]                                                   |
| Stages   probe ok | extract ok | transcribe 41% 12/29       |
|          [===============----------------------]  Cancel    |
+------------------------------------------------------------+
```

Cue table after a run:

```
+------+---------------+-------------------------------+-----------+
| #    | Start         | Text                          | Dur       |
+------+---------------+-------------------------------+-----------+
| 1    | 00:00:02,140  | (music)                       | 1.2s      |
| 2    | 00:00:04,020  | You came early today.         | 2.4s      |
+------+---------------+-------------------------------+-----------+
 [ Open in player ] [ Copy ]        Offset (ms): [ 0 ] [ Apply ]
```

Settings:

```
Endpoint  [ https://litellm.example/v1        ]
Model     [ edi/deepseek-v4.1-flash          ]
API key   [ ************************ ]  (stored in plain text)
Model     [ large-v3 v ]   Device [ auto v ]
Offset ms [ 0 ]   Jobs dir [ ~/.local/share/subsmith/jobs ]
```

## Testing

- Pure units first: cue shaper, SRT writer, glossary parser, chunker, prompt composer,
  response validator, settings precedence, offset application.
- `FakeTranscriber` and `FakeTranslator` behind protocols. No network in tests, no
  model download in the default run.
- One `slow` test: a 30 second fixture, real ffmpeg, tiny model on CPU, canned
  translation. This is the integration proof that runs on a GPU-less runner.
- UI tests with offscreen rendering; every UI change attaches PNGs to its pull request.
- `make check` is the gate: 0 pass, 1 wrong, 3 could not run.

## Milestones

- **M0** contract and this document, approved. Nothing else lands first.
- **M1** pipeline library and headless CLI: probe to SRT with fakes in tests.
- **M2** worker process, stages, resume, cancel.
- **M3** Qt job screen, settings, cue table.
- **M4** packaging: PyInstaller, CI matrix, nix flake.
- **M5** a second language pair, proving the profile mechanism.

## Risks

- **Windows GPU packaging.** CTranslate2 needs matching CUDA and cuDNN libraries. The
  app must degrade to CPU with a clear message. Mitigation: never make GPU the default
  assumption in tests or docs.
- **faster-whisper drift on long files.** Mitigation: word timestamps, offset recording,
  and the QA delta metric that turns an invisible problem into a number.
- **Endpoint variability.** Cheap OpenAI-compatible endpoints differ on `json_object`,
  temperature, and key format. Mitigation: validation and per-id fallback rather than
  trusting the response shape.
- **Qt bundle size.** A couple hundred megabytes. Accepted, since the alternative is a
  shell rewrite when playback lands.

## What is left to the builder

- Exact Qt widget choices and layout details, within the screens above.
- Chunk size (twenty) and retry policy (one validation retry) are defaults, adjustable
  by tests and evidence.
- Which candidate-extraction heuristics actually find proper nouns in a given source
  language.
- The Nix flake shape.

## Open decisions

Settled in the design, but each one is worth an explicit yes before implementation starts.

1. Glossary is automatic and hidden, no pause for review.
2. Queue is sequential.
3. Settings live in TOML, not QSettings.
4. Default model `large-v3`, turbo as an option.
5. Display offset applies at write time only.
6. v1 has no playback, but the layout reserves room for it.
7. The repo ships an SRT writer and a cue table rather than an ASS or VTT path.
