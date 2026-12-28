# Glossary

One entry per term, alphabetical. Each entry says what the term means and where the
behaviour that defines it lives in this tree. The code is the authority: when an entry and
the code disagree, the code is right and the entry is the defect.

A change that touches a term updates its entry in the same pull request, as `AGENTS.md`
requires.

## adjustment

One recorded change the fit stage makes to a cue, with a kind of `merge`, `split`, `extend`,
`condense` or `trim`. It carries the cue id so the change stays attributable, because a
silent truncation is the failure this project exists to prevent.

Where: `src/subsmith/pipeline/types.py` (`Adjustment`), `src/subsmith/pipeline/cues.py`

## app paths

The three roots the app writes under: `data`, `config` and `state`. Without `--home` each is
a single `subsmith` directory under its platform parent with no vendor level; with `--home`
they are `<home>/data`, `<home>/config` and `<home>/state`. The leaves inside every root are
fixed in `src/subsmith/paths.py`, so no two can differ only by case or collide with a
reserved Windows device name.

Where: `src/subsmith/paths.py` (`AppPaths`, `app_paths`)

## ASS

A subtitle file format written by `src/subsmith/pipeline/ass.py`, one event per cue, with
graphics lines first and dialogue lines after them. A cue that is all graphics uses the
`ScreenText` style; a mixed cue uses `Dialogue` and wraps only its graphics lines in an
inline override. Times are `H:MM:SS.cc` in centiseconds with unbounded hours; milliseconds
round half up onto the grid and a cue too short to survive it is refused. Writes are
atomic, and an existing file is kept unless the caller asks for the overwrite.

Where: `src/subsmith/pipeline/ass.py`

## attribution

A card that credits someone, as opposed to a card that says something. What counts as a
credit is language data carried by the language profile, so the onscreen modules hold no
vocabulary of their own. A label is one to three of the profile's credit words. It marks a
credit when the credited party follows it (after punctuation, after a connector word, or
after a bare space when the label ends with a space-separated tail), and also when the label
ends the card. A profile that declares no rule means every card is content.

Where: `src/subsmith/languages/attribution.py`, `src/subsmith/onscreen/classify.py`

## audio.wav

The extracted audio every recognition pass reads: 16 kHz, mono, `pcm_s16le`. Extraction is
one pass with no trimming, no loudnorm and no voice activity detection, because removing
silence would destroy the mapping back to the original timeline. `ingest` writes it beside
`probe.json`, and it exists only when ingest verified it.

Where: `src/subsmith/pipeline/ingest.py`

## audit flag

One line, or one cue, the final-output audit recorded in `qa.json` under `audit` as an
object with `id`, `kind`, `reason` and `fix`. `kind` is one of `uncovered` (no subtitle
text or no cue over the line), `invented` (a cue over no line, where `id` is the cue id),
`language` or `meaning`; `fix` is empty when the defect stayed unfixed, or `translated`,
`redecoded` or `rescued`. An audit flag is written for both the automatic fix and a line
the checks offer to the rescue helper, and a flag is never dropped when the fix fails.

Where: `src/subsmith/pipeline/audit.py` (`AuditFlag`), `src/subsmith/pipeline/qa.py`

## burned-in captions

Text rendered permanently into the picture, checked only after the sidecar and
embedded-track checks miss. The check samples every `sample_interval_s` capped at
`max_samples` and spread from the video's start to its end, hands only the lower band of
each frame to the target's OCR engine, and counts sampled frames carrying a line in the
target profile's script; the target is skipped when that share reaches `min_coverage`. A
run with no configured source (the default) reports `burned_in_ambiguous` and generates,
because captions cannot be attributed to a script; `detect` set to false reports it was off
and generates, and five consecutive OCR failures on one file report `burned_in_unavailable`
and generate.

Where: `src/subsmith/watch/burned.py` (`BurnedInChecker`, `BurnedInVerdict`),
`src/subsmith/languages/script.py` (`Script`), `src/subsmith/watch/loop.py` (`WatchLoop`)

## card

One piece of on-screen text held over time, either a graphic or an attribution. Identical
text on consecutive frames becomes one held card, while a card that disappears for a second
and comes back is two cards. A card starts at its first frame, is held at least 2200 ms and
never past 8000 ms, and stops 100 ms before a later card that would collide with it; cards
that start on the same frame are on screen together, so no collision stop applies between
them.

Where: `src/subsmith/onscreen/types.py` (`Card`), `src/subsmith/onscreen/grouping.py`

## chunk

One translation request: twenty segment ids with their text. The answer is keyed by the
string form of the id, and a payload that misses, adds or renumbers an id is rejected
wholesale. Nothing in the request or the answer carries a time.

Where: `src/subsmith/pipeline/translate.py` (`CHUNK_SIZE`)

## classifier

The rule that decides a fragment read from a frame is not on-screen content. A fragment
equal to the speech recognized in the same second is a dialogue caption and is discarded,
because speech recognition already carries that text. Case, spaces and punctuation are
dropped on both sides before comparing, and one character is not enough to count as evidence
of a caption; a fragment whose words merely appear inside a longer segment stays.

Where: `src/subsmith/onscreen/classify.py`

## clause mark

A character that ends a clause in a target language's text and that the fit stage prefers
as a split point: `_boundaries` offers the positions after the policy's clause marks before
plain word boundaries, nearest the proportional split point first. `clause_marks` on the
profile's cue settings defaults to the ASCII marks and the ellipsis, and a profile whose
script uses other clause punctuation lists its own.

Where: `src/subsmith/pipeline/cues.py` (`CLAUSE_MARKS`, `_boundaries`),
`src/subsmith/languages/profile.py` (`CueSettings`)

## codes

The language spellings a profile stores because they differ from its tag: `whisper` is the
recogniser's token, two or three lowercase letters; `aliases` are the strings containers
write; and `iso_639_2b` is the three-letter ISO 639-2/B code `iso` naming writes. The
two-letter ISO code is the tag's primary subtag, so no profile stores it. The alias map and
the ISO 639-2/B map are both generated from the profiles' claims, so a tag with no declared
code is refused by name, and two profiles that resolve to one language are refused.

Where: `src/subsmith/languages/profile.py`, `src/subsmith/languages/profiles/__init__.py`,
`src/subsmith/languages/iso639.py`

## condense

The fit stage passing exactly one cue's text to a hook that asks a model for a shorter
version of the same line. The hook owns the context, the glossary and the network; the fit
stage only judges the answer against the cue policy and records it as a `condense`
adjustment on that cue.

Where: `src/subsmith/pipeline/cues.py` (`CondenseHook`)

## container offset

The start time the source container reports for its audio, recorded once at probe. It is
applied to the written subtitle only and never to the cue table, so the cue table stays on
the audio timeline.

Where: `src/subsmith/pipeline/ingest.py`, `src/subsmith/pipeline/run.py`,
`src/subsmith/pipeline/types.py` (`Probe`)

## CUDA runtime

The pinned NVIDIA CUDA 12 libraries a GPU run needs: cuBLAS (including cuBLASLt) and
cuDNN 9, plus the helper wheels ONNX Runtime's CUDA provider needs (the CUDA runtime,
cuRAND, cuFFT, NVRTC and nvJitLink) and the verified `onnxruntime-gpu` wheel for the
on-screen reader. `transcribe.device` and `onscreen.device` decide when they are fetched
from PyPI and verified against `cuda.lock`: transcription uses the cuBLAS and cuDNN wheels,
the on-screen GPU path adds the helper wheels in the same `<data>/runtime/cuda12/<platform>`
directory and extracts `onnxruntime-gpu` under
`<data>/runtime/onnxruntime-gpu/<platform>`, then places that package first on the import
path for that run only. An `auto` run whose provider probe lists no CUDA after that
provisioning takes the package back off the import path and evicts its modules so the
installed CPU package is imported. Every shared library is preloaded with global symbol
visibility before CTranslate2 loads a model or an OCR session opens. `cpu` never fetches any of them,
`auto` fetches only with an NVIDIA card present, and an explicit `cuda` requests the GPU
path. The warning for an `auto` fallback names the cause it knows: the missing card, the
missing library when provisioning failed, the driver when the card is present but the
runtime could not use it, or a CUDA session that did not register the provider.
An explicit `cuda` without usable CUDA refuses before a frame is read and writes no
deliverable.

Where: `src/subsmith/cuda_runtime.py` (`prepare_cuda_runtime`, `preload_runtime`,
`install_cuda_runtime`, `install_ocr_libraries`, `install_onnx_gpu_runtime`,
`provision_ocr_runtime`, `activate_onnx_gpu`, `deactivate_onnx_gpu`),
`src/subsmith/onscreen/device.py` (`plan_ocr_device`), `src/subsmith/cli/run.py`
(`_build_transcriber`, `build_onscreen`),
`src/subsmith/models_cli.py` (`_install_cuda`)

## cuda.lock

The pin file for every wheel a GPU run fetches, one row per package and platform with its
filename, URL, size and sha256: `[[wheel]]` rows for the CUDA 12 cuBLAS and cuDNN 9 wheels,
`[[ocr-wheel]]` rows for the CUDA 12 helper wheels ONNX Runtime needs, and
`[[onnx-runtime]]` rows for the `onnxruntime-gpu` wheel. Every downloaded wheel and the
libraries extracted from it are verified before they load, and the compiler, Python and
interface inside the wheel are never executed.

Where: `cuda.lock`, `src/subsmith/cuda_runtime.py` (`load_cuda_lock`, `load_ocr_wheels`,
`load_onnx_gpu_wheels`)

## cue

One final readable subtitle entry: a span whose end is after its start, one or more display
lines, and the adjustments that produced it. Graphics lines come first and dialogue lines
last, and `graphics_count` says how many lines are graphics. A block holds at most three
lines, at most two of them graphics, and no two cues overlap.

Where: `src/subsmith/pipeline/types.py` (`Cue`)

## cue policy

The values describing how a target language reads: maximum characters per line, maximum
characters per second, minimum duration, maximum duration and its clause marks. The target
language profile's values seed the in-memory settings object, which the fit stage reads;
the fit stage adds only the split gap (120 ms) and the extend gap (40 ms) as timing
defaults, and a caller that builds a policy with no profile gets the script-neutral clause
marks. Line counts stay out of it, because how many lines fit on screen is a screen rule
the whole app shares.

Where: `src/subsmith/pipeline/cues.py` (`CuePolicy`), `src/subsmith/languages/profile.py`
(`CueSettings`), `src/subsmith/settings.py` (`Settings.cue_for`)

## cues.json

The cue table: the finished cues plus the log of every adjustment. It is job state for
resume and for the cue table, never a deliverable.

Where: `src/subsmith/pipeline/output.py`

## decode window

One span of audio handed to the recogniser as a single decode. The sentence-window builder
merges voice-activity clips that touch or overlap only up to the thirty-second encoder read
(it closes a merged run at the cap and opens the next clip as a new clip, so no clip is
cut), closes a window at the first pause once its span has reached ten seconds, and keeps
every window within that cap. A window is decoded at temperature 0 only in the language its
own detection names over the whole span, and pass two receives its own hotword hint from
the glossary rows whose line ids fall in the window, plus the context-only rows, trimmed to
the prompt token budget.

Where: `src/subsmith/pipeline/transcribe.py` (`_sentence_windows`, `_merge_clips`,
`FasterWhisperTranscriber`)

## deliverable

The file a person keeps: `<input stem>.<code>.<ext>`, where `output.name` selects the code
(the BCP 47 tag, its two-letter subtag, or the three-letter ISO 639-2/B code) and
`output.format` selects `.srt`, `.ass` or both. It is written beside the video, or into a
Subs folder inside the video's directory when output.location is subs_folder, and never into
the job directory. Job state files are never deliverables. An existing deliverable is kept
unless the caller passes `overwrite`, and with it the old file is preserved as `.bak` first.

Where: `src/subsmith/pipeline/naming.py`, `src/subsmith/pipeline/run.py`,
`src/subsmith/pipeline/srt.py`, `src/subsmith/pipeline/ass.py`

## detector

The model that finds text regions in a frame, as opposed to the recogniser that reads them.
It is pinned in `models.toml` under `[detectors]` by variant and installed as part of the
on-screen model set.

Where: `models.toml`, `src/subsmith/model_lock.py`, `src/subsmith/models.py`

## device

Where recognition runs: `auto`, `cpu` or `cuda`. Transcription's `transcribe.device` takes
the three values and `auto` resolves to `cuda` when the machine has a CUDA device
CTranslate2 can see, otherwise to `cpu`; an explicit device is kept as asked, and a driver
fault counts as zero devices. On-screen reading's `onscreen.device` takes the same values
and defaults to `auto`: `cpu` opens the CPU provider only and fetches nothing, `auto`
resolves to `cuda` when an NVIDIA card is present, the shared CUDA 12 runtime and the GPU
ONNX Runtime wheel provision, and ONNX Runtime lists the CUDA provider, otherwise to `cpu`
with one warning naming the cause, and an explicit `cuda` with no usable CUDA refuses before
a frame is read naming the missing library or driver. A GPU-selected run provisions the CUDA
runtime before CTranslate2 loads a model or an OCR session opens, while `cpu` never
downloads it. The watch loop's burned-in caption check follows the same `onscreen.device`
rule for its OCR engine. `job.json` carries both as `device` and `onscreen_device`.

Where: `src/subsmith/pipeline/transcribe.py` (`resolve_device`),
`src/subsmith/onscreen/device.py` (`plan_ocr_device`, `ocr_fallback_warning`),
`src/subsmith/cli/run.py` (`_execute`, `_cpu_fallback_line`, `build_onscreen`),
`src/subsmith/cuda_runtime.py` (`prepare_cuda_runtime`)

## dialogue caption

Text in the picture that repeats what the recogniser already heard. The classifier discards
it, so the same sentence is not carried twice, once as speech and once as an on-screen card.

Where: `src/subsmith/onscreen/classify.py`

## dropped span

A span of decoded lines the language routing rule reports for one target on a mixed file
(more than one label, or a label outside the targets): every line is kept, so a reported
line's reason is `kept`, whether its label is that target or resolves to no shipped profile.
A job with several targets routes each target on its own tag, so a line in one target's
language is kept, written as spoken for that target, and translated for another. The span
is recorded in that target's `qa.json` under `dropped` with its start and end in
milliseconds, its language (the shipped profile's tag when the label resolves through the
registry, the unsupported token, or `other` from the gateway model), and the reason.
Adjacent reported lines of one language and reason merge into one span, and the run prints
one line per target naming its spans.

Where: `src/subsmith/pipeline/interpretation.py` (`DroppedSpan`, `route_lines`),
`src/subsmith/pipeline/output.py` (`load_segments`), `src/subsmith/pipeline/qa.py`

## event stream

The lines a run writes on stdout as its steps and deliverables complete: a progress line per
finished step (and, when piped, throttled running lines and a line at each phase change) in
the `subsmith-cli: <step>/<total> <caption>: ...` shape, and `wrote <path>` per deliverable.
A run that processed at least one video exits 0 with one closing line after its last
outcome line, `subsmith-cli: finished in <duration>`, the wall time of the whole invocation;
a non-zero exit, an interrupted run and a run whose inputs were all skipped print neither
that line nor its event. Under `--json` stdout holds one JSON object per line and the human
rendering moves to stderr, so stdout is nothing but parseable objects; a stage event carries
`stage`, `stage_id`, `pass`, `caption`, `phase`, `status`, `step`, `total`, `fraction`,
`eta_ms` and `elapsed_ms`, plus `target` for a per-target step, and the closing event is
`{"event": "finished", "elapsed_ms": <int>}` on stdout while its human line goes to stderr.
`stage` keeps the legacy plan label (`transcribe 1/2` for the two passes, the step id
otherwise), `stage_id` is the step spec's machine id, `pass` is the recognition pass or
null, and `phase` is the phase's human label or null.

Where: `src/subsmith/cli/progress.py` (`ProgressView`, `event_payload`, `spec_for`,
`format_duration`), `src/subsmith/cli/run.py` (`_Events`, `_stage_printer`)

## execution provider

The backend that actually ran the on-screen models: `cpu` or `cuda` for the local ONNX
engine, reported as `provider` on the stage's QA block. The job merges that block into
`qa.json`, so a run states the provider it used. It is `cuda` only when both the detection
and recognition sessions registered the CUDA provider; a `cpu` device asks for the CPU
provider only, an `auto` run that cannot register CUDA falls back to the CPU and warns once,
and an explicit `cuda` request that cannot register CUDA refuses instead.

Where: `src/subsmith/onscreen/engine.py` (`OcrEngine`), `src/subsmith/onscreen/run.py`
(`OnscreenQa`), `src/subsmith/onscreen/onnx_engine.py` (`OnnxOcrEngine`)

## fit

The stage that turns translated text plus word times into cues a person can read. It takes
segments, a map of translated text and one cue policy, and returns cues plus the log of
every decision. Per cue it keeps a cue that fits, otherwise splits inside a real pause,
extends into following silence, condenses through the hook, and only then trims the text. It
knows no language, reads no file, starts no process and looks at no clock.

Where: `src/subsmith/pipeline/cues.py` (`fit_cues`)

## fragment

One run of text read from a frame, with its confidence and the box it occupied. A frame with
no text returns an empty sequence and never raises. Fragments feed the classifier; a card is
what survives it.

Where: `src/subsmith/onscreen/types.py` (`Fragment`, `Box`)

## frame

One picture sampled from the video, one per whole second from zero, stopping before the
duration is reached. Sampling is pure arithmetic, and the extractor sits behind a seam so
the tests need no ffmpeg binary and no video file. The real extractor seeks to each sampled
time, decodes one binary PPM still on standard output, and reads the picture's size from
the still's own header, so no frame is written to disk.

Where: `src/subsmith/onscreen/sampling.py` (`FrameSource`),
`src/subsmith/onscreen/frames.py` (`FfmpegFrameSource`)

## glossary

The working file `glossary.tsv` in the job directory: rows of source term, target rendering
and a free note. It is generated after the first recognition pass, used as hotwords for the
second, injected into the prompt of every translation chunk that carries a row with a
rendering, and audited against the finished cues of any target that has a line to translate;
a job whose kept lines all already read in every target skips nomination and glossary audit,
while rows already in the file still run as pass-two hotwords. It is loaded and extended
rather than replaced, so a re-run inherits the rows already in the file.
A file that cannot be read, including one saved in a legacy encoding, or a row that cannot
be parsed does not abort the job after recognition: the stage rebuilds the file from the
nominated terms and records the read or parse error in the glossary warning in `qa.json`.
A merge adds at most forty new rows, and a nominated term longer than forty characters is
skipped; rows already in the file are kept as loaded. The file is UTF-8 with
a byte order mark, because Excel on Windows reads BOM-less UTF-8 as ANSI and would show a
non-Latin target as mojibake.

Where: `src/subsmith/pipeline/glossary.py`

## glossary audit

The check that a term the glossary fixed a rendering for still appears that way in the
finished cues of a target with at least one line to translate, which is a kept line whose
label names a shipped profile and differs from the target. A target whose kept lines all
already read in its own language, or name no shipped profile, has nothing to translate, so
the audit is handed no glossary rows and reports nothing, because no translation prompt
took a rendering. Its warnings land in `qa.json`, so a drifted name is a reported number
and not a silent change.

Where: `src/subsmith/pipeline/output.py` (`glossary_audit`),
`src/subsmith/pipeline/glossary.py`, `src/subsmith/pipeline/run.py` (`_tail`)

## help

The top-level page `subsmith-cli --help`, `-h` and `help` print: every verb, the global
flags, an example per common workflow and the exit codes. `help <verb> [subcommand]` hands
off to that verb's own argparse parser, so `help run` and `run --help` print the same text
and cannot drift from the flags the parser accepts.

Where: `src/subsmith/cli/help.py`, `src/subsmith/cli/__init__.py` (`_help`)

## home

The global `--home <dir>` flag: replaces the platform config, data and state roots with
`<dir>/config`, `<dir>/data` and `<dir>/state`, the container layout. A relative path is
refused because a service has no working directory to resolve it against.

Where: `src/subsmith/paths.py` (`app_paths`), `src/subsmith/cli/__init__.py`

## hotwords

Glossary terms handed to the recogniser on the second pass, so a name it misheard the first
time is biased toward the spelling the job settled on. Every source term is a hotword, with
or without a rendering. Pass two takes them two ways: a video-wide list of every source term
and, per decode window, the terms whose nominated line ids start inside that window plus the
rows the context names with no line at all, expanded with their renderings and trimmed at a
term boundary under the prompt token budget. A row with a rendering is injected into every
translation chunk's prompt whether or not the chunk's text mentions it.

Where: `src/subsmith/pipeline/glossary.py`, `src/subsmith/pipeline/transcribe.py`,
`src/subsmith/pipeline/translate.py`

## inspect

The CLI verb that reads one job directory without running a stage: it reports each artifact
of the job (`job.json`, `probe.json`, `audio.wav`, `segments.json`, `glossary.tsv`, and one
target's `translated.json`, `cues.json` and `qa.json`) as valid, missing or invalid, then
prints every field of each target's `qa.json`. Valid means the file parses back through the
type or loader the pipeline writes it with, and an optional `onscreen.json` is checked when
present. A path that is not a directory, or a directory that cannot be listed, exits 2 with
one error line; a missing or invalid artifact is a reported finding with exit 0.

Where: `src/subsmith/cli/inspect.py` (`inspect_job`, `Check`)

## interpretation

The module holding the language routing rule, kept under its historical name. Every
decoded line carries one label; with target set T (a job routes each target with its own
tag) and label L, a line in T is kept and written as spoken, a line resolving to a shipped
profile and not in T is kept and translated, and an unsupported label is kept and written
as spoken. A reported line on a mixed file is recorded with reason `kept`. A file whose
speech has no shipped profile is refused with exit 1 naming the labels detected and writes
no subtitle file. Recognition runs two passes over sentence decode windows: voice-activity
clips are packed into windows up to the 30 s encoder read, each window closes at its first
pause once it holds at least 10 s and is decoded at temperature 0 only in the language its
own detection names over the whole span, and labelling reads the transcript text and the
local speech-run detector is the fallback.

Where: `src/subsmith/pipeline/interpretation.py` (`route_lines`, `Routing`),
`src/subsmith/pipeline/labelling.py`, `src/subsmith/pipeline/transcribe.py`
(`FasterWhisperTranscriber`), `src/subsmith/pipeline/run.py` (`_head`)

## job

One video with a list of target languages and no source language, run into one job
directory that `job.json` describes. Recognition runs once for the job and labels every
decoded line; routing decides which lines each target translates. Translation, fit and
write run once per target, in a working subdirectory per tag when the job has several
targets. It holds the lock on its directory for the duration of the run.

Where: `src/subsmith/pipeline/run.py`, `src/subsmith/pipeline/types.py` (`JobConfig`)

## job directory

The directory one job writes into: `job.json`, `probe.json`, `audio.wav`, `segments.json`
and `glossary.tsv`, plus `onscreen.json` when the job ran the on-screen stage and one
working subdirectory per target (`<job_dir>/<tag>/`) holding `translated.json`, `cues.json`
and `qa.json` when the job has several targets; a single-target job writes those files in
the job directory itself. A target with nothing to translate writes no `translated.json`,
because no translation stage runs for it. Its name is a generated 32 character hex id, never
a user string,
so no user text can collide with another job or hit a reserved name, and `--job-dir` names
it for one video instead of generating one. It carries a `.lock` file held for the run, so
a second run on the same directory refuses instead of interleaving writes: it exits 2 with
the directory named and leaves the first run's artifacts untouched.

Where: `src/subsmith/paths.py` (`JobLock`, `JOB_ID`), `src/subsmith/pipeline/run.py`,
`src/subsmith/cli/run.py`

## job.json

The job description a run reads with `run --job <file>`. The input path, job directory and
target language are required; `context`, `model`, `device`, `onscreen_device` and
`overwrite` are optional.
There is no required source language: a v0.2.0 file that still carries `source_lang`
loads, the value is ignored, and it is not written back into the snapshot. A relative input
path or job directory resolves against the directory holding the file, never the process
working directory. A missing required field is refused by name rather than by traceback,
and `overwrite` is also a command line switch, so it is not written into the snapshot the
run keeps.

Where: `src/subsmith/pipeline/types.py` (`JobConfig`), `src/subsmith/cli/run.py`
(`load_job`)

## language pair

The two profiles a call pairs for a role check, loaded by tag with a tag that has no
shipped profile refused. Every shipped profile carries both `prompt.source_rules` and
`prompt.target_rules`, so any shipped language can translate into any other. A target
whose tag equals the source's is a legal pair that composes no prompt.

Where: `src/subsmith/languages/profile.py` (`LanguagePair`),
`src/subsmith/languages/profiles/__init__.py`

## language profile

The module that holds what differs per language: prompt fragments, cue numbers and clause
marks, the writing system its `script` slot declares, the codes a container writes, and the
credit rule for on-screen cards. There is one Python module per
language under `src/subsmith/languages/profiles/`, named by its canonical BCP 47 tag with
the hyphen written as an underscore, and the registry refuses a module whose name disagrees
with the tag it declares. A stage whose rules differ per language reads a slot from the
profile and holds no vocabulary of its own.

Where: `src/subsmith/languages/profile.py`, `src/subsmith/languages/profiles/`

## languages

The CLI verb that lists the shipped languages with their tags and names. An optional tag
filters the list to one language, and an unknown tag exits 2 with the tag in the message.

Where: `src/subsmith/cli/languages.py` (`shipped_languages`, `main`)

## localization check

One gateway call per job, right after the recognition passes and routing and before
translation, over the kept recognised lines: each line's text, language label and the job
context. It flags only clear errors (a name the context contradicts, a mis-hearing, text
that is not a sentence in its language) as `LineFlag` values, optionally with the wrong
word's `term` and its target `rendering`. The validator refuses an unknown id, a duplicate,
an unknown key or a blank reason, and a rejected answer is retried once; an unavailable
endpoint records no flags and does not fail the run. Flags are recorded in `qa.json` under
`flagged` as objects carrying `id`, `reason`, `term`, `rendering` and `repair`, where
`repair` is the accepted candidate's origin or empty, and the flag rides on to the meaning
repair stage.

Where: `src/subsmith/pipeline/localization.py` (`LineFlag`, `validate_flags`),
`src/subsmith/pipeline/openai_client.py` (`OpenAILineLocalizer`),
`src/subsmith/pipeline/run.py` (`_head`)

## meaning repair

The source-side repair of a line the localization check flagged: the line is re-read from
wider decode windows (the flagged span pulled back one voice-activity clip and forward one,
at temperature 0, with the glossary and the flag's term and rendering as hotwords), and a
meaning picker chooses among the original and the candidate decodes by meaning against the
context, never by fluency. A line with no picker, no differing candidate, or no repairer
keeps its recognised text. A repaired line goes back to the localization check, up to three
tries with the latest reason; the replacement is accepted when the check no longer flags
the line, when no localizer is wired, or when the recheck raises a localization error
(fail-open, so a checker outage never discards a repair the run already made), and the
line keeps the winning text and its words clamped to its own span. A
line still flagged after the last try, or a flag the repair never changed, becomes an
unfixed `meaning` audit flag for the rescue helper.

Where: `src/subsmith/pipeline/repair.py` (`repair_flagged`, `FasterWhisperRepairer`),
`src/subsmith/pipeline/run.py` (`_head`)

## model install

The result of resolving a job's on-screen models: the pinned files the language pair names,
and which of them this run wrote because they were missing or damaged. The report prints
one line per file, so what a run installed is stated rather than implied, and a second run
reports every file as already installed.

Where: `src/subsmith/models.py` (`ModelInstall`, `resolve_for_pair`)

## models.lock

The generated pin file, and the only model file the app reads at run time. It holds one
entry per file: `model`, `variant`, `role`, `filename`, `revision`, `sha256`, `size` and
`URL`. Resolving a pin costs no model download, because the Hub publishes a large file's
sha256 in its tree listing; only the small YAML config is fetched and hashed. `lock_text`
renders it deterministically so a check is a byte comparison, and the wheel ships a copy
inside the package.

Where: `src/subsmith/model_lock.py`, `src/subsmith/models.py`

## models.toml

The hand-edited pin of the speech model. `[models]` names an artifact by
`owner/repo@revision`, and `[detectors]` points at the detector by variant; an explicit file
path list per model is the escape hatch. It is never read at run time.

Where: `models.toml`, `src/subsmith/model_lock.py`

## nominator

The endpoint call after the first recognition pass that names the terms whose rendering has
to stay consistent: names, places, works, dishes and recurring words. Each answer carries
the correct spoken spelling, the wrong `heard` spelling the transcript shows, the pass-one
line ids where the term is spoken, and the English rendering. A term enters the glossary
when the transcript spells either its term or its heard form, or when the job context names
it, so a model cannot invent a term while a mis-heard or never-spelled name the context
states can still enter; context-named rows come first, the merge adds at most forty rows,
and a rendering that equals another row's source term is refused. A job whose kept lines
all already read in every target makes no nomination call, and rows already in
`glossary.tsv` still run as pass-two hotwords. A nomination that fails leaves a warning in
`qa.json` and the job continues without new terms.

Where: `src/subsmith/pipeline/glossary.py` (`merge_glossary`, `NominatedTerm`)

## onscreen.json

The file the on-screen stage writes: the cards read from the picture, in time order. An
empty list is written when the engine is off, when the input has no video stream to sample
(an attached cover picture does not count as one), or when the container reports no
duration to sample a second from, and the stage returns a note saying the picture's text is
missing from the job and why. A sampled second whose frame could not be decoded, which is
what a picture that ends before its container produces, is skipped rather than fatal: the
block names those seconds in its notes. A picture that yields no frame at any sampled
second is refused by name instead, and no file is written.
A job runs the stage when it is given one, between the glossary pass's merge and translation,
and merges the stage's QA block into `qa.json`; a job with no stage writes neither the file
nor the block. The profile the stage reads the picture with is the language of the routed
kept speech whose label carries the most kept lines (the earliest line breaking a tie), or
the first target when no kept line carries one; that profile's recognisers read the text
and its attribution rule classifies the cards, so a Korean video aimed at English reads
Korean on-screen text with the Korean profile.

Where: `src/subsmith/onscreen/run.py`, `src/subsmith/onscreen/types.py`

## onset

The time the first sound energy appears in the extracted audio, measured on 20 ms windows
against an RMS threshold. It is an energy measurement and not a speech detector: it answers
when sound started, and the distance to the first cue is the number worth reading.

Where: `src/subsmith/pipeline/output.py`

## output audit

The final-output check over what a viewer will read, in three parts: a per-line language
re-decode of the line's own audio, one gateway review of the final subtitle text shown
beside its recognised source line, and two coverage checks over the finished cues (every
kept line under a cue, every cue over a line). A line flagged `meaning` is re-translated
with the reviewer's reason as feedback and sent back to the reviewer, up to three tries; a
line flagged `language` is replaced by the better-fitting decode. A blank subtitle text is
flagged `uncovered` with no model call, and a line still flagged is recorded as an unfixed
audit flag. Automatic repair is re-translation and the language replacement only, and
nothing here invents a line for speech that was never recognised.

Where: `src/subsmith/pipeline/audit.py` (`audit_language`, `audit_text`, `audit_cues`),
`src/subsmith/pipeline/run.py` (`_head`, `_tail`)

## output settings

The `output` table of settings.toml: `format` selects which deliverables are written (both,
srt or ass), `location` selects beside the video or the Subs folder inside its directory,
`target_languages` names the targets a run with no `--target` uses, and `name` selects the
filename shape: `plex` and `jellyfin` write the two-letter code, `iso` the three-letter ISO
639-2/B code, and `plain` the whole BCP 47 tag. The name and location settings are
independent: `jellyfin` with `subs_folder` is written as asked, and settings check warns
once that Jellyfin reads subtitles from the video's folder only. A hyphenated `plain` tag is
a filename suffix a player that selects by the two- or three-letter code will not recognise.

Where: `src/subsmith/settings.py` (`OutputSettings`), `src/subsmith/pipeline/naming.py`,
`src/subsmith/cli/run.py` (`_deliverables`)

## pass one and pass two

Two recognition passes over the same audio. Pass one is raw recognition and produces the
text the glossary is nominated from; a job whose kept lines all already read in every target
makes no nomination, so only rows already in `glossary.tsv` bias pass two. Pass two runs
with the glossary rows as its video-wide hotwords and, per decode window, the terms whose
nominated line ids fall in that window plus context-only rows, trimmed to the prompt token
budget. Lines are paired by greatest time overlap, not by index: a paired line keeps pass
one's timing and language label and takes pass two's wording only when it looks like a
plausible correction (not a hint echo, no collapsed word times, not Latin text over a
non-Latin line); the paired segment id is recorded in `pass_disagreements`. A line with no
overlapping pass-two segment keeps pass one's text.

Where: `src/subsmith/pipeline/run.py` (`merge_passes`), `src/subsmith/pipeline/types.py`

## prelude

The one line shown before step 1 for startup work that is not a counted step:
`subsmith-cli: preparing the run: <phase>`. Its phases are `checking the device`, which
covers device resolution and any CUDA runtime wheel download and names the wheel with its
percent and ETA while it downloads, and `loading on-screen models`, which announces that
the on-screen stage will resolve its models. The prelude line is ended before anything
else writes to the same stream and is closed before the first step line. The on-screen
stage resolves its recognisers once routing has detected the spoken language, after the
close, so a download sample arriving then is ignored and the model notices print on their
own lines under the `reading on-screen text` caption. A notice printed while a step line is
live (the models resolve during that step) breaks the live line first and the step redraws
below it.

Where: `src/subsmith/cli/progress.py` (`Prelude`, `render_prelude_line`,
`ProgressView`, its `notice`), `src/subsmith/cli/run.py` (`_execute`)

## probe

The ffprobe reading of the source container: its streams, its duration and its start offset.
Each stream carries its codec, its language marker and its `forced`, `commentary` and
`attached_pic` dispositions, so the skip rule and the picture check read the record instead
of probing again; an attached picture is the cover an mp3 or m4a carries and is not a video
stream to sample. The marker is the muxer's IETF tag when ffprobe reports one, the
`language` element and the title, which is
read from the `title` tag or the `name` tag an MP4 or MOV track uses. ffprobe reports that
`name` tag only from version 8.1 onward, so on 8.0.1 a titled `mov_text` track records a
null title. ffmpeg does not write the Matroska IETF element (FFmpeg ticket 10291), so a
track muxed without that tag records a null IETF field and the marker falls back to
`language` and `title`. It is stored as
`probe.json` beside the extracted audio and exists only when the audio passed verification.
It also records the source file's identity (size, modification time and SHA-256) and the
audio stream's duration, so resume can check the file and its extracted audio still match.
A file that cannot be read, or that carries no audio, fails here with the file named before
any recognition is attempted. The `probe` verb prints this reading's stream inventory and
the skip rule's verdict for each target, creating no job directory and extracting no audio.
Each requested target must carry `prompt.target_rules`; a profile that cannot be a target
exits 2 with its tag in the message.

Where: `src/subsmith/pipeline/ingest.py`, `src/subsmith/pipeline/types.py` (`Probe`,
`Stream`), `src/subsmith/cli/probe.py`

## progress

The per-run view over the plan of steps: nine step specs (probe, extract, transcribe pass 1,
glossary, transcribe pass 2, onscreen, then translate, fit and write once per target), each
one `StepSpec` carrying its machine id, its 3 to 5 word caption, its phases and its optional
pass index. Human lines read `subsmith-cli: <step>/<total> <caption>: ...`; a named phase
puts its label before the percent (`downloading model`, `loading model` and `recognizing` on
the transcribe steps). Each phase reports its own fraction and an ETA from its own observed
rate over the last 20 seconds (or all samples when the phase is shorter), reads `estimating`
until two samples span at least one second, and resets the line at a phase change; a percent
never falls inside one phase. Its sources are model download bytes written to disk against
the combined size of the whisper files (one byte bar per fetch, each byte counted once),
recognition segment ends against the media duration, on-screen frames against the sample
count and translation chunks against the planned count; probe, extract, fit and write are
fast, and the single-call glossary step is indeterminate. A terminal gets one line rewritten
with `\r`; piped stdout and `--json` get a line per finished step, phase change or throttle.

Where: `src/subsmith/cli/progress.py` (`StepSpec`, `PhaseSpec`, `Progress`, `ProgressView`),
`src/subsmith/cli/run.py` (`_execute`), `src/subsmith/models.py` (`_progress_meter`)

## provider refusal

A refusal an endpoint returns on content policy, fatal for every call: translation, glossary
nomination and on-screen reading each stop the run with no retry and no per-item skip. The
command prints it on standard error and exits 4, distinct from the exit 1 a pipeline refusal
earns.

Where: `src/subsmith/pipeline/translate.py` (`ProviderRefusal`), `src/subsmith/cli/run.py`

## qa.json

The report a run leaves behind: cue count, covered duration, reading speed, longest line,
overlap count, the furthest cue-to-word delta, trim and condense counts, glossary warnings,
the audio onset against the first cue, the count of untranslated ids (the ids stay in
`translated.json`), pass disagreements, the container offset, the device and model that ran,
the resolved source and target tags, the dropped spans the routing rule reports for that
target, the on-screen block when the job ran that stage, and, when anything was flagged, the
`flagged` rows from the localization check and the `audit` rows from the final-output audit.
`source_tag` names the kept lines' distinct source labels, sorted and joined with `+` when
the speech changed language.
The cue measurements are recomputed from the finished cues and the recognized words; the
untranslated count is what the translate stage recorded, the disagreements are what the
pass merge recorded, the onset is measured from the audio, and the offset, device, model
and tags come from the probe, the transcriber and the line labels. The `flagged` rows carry
`id`, `reason`, `term`, `rendering` and `repair`, where `repair` is the origin of the
accepted repair candidate or empty; the `audit` rows carry `id`, `kind`, `reason` and `fix`,
where `fix` is empty, `translated`, `redecoded` or `rescued`; each list is absent when it is
empty. The on-screen
block is what the stage returned: the engine, the provider it ran on, the sampled frames,
the fragments read, the discarded dialogue captions, the card count, the attribution texts,
the count of attribution cards left untranslated and any note: that the engine read
nothing, that the input has no picture, that the container reports no duration to sample a
second from, that a sampled second could not be decoded, or that the run went to the CPU.
The report is validated against `QaReport` before it is written, so a missing or unknown
field is refused at the write.

Where: `src/subsmith/pipeline/output.py` (`measure_qa`), `src/subsmith/pipeline/qa.py`
(`QaReport`, `write_qa`), `src/subsmith/onscreen/run.py` (`OnscreenQa`)

## recogniser

The model that reads text out of a text region, as opposed to the detector that finds the
regions. It is pinned per language profile, so a language either names the recogniser it
uses or the job is refused. The crop cap follows the variant, because a server model is
dynamic and a mobile one is not.

Where: `models.toml`, `src/subsmith/models.py`, `src/subsmith/onscreen/onnx_engine.py`

## reference

A whole-value `{env:NAME}` or `{file:PATH}` in one of the six connection strings:
`base_url`, `model` and `api_key` under `[translate]` and `[onscreen.llm]`. It is resolved
once at load; an unset variable or an unreadable, empty or non-UTF-8 file refuses the load
naming the variable or file, the key holding the reference and its line, and a brace
sequence that is not the whole value stays literal text.

Where: `src/subsmith/settings.py` (`resolve_references`)

## release

One deliberate act by the maintainer: opening and merging a release pull request.
`scripts/release.py` classifies the commits since the last v tag from each subject, any
`BREAKING CHANGE:` footer and any revert target, writes the next SemVer into the one
`__version__` literal in `src/subsmith/__init__.py`, commits `chore(release): <version>` on
`chore/release-<version>` and pushes that branch, printing the pull-request URL. A dirty
tree, a branch other than main, `HEAD` unequal to `origin/main`, a tag or branch that
already exists, a version literal that is not SemVer and a range with no bumping commit are
refused before anything is written. When the branch push fails or does not land on origin,
or the release commit cannot be made, the checkout returns to main and the local release
branch is deleted, with the version literal restored on a failed commit, so a retry can run.
An unfinished earlier release is refused before a new version is computed: a landed
`chore(release):` commit without its `v<version>` tag at HEAD, a version literal that
differs from the version at the last tag in either direction, a local v tag merged into HEAD
that origin lacks at the same commit, and a local tag whose name origin carries at another
commit (the last two only in a real run). A release commit whose version was reverted before
it was published is abandoned rather than unfinished, so the next prepare proposes the
version again. `--dry-run` prints the range, classification,
version, tag and branch without writing anything or contacting origin. After the merge,
`--release-tag` recognises the landed release under every landing shape, squash, rebase and
merge commit included: the release is the `chore(release): <version>` commit landed since
the previous v tag, whether on HEAD itself (a squash merge, or a rebase merge ending at the
release commit), anywhere on the merged side (a merge commit, including a release branch
with follow-up commits or a merge of main into it) or on the history since the previous tag
(a rebase landing whose release commit is not the tip). A v tag already at HEAD is looked
past elsewhere, so a re-run on the release commit reports the same release, but a pin commit
that already carries its own release tag at HEAD is the end of a published release and
reports nothing, so the push that fast-forwards main to the pin commit starts no second
release pass; a pin commit without that tag still reports the release for a repair run. A
release commit whose version was reverted before it was published is skipped. It checks the
literal at HEAD against the version, prints `v<version>`, and creates no tag; it prints
nothing when no release commit landed since the last tag. The release workflow builds the
archives, then `scripts/publish_release.py` writes the release pin, commits it on a
temporary branch, creates the `v<version>` tag and the GitHub release at that commit, checks
the published download and the tag's flake as a user reaches them, and only then
fast-forwards main to the pin commit. A failed check removes the release, the tag and the
temporary branch and leaves main untouched.

Where: `scripts/release.py`, `scripts/publish_release.py`, `.github/workflows/release.yml`

## release notes

The markdown `scripts/release.py --notes <tag>` prints for the commits between the previous
v tag and `<tag>`, or the whole history for the first tag: Breaking Changes, Features, Bug
Fixes, Performance Improvements, Reverts, Documentation, Styles, Code Refactoring, Tests,
Build System, Continuous Integration, Chores and Other, ending with a changelog link that is
a compare URL from the second tag onward and the commits URL for the first tag. A
squash-merged pull request keeps its title as the commit subject and its own commits as
`* type(scope): description` bullets in the body: the bullets are the listed messages when
present and the subject is listed otherwise, each message listed once at its first
appearance even when stacked branches repeat a bullet, and a commit without a conventional
message lands under Other. Cancelled revert pairs are dropped except that a revert of an
older release commit is listed under the reverted commit's section (Breaking Changes,
Features, Bug Fixes, Performance Improvements, Documentation or Other as its class
dictates), and the landed `chore(release):` commit and the `build(packaging):` pin commit
are left out. The release workflow writes the output to a file and passes `--notes-file`
when it creates the GitHub release.

Where: `scripts/release.py`

## release pin

The checked-in record `packaging/release-archive.json` that names one release: its
version, the exact GitHub release URL of the Linux archive and that archive's sha256, written
together by `scripts/update_release_archive.py`. The flake fetches the archive with the
recorded hash, so a locked flake revision and a release tag install one archive, and a
replaced archive on the release page fails the hash check. `scripts/publish_release.py`
commits the pin on a temporary branch, creates the `v<version>` tag and the release on that
commit, and fast-forwards main to it, so `github:anthonyma94/subsmith/v<version>` pins the
release and main follows the latest pin.

Where: `packaging/release-archive.json`, `scripts/update_release_archive.py`,
`scripts/publish_release.py`, `flake.nix`

## rendering

The target language text a glossary term is fixed to for the whole job. It is injected into
every translation prompt so the same name is translated the same way in every chunk; a term
without a rendering is context only and is not injected as a rule.

Where: `src/subsmith/pipeline/glossary.py`, `src/subsmith/pipeline/prompt.py`

## rescue helper

The bounded model loop over lines the final-output audit or the localization check flagged
and left unfixed: `meaning` and `uncovered` flags with no fix. For each line the model
chooses one action per step from a closed set (listen to the line's own audio in a language,
translate a candidate, accept a text, give up), and each action goes through deterministic
tools: a whisper listener over the line's span and, when the target translates, the
translator. A line gets at most four steps; only an accepted text that is non-blank and
differs from the current one replaces it and records `rescued` as the flag's fix. A line
the loop gives up on, or a model or tool failure, keeps its text and its flag unfixed.
A same-language target has no translator and its loop still listens and accepts. Coverage
flags raised after fit are offered on the same terms: an accepted text is fitted again and
the flag records `rescued` only when the new cues cover the line.

Where: `src/subsmith/pipeline/rescue.py` (`rescue_lines`, `ListenAndTranslate`),
`src/subsmith/pipeline/run.py` (`_tail`)

## resume

A run given an existing job directory validates each stage's committed artifact (the
`probe.json` and `audio.wav` pair, `segments.json` with `glossary.tsv`, `translated.json`,
`cues.json`) and skips the stage when the artifact parses, the job snapshot names the same
machine settings, `probe.json`'s recorded source identity (size, modification time, SHA-256
and audio stream duration) matches the input, and the artifact's fingerprint matches the
glossary, context and cue policy it was made from. The WAV must hold every frame its header
declares and match the probed audio duration, and `segments.json` carries the glossary
warning so a resumed run keeps it in `qa.json`, and every segment carries a language label
(a file without labels does not resume, so recognition labels it again); a resumed run
routes the stored labels again for each target so each `qa.json` carries the same dropped
spans as the first run. The write stage still runs so
its overwrite contract holds and `qa.json` stays current, and the on-screen stage still runs
because `onscreen.json` does not carry its QA block; any mismatch starts the stages over.
When ingest has to run again, the old `segments.json` is removed before recognition begins,
so a failed, interrupted or killed recognition cannot leave segments from the previous
input beside the new `probe.json` and `audio.wav`.

Where: `src/subsmith/pipeline/run.py` (`_same_job_snapshot`, `_head`, `_tail`),
`src/subsmith/pipeline/ingest.py` (`load_ingested`), `src/subsmith/pipeline/output.py`
(`load_segments`, `load_cues`, `cue_fingerprint`), `src/subsmith/pipeline/translate.py`
(`load_translated`, `translation_fingerprint`)

## retry

One second request within the same chunk, carrying the validator's own words about what was
wrong. If that fails, each id in the rejected chunk is asked for alone. An id that still
fails keeps its source text, is counted as untranslated in `qa.json`, and the job moves on
to the fit stage.

Where: `src/subsmith/pipeline/translate.py`

## run

The CLI verb that turns videos or one job file into deliverables: `run <video>` builds a job
from the settings file and the flags, `run --job <file>` reads a `job.json`, and a named
video can be repeated to run several in one invocation. A run takes target languages and no
source language; `--source` leaves the help text, stays accepted without changing output for
one release, and a file whose speech is in one language needs no translation key. A run
accepts several target
languages, recognizing once, labelling and routing every decoded line, and translating,
fitting and writing each target in turn, and
exits 0 when every target is written; before
any job directory exists it applies the skip rule's embedded-track verdict, asking on a
terminal whether to generate anyway (Enter or `n` declines with exit 0, one skip event and
no extraction) and generating without asking under `--regenerate`. Without a terminal, or
under `--json`, it does not generate by default and its event names `--regenerate`; a skip
on one video leaves the rest of a multi-video invocation to run, and the probe taken for the
verdict is the one extraction reuses. It prints one line per target naming that target's
dropped spans in `qa.json`, with the target word added when the job has several targets; a
file whose only speech has no shipped language profile exits 1 naming the labels detected
and writes no subtitle.
`--json` makes stdout one JSON object per event with human lines on stderr (`dropped`
carries the dropped spans, and the target tag when the job has several targets); one SIGINT
stops the run after the stage it is in and exits 130, and a second SIGINT ends it at once.
A run that processed at least one video closes with `subsmith-cli: finished in <duration>`,
the wall time of the whole invocation, after its last outcome line; a non-zero exit, an
interrupt and a run whose inputs were all skipped print neither that line nor a `finished`
event.

Where: `src/subsmith/cli/run.py` (`main`, `_embedded_matches`),
`src/subsmith/cli/__init__.py`

## screen budget

How much text one cue may occupy: at most three lines in a block, at most two graphics lines
and at most two dialogue lines. Dialogue never grows because graphics shrank, and graphics
never exceed two lines. It is a screen rule the whole app shares and not part of a
language's cue policy.

Where: `src/subsmith/pipeline/types.py` (`MAX_BLOCK_LINES`, `MAX_GRAPHICS_LINES`,
`MAX_DIALOGUE_LINES`)

## script

A writing system a language profile declares as a name and inclusive Unicode code point
ranges, so a stage that classifies text by script reads the profile's `script` slot instead
of holding ranges of its own. `covers` looks at letters only, so digits, spaces and
punctuation are neither evidence for nor against the script, and it is true when the text
has at least one letter and every letter falls in one of the ranges. Two profiles whose
scripts are equal cannot be told apart by script, which the burned-in caption check reports
as ambiguous.

Where: `src/subsmith/languages/script.py` (`Script`, `LATIN`, `HANGUL`, `JAPANESE`),
`src/subsmith/languages/profile.py` (`LanguageProfile`)

## seam

A protocol that keeps a heavy dependency out of the default test suite: the transcriber, the
language detector, the language labeller, the translator, the term nominator, the ffmpeg
runner, the OCR engine and the frame source. Each
seam has a fake in `tests/fakes.py` or `tests/onscreen/fakes.py`, so the suite runs with no
network, no API key, no GPU and no ffmpeg. `mypy` type-checks the tests against the
protocols, so a double that drifts from its protocol fails the gate.

Where: `src/subsmith/pipeline/protocols.py`, `src/subsmith/pipeline/ingest.py`,
`src/subsmith/onscreen/engine.py`, `tests/fakes.py`

## segment

One recognition segment: the text that was said, when, which pass produced it, the
language label routing reads (a shipped tag, or `other`, or a raw unsupported token from
the detector fallback), optionally who said it, and the words inside it with their own
times. Every word lies inside its segment, and a word outside is widened to cover it
rather than clamped, because the word time is the accurate one.

Where: `src/subsmith/pipeline/types.py` (`Segment`)

## segments.json

The recognized segments the run kept after merging the two passes, each carrying its
language label, with the reported spans (`kept`) the shared head routing recorded. Each
target's own reported spans are written to its `qa.json`, because routing is per target. It
is job state for resume and for the QA numbers, never a deliverable. A file written before
per-line labels existed does not resume, so its recognition runs again.

Where: `src/subsmith/pipeline/output.py`

## settings

settings.toml, the one validated file read once into a `Settings` object, and the settings
init, check and show verbs. `init` writes a commented default without replacing an existing
file, `check` validates, names the offending key and line and prints one warning for an
accepted combination a vendor does not read, such as Jellyfin naming with a Subs folder, or
a v0.2.0 `watch.source_lang` that is ignored, while exiting 0, and `show` prints the
resolved values with secrets masked until `--reveal`.
Table and key names are read case-sensitively, and a file that spells a table or key twice
in two cases is refused naming both lines.

Where: `src/subsmith/settings.py`, `src/subsmith/cli/settings.py`

## sidecar

A subtitle file beside the video that holds one language, named with the video's own stem, a
marker and a `.srt` or `.ass` extension, in the video's folder or in a `Subs` or `Subtitles`
folder beside it. Only the first dot-separated word after the stem is the marker, and any
word after it must be a qualifier, so a sidecar for another cut of the same title is not
read as this file's.

Where: `src/subsmith/watch/skip.py` (`_marker_of`, `SIDECAR_SUFFIXES`, `SIDECAR_FOLDERS`)

## skip rule

The answer to whether a requested target language already exists for a video, read per
target in cost order from a sidecar, a sidecar in a subtitle folder, then an embedded
subtitle track whose marker resolves to the target, with forced and commentary tracks
refused, and in `watch`, after those miss, burned-in captions in the target's script. A
found target is not generated again, the `missing` list names the rest, and a
skip line carries the raw marker read and the tag it resolved to; `force` names every target
as missing while keeping that evidence. A marker that names the language without the region
a target requires is a near miss, kept in `near_misses` and not a skip; `watch` applies the
verdict silently while `run` applies the same rule to an embedded track before extraction,
asking on a terminal or naming `--regenerate` instead, and hands the probe read for that
verdict to ingest instead of probing the input a second time.

Where: `src/subsmith/watch/skip.py` (`decide`, `Decision`),
`src/subsmith/pipeline/ingest.py` (`MediaReading`, `read_media`), `src/subsmith/cli/run.py`
(`_embedded_matches`)

## speech run

One stretch of speech the voice-activity detector finds in the audio, in milliseconds on
the audio timeline. The local detector is the labelling fallback: a decoded line takes the
language of the run it sits in when the gateway labeller fails or is unavailable.

Where: `src/subsmith/pipeline/interpretation.py` (`SpeechRun`),
`src/subsmith/pipeline/labelling.py` (`detector_labels`),
`src/subsmith/pipeline/transcribe.py`

## SRT

The file a person actually keeps: sequential numbering from one, times in `HH:MM:SS,mmm`
with unbounded hours, one blank line between blocks and a trailing newline. Writing is
atomic, so a crash leaves either the old file or the new one and never half of each. Cue
edges round to the 10 ms grid the ASS format carries, so the two files of a pair name the
same millisecond for every event, and a cue too short to survive the grid is refused. The
container offset is applied to the written copy only, and the cues in memory are never
mutated.

Where: `src/subsmith/pipeline/srt.py`

## status

The CLI verb that reads the watch state files under `<home>/state/watch` and reports each
root's last reconcile age, queue depth and per-verdict counts. Queue depth is the count of
records still `queued`, and it exits 0 only while every root's last reconcile is within two
`watch.reconcile_interval_s` intervals. A stale root exits 1 with its age; a readable
directory with no state file exits 1 because the loop has never reconciled, and a state
directory that cannot be listed exits 1 naming the directory and the error.

Where: `src/subsmith/cli/status.py` (`read_state`, `main`)

## tag

The canonical BCP 47 tag, which is a language's identity: it names the profile module, keys
the user's overrides and labels the deliverable. It is validated once when constructed, so
the rest of the app may rely on it being lowercase and well formed. A deprecated tag is
refused with its replacement named in the error, and extensions or private use subtags are
refused because they cannot name a shipped profile.

Where: `src/subsmith/languages/tags.py` (`Tag`)

## term

One glossary row: a source term, an optional rendering and an optional note. A term whose
rendering has to stay consistent is injected into the prompt of every translation chunk,
whether or not the chunk's text mentions it, and audited against the finished cues of any
target that has a line to translate; a target whose kept lines all already read in its own
language gets neither, while the row still supplies a hotword. A term with no rendering is
context only.

Where: `src/subsmith/pipeline/glossary.py`

## test tier

The marker that decides which runner a test belongs to. The default tier is fast and
in-process: no network, API key, GPU, real subprocess or ffmpeg. `integration` marks tests
that need real subprocesses, generated repositories or external repository tools; `slow`
marks tests that need real ffmpeg or cached speech models; `gpu` marks tests that need a
CUDA device. `make check` runs the default tier, `make test-integration` runs `integration`
and `make test-slow` runs `slow`; `pyproject.toml` sets the markers and `addopts`, and
`scripts/check.sh` selects the tier. `scripts/test_hygiene.py` reports the inventory and
fails when a fast test calls subprocess or sleeps without a marker.

Where: `pyproject.toml`, `scripts/check.sh`, `scripts/test_hygiene.py`

## timing.json

The opt-in wall-time counters for one run, enabled by the environment variable
`SUBSMITH_TIMING`; unset, every timed block is empty and no file is written. With it set,
each named phase and gateway call kind accumulates a call count, total seconds and longest
single call, and the run writes `job/timing.json` as a working file, never a deliverable.
The counters are instrumentation only and change nothing a run produces.

Where: `src/subsmith/pipeline/timing.py` (`timed`, `write`, `ENV_VAR`)

## translate

The stage that turns segments into translated text without ever trusting a whole answer.
A chunk holds up to twenty consecutive lines in transcript order and may mix source
languages: each line is tagged with its own language label, the chunk's language names its
distinct labels sorted and joined with `+`, and the prompt is composed from the target
profile and every source profile in the chunk, with one profile's rules for a
single-language chunk and a `## Source languages` block plus the tagged-line rule for
several. A kept line whose label equals the target's tag, or names no shipped profile, is
written as spoken and calls nothing for it. Answers are keyed by segment id and nothing in
the request or
the answer carries a time, and a partly believable payload is rejected wholesale.
`translated.json` is rewritten atomically after every chunk, and a kill leaves a partial
file that `load_translated` rejects: the next run translates again from the first chunk,
while earlier stages resume from their artifacts.

Where: `src/subsmith/pipeline/translate.py`, `src/subsmith/pipeline/prompt.py`
(`compose_prompt`)

## translated.json

The translated text per segment id, rewritten atomically after every chunk, with a
fingerprint of the segments (each line's text and language), target, context and glossary
it was made for. `source_lang` names the distinct source labels, joined with `+` when the
speech changed language. A complete
file is reused on resume only when that fingerprint matches; a partial file left by a killed
run makes the translate stage start again from the first chunk. Job state, never a
deliverable.

Where: `src/subsmith/pipeline/translate.py` (`translate_segments`, `load_translated`,
`translation_fingerprint`)

## trim

Shortening a cue's text, the last resort in the fit ladder after `split`, `extend` and
`condense` have been tried. It is always recorded as a trim adjustment with the cue id and
counted in `qa.json`, because a silent truncation is the failure this project exists to
prevent.

Where: `src/subsmith/pipeline/cues.py`, `src/subsmith/pipeline/output.py`

## variant

The size class of an on-screen model, `mobile` or `server`. The variant comes from the repo
name and the file set comes from the role: a recogniser installs an ONNX file with its YAML
config, a detector installs the ONNX file only. The recogniser's crop cap follows the
variant, because a server model is dynamic to a larger input. `models install` and `models
status` take the server variant by default when an accelerator ONNX Runtime provider or an
NVIDIA card is present and the language has one, the mobile variant otherwise, and
`--server` or `--mobile` overrides that; a run resolves the same way from its
`onscreen.device` plan, and a message that names a missing server recogniser names the
`--server` install command.

Where: `models.toml`, `src/subsmith/model_lock.py`, `src/subsmith/models.py`,
`src/subsmith/models_cli.py`

## verbosity

The three log levels the global flags select: default info (the progress view and our own
warnings), `--verbose` debug (third-party library detail and per-step timings) and `--quiet`
errors and final paths only. Third-party noise is silent by default: Hugging Face hub
logging is set to error with its progress bars disabled (`HF_HUB_DISABLE_PROGRESS_BARS`),
and the OCR engine sets onnxruntime's logger severity to error immediately before it opens
sessions; `--verbose` restores warnings and bars. A watch run hands its level to every job
child as `--verbose` or `--quiet` before the verb and gates the loop's own status lines and
warnings the same way. Under `--quiet` a non-JSON run prints only written paths: the skip,
dropped and finished human lines are suppressed, while their structured events still go out
under `--json`.

Where: `src/subsmith/cli/log.py` (`Verbosity`, `configure_third_party`, `onnx_severity`),
`src/subsmith/onscreen/onnx_engine.py` (`set_logger_severity`),
`src/subsmith/cli/__init__.py` (`_strip_global_flags`), `src/subsmith/watch/loop.py`
(`child_argv`, `WatchLoop`), `src/subsmith/cli/run.py` (`_Events`)

## watch state

The JSON files under `<home>/state/watch` that `status` reads, one per watched root, keyed
by a hash of the resolved root: a format version, the settings fingerprint, a
`last_reconcile` ISO 8601 timestamp, and `files`, a map from a relative video path to a
record holding its size, mtime, last verdict (`queued`, `started`, `skip`, `done` or
`failed`), reason, attempt count, timestamp and job directory. A file is re-checked when
its size or mtime changes or the fingerprint changes; a file that does not parse is
discarded with one warning and rebuilt. A lock file beside each state file keeps a second
watcher off the same root.

Where: `src/subsmith/watch/state.py` (`RootState`, `FileRecord`, `WatchLock`),
`src/subsmith/watch/loop.py`, `src/subsmith/cli/status.py` (`read_state`,
`WATCH_STATE_DIR`)
## watch

One run of the directory watcher: `watch.include` plus the paths given on the command line,
matched against the tree by globs in which `*` stays inside one segment, `**` as a whole
segment crosses separators and matches zero or more segments, neither reaches or crosses a
segment starting with a dot, a bare directory selects its immediate entries rather than the
directory node, and a trailing `**` therefore also selects its own root when that root
exists as a directory. An exclude wins over an include, and an excluded
directory is pruned with its subtree and logged once. Include patterns must be absolute;
relative excludes (the shipped defaults are relative) are anchored at each watched root.
Every include root is tested against the excludes anchored at the root and at every ancestor
directory, so a root whose own name an exclude matches (a hidden directory, a `Subs`
directory, a sample file) is refused and a directory root is pruned and reported. A root
nested at or below another include's static root has each ancestor inside that tree tested
too, even when that include is depth-bounded, so naming a path below an excluded directory
never overrides the exclude and the outermost excluded directory is pruned once; ancestors
outside every other watched tree are not tested, which keeps a library below a hidden
directory watchable. A command-line path joins `watch.include` for that run and is never
written back to the settings file. The watch verb runs the loop with
`output.target_languages` as the targets and no source language: `watch.source_lang` is
optional and ignored with one warning when a v0.2.0 file still carries it, and `--source` is
accepted without changing the run. Without a configured source the burned-in check reports
`burned_in_ambiguous` and generates, because captions cannot be attributed to a script.
`--force` processes a file the skip rule would skip and `--once` reconciles one pass and
exits. The loop behind it runs an observer in `events = "auto"`
mode and only a reconciling scan every `reconcile_interval_s` in `"scan"` mode, queues a
file only after `settle_s` with an unchanged size and mtime, and runs one job child at a
time in mtime order, each in its own process group. Each watched root gets an observer at
the shallowest depth its include needs (one level unless a pattern reaches below it), each
with its own observer so one refused root leaves the others watched; an include root is
resolved before it is matched, watched and recorded, so an event under a symlinked root
matches its pattern. A watch the kernel refuses (ENOSPC, EMFILE) leaves that subtree to
the scan with one warning naming `fs.inotify.max_user_watches`, and an event for a file
whose recorded verdict is `done`, `skip` or `failed` does not reopen it unless its size or
mtime changed. The start line names each root and its filesystem,
an excluded directory logs as `prune <path>`, a marker that names the language without the
region a target requires logs as `near-miss <path> <tag>: <evidence>`, and
`watch.job_timeout_s` of 0 derives each job timeout as six times the video duration with a
900 second floor while a positive value fixes it. A transient failure is retried up to
`max_attempts` before the failed verdict is recorded, and only a terminal failure counts
toward the three consecutive same-class failures that stop the loop.

Where: `src/subsmith/watch/glob.py`, `src/subsmith/watch/settings.py`,
`src/subsmith/watch/loop.py`, `src/subsmith/watch/state.py`,
`src/subsmith/cli/watch.py`

## word

One recognized word with its own start and end time in milliseconds. Word times, not segment
times, are the boundary every cue edge derives from.

Where: `src/subsmith/pipeline/types.py` (`Word`)
