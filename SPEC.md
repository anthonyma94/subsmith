# subsmith: product specification

## What it is

A desktop application that takes a video file or a link, transcribes the speech, and
produces a timed subtitle file translated into a target language, plus the working
artifacts needed to revise that file later without re-running the whole pipeline.

It is a local tool with one network dependency: the translation request goes to an
OpenAI-compatible endpoint that the user configures. Speech recognition runs on the
user's machine, on GPU when a CUDA device is present and on CPU otherwise.

## Who uses it

1. **The maintainer**, subtitling Korean media for English-speaking viewers on a
   Windows or Linux desktop with an NVIDIA GPU.
2. **Anyone who finds the repo**, on the same two platforms, running a file they own
   and pointing the app at their own endpoint and key.

That second user is why settings exist as a screen, why nothing is hardcoded to one
provider, and why the app must run without a Python installation.

## What v1 must do

1. Accept a local video file (mp4, mkv, webm, mov, avi, ts). No URL input: downloading
   from video sites brings signature churn, cookies, and rate limits into a tool that
   does not need them.
2. Read the container offset from ffprobe and carry it through to every cue.
3. Use an embedded subtitle track when one exists and is usable, instead of running
   speech recognition blindly.
4. Transcribe with faster-whisper, word-level timestamps, a second pass biased by a
   generated glossary, GPU when available.
5. Translate in id-keyed chunks against any OpenAI-compatible endpoint, with a scene
   context field, a glossary block, and rules loaded from language profile files.
6. Shape cues to a per-target-language policy, fitting text by splitting, extending
   into silence, then condensing, and trimming only as a logged last resort.
7. Write an SRT and a styled ASS from one cue list, with the QA report and the working
   files kept inside the job directory rather than offered as outputs.
8. Read on-screen text with a local OCR engine, discard the fragments that match
   recognised speech, and treat the rest as content: translated, timed to the frame it
   appeared on, and placed above the dialogue.
9. Run the pipeline in a worker process that can be cancelled and resumed per stage.
10. Present a Qt job screen (input, languages, context, progress, cue table) and a
    settings screen.
11. Ship as a PyInstaller build for Windows and Linux through GitHub Actions, with a
    Nix flake for the maintainer's own machine.

## What v1 must not do

- No URL or streaming input, and no bundled downloader.
- No in-app video playback. The cue table is the review surface; a button opens the
  system player at a cue's timestamp.
- No user-facing glossary editing. The glossary is a working file.
- No subtitle editing, keyframes, waveform, or timeline.
- No OCR of arbitrary picture content: no object detection, no scene description, no
  reading of text that the detector did not find. On-screen text only.
- No diarization, no speaker labels.
- No macOS build. The transcriber interface leaves room for a Metal backend later.
- No language pack beyond Korean source and English target. The profile mechanism is
  built in v1 and proven by a second pair in a later milestone.

## Definition of done for v1

`make check` exits 0 on both CI runners. A 45 minute Korean video produces an English
SRT and ASS with no overlapping cues, no cue more than 200 ms from its word boundaries,
no cue longer than three lines, on-screen cards translated and placed above the dialogue,
a QA report listing any trim or condense, and a Windows artifact that runs on a machine
with no Python installed.
