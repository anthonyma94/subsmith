# Lane 07: worker

Run the pipeline out of process, so the window survives a crash and cancel is a kill.

## Inputs

A job description from the UI or the command line: input path, profile pair, context,
settings, job directory.

## Outputs

JSON lines on stdout, one event per line: `{type, stage, current, total, detail}`.
Final event is `done` or `error`.
Exit codes: 0 success, 1 pipeline failure, 2 bad job description.

## Design notes

The same executable runs as the worker under `--worker <job.json>`. The UI spawns it
with `QProcess` and reads line-buffered stdout. No state is shared in memory, which
keeps CUDA, CTranslate2, and the model cache out of the UI process entirely.

Stages: `probe`, `extract`, `transcribe`, `glossary`, `translate`, `fit`, `write`.
Each stage declares its output artifact. Resume inspects the job directory, validates
each artifact against its schema, and skips stages whose outputs exist and validate.

Every artifact write is atomic (temporary file plus rename), so a kill can never leave a
truncated JSON file that a later resume would trust.

A job directory is a generated 32 character hex id under the app data `jobs` directory,
not a video title, so a name cannot capture a path or a reserved Windows device name.
The run holds an exclusive lock on the directory; a second run on the same id refuses
with the directory named instead of interleaving writes.

Cancel is `terminate()` then `kill()` after two seconds. Completed artifacts stay.

## Acceptance assertions

- WK7.1 A worker run emits one JSON object per line, and every line parses.
- WK7.2 Progress events for a stage increase monotonically and end at `total`.
- WK7.3 Killing the worker mid-translate leaves `segments.json` intact and valid.
- WK7.4 Re-running the same job after a kill skips `probe`, `extract`, and `transcribe`,
  and the emitted stage list proves it.
- WK7.5 A corrupted artifact causes that stage to re-run rather than be trusted.
- WK7.6 Cancel returns within two seconds and the final event is `cancelled`.
- WK7.7 A job description missing a required field exits 2 with the field named.
- WK7.8 The UI never imports `faster_whisper` or the translation client directly.
- WK7.9 A second run on a job directory already held refuses with the directory named,
  and the first run's artifacts stay intact.
