# Lane 02: transcribe

Audio to timed segments, with word-level boundaries and a glossary-biased second pass.

## Inputs

`audio.wav` from ingest, the source language profile, a glossary (possibly empty).

## Outputs

`segments.json`: a list of records with `start_ms`, `end_ms`, `text`, `words[]`, and
which pass produced the segment.

## Design notes

faster-whisper, `word_timestamps=True`, `beam_size=5`, `condition_on_previous_text=False`
on the first pass to avoid repetition loops. Device resolves to CUDA when CTranslate2
reports a device, else CPU with int8.

Two passes. Pass one is raw. Candidate proper nouns are extracted from pass one and
merged with names supplied in the job context to build the glossary. Pass two re-runs
with `hotwords` set from the glossary. Segments that agree across passes are kept as is;
disagreements keep the pass-two spelling and are noted.

The model is selected by the job, default `large-v3`, alternative `large-v3-turbo`,
downloaded to the app data directory on first use with a checksum check and a visible
size in the UI.

Language is forced from the source profile by default, with an `auto` override per job,
because detection on short or music-heavy clips picks the wrong language confidently.

## Acceptance assertions

- TR2.1 `segments.json` validates against the schema and every segment has
  `start_ms <= end_ms`, with words inside the segment bounds.
- TR2.2 Word timestamps are present for every non-empty segment; cue times derive from
  word times, not segment times.
- TR2.3 The recorder field identifies pass one or pass two per segment.
- TR2.4 A silent fixture produces zero segments and the job proceeds to an empty-output
  error naming the cause.
- TR2.5 The chosen device (`cuda` or `cpu`) and model name are written to `probe.json`.
- TR2.6 With a glossary containing a name, pass two spells that name identically in
  every segment where it appears in the fixture.
- TR2.7 A CPU-only 30 second fixture transcribes end to end in CI with the tiny model,
  marked `slow`, no network access.
