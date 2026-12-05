# Lane 03: glossary

A hidden working file that keeps names consistent across a job, and across re-runs of
the same job.

## Inputs

`segments.json` from pass one, plus names the user typed into the job context.

## Outputs

`glossary.tsv`, tab separated: `source_term`, `target_term`, `note`.

## Design notes

No UI in v1. The file is generated, used, and kept in the job directory. If it already
exists there, it is loaded and extended rather than replaced, which is what a re-run of
the same job relies on. One glossary belongs to one job; v1 has no shared or
series-level file.

Candidate extraction is one call to the translation endpoint after pass one. It receives
the job context and the pass-one transcript and nominates the names, places,
organisations, works, dishes and recurring terms whose English rendering has to stay the
same, with a dictionary headword and one English rendering for each. The pipeline keeps
only terms that occur literally in the pass-one text, normalises them to NFC, deduplicates
them and caps the new rows, so a model cannot invent a term. An entry is a stem; the
source and target language rules decide how it appears in a line, including inflection,
address forms and particles. A term with no rendering stays in the file with an empty
target and is treated as context only. A nomination that fails leaves the job valid and
records the error in `qa.json`.

The glossary is applied three ways: as `hotwords` for the second recognition pass, as a
hard block in every translation prompt, and as a final audit over the SRT.

## Acceptance assertions

- GL3.1 `glossary.tsv` is written after pass one and before pass two, with a header row
  and one row per term.
- GL3.2 An existing glossary in the job directory is loaded, and no existing row is
  overwritten by generation.
- GL3.3 Every glossary row with a non-empty target appears in the translation prompt
  block for every chunk.
- GL3.4 The audit lists each cue where a source term is present but its target term is
  absent or spelled differently, as a QA warning.
- GL3.5 No glossary surface appears in the UI in v1.
- GL3.6 Deleting the glossary and re-running produces a valid job without a crash.
- GL3.7 `glossary.tsv` is UTF-8 with a BOM, and every field escapes backslash, tab,
  newline and carriage return (`\\`, `\t`, `\n`, `\r`), so a note can be a sentence
  without breaking the one-row-per-line shape.
- GL3.8 A nominated term is written only when it occurs literally in the pass-one text;
  a term that does not is absent from the file.
- GL3.9 A nomination that fails leaves the job valid, writes no new terms, and records the
  error in `qa.json`.
- GL3.10 The glossary block in the translation prompt says that an entry is a stem and
  that the source and target language rules decide how it appears in a line.
