# Lane 06: output

Write the files a user actually keeps.

## Inputs

The final cue list, the job directory, the display offset.

## Outputs

`<stem>.<target>.srt`, `qa.json`, and the retained artifacts: `segments.json`,
`glossary.tsv`, `translated.json`.

## Design notes

SRT only in v1. Numbering is sequential from one with no gaps. Times are
`HH:MM:SS,mmm` with hours unbounded. A trailing newline ends the file, and each cue is
separated by a blank line.

Writes are atomic: write to a temporary name in the same directory, then rename. An
existing output file is never overwritten without an explicit overwrite flag, in which
case the previous file is renamed with a `.bak` suffix first.

`qa.json` carries: cue count, covered duration, average characters per second, longest
line, overlap count, maximum cue-to-word delta, count of trims, count of condenses,
glossary audit warnings, first speech onset versus first cue start, and the device and
model used.

## Acceptance assertions

- OUT6.1 A generated SRT parses with a strict SRT reader and every block has an index,
  a well-formed time line, and non-empty text.
- OUT6.2 Indices are sequential from one, and times are strictly increasing with no
  overlap.
- OUT6.3 A file that already exists is not overwritten unless the overwrite flag is
  set, and then the old file is preserved as `.bak`.
- OUT6.4 `qa.json` contains every field listed above and validates against the schema.
- OUT6.5 `segments.json`, `glossary.tsv`, and `translated.json` remain in the job
  directory after a successful run.
- OUT6.6 Hours beyond 99 do not break the SRT time format, verified with a synthetic
  cue at 100 hours.
- OUT6.7 The output filename uses the source stem and the target language code.
