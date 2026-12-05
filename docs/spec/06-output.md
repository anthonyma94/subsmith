# Lane 06: output

Write the files a user actually keeps.

## Inputs

The final cue list, the job directory, the display offset.

## Outputs

The deliverables are `<stem>.<tag>.srt` and `<stem>.<tag>.ass`. The job directory also
holds `qa.json` for the UI's QA report and the working files each stage needs:
`segments.json`, `onscreen.json`, `glossary.tsv`, `translated.json`, `cues.json`. A
working file is internal state for resume and the cue table, never a deliverable: v1 has
no flag that exposes one, and a debug dump is out of scope. The tag is the target
profile's canonical BCP 47 tag, lowercased, so two scripts of one language cannot collide
in a folder.

## Design notes

Two files from one cue list. The SRT is the portable copy; the ASS is the copy that keeps
the difference between dialogue and on-screen graphics visible.

**SRT.** Numbering is sequential from one with no gaps. Times are `HH:MM:SS,mmm` with
hours unbounded. A trailing newline ends the file, and each cue is separated by a blank
line. A cue carries up to three lines: graphics lines first, dialogue lines last. SRT has
no styling, so a mixed cue reads as plain text and the order is the only signal.

**ASS.** Script info and two styles in a V4+ styles block. `Dialogue` is the target
language's normal subtitle style. `ScreenText` is smaller, italic, a different colour, and
drawn with a translucent backing plate so it stays legible over the picture. A mixed cue
is one event whose graphics lines carry an inline override (`{\i1\c...}`) and reset before
the dialogue lines, because a style applies per event and the distinction is per line.
Placement follows the cue policy: graphics above dialogue, both bottom anchored by default,
with the alignment field left to the profile so a player that anchors at the top keeps
graphics above dialogue.

**Writes are atomic.** Write to a temporary name in the same directory, then rename.
An existing output file is never overwritten without an explicit overwrite flag, in which
case the previous file is renamed with a `.bak` suffix first. The display offset is applied
to both files at write time.

**Output format is a setting, both by default.** The in-memory settings object carries
the format choice: `both` (the v1 default), `srt`, or `ass`. v1 renders no control for it,
on the same rule as the cue numbers; the writer reads the value at job start, so adding
the screen later does not change the writer. `ass` alone is the lossless choice, `both`
adds the portable copy, and `srt` alone flattens graphics into ordered plain lines. A
format that cannot carry styling still writes the text; it never drops a graphics line
silently.

`qa.json` carries: cue count, covered duration, average characters per second, longest
line, overlap count, maximum cue-to-word delta, count of trims, count of condenses,
glossary audit warnings, first speech onset versus first cue start, the device and model
used, the OCR engine and its execution provider, the number of on-screen cards, the number
of attribution cards left untranslated, and the resolved source and target tags.

## Acceptance assertions

- OUT6.1 A generated SRT parses with a strict SRT reader and every block has an index,
  a well-formed time line, and non-empty text.
- OUT6.2 Indices are sequential from one, and times are strictly increasing with no
  overlap.
- OUT6.3 A file that already exists is not overwritten unless the overwrite flag is
  set, and then the old file is preserved as `.bak`.
- OUT6.4 `qa.json` contains every field listed above and validates against the schema.
- OUT6.5 A successful run exposes only the subtitle deliverables and the QA report: the
  writer returns the SRT and ASS paths (or the one the format selects), and no working
  file is presented as an output.
- OUT6.6 Hours beyond 99 do not break the SRT time format, verified with a synthetic
  cue at 100 hours.
- OUT6.7 The output filename uses the source stem and the target profile's tag,
  lowercased, and the cost of a hyphenated suffix (player language selection is by two or
  three letter code) is stated in the release notes or the UI, not implied.
- OUT6.8 A cue carrying both kinds writes its graphics lines before its dialogue lines in
  both files, and no block exceeds three lines.
- OUT6.9 A generated ASS declares both styles, and a mixed event carries the inline
  override on its graphics lines only, with the style reset before the dialogue lines.
- OUT6.10 The ASS parses as a valid script: one script info block, a styles block with
  `Dialogue` and `ScreenText`, and events whose start is before their end.
- OUT6.11 The same cue list and offset produce an SRT and an ASS whose event times agree
  to the millisecond.
- OUT6.12 The writer selects its files from the settings object's format: `both` writes
  the pair, `ass` writes only ASS, `srt` writes only SRT, and with no value set the
  default is `both`.
