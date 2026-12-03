# Lane 05: fit and timing

Make each cue readable, inside its time, without losing content.

## Inputs

`segments.json` word times, `translated.json`, the target language profile's cue policy.

## Outputs

An in-memory cue list with final `start_ms`, `end_ms`, `lines[]`, plus a list of
adjustments that were made.

## Design notes

Cue policy per target language: characters per line, maximum lines, maximum characters
per second, minimum duration, maximum duration. English defaults 42, 2, 21, 0.8 s, 7 s.
A CJK target overrides characters per line lower.

Fit order, applied per cue, stopping at the first that works:

1. The translation prompt already carried the duration and character budget, so most
   cues arrive fitting.
2. Split at a clause boundary when a silence gap of at least 120 ms follows and both
   halves clear the minimum duration.
3. Extend the end into following silence, capped by the next cue's start minus 40 ms.
4. Condense with a dedicated request for that one cue, rejected if the result drops a
   number or a glossary term.
5. Trim the text, and log the cue id, original, and final length as a QA warning.

Timing rules: a merge takes the earliest word start of its parts and the latest word
end. A shortened end never moves a start. A split divides at a word boundary inside the
gap. No cue may overlap its neighbour. Stored cues are never mutated by the display
offset; the offset is applied only at write time.

## Acceptance assertions

- FT5.1 After shaping, no two cues overlap and every cue has `end_ms > start_ms`.
- FT5.2 Every cue has at most the profile's lines and characters per line, or carries a
  logged trim.
- FT5.3 A merge's start equals the earliest contained word start and its end equals the
  latest contained word end.
- FT5.4 For every unsplit, unmerged cue, `abs(cue.start_ms - first_word.start_ms)` and
  `abs(cue.end_ms - last_word.end_ms)` are both at most 200 ms.
- FT5.5 A cue whose translation overflows is split or extended before it is trimmed;
  a fixture with a known overflow produces a split, not a trim.
- FT5.6 A condense that drops a glossary term or a digit is rejected and the previous
  candidate is used.
- FT5.7 A non-zero display offset shifts every cue by that amount at write time only,
  and re-reading stored cues shows the unshifted values.
- FT5.8 Cues shorter than the profile minimum are merged into a neighbour or reported in
  the QA summary, never silently dropped.
