# Lane 05: fit and timing

Make each cue readable, inside its time, without losing content.

## Inputs

`segments.json` word times, `translated.json`, and the cue policy the in-memory settings
object resolves for the target language.

## Outputs

An in-memory cue list with final `start_ms`, `end_ms`, `lines[]`, plus a list of
adjustments that were made.

## Design notes

Cue policy per target language: characters per line, characters per second, minimum
duration, maximum duration. The shipped defaults live in the `profiles/_defaults.py` module
and a profile overrides any of them; English's are 42, 21, 0.8 s, 7 s. The effective numbers
enter the in-memory settings object at load, and this stage reads them from there rather
than from the profile or a constant, so a settings screen is additive. v1 ships no screen
for them; that absence is the only limit on editing. Line counts are not part of the policy:
how
many lines a subtitle may occupy is a screen rule (FT5.9), not a property of a language,
and the policy comes from the target because it describes how the output language reads.

**Screen budget.** The unit that must not be exceeded is the frame, not the cue: at most
three text lines at any instant. Dialogue takes one or two of them, on-screen graphics
take what is left, and graphics never exceed two lines. So a two line dialogue leaves one
graphics line, and a one line dialogue allows two. The reverse is not allowed: dialogue
never grows because graphics shrank. Graphics lines come first in the block and dialogue
lines last, which places graphics above dialogue in a bottom anchored frame and keeps
that order when a player anchors the block at the top.

**Speakers.** A cue may hold one speaker or two, one speaker per line. Every line after
the first in a cue begins with `»` (U+00BB) and a space, and those two characters count
inside the line's character budget. Two speakers is the ceiling because the dialogue
budget is two lines.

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
- FT5.2 Every cue has at most two dialogue lines and the target's characters per line, or
  carries a logged trim.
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
- FT5.8 Cues shorter than the target minimum are merged into a neighbour or reported in
  the QA summary, never silently dropped.
- FT5.9 No cue carries more than three text lines. A cue with two dialogue lines has at
  most one graphics line, a cue with one dialogue line has at most two, and graphics lines
  never exceed two whatever the dialogue does.
- FT5.10 A cue that holds two speakers has one speaker per line, and each line after the
  first begins with `»` and a space, counted inside the line's character budget.
- FT5.11 In every cue, graphics lines precede dialogue lines.
- FT5.12 The fit stage reads its four numbers from the in-memory settings object; changing
  the target's cue policy there changes the result without touching the stage.

