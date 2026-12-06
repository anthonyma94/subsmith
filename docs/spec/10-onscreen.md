# Lane 10: onscreen

Text that is on the picture but not in the audio: caption cards, time and place cards,
signs, nameplates, product blurbs, gag captions. It is content, so it is translated and
placed, not silently dropped.

## Inputs

The video path, `probe.json`, `segments.json` from lane 02, the source language profile,
and the OCR setting (engine and, for the optional vision engine, endpoint and model).

## Outputs

`onscreen.json`: one record per card with `start_ms`, `end_ms`, `text`, `confidence`,
`box` (x, y, width, height in source pixels), `first_frame`, `last_frame`, and `kind`
(`graphic` or `attribution`). An empty list when the engine is off or nothing was found.

## Design notes

**Sampling.** Frames are taken at 1 fps through the same runner seam ingest uses for
ffmpeg, inside the video duration. No frame is written to disk unless debug is on.

**Regions.** A text detector proposes boxes. Two regions are always sampled for a video
with a text subtitle track: the bottom third (the band a burnt-in caption occupies) and
the full frame at reduced scale, so a card in the middle of the picture is not missed.

**Recognition.** The local engine is ONNX Runtime with the PP-OCRv5 detection model and a
language recognition model from the same family. Korean uses `korean_PP-OCRv5_mobile_rec`
(13.4 MB); it is the highest accuracy Korean recognition model Paddle ships, because the
server sized model exists only for Chinese, English and Japanese. Other languages add
their own recognition model and their own golden test.

Model files are fetched by `scripts/fetch_models.sh` into the app data directory, checked
against a pinned sha256, and never committed. The manifest lives beside the script.

**Provider.** `onnxruntime` decides. When the CUDA provider loads, it is used and recorded
in `qa.json`; otherwise the CPU provider is used and the job says so once. The same code
path serves both.

**Classification.** Every fragment is compared with what the recogniser heard in the same
second, after normalising case, spaces and punctuation. A fragment that matches is a
dialogue caption and is discarded, because lane 02 already carries that text. The rest
are cards. This is the rule that separates the two sources, and it is a pure function so
it is tested without a model.

**Grouping.** Identical text on consecutive frames becomes one card spanning the first to
the last frame it appeared on. A card is held for at least 2200 ms and never beyond 8000 ms,
and it ends at the frame it was last seen, not at a fixed duration.

**Attribution.** A card that opens with a credit label, as the source language profile's
attribution rule defines it, is recorded with `kind = attribution`: kept in `onscreen.json`,
not translated, and listed in `qa.json`. The vocabulary is language data, so the lane names
no language and holds none of its own; a source profile with no attribution rule treats
every card as content. They credit someone; inventing a translation for a credit is worse
than leaving it.

**Engines.** `local` is the default and needs no network. `llm` sends each sampled frame
to an OpenAI-compatible vision endpoint the user configures, for cases the local model
reads badly; it costs tokens per frame and is off unless chosen. `off` skips this lane,
writes an empty `onscreen.json`, and states the omission in `qa.json`. Engines sit behind
one protocol with a fake, so CI never touches a model or a network.

## Acceptance assertions

- OS10.1 Frame sampling yields times at 1000 ms intervals from zero to the last whole
  second of the duration, and no time beyond it.
- OS10.2 The same text on consecutive frames produces exactly one card whose `start_ms`
  is the first frame and whose `end_ms` is the last frame, plus the hold rule.
- OS10.3 A fragment that matches recognised speech in the same second is discarded; a
  fragment that does not match becomes a card.
- OS10.4 A card shorter than 2200 ms is extended to 2200 ms, unless the next card starts
  earlier, in which case it stops 100 ms before that start.
- OS10.5 `engine = off` writes an empty list and a `qa.json` note naming the omission, and
  the job completes without an error.
- OS10.6 The engine reports the execution provider it used, and `qa.json` carries it.
- OS10.7 The fetch script refuses a model whose sha256 does not match the manifest, and
  no model file exists anywhere in the repository.
- OS10.8 The fake engine drives the whole lane in CI: sampling, grouping, classification
  and `onscreen.json` are produced with no network and no model.
- OS10.9 An attribution card is recorded with `kind = attribution`, is absent from the
  translated set, and is named in `qa.json`.
- OS10.10 A frame with no text produces no card and no error.
