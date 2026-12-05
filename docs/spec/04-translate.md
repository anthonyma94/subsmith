# Lane 04: translate

Source text to target text, chunked, id-keyed, and validated.

## Inputs

`segments.json`, the source and target language profiles, `glossary.tsv`, the job context.

## Outputs

`translated.json`: a map from segment id to target text, plus a record of which chunk
and which attempt produced it.

## Design notes

Chunks of twenty cues. The request is a JSON object keyed by the string form of the
segment id. The prompt is composed from five parts:

1. Base rules (ids preserved, no renumbering, no timestamps, no summarising).
2. Source profile fragment (romanization, honorifics, speech level handling).
3. Target profile fragment (line width, punctuation, register, no em-dashes for English).
4. Scene context from the job, in the user's words.
5. Glossary block, then the previous three finished lines for cohesion.

`response_format` is `json_object` where the endpoint accepts it. Validation is a
pydantic model over the exact id set. On validation failure the request retries once
with the error appended; after that, only the failing ids are re-requested one per call.
Each chunk is appended to `translated.json` as it completes, so a network drop costs one
chunk, not the job.

The model produces no timestamps. Timing is untouched by this lane.

## Acceptance assertions

- XL4.1 No chunk exceeds twenty cues, and the union of chunk ids equals the segment id
  set exactly once.
- XL4.2 A response missing one id triggers exactly one retry with the validation error
  in the prompt, and the missing id is recovered.
- XL4.3 A response with an extra id, a renumbered id, or non-string values is rejected
  before it reaches `translated.json`.
- XL4.4 No request or response contains a timestamp field.
- XL4.5 Endpoint, model, and key come from the `[translate]` settings table, each of which
  may be written as `{env:NAME}` or `{file:PATH}` and is resolved before the first request,
  and a base URL with a path prefix (for example `/v1`) works unchanged.
- XL4.6 A chunk that fails permanently is recorded with its ids and the job continues
  to the fit stage with those cues in the source language, flagged in the QA report.
- XL4.7 A canned-response fake translator satisfies every assertion above with no
  network access.
