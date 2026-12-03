# Contributing to subsmith

subsmith takes contributions against the repository contract, not against a conversation.

## Before you write code

1. Read `SPEC.md` for scope and the lane file in `docs/spec/` for the acceptance
   assertions your change will satisfy.
2. Open an issue naming the assertion id. A change that does not map to one needs the
   assertion added first, in its own pull request, because the assertion is the thing
   that will still be true after your code is rewritten.
3. One pull request, one lane, one purpose. If a change spans two lanes, split it.

## Working rules

- Tests first. The failing test named after the assertion is the start of the work.
- `make check` must exit 0. Exit 1 means the change is wrong. Exit 3 means tooling is
  missing and is not a pass.
- No network in tests. Speech recognition and translation sit behind protocols with
  fakes, so the suite runs on a machine with no GPU and no API key.
- Do not edit `LICENSE`, change numbered assertions, or touch files outside your lane
  without maintainer agreement.

## Commits and pull requests

- Small commits, imperative subject line, body explaining why rather than what.
- The pull request body names the assertion ids, the command you ran, and its exit code.
- A maintainer merges. Authors do not merge their own work, and a green check is
  evidence, not approval.

## Reporting a bad subtitle file

Attach three things: the `ffprobe -show_format -show_streams` output for the source, the
generated SRT, and `qa.json` from the job directory. `qa.json` is what makes a timing or
truncation report reproducible instead of an impression.

## Language pairs

A new pair is a data change: one TOML file per language under `src/subsmith/languages/`,
plus a golden test. Prompt rules, romanization policy and cue width live there, not in
Python, so a contributor can add a language without touching the pipeline.
