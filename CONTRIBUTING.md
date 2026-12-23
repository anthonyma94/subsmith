# Contributing to subsmith

subsmith takes contributions against the repository contract, not against a conversation.

## Before you write code

1. Open an issue describing the behaviour and why it is wrong or missing. The product
   scope and the acceptance assertions are maintained outside this repository, so the
   maintainer replies with the assertion id and its text.
2. A change that does not map to an assertion needs one agreed first, as its own
   change, because the assertion is the thing that will still be true after your code
   is rewritten.
3. One pull request, one area, one purpose. If a change spans two areas, split it.

## Working rules

- Tests first. The failing test named after the behaviour is the start of the work; it
  states the behaviour or acceptance id it protects. Extend an existing test before
  adding another test for the same behaviour.
- `make check` must exit 0. Exit 1 means the change is wrong. Exit 3 means tooling is
  missing and is not a pass. The default suite is in-process: no network, no API key,
  no GPU, no real subprocess and no ffmpeg. `make test-integration` and `make test-slow`
  run the marked tiers; real-tool tests carry the matching marker.
- Do not add tests that assert workflow YAML, Dockerfile or flake text when the CI job or
  smoke script already exercises it. `python scripts/test_hygiene.py` reports duplication
  and unmarked heavy tests.
- Do not edit `LICENSE`, move an acceptance assertion, or touch files outside your area
  without maintainer agreement.

## Commits and pull requests

Commits follow **Conventional Commits** and releases follow **Semantic Versioning**. The
format is what lets the version be derived instead of argued about:

```
type(scope)!: description
```

| type | use for | version effect |
|---|---|---|
| `feat` | a new capability | minor |
| `fix` | a defect in shipped behaviour | patch |
| `perf` | faster with the same behaviour | patch |
| `refactor` | no behaviour change | none |
| `docs` | documentation only | none |
| `test` | tests only | none |
| `build` | packaging, dependencies | none |
| `ci` | workflows and runners | none |
| `chore` | maintenance that fits nowhere else | none |
| `revert` | undoing an earlier commit | follows the reverted commit |

- `scope` is optional and names the area or module: `fix(fit): cap cue end at next start`.
- A breaking change takes `!` before the colon, and a `BREAKING CHANGE:` footer explains
  it. That is the only thing that moves the major version.
- The subject is 72 characters or fewer, imperative, and has no trailing period.
- The body, when there is one, starts after a blank line and explains why.
- Merge commits, `Revert "..."` and `fixup!`/`squash!` messages are exempt.

`scripts/install-hooks.sh` points the clone at `.githooks/`, which rejects a subject that
does not match the format. Hooks are per clone, so run it once.

Version policy: the version lives in the package as `__version__` in
`src/subsmith/__init__.py` and is tagged `vX.Y.Z`. Before 1.0,
a breaking change moves the minor version, because the public surface is not promised yet.
A release is a pull request: `scripts/release.py` writes the next version on a branch, the
maintainer merges it, and the release workflow tags the merged commit, builds the archives
and the container images and publishes the release with notes generated from the commits
between tags.

## Reporting a bad subtitle file

Attach three things: the `ffprobe -show_format -show_streams` output for the source, the
generated SRT, and `qa.json` from the job directory. `qa.json` is what makes a timing or
truncation report reproducible instead of an impression.

## Language pairs

A new pair is a code change, not a data file: a language is one Python module under
`src/subsmith/languages/profiles/`, named by its canonical BCP 47 tag with `-` written as
`_`, plus one line in that package's `MODULES` and a golden test. The module holds what
differs per language (prompt fragments, cue numbers, the codes a container writes, the
attribution rule), so a contributor can add a language without touching the pipeline.
