# AGENTS.md

## Build and test

| command | meaning |
|---|---|
| `make check` | ruff format check, ruff lint, mypy, test hygiene, fast pytest. Exit 0 pass, 1 the work is wrong, 3 the check could not run. |
| `make test` | fast pytest only |
| `make test-integration` | pytest marked integration: real subprocesses, generated repositories and external tools |
| `make test-slow` | pytest marked slow: real ffmpeg and model runs |
| `make fmt` | rewrite formatting in place |

`make check` is the contract. A change is done when it exits 0 and the acceptance command
named in its pull request exits 0. A dev server that starts, or a screenshot, is not done.

Tooling lives in a venv or a nix shell. If `ruff`, `mypy` or `pytest` is absent,
`make check` exits 3 and no one should treat that as a pass.

```bash
uv sync --frozen --python 3.14 --extra dev
PATH="$PWD/.venv/bin:$PATH" make check
```

`uv.lock` is the lockfile for both the uv venv and the Nix flake, which derives its
Python environment from `pyproject.toml` and `uv.lock` rather than repeating dependencies.

## Code and tests

The shared coding standards are the default; this section records only what is true here.

- mypy is the typing gate and runs over `src` and `tests`, so every def is annotated.
  Never relax `disallow_untyped_defs` to land a change.
- Ruff is the only formatter and linter. `T20` (print), `PT` (pytest mistakes) and
  `RUF100` (unused noqa) are candidates once the suite is clean under them; enabling a
  rule is its own change.
- A test is named after the behaviour it protects, not the function under test. A
  changed function is not a test obligation; a behaviour a user can see is. A new test
  states the behaviour or acceptance id it protects in its name or docstring.
- A test protects observable behaviour or a failure contract, not an implementation
  detail. Before adding one, ask: would a user or caller notice the change, would a
  behaviour-preserving refactor fail the test, and does it prove the contract or merely
  restate the implementation? If it would fail only because internals moved, rewrite
  or delete it.
- Test success, failure and what the failure leaves behind: no partial files,
  resumable jobs, preserved backups, masked secrets, compatibility with older artifacts,
  and deterministic ordering or output. A failure test that checks only the exception
  and not the resulting state is incomplete.
- Do not over-specify. Private helpers, mock call order, incidental wording and every
  equivalent input spelling make tests fragile. Assert exact values only where they are
  part of the contract: timing, file formats, exit codes, error keys and lines, and
  documented CLI output.
- Static source, repository-layout or config assertions are guards, not behaviour
  coverage. State the failure they prevent and prefer a lint, CI check, build check or
  runtime smoke test. Do not assert workflow YAML, Dockerfile or flake text when the CI
  job or smoke script runs it. Keep a static test only when no runtime check catches
  the failure, and keep one assertion per guard rather than a matrix of text matches.
- Extend or merge an existing test before adding a new file; do not add a second test
  that repeats a behaviour already covered. `python scripts/test_hygiene.py` reports
  duplicate bodies, duplicate names and unmarked heavy tests.
- Speech and translation stay behind the protocols with the fakes in `tests/fakes.py`:
  no network, no API key, no real subprocess and no GPU in the default suite. `slow`
  marks real ffmpeg/model runs, `integration` marks subprocess or repository-tool runs,
  and `gpu` marks CUDA runs.
- Python 3.14 syntax: `list[str]`, `X | None`, no `from __future__ import annotations`.
- No coverage gate and no test-count target.

## Glossary

`GLOSSARY.md` at the repository root is where the vocabulary of this project is written
down: the domain terms used in code, tests, CLI help, commit bodies and pull-request prose.
It is the only place a term is defined.

- One entry per term, alphabetical: what the term means, and where the behaviour that
  defines it lives in this tree.
- An entry describes what the code does now. When an entry and the code disagree, the code
  is correct and the entry is the defect.
- A change that touches a domain term updates its entry in the same pull request:
  introducing, renaming, narrowing or retiring a term all count as touching it.
- A user-visible word (a CLI verb, a setting, an output mode) gets the same entry as an
  internal type name; the README and the CLI help paraphrase an entry, never redefine it.

## Ownership

| area | paths | notes |
|---|---|---|
| contract | `AGENTS.md`, `GLOSSARY.md`, `Makefile`, `scripts/check.sh`, `scripts/test_hygiene.py` | an entry in `GLOSSARY.md` is updated by the change that makes it true; an acceptance assertion lives outside this repo and changing one needs maintainer agreement |
| pipeline | `src/subsmith/pipeline/`, `tests/pipeline/` | pure functions, no Qt imports |
| onscreen | `src/subsmith/onscreen/`, `tests/onscreen/` | OCR adapters behind a protocol; models are fetched, never committed |
| languages | `src/subsmith/languages/` | one module per language under `profiles/`, named by its tag; data and per-language rules live there |
| worker | `src/subsmith/worker/` | process boundary, JSON-lines protocol |
| ui | `src/subsmith/ui/` | Qt widgets only, no pipeline logic |
| packaging | `packaging/`, `.github/workflows/`, `flake.nix` | release artifacts |

## Never touch

- `LICENSE` (legal text, MIT, owner decides)
- `.github/workflows/release.yml` secrets and environment names
- an acceptance assertion's meaning, without maintainer agreement first
- any file outside the area the change declares

## Rules that are not negotiable

- Commits follow Conventional Commits (`type(scope): description`); the version follows
  Semantic Versioning. `.githooks/commit-msg` enforces the format, `scripts/install-hooks.sh`
  installs it.
- Timestamps come from speech recognition only. No model output ever sets a time.
- Audio is resampled to 16 kHz mono and never trimmed before recognition.
- No em-dashes or en-dashes in English subtitle output.
- No silent truncation. Every trim and every condense is logged with its cue id.
- No network in tests. Speech and translation go behind protocols with fakes.
- Never commit a model file, an audio file, or a generated SRT.
- A language profile is a Python module under `src/subsmith/languages/profiles/`, named by
  its canonical lowercase BCP 47 tag with `-` written as `_` (`zh_hant.py`). The module
  declares its tag and the registry refuses one that disagrees with the name. The codes a
  profile stores are the ones that differ from the tag: `whisper` for the model's token,
  `aliases` for the spellings containers write, and `iso_639_2b` for the three-letter
  bibliographic code `iso` naming writes. The two-letter ISO code is the tag's language
  subtag and is not stored.
- Core stages are language-agnostic: no per-language vocabulary, script literal or language
  name in `src/subsmith/pipeline/` or `src/subsmith/onscreen/`. A stage whose rules differ
  per language reads them from the source or target profile, and a rule that needs code
  lives beside the profile that supplies it.
- Never push to the default branch. Branch, push, open a PR, a human merges.
