# AGENTS.md

## Build and test

| command | meaning |
|---|---|
| `make check` | ruff format check, ruff lint, mypy, pytest. Exit 0 pass, 1 the work is wrong, 3 the check could not run. |
| `make test` | pytest only |
| `make fmt` | rewrite formatting in place |

`make check` is the contract. A change is done when it exits 0 and the card's own
acceptance command exits 0. A dev server that starts, or a screenshot, is not done.

Tooling lives in a venv or a nix shell. If `ruff`, `mypy` or `pytest` is absent,
`make check` exits 3 and no one should treat that as a pass.

```bash
uv venv --python 3.14 .venv
VIRTUAL_ENV=.venv uv pip install ruff mypy pytest
PATH="$PWD/.venv/bin:$PATH" make check

# once src/subsmith exists, the project itself installs too:
VIRTUAL_ENV=.venv uv pip install -e '.[dev]'
```

## Ownership lanes

| lane | paths | notes |
|---|---|---|
| contract | `SPEC.md`, `docs/spec/`, `AGENTS.md`, `Makefile`, `scripts/check.sh` | changing an acceptance assertion needs the author's agreement |
| pipeline | `src/subsmith/pipeline/`, `tests/pipeline/` | pure functions, no Qt imports |
| languages | `src/subsmith/languages/*.toml` | data only; adding a language is a TOML file and a golden test |
| worker | `src/subsmith/worker/` | process boundary, JSON-lines protocol |
| ui | `src/subsmith/ui/` | Qt widgets only, no pipeline logic |
| packaging | `packaging/`, `.github/workflows/`, `flake.nix` | release artifacts |

## Never touch

- `LICENSE` (legal text, MIT, owner decides)
- `.github/workflows/release.yml` secrets and environment names
- `docs/spec/*.md` numbered assertions, without the author agreeing first
- any file outside the card's declared lane

## Card notifications

Card events for this repo go to the Discord thread **subsmith notifications**
(`1578191035954233396`) in `#hermes-builder`, parent channel `1565510942609899622`,
guild `952301178971099246`. Never subscribe a card to a working conversation thread.

```bash
hermes kanban --board subsmith notify-subscribe <task_id> \
  --platform discord \
  --chat-id 1578191035954233396 --thread-id 1578191035954233396 \
  --chat-type thread \
  --parent-chat-id 1565510942609899622 \
  --guild-id 952301178971099246
```

Create cards from the CLI. A card created inside a Discord turn auto-subscribes to that
turn's thread, which is the wrong destination for this project; a script created card
needs the command above.

## Rules that are not negotiable

- Timestamps come from speech recognition only. No model output ever sets a time.
- Audio is resampled to 16 kHz mono and never trimmed before recognition.
- No em-dashes or en-dashes in English subtitle output.
- No silent truncation. Every trim and every condense is logged with its cue id.
- No network in tests. Speech and translation go behind protocols with fakes.
- Never commit a model file, an audio file, or a generated SRT.
- Never push to the default branch. Branch, push, open a PR, the author merges.
