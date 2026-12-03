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

Card events must not go to a working conversation thread. Each card is subscribed to a
dedicated notification thread whose ids live in local configuration, never in this repo:
`SUBSMITH_NOTIFY_THREAD`, `SUBSMITH_NOTIFY_CHANNEL`, `SUBSMITH_NOTIFY_GUILD` in the
profile's `.env`. A thread subscription on a routed channel needs the parent channel and
guild or the notifier refuses it with "no parent_chat_id anchor".

```bash
hermes kanban --board subsmith notify-subscribe <task_id> \
  --platform discord \
  --chat-id "$SUBSMITH_NOTIFY_THREAD" --thread-id "$SUBSMITH_NOTIFY_THREAD" \
  --chat-type thread \
  --parent-chat-id "$SUBSMITH_NOTIFY_CHANNEL" \
  --guild-id "$SUBSMITH_NOTIFY_GUILD"
```

Create cards from the CLI. A card created inside a chat turn auto-subscribes to that
turn's thread, which is the wrong destination. If the variables are unset, subscribe
nothing and say so in the card.

## Rules that are not negotiable

- Timestamps come from speech recognition only. No model output ever sets a time.
- Audio is resampled to 16 kHz mono and never trimmed before recognition.
- No em-dashes or en-dashes in English subtitle output.
- No silent truncation. Every trim and every condense is logged with its cue id.
- No network in tests. Speech and translation go behind protocols with fakes.
- Never commit a model file, an audio file, or a generated SRT.
- Never push to the default branch. Branch, push, open a PR, the author merges.
