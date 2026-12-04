# subsmith

Desktop app that turns a video into timed, translated subtitles.

Give it a file, pick a source and target language, and it produces an SRT plus the
artifacts needed to revise it later. Speech recognition runs locally with
faster-whisper. Translation goes to any OpenAI-compatible endpoint.

Status: pre-alpha. The design is in
[`docs/superpowers/specs/2026-12-03-subsmith-design.md`](docs/superpowers/specs/2026-12-03-subsmith-design.md).
Nothing here runs yet.

- Python 3.14, PySide6 (Qt widgets), faster-whisper, ffmpeg
- Windows and Linux. macOS is out of scope until asked for.
- MIT licensed. Bundled ffmpeg is decode-only, so no GPL obligation lands on users.

## Layout

- `SPEC.md` product scope
- `docs/spec/` one file per lane, each ending in numbered acceptance assertions
- `AGENTS.md` build, test and ownership rules
- `CONTRIBUTING.md` how to land a change
- `make check` the contract: typecheck, lint, tests

## Developing

```
scripts/install-hooks.sh   # once per clone: enforce Conventional Commits
make check     # 0 pass, 1 fail, 3 tooling missing
make fmt       # rewrite formatting
```

Commits are Conventional Commits, versions are SemVer. See `CONTRIBUTING.md`.
