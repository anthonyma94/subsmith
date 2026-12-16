"""`python -m subsmith.cli`: the runnable entry point a watch job child spawns.

The console script calls `subsmith.cli:main` directly; a watch child starts
`<python> -m subsmith.cli run --job ...` so the package itself has to be executable.
"""

from __future__ import annotations

from subsmith.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
