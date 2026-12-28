"""`python -m subsmith.cli`: the module entry point when the package itself is run.

The console script calls `subsmith.cli:main` directly; `<python> -m subsmith.cli` runs the
same entry point inside the package.
"""

from __future__ import annotations

from subsmith.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
