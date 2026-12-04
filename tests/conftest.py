"""Make the src layout importable without installing the package.

`scripts/check.sh` runs `pytest` in a venv that holds only ruff, mypy and pytest, so the
package is not installed and `src` has to reach `sys.path` from here.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
