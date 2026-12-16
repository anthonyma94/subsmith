"""Entry script for the PyInstaller archives; one entry point for both platforms."""

import sys

from subsmith.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
