"""Layout shared between the PyInstaller spec and the archive builder.

PyInstaller 6 keeps every collected binary and data file in a contents directory next to
the executable. The spec passes this name explicitly and the builder resolves the bundled
ffmpeg through the same constant, so neither relies on PyInstaller's built-in default.
"""

CONTENTS_DIRECTORY = "_internal"
