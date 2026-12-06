"""Read a committed fixture frame without an image library.

The fixture is a plain P6 PPM: a short ASCII header and packed RGB bytes, which is exactly
what `Frame.pixels` wants. Committing pixels rather than a codec means the slow engine test
needs no Pillow and no codec to load the picture a model is asked to read.
"""

from __future__ import annotations

from pathlib import Path

from subsmith.onscreen.types import Frame

FIXTURES = Path(__file__).resolve().parent / "fixtures"


class PpmError(ValueError):
    """The fixture is not a header plus packed RGB the way it claims to be."""


def load_ppm(path: Path, *, time_ms: int = 0) -> Frame:
    """Return the picture in `path` as a `Frame` at `time_ms`."""
    data = path.read_bytes()
    magic, width, height, maxval, offset = _parse_header(data)
    if magic != "P6":
        raise PpmError(f"{path} is a {magic} PPM; only P6 (binary RGB) is supported")
    if maxval != 255:
        raise PpmError(f"{path} has maxval {maxval}; only 8-bit samples are supported")
    expected = width * height * 3
    pixels = data[offset:]
    if len(pixels) != expected:
        raise PpmError(
            f"{path} carries {len(pixels)} pixel bytes; {width}x{height} needs {expected}"
        )
    return Frame(time_ms=time_ms, width=width, height=height, pixels=pixels)


def _parse_header(data: bytes) -> tuple[str, int, int, int, int]:
    fields: list[str] = []
    index = 0
    while len(fields) < 4:
        while index < len(data) and data[index : index + 1].isspace():
            index += 1
        if index < len(data) and data[index : index + 1] == b"#":
            while index < len(data) and data[index : index + 1] != b"\n":
                index += 1
            continue
        start = index
        while index < len(data) and not data[index : index + 1].isspace():
            index += 1
        if start == index:
            raise PpmError("the PPM header ended before its four fields")
        fields.append(data[start:index].decode("ascii"))
    if index >= len(data) or not data[index : index + 1].isspace():
        raise PpmError("the PPM header is not followed by a whitespace byte")
    return fields[0], int(fields[1]), int(fields[2]), int(fields[3]), index + 1
