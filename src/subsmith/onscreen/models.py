"""The recognition config: which class each output index of a recogniser stands for.

The catalogue, the pins and the download live in `subsmith.models`, which names no
language. This module only parses what a Paddle recognition model ships beside its weights:
the character list its CTC decoder reads out. Which file to open is not a decision that
differs per language, so it is made once, here.
"""

from pathlib import Path

from subsmith.models import ModelError

_DICT_HEADER = "character_dict:"


def parse_character_dict(text: str) -> tuple[str, ...]:
    """Read `PostProcess.character_dict` out of a Paddle recognition config.

    The list is the model's class order with the blank class omitted: the CTC decoder adds
    `blank` at index 0 and a space after the last entry. Only the YAML subset Paddle writes
    is supported (a block list of single scalars, optionally single or double quoted).

    An entry may itself be whitespace, and the multilingual recognisers start with an
    ideographic space, so a line is cut at its bullet and the value after it is kept
    exactly. Stripping the line first would turn `- U+3000` into `-` and end the list.
    """
    lines = text.splitlines()
    header = None
    header_indent = 0
    for index, line in enumerate(lines):
        if line.strip() == _DICT_HEADER:
            header = index
            header_indent = len(line) - len(line.lstrip())
            break
    if header is None:
        raise ModelError("the recognition config has no PostProcess.character_dict")

    entries: list[str] = []
    for raw in lines[header + 1 :]:
        if not raw.strip():
            continue
        indent = len(raw) - len(raw.lstrip())
        body = raw[indent:]
        if indent < header_indent or not body.startswith("- "):
            break
        entries.append(_unquote(body[2:]))

    if not entries:
        raise ModelError("the recognition config has an empty PostProcess.character_dict")
    return tuple(entries)


def read_dictionary(config_path: Path) -> tuple[str, ...]:
    """The character order of a recognition model, read from its config file."""
    try:
        text = Path(config_path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ModelError(f"cannot read the recognition config at {config_path}: {exc}") from exc
    return parse_character_dict(text)


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] == "'":
        return value[1:-1].replace("''", "'")
    if len(value) >= 2 and value[0] == value[-1] == '"':
        return value[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    return value


__all__ = ["parse_character_dict", "read_dictionary"]
