#!/usr/bin/env python3
"""Pin packaging/release-archive.json to a published release archive.

The version, the tag URL of the Linux archive and its sha256 are written together, so the
flake can never name one release while carrying another archive's hash. Run after the
release asset exists; the release workflow passes the sha256 of the downloaded archive.
"""

import argparse
import base64
import binascii
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIN_FILE = ROOT / "packaging" / "release-archive.json"
ARCHIVE_URL = (
    "https://github.com/anthonyma94/subsmith/releases/download/"
    "v{version}/subsmith-linux-x64.tar.gz"
)
SEMVER = re.compile(r"^v?(\d+\.\d+\.\d+)$")


def sri_sha256(value: str) -> str:
    """Accept a hex sha256 or an SRI sha256 hash and return the SRI form."""
    text = value.strip()
    if re.fullmatch(r"[0-9a-fA-F]{64}", text):
        return "sha256-" + base64.b64encode(bytes.fromhex(text)).decode("ascii")
    if text.startswith("sha256-"):
        try:
            raw = base64.b64decode(text.removeprefix("sha256-"), validate=True)
        except binascii.Error as error:
            raise ValueError(f"invalid sha256 SRI hash: {value!r}") from error
        if len(raw) == 32:
            return text
    raise ValueError(f"expected a sha256 hex digest or SRI hash, got {value!r}")


def pin_archive(version: str, sha256: str, path: Path = PIN_FILE) -> dict[str, str]:
    """Write the release pin atomically and return it."""
    match = SEMVER.fullmatch(version.strip())
    if match is None:
        raise ValueError(f"expected a release version like 1.2.3, got {version!r}")
    normalized = match.group(1)
    pin = {
        "version": normalized,
        "url": ARCHIVE_URL.format(version=normalized),
        "sha256": sri_sha256(sha256),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(pin, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return pin


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="release version (X.Y.Z or vX.Y.Z)")
    parser.add_argument("sha256", help="archive sha256 digest as hex or SRI")
    parser.add_argument("--path", type=Path, default=PIN_FILE, help="pin file to rewrite")
    args = parser.parse_args(argv)
    try:
        pin = pin_archive(args.version, args.sha256, args.path)
    except ValueError as error:
        print(f"update_release_archive: {error}", file=sys.stderr)
        return 1
    print(f"pinned {args.path} to v{pin['version']} ({pin['sha256']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
