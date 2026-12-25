#!/usr/bin/env python3
"""Publish a release tag on the commit that records its archive pin, then move main.

The release workflow runs this once the desktop archives are built. It writes the release
archive pin (packaging/release-archive.json) with the version and the sha256 of the built
Linux archive, commits the pin on a temporary branch, creates the v tag and the GitHub
release at that commit with both archives, checks the published download and a Nix build of
the tag exactly as a user would, and only then fast-forwards main to the pin commit. A failed
check removes the release, the tag and the temporary branch and leaves main untouched, so the
previous release keeps serving until a re-run succeeds.
"""

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from update_release_archive import pin_archive  # noqa: E402

LINUX_ARCHIVE = "subsmith-linux-x64.tar.gz"
WINDOWS_ARCHIVE = "subsmith-windows-x64.zip"
PIN_FILE = "packaging/release-archive.json"
RELEASE_SCRIPT = Path(__file__).resolve().parent / "release.py"
DOWNLOAD_ATTEMPTS = 12
DOWNLOAD_WAIT_S = 10


class PublishError(Exception):
    """A refusal or a failed check, printed as one line and exiting non-zero."""


def _run(
    command: list[str], root: Path, *, check: bool = True
) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        command,
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=1800,
    )
    if check and completed.returncode != 0:
        detail = next(
            (line.strip() for line in completed.stderr.splitlines() if line.strip()),
            completed.stdout.strip(),
        )
        raise PublishError(
            f"{' '.join(command[:2])} failed: {detail or f'exit {completed.returncode}'}"
        )
    return completed


def _git(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return _run(["git", *args], root, check=check)


def repo_root() -> Path:
    completed = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode != 0 or not completed.stdout.strip():
        raise PublishError("not inside a git repository")
    return Path(completed.stdout.strip())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def repository_slug() -> str:
    slug = os.environ.get("GITHUB_REPOSITORY", "").strip()
    if not slug or "/" not in slug:
        raise PublishError("GITHUB_REPOSITORY must name owner/repo to build the archive URL")
    return slug


def pin_subject(tag: str) -> str:
    return f"build(packaging): pin the {tag} release archive"


def remote_ref(root: Path, ref: str) -> str | None:
    completed = _git(root, "ls-remote", "origin", ref, check=False)
    if completed.returncode != 0:
        raise PublishError("git ls-remote origin failed")
    for line in completed.stdout.splitlines():
        sha, _, name = line.partition("\t")
        if name == ref:
            return sha
    return None


def remote_tag_commit(root: Path, tag: str) -> str | None:
    """The commit origin's tag peels to, plain or annotated, or None when origin lacks it."""
    completed = _git(root, "ls-remote", "origin", f"refs/tags/{tag}", f"refs/tags/{tag}^{{}}")
    plain: str | None = None
    peeled: str | None = None
    for line in completed.stdout.splitlines():
        sha, _, name = line.partition("\t")
        if name == f"refs/tags/{tag}":
            plain = sha
        elif name == f"refs/tags/{tag}^{{}}":
            peeled = sha
    return peeled or plain


def release_exists(root: Path, tag: str) -> bool:
    completed = _run(["gh", "release", "view", tag, "--json", "tagName"], root, check=False)
    return completed.returncode == 0


def published_archives(root: Path, tag: str) -> set[str]:
    completed = _run(
        ["gh", "release", "view", tag, "--json", "assets", "--jq", ".assets[].name"],
        root,
        check=False,
    )
    if completed.returncode != 0:
        return set()
    return {line.strip() for line in completed.stdout.splitlines() if line.strip()}


def _remove_published(root: Path, tag: str) -> None:
    """Delete the GitHub release and the tag, ignoring what is not there."""
    if release_exists(root, tag):
        _run(["gh", "release", "delete", tag, "--yes", "--cleanup-tag"], root, check=False)
    if remote_tag_commit(root, tag) is not None:
        _git(root, "push", "--quiet", "origin", f":refs/tags/{tag}", check=False)


def _delete_branch(root: Path, branch: str) -> None:
    if remote_ref(root, f"refs/heads/{branch}") is not None:
        _git(root, "push", "--quiet", "origin", "--delete", branch, check=False)


def verify_published(root: Path, slug: str, tag: str, version: str, sha256: str) -> None:
    """Check the release exactly as a user reaches it: download, sha256 and the tag's flake."""
    url = f"https://github.com/{slug}/releases/download/{tag}/{LINUX_ARCHIVE}"
    with tempfile.TemporaryDirectory() as scratch:
        downloaded = Path(scratch) / LINUX_ARCHIVE
        acquired = False
        for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
            if downloaded.exists():
                downloaded.unlink()
            completed = _run(
                ["curl", "-fsSL", "--retry", "3", url, "-o", str(downloaded)], root, check=False
            )
            if (
                completed.returncode == 0
                and downloaded.is_file()
                and downloaded.stat().st_size > 0
            ):
                acquired = True
                break
            if attempt < DOWNLOAD_ATTEMPTS:
                time.sleep(DOWNLOAD_WAIT_S)
        if not acquired:
            raise PublishError(f"published archive did not appear: {url}")
        digest = sha256_file(downloaded)
    if digest != sha256:
        raise PublishError(f"published archive sha256 {digest} differs from the pin {sha256}")

    flake = f"github:{slug}/{tag}"
    out = _run(["nix", "build", "--no-link", "--print-out-paths", flake], root)
    outputs = [line.strip() for line in out.stdout.splitlines() if line.strip()]
    if not outputs:
        raise PublishError(f"nix build {flake} printed no output path")
    binary = Path(outputs[-1]) / "bin" / "subsmith-cli"
    reported = _run([str(binary), "--version"], root).stdout.strip()
    if reported != f"subsmith-cli {version}":
        raise PublishError(f"{tag} built a binary reporting {reported!r}, not {version}")
    evaluated = _run(
        ["nix", "eval", "--raw", f"{flake}#packages.x86_64-linux.default.version"], root
    ).stdout.strip()
    if evaluated != version:
        raise PublishError(f"{tag} flake reports version {evaluated!r}, not {version}")


def _discard(
    root: Path, tag: str, branch: str | None, *, restore_pin: bool
) -> None:
    """Undo an attempted publication: release, tag and temporary branch, main untouched."""
    _remove_published(root, tag)
    if branch is not None:
        _delete_branch(root, branch)
    _git(root, "tag", "-d", tag, check=False)
    current = _git(root, "symbolic-ref", "--quiet", "--short", "HEAD", check=False).stdout.strip()
    if current == branch:
        _git(root, "switch", "--quiet", "main", check=False)
    if branch is not None:
        _git(root, "branch", "-D", branch, check=False)
    if restore_pin:
        _git(root, "restore", "--staged", "--worktree", "--source=HEAD", "--", PIN_FILE, check=False)


def pin_at(root: Path, rev: str) -> str:
    return _git(root, "show", f"{rev}:{PIN_FILE}").stdout


def main_contains(root: Path, sha: str) -> bool:
    """Whether origin/main already carries sha, fetching it first when needed."""
    _git(root, "fetch", "--quiet", "origin", "main", check=False)
    listed = _git(root, "rev-parse", "--quiet", "--verify", "refs/remotes/origin/main", check=False)
    if listed.returncode != 0:
        return False
    checked = _git(root, "merge-base", "--is-ancestor", sha, "refs/remotes/origin/main", check=False)
    return checked.returncode == 0


def publish(root: Path, version: str, asset_dir: Path) -> str:
    slug = repository_slug()
    linux_archive = asset_dir / LINUX_ARCHIVE
    windows_archive = asset_dir / WINDOWS_ARCHIVE
    for archive in (linux_archive, windows_archive):
        if not archive.is_file() or archive.stat().st_size == 0:
            raise PublishError(f"built archive missing: {archive}")
    if _git(root, "status", "--porcelain", "--untracked-files=no").stdout.strip():
        raise PublishError("working tree has uncommitted changes; refusing to publish")

    sha256 = sha256_file(linux_archive)
    pin = pin_archive(version, sha256, root / PIN_FILE)
    normalized = pin["version"]
    tag = f"v{normalized}"

    head = _git(root, "rev-parse", "HEAD").stdout.strip()
    pin_changed = bool(
        _git(root, "status", "--porcelain", "--untracked-files=no").stdout.strip()
    )

    branch: str | None = None
    if not pin_changed:
        # main already carries a pin recording this version and sha256; find the commit.
        listed = _git(
            root,
            "log",
            "-1",
            "--format=%H",
            "--fixed-strings",
            f"--grep={pin_subject(tag)}",
            check=False,
        )
        pin_sha = listed.stdout.strip()
        if not pin_sha:
            raise PublishError(
                f"the pin already names {tag} but no commit on this history pins it at the "
                f"HEAD {head[:7]}"
            )
        if pin_at(root, pin_sha) != pin_at(root, "HEAD"):
            raise PublishError(f"commit {pin_sha[:7]} does not carry the {tag} pin")
        healthy = (
            remote_tag_commit(root, tag) == pin_sha
            and release_exists(root, tag)
            and published_archives(root, tag) >= {LINUX_ARCHIVE, WINDOWS_ARCHIVE}
            and main_contains(root, pin_sha)
        )
        if healthy:
            print(f"{tag} already published at {pin_sha[:7]}")
            return tag
    else:
        branch = f"chore/release-pin-{tag}"
        if _git(
            root, "rev-parse", "--quiet", "--verify", f"refs/heads/{branch}", check=False
        ).stdout.strip():
            _git(root, "branch", "-D", branch)
        _git(root, "switch", "--quiet", "-c", branch)
        _git(root, "add", PIN_FILE)
        committed = _git(root, "commit", "--quiet", "-m", pin_subject(tag), check=False)
        if committed.returncode != 0:
            _discard(root, tag, branch, restore_pin=True)
            detail = next(
                (line.strip() for line in committed.stderr.splitlines() if line.strip()),
                "git commit refused",
            )
            raise PublishError(f"could not commit the pin: {detail}")
        pin_sha = _git(root, "rev-parse", "HEAD").stdout.strip()
        pushed = _git(
            root,
            "push",
            "--quiet",
            "--force",
            "origin",
            f"refs/heads/{branch}:refs/heads/{branch}",
            check=False,
        )
        if pushed.returncode != 0 or remote_ref(root, f"refs/heads/{branch}") != pin_sha:
            _discard(root, tag, branch, restore_pin=True)
            raise PublishError(f"could not push the pin branch {branch}")

    _git(root, "tag", "-f", tag, pin_sha)
    notes = _run([sys.executable, str(RELEASE_SCRIPT), "--notes", tag], root).stdout
    with tempfile.TemporaryDirectory() as scratch:
        notes_file = Path(scratch) / "notes.md"
        notes_file.write_text(notes, encoding="utf-8")
        if release_exists(root, tag) or remote_tag_commit(root, tag) is not None:
            _remove_published(root, tag)
        created = _run(
            [
                "gh",
                "release",
                "create",
                tag,
                str(windows_archive),
                str(linux_archive),
                "--target",
                pin_sha,
                "--title",
                tag,
                "--notes-file",
                str(notes_file),
            ],
            root,
            check=False,
        )
    if created.returncode != 0:
        _discard(root, tag, branch, restore_pin=branch is not None)
        detail = next(
            (line.strip() for line in created.stderr.splitlines() if line.strip()),
            "gh release create refused",
        )
        raise PublishError(f"could not create release {tag}: {detail}")

    landed = remote_tag_commit(root, tag)
    if landed != pin_sha:
        _discard(root, tag, branch, restore_pin=branch is not None)
        raise PublishError(f"tag {tag} landed at {str(landed)[:7]}, not at the pin commit {pin_sha[:7]}")

    try:
        verify_published(root, slug, tag, normalized, sha256)
    except PublishError:
        _discard(root, tag, branch, restore_pin=branch is not None)
        raise

    if not main_contains(root, pin_sha):
        advanced = _git(root, "push", "--quiet", "origin", f"{pin_sha}:refs/heads/main", check=False)
        if advanced.returncode != 0 or remote_ref(root, "refs/heads/main") != pin_sha:
            if branch is not None:
                _delete_branch(root, branch)
            raise PublishError(
                "fast-forwarding main to the pin commit failed; main moved meanwhile: re-run the "
                "release workflow"
            )
    if branch is not None:
        _delete_branch(root, branch)
        _git(root, "switch", "--quiet", "main", check=False)
        _git(root, "branch", "-D", branch, check=False)
    print(f"published {tag} at {pin_sha[:7]}")
    return tag


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="publish_release.py", description=__doc__)
    parser.add_argument("version", help="release version (X.Y.Z or vX.Y.Z)")
    parser.add_argument("assets", type=Path, help="directory holding both built archives")
    parser.add_argument("--root", type=Path, help="repository root (default: the current one)")
    arguments = parser.parse_args(argv)
    try:
        root = arguments.root if arguments.root is not None else repo_root()
        publish(root, arguments.version, arguments.assets.resolve())
    except PublishError as error:
        message = " ".join(str(error).split())
        print(f"publish_release: {message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
