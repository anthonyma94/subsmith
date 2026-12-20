#!/usr/bin/env python3
"""Compute, write, commit, tag and push one release, or render release notes.

The bump follows the commits since the last v tag, read from each Conventional Commit
subject, any BREAKING CHANGE footer in the trailing footer block and any revert target: a
breaking change moves the minor while the major is zero and the major from one onward, a
feat moves the minor, a fix or perf moves the patch, and a revert cancels an in-range commit
or follows the class of the older commit it reverts. The script writes the single
__version__ literal in the package, commits chore(release): <version>, pushes main before
the tag, and reads both refs back from the remote. `--dry-run` previews the classification
and writes nothing. `--notes <tag>` prints the markdown notes for the range ending at that
tag, with the curated header from the tagged commit above the generated body.
"""

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

VERSION_FILE = "src/subsmith/__init__.py"
NOTES_DIR = ".github/release-notes"

SEMVER_RE = re.compile(
    r"^(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)"
    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$"
)
TAG_RE = re.compile(r"^v\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$")
VERSION_LITERAL_RE = re.compile(
    r"^(?P<prefix>__version__\s*=\s*)(?P<quote>[\"'])(?P<version>[^\"']+)(?P=quote)", re.M
)
SUBJECT_RE = re.compile(
    r"^(?P<type>[a-z]+)(?:\((?P<scope>[a-z0-9._/-]+)\))?(?P<bang>!)?: (?P<description>.+)$"
)
FOOTER_LINE_RE = re.compile(r"^[A-Za-z][A-Za-z0-9 -]*: \S.*$")
REVERT_TARGET_RE = re.compile(r"This reverts commit (?P<sha>[0-9a-f]{4,40})\.")
RELEASE_SUBJECT_RE = re.compile(r"^chore\(release\): (?P<version>\S+?)(?: \(#\d+\))?$")

INTERNAL_TYPES = frozenset({"docs", "test", "build", "ci", "chore", "refactor", "style"})
RELEASING_TYPES = frozenset({"feat", "fix", "perf"})
KNOWN_TYPES = INTERNAL_TYPES | RELEASING_TYPES | {"revert"}

SECTIONS = ("Breaking changes", "Features", "Fixes", "Performance", "Other")


class ReleaseError(Exception):
    """A refusal whose message is printed as one line and exits non-zero."""


class Bump(IntEnum):
    NONE = 0
    PATCH = 1
    MINOR = 2
    BREAKING = 3


@dataclass
class Entry:
    sha: str
    parents: tuple[str, ...]
    subject: str
    body: str
    parsed_type: str | None
    bang: bool
    footer: str | None
    revert_target: str | None
    is_merge: bool
    cancelled: bool = False
    bump: Bump = Bump.NONE
    section: str | None = None


def _git(root: Path, args: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and completed.returncode != 0:
        raise ReleaseError(f"git {args[0]} failed")
    return completed


def repo_root() -> Path:
    completed = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode != 0 or not completed.stdout.strip():
        raise ReleaseError("not inside a git repository")
    return Path(completed.stdout.strip())


def rev_parse(root: Path, ref: str) -> str | None:
    completed = _git(root, ["rev-parse", "-q", "--verify", ref], check=False)
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


def previous_tag(root: Path, rev: str, *, exclude: str | None = None) -> str | None:
    completed = _git(root, ["tag", "--list", "v*", "--merged", rev, "--sort=-v:refname"])
    for line in completed.stdout.splitlines():
        tag = line.strip()
        if not TAG_RE.match(tag):
            continue
        if exclude is not None and tag == exclude:
            continue
        return tag
    return None


def breaking_footer(body: str) -> str | None:
    paragraphs = [p for p in re.split(r"\n\s*\n", body.strip("\n")) if p.strip()]
    if not paragraphs:
        return None
    lines = paragraphs[-1].splitlines()
    if not lines or FOOTER_LINE_RE.match(lines[0]) is None:
        return None
    for line in lines[1:]:
        if FOOTER_LINE_RE.match(line) is None and not line.startswith((" ", "\t")):
            return None
    for line in lines:
        if line.startswith("BREAKING CHANGE:"):
            return line.strip()
    return None


def parse_message(raw: str) -> tuple[str, str, str | None, bool, str | None, str | None]:
    lines = raw.splitlines()
    subject = lines[0].strip() if lines else ""
    body = "\n".join(lines[1:]).strip("\n")
    parsed = SUBJECT_RE.match(subject)
    parsed_type = parsed.group("type") if parsed else None
    bang = bool(parsed and parsed.group("bang"))
    footer = breaking_footer(body)
    revert_match = REVERT_TARGET_RE.search(body)
    target = revert_match.group("sha") if revert_match else None
    return subject, body, parsed_type, bang, footer, target


def collect_entries(root: Path, prev: str | None, rev: str) -> list[Entry]:
    spec = f"{prev}..{rev}" if prev else rev
    listed = _git(root, ["rev-list", "--reverse", "--parents", spec]).stdout
    entries: list[Entry] = []
    for line in listed.splitlines():
        parts = line.split()
        if not parts:
            continue
        sha = parts[0]
        parents = tuple(parts[1:])
        raw = _git(root, ["show", "-s", "--format=%B", sha]).stdout
        subject, body, parsed_type, bang, footer, target = parse_message(raw)
        entries.append(
            Entry(
                sha=sha,
                parents=parents,
                subject=subject,
                body=body,
                parsed_type=parsed_type,
                bang=bang,
                footer=footer,
                revert_target=target,
                is_merge=len(parents) > 1,
            )
        )
    return entries


def _target_class(root: Path, sha: str) -> tuple[Bump, str | None]:
    raw = _git(root, ["show", "-s", "--format=%B", sha]).stdout
    _subject, _body, parsed_type, bang, footer, _target = parse_message(raw)
    if bang or footer is not None:
        return Bump.BREAKING, "Breaking changes"
    if parsed_type == "feat":
        return Bump.MINOR, "Features"
    if parsed_type == "fix":
        return Bump.PATCH, "Fixes"
    if parsed_type == "perf":
        return Bump.PATCH, "Performance"
    if parsed_type in INTERNAL_TYPES:
        return Bump.NONE, None
    return Bump.NONE, "Other"


def classify(root: Path, entries: list[Entry]) -> None:
    by_sha = {entry.sha: entry for entry in entries}
    resolved: dict[str, str | None] = {}
    targets: dict[str, str | None] = {}
    for entry in entries:
        if entry.revert_target is None:
            continue
        if entry.revert_target not in resolved:
            resolved[entry.revert_target] = rev_parse(root, entry.revert_target)
        targets[entry.sha] = resolved[entry.revert_target]

    for entry in entries:
        if entry.revert_target is None:
            continue
        chain = [entry]
        current: Entry | None = entry
        base: Entry | None = None
        while current is not None:
            target_sha = targets.get(current.sha)
            if target_sha is None or target_sha == current.sha or target_sha not in by_sha:
                break
            candidate = by_sha[target_sha]
            if candidate.revert_target is None:
                base = candidate
                break
            chain.append(candidate)
            current = candidate
        if base is not None:
            for revert in chain:
                revert.cancelled = True
            base.cancelled = len(chain) % 2 == 1
        elif len(chain) > 1:
            for revert in chain:
                revert.cancelled = True

    for entry in entries:
        if entry.is_merge or entry.cancelled:
            continue
        breaking = entry.bang or entry.footer is not None
        if breaking:
            entry.bump = Bump.BREAKING
            entry.section = "Breaking changes"
            continue
        if entry.revert_target is not None:
            target_sha = resolved.get(entry.revert_target)
            if target_sha is not None and target_sha not in by_sha:
                bump, section = _target_class(root, target_sha)
                entry.bump = bump
                entry.section = section
                continue
        if entry.parsed_type in RELEASING_TYPES:
            if entry.parsed_type == "feat":
                entry.bump = Bump.MINOR
                entry.section = "Features"
            elif entry.parsed_type == "fix":
                entry.bump = Bump.PATCH
                entry.section = "Fixes"
            else:
                entry.bump = Bump.PATCH
                entry.section = "Performance"
            continue
        if entry.parsed_type in INTERNAL_TYPES:
            entry.section = None
            continue
        entry.section = "Other"


def highest_bump(entries: list[Entry]) -> Bump:
    highest = Bump.NONE
    for entry in entries:
        if entry.is_merge or entry.cancelled:
            continue
        if entry.bump > highest:
            highest = entry.bump
    return highest


def bump_version(current: str, highest: Bump) -> str:
    match = SEMVER_RE.match(current)
    if match is None:
        raise ReleaseError(f"__version__ '{current}' is not SemVer")
    major = int(match.group("major"))
    minor = int(match.group("minor"))
    patch = int(match.group("patch"))
    if highest == Bump.BREAKING:
        if major >= 1:
            return f"{major + 1}.0.0"
        return f"0.{minor + 1}.0"
    if highest == Bump.MINOR:
        return f"{major}.{minor + 1}.0"
    if highest == Bump.PATCH:
        return f"{major}.{minor}.{patch + 1}"
    raise ReleaseError("no bumping commit to release")


def read_version(root: Path) -> str:
    path = root / VERSION_FILE
    if not path.is_file():
        raise ReleaseError(f"{VERSION_FILE} does not exist")
    text = path.read_text(encoding="utf-8")
    match = VERSION_LITERAL_RE.search(text)
    if match is None:
        raise ReleaseError(f"{VERSION_FILE} has no __version__ literal")
    return match.group("version")


def read_version_at(root: Path, rev: str) -> str | None:
    shown = _git(root, ["show", f"{rev}:{VERSION_FILE}"], check=False)
    if shown.returncode != 0:
        return None
    match = VERSION_LITERAL_RE.search(shown.stdout)
    return match.group("version") if match else None


def landed_commits(root: Path, head: str) -> list[tuple[str, str]]:
    """Commits a release may have landed as: HEAD, and on a merge commit every commit the
    merge brought in from its other parents, as (sha, subject) pairs.

    GitHub lands a branch one of three ways, and the release commit's subject survives
    differently in each: a squash merge makes one commit on top of main whose subject has
    the pull request number appended, a rebase merge keeps each commit subject as written,
    and a merge commit leaves the branch's commits as ancestors of HEAD's second parent with
    the merge itself titled after the branch. A follow-up commit on the branch puts the
    release commit below the second parent's tip, so the merge's other side is walked whole.
    """
    commits: list[tuple[str, str]] = []
    shown = _git(root, ["log", "-1", "--format=%H%x00%s", head]).stdout.strip()
    if shown:
        sha, _, subject = shown.partition("\0")
        commits.append((sha, subject))
    parents = _git(root, ["rev-list", "--parents", "-n", "1", head]).stdout.split()
    if len(parents) > 2:
        merged = _git(
            root, ["log", "--no-merges", "--format=%H%x00%s", head, f"^{parents[1]}"]
        ).stdout
        for line in merged.splitlines():
            sha, _, subject = line.partition("\0")
            if sha:
                commits.append((sha, subject))
    return commits


def first_version(root: Path) -> str | None:
    """The first version the literal ever held, for a repository with no v tag yet."""
    listed = _git(root, ["log", "--reverse", "--format=%H", "--", VERSION_FILE]).stdout
    for line in listed.splitlines():
        version = read_version_at(root, line.strip())
        if version is not None:
            return version
    return None


def unfinished_release(root: Path, prev: str | None, current: str) -> str | None:
    head = rev_parse(root, "HEAD")
    if head is None:
        return None
    for sha, subject in landed_commits(root, head):
        match = RELEASE_SUBJECT_RE.match(subject)
        if match is None:
            continue
        version = match.group("version")
        tag = f"v{version}"
        tagged_at = rev_parse(root, f"refs/tags/{tag}^{{commit}}")
        if SEMVER_RE.match(version) is not None and tagged_at not in (head, sha):
            return (
                f"unfinished release: commit {sha[:7]} is chore(release): {version} "
                f"without tag {tag}; tag it and push refs/tags/{tag}, or discard the commit"
            )
    if prev is not None:
        tagged = read_version_at(root, prev)
        if tagged is not None and tagged != current:
            return (
                f"unfinished release: __version__ {current} differs from {tagged} at the "
                f"last tag {prev}; reconcile the version and tag before releasing"
            )
    else:
        first = first_version(root)
        if first is not None and first != current:
            tag = f"v{current}"
            if rev_parse(root, f"refs/tags/{tag}^{{commit}}") != head:
                return (
                    f"unfinished release: __version__ {current} has no tag {tag} and differs "
                    f"from {first}, the first version the literal held; tag it and push "
                    f"refs/tags/{tag}, or reconcile the version"
                )
    return None


def origin_tags(root: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Map every tag name origin carries to its ref object id, and annotated tags to the
    commit they peel to."""
    probing = _git(root, ["ls-remote", "--tags", "origin"], check=False)
    if probing.returncode != 0:
        raise ReleaseError("git ls-remote origin failed")
    plain: dict[str, str] = {}
    peeled: dict[str, str] = {}
    for line in probing.stdout.splitlines():
        parts = line.split()
        if len(parts) != 2 or not parts[1].startswith("refs/tags/"):
            continue
        name = parts[1].removeprefix("refs/tags/")
        if name.endswith("^{}"):
            peeled[name.removesuffix("^{}")] = parts[0]
        else:
            plain[name] = parts[0]
    return plain, peeled


def unpushed_release_tag(root: Path) -> str | None:
    """Name the first local v tag reachable from HEAD that origin does not carry at the same
    commit."""
    listed = _git(root, ["tag", "--list", "v*", "--merged", "HEAD", "--sort=v:refname"])
    tags = [tag for tag in listed.stdout.split() if TAG_RE.match(tag) is not None]
    if not tags:
        return None
    plain, peeled = origin_tags(root)
    remote = {**plain, **peeled}
    for tag in tags:
        local = rev_parse(root, f"refs/tags/{tag}^{{commit}}")
        if local is None:
            continue
        carried = remote.get(tag)
        if carried is None:
            return (
                f"local tag {tag} at {local[:7]} was never pushed to origin; "
                f"push refs/tags/{tag} to finish the release"
            )
        if carried != local:
            return (
                f"local tag {tag} is at {local[:7]} but origin carries {tag} at {carried[:7]}; "
                f"reconcile the tag before releasing"
            )
    return None


def colliding_local_tag(root: Path) -> str | None:
    """Name the first local tag, reachable or not, that origin carries as a different tag
    at another commit.

    The tag fetch runs with --force so an origin tag can replace a local tag of a different
    type at the same commit. Checking every local tag name against origin first keeps --force
    from moving a tag ref the release window never covered.
    """
    listed = _git(root, ["tag", "--list", "--sort=refname"])
    tags = [line.strip() for line in listed.stdout.splitlines() if line.strip()]
    if not tags:
        return None
    plain, peeled = origin_tags(root)
    for tag in tags:
        raw = plain.get(tag)
        if raw is None:
            continue
        local_object = rev_parse(root, f"refs/tags/{tag}") or ""
        if local_object == raw:
            continue
        carried = peeled.get(tag, raw)
        local = rev_parse(root, f"refs/tags/{tag}^{{commit}}")
        if local == carried:
            continue
        if local is None:
            return (
                f"local tag {tag} at {local_object[:7]} does not point at a commit while origin "
                f"carries {tag} at {carried[:7]}; reconcile the tag before releasing"
            )
        return (
            f"local tag {tag} is at {local[:7]} but origin carries {tag} at {carried[:7]}; "
            f"reconcile the tag before releasing"
        )
    return None


def write_version(root: Path, new_version: str) -> None:
    path = root / VERSION_FILE
    text = path.read_text(encoding="utf-8")
    match = VERSION_LITERAL_RE.search(text)
    if match is None:
        raise ReleaseError(f"{VERSION_FILE} has no __version__ literal")
    replacement = (
        f"{match.group('prefix')}{match.group('quote')}{new_version}{match.group('quote')}"
    )
    path.write_text(text[: match.start()] + replacement + text[match.end() :], encoding="utf-8")


def read_remote_ref(root: Path, ref: str) -> str | None:
    completed = _git(root, ["ls-remote", "origin", ref], check=False)
    if completed.returncode != 0:
        return None
    for line in completed.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1] == ref:
            return parts[0]
    return None


def _bump_label(entry: Entry) -> str:
    if entry.cancelled:
        return "cancelled"
    return {
        Bump.BREAKING: "breaking",
        Bump.MINOR: "minor",
        Bump.PATCH: "patch",
        Bump.NONE: "none",
    }[entry.bump]


def _web_base(url: str) -> str | None:
    url = url.strip()
    if not url:
        return None
    if "://" in url:
        rest = url.split("://", 1)[1]
        authority, _, path = rest.partition("/")
        if "@" in authority:
            authority = authority.rsplit("@", 1)[1]
        host = authority.split(":", 1)[0]
    elif ":" in url and "/" not in url.split(":", 1)[0]:
        authority, _, path = url.partition(":")
        host = authority.rsplit("@", 1)[-1]
    else:
        return None
    path = path.strip("/")
    if path.endswith(".git"):
        path = path[:-4]
    if not host or "/" not in path:
        return None
    return f"https://{host}/{path}"


def repository_url(root: Path) -> str:
    remote = _git(root, ["remote", "get-url", "origin"], check=False)
    if remote.returncode == 0:
        base = _web_base(remote.stdout)
        if base is not None:
            return base
    environment = os.environ.get("GITHUB_REPOSITORY", "").strip()
    if "/" in environment:
        return f"https://github.com/{environment}"
    raise ReleaseError("cannot derive a repository URL from origin or GITHUB_REPOSITORY")


def compare_url(root: Path, prev: str | None, tag: str) -> str:
    base = repository_url(root)
    if prev is not None:
        return f"{base}/compare/{prev}...{tag}"
    return f"{base}/commits/{tag}"


def read_header(root: Path, tag: str) -> str | None:
    path = f"{NOTES_DIR}/{tag}.md"
    exists = _git(root, ["cat-file", "-e", f"{tag}:{path}"], check=False)
    if exists.returncode != 0:
        return None
    return _git(root, ["show", f"{tag}:{path}"]).stdout


def render_notes(root: Path, entries: list[Entry], prev: str | None, tag: str) -> str:
    grouped: dict[str, list[str]] = {name: [] for name in SECTIONS}
    for entry in entries:
        if entry.is_merge or entry.cancelled or entry.section is None:
            continue
        line = f"- {entry.subject}"
        if entry.section == "Breaking changes" and entry.footer:
            line += f"\n  {entry.footer}"
        grouped[entry.section].append(line)
    blocks = []
    for name in SECTIONS:
        if not grouped[name]:
            continue
        blocks.append(f"## {name}\n\n" + "\n".join(grouped[name]))
    link = f"**Full changelog**: {compare_url(root, prev, tag)}"
    if blocks:
        return "\n\n".join(blocks) + "\n\n" + link + "\n"
    return link + "\n"


def write_notes(root: Path, tag_argument: str) -> None:
    tag = tag_argument if tag_argument.startswith("v") else f"v{tag_argument}"
    if rev_parse(root, f"refs/tags/{tag}") is None:
        raise ReleaseError(f"tag {tag} does not exist")
    prev = previous_tag(root, tag, exclude=tag)
    entries = collect_entries(root, prev, tag)
    classify(root, entries)
    header = read_header(root, tag)
    body = render_notes(root, entries, prev, tag)
    if header is not None:
        if header.endswith("\n\n"):
            separator = ""
        elif header.endswith("\n"):
            separator = "\n"
        else:
            separator = "\n\n"
        sys.stdout.write(header + separator + body)
    else:
        sys.stdout.write(body)


def run_release(root: Path, *, dry_run: bool) -> None:
    status = _git(root, ["status", "--porcelain"]).stdout
    if status.strip():
        raise ReleaseError("working tree is dirty; commit or stash before releasing")
    branch = _git(root, ["symbolic-ref", "--quiet", "--short", "HEAD"], check=False)
    if branch.returncode != 0:
        raise ReleaseError("detached HEAD; releases run from main")
    name = branch.stdout.strip()
    if name != "main":
        raise ReleaseError(f"on branch '{name}'; releases run from main")

    current = read_version(root)
    if SEMVER_RE.match(current) is None:
        raise ReleaseError(f"__version__ '{current}' is not SemVer")

    prev = previous_tag(root, "HEAD")
    guard = unfinished_release(root, prev, current)
    if guard is not None:
        raise ReleaseError(guard)
    if not dry_run:
        unpushed = unpushed_release_tag(root)
        if unpushed is not None:
            raise ReleaseError(unpushed)
        colliding = colliding_local_tag(root)
        if colliding is not None:
            raise ReleaseError(colliding)
    entries = collect_entries(root, prev, "HEAD")
    classify(root, entries)
    range_label = f"{prev}..HEAD" if prev is not None else "full history (no v tag yet)"
    highest = highest_bump(entries)
    if highest == Bump.NONE:
        raise ReleaseError(f"no commit in {range_label} bumps the version")
    next_version = bump_version(current, highest)
    tag = f"v{next_version}"

    if rev_parse(root, f"refs/tags/{tag}") is not None:
        raise ReleaseError(f"tag {tag} already exists locally")
    if not dry_run:
        remote_tags = _git(root, ["ls-remote", "--tags", "origin", f"refs/tags/{tag}"], check=False)
        if remote_tags.returncode != 0:
            raise ReleaseError("git ls-remote origin failed")
        if remote_tags.stdout.strip():
            raise ReleaseError(f"tag {tag} already exists on origin")

    if dry_run:
        lines = [f"range: {range_label}"]
        for entry in entries:
            short = entry.sha[:7]
            lines.append(f"  {short} {entry.subject} -> {_bump_label(entry)}")
        lines.append(f"version: {next_version}")
        lines.append(f"tag: {tag}")
        print("\n".join(lines))
        return

    # colliding_local_tag refused every local tag name origin carries at another commit, so
    # --force here only lets an origin tag that peels to the same commit replace a local tag
    # of a different type (annotated vs lightweight) instead of aborting the run.
    fetched = _git(root, ["fetch", "--tags", "--force", "origin"], check=False)
    if fetched.returncode != 0:
        raise ReleaseError("git fetch --tags origin failed")
    head = rev_parse(root, "HEAD")
    origin_main = rev_parse(root, "refs/remotes/origin/main")
    if head is None or origin_main is None:
        raise ReleaseError("origin/main is missing; fetch --tags did not provide it")
    if head != origin_main:
        raise ReleaseError(f"HEAD {head[:7]} is not origin/main {origin_main[:7]}; push or pull first")

    write_version(root, next_version)
    _git(root, ["add", VERSION_FILE])
    subject = f"chore(release): {next_version}"
    committed = _git(root, ["commit", "-m", subject], check=False)
    if committed.returncode != 0:
        raise ReleaseError("git commit failed")
    new_head = rev_parse(root, "HEAD")
    if new_head is None:
        raise ReleaseError("git commit produced no HEAD")

    pushed_main = _git(root, ["push", "origin", "HEAD:refs/heads/main"], check=False)
    if pushed_main.returncode != 0:
        rolled = _git(root, ["reset", "--keep", head], check=False)
        if rolled.returncode != 0:
            raise ReleaseError(
                f"push to refs/heads/main failed and local HEAD {new_head[:7]} "
                f"could not be rolled back to {head[:7]}"
            )
        raise ReleaseError("push to refs/heads/main failed")
    if read_remote_ref(root, "refs/heads/main") != new_head:
        rolled = _git(root, ["reset", "--keep", head], check=False)
        if rolled.returncode != 0:
            raise ReleaseError(
                f"refs/heads/main did not land on origin and local HEAD {new_head[:7]} "
                f"could not be rolled back to {head[:7]}"
            )
        raise ReleaseError("refs/heads/main did not land on origin")

    _git(root, ["tag", tag, new_head])
    pushed_tag = _git(root, ["push", "origin", f"refs/tags/{tag}"], check=False)
    if pushed_tag.returncode != 0:
        raise ReleaseError(f"push to refs/tags/{tag} failed")
    if read_remote_ref(root, f"refs/tags/{tag}") != new_head:
        raise ReleaseError(f"refs/tags/{tag} did not land on origin")
    print(f"released {tag} at {new_head[:7]}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="release.py",
        description="Compute the next version, write it, commit, tag and push, or print notes.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the range, classification, version and tag without writing anything",
    )
    parser.add_argument(
        "--notes",
        metavar="TAG",
        help="print the markdown release notes for the range ending at TAG",
    )
    arguments = parser.parse_args(argv)
    if arguments.notes and arguments.dry_run:
        parser.error("--notes cannot be combined with --dry-run")
    try:
        root = repo_root()
        if arguments.notes:
            write_notes(root, arguments.notes)
        else:
            run_release(root, dry_run=arguments.dry_run)
    except ReleaseError as error:
        message = " ".join(str(error).split())
        print(f"release: {message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
