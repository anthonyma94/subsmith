#!/usr/bin/env python3
"""Prepare a release pull request, tag a landed release commit, or print release notes.

A release is a pull request. The bump follows the commits since the last v tag, read from
each Conventional Commit subject, any BREAKING CHANGE footer in the trailing footer block
and any revert target: a breaking change moves the minor while the major is zero and the
major from one onward, a feat moves the minor, a fix or perf moves the patch, and a revert
cancels an in-range commit or follows the class of the older commit it reverts.

The default run is the bump: it writes the next SemVer into the one __version__ literal in
the package, commits chore(release): <version> on a new branch chore/release-<version> and
pushes that branch, printing the pull-request URL; a failed push returns the checkout to
main and deletes the new local branch so a retry can run. Merging the pull request is the
maintainer's act. After the merge, `--tag-release` recognises the landed release commit
under every landing shape a merge produces: a squash merge (HEAD's subject carries the
version and the pull request number), a rebase merge or a merge commit, including a release
branch that carries commits after the release commit or a merge of main; the release is the
newest `chore(release): <version>` subject between the previous v tag and HEAD, looking past
a v tag already at HEAD so a re-run of the workflow reports the same release. A release
commit whose version was reverted before it was tagged is abandoned and skipped. It checks
that the literal at HEAD agrees with the version, tags HEAD v<version> and pushes the tag
when origin lacks it; the release workflow runs the check, builds the archives and the
container images and publishes the release with the notes. `--dry-run` previews the
classification and writes nothing. `--notes <tag>` prints the markdown notes for the range
ending at that tag.
"""

import argparse
import contextlib
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

VERSION_FILE = "src/subsmith/__init__.py"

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

SECTION_FOR_TYPE = {
    "feat": "Features",
    "fix": "Bug Fixes",
    "perf": "Performance Improvements",
    "revert": "Reverts",
    "docs": "Documentation",
    "style": "Styles",
    "refactor": "Code Refactoring",
    "test": "Tests",
    "build": "Build System",
    "ci": "Continuous Integration",
    "chore": "Chores",
}
SECTIONS = (
    "Breaking Changes",
    "Features",
    "Bug Fixes",
    "Performance Improvements",
    "Reverts",
    "Documentation",
    "Styles",
    "Code Refactoring",
    "Tests",
    "Build System",
    "Continuous Integration",
    "Chores",
    "Other",
)

BULLET_PREFIX = "* "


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
    reverted_section: str | None = None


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


def merged_tags(root: Path, rev: str) -> list[str]:
    """Every v tag merged into rev, newest version first."""
    completed = _git(root, ["tag", "--list", "v*", "--merged", rev, "--sort=-v:refname"])
    names = (line.strip() for line in completed.stdout.splitlines())
    return [tag for tag in names if TAG_RE.match(tag)]


def previous_tag(root: Path, rev: str, *, exclude: str | None = None) -> str | None:
    for tag in merged_tags(root, rev):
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


def _target_class(root: Path, sha: str) -> Bump:
    raw = _git(root, ["show", "-s", "--format=%B", sha]).stdout
    _subject, _body, parsed_type, bang, footer, _target = parse_message(raw)
    if bang or footer is not None:
        return Bump.BREAKING
    if parsed_type == "feat":
        return Bump.MINOR
    if parsed_type in ("fix", "perf"):
        return Bump.PATCH
    return Bump.NONE


def _commit_section(root: Path, sha: str) -> str:
    """The notes section the single message of a commit belongs to."""
    raw = _git(root, ["show", "-s", "--format=%B", sha]).stdout
    subject, _body, _parsed_type, bang, footer, _target = parse_message(raw)
    if bang or footer is not None:
        return "Breaking Changes"
    parsed = SUBJECT_RE.match(subject)
    if parsed is None:
        return "Other"
    return SECTION_FOR_TYPE.get(parsed.group("type"), "Other")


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
        if entry.bang or entry.footer is not None:
            entry.bump = Bump.BREAKING
            continue
        if entry.revert_target is not None:
            target_sha = resolved.get(entry.revert_target)
            if target_sha is not None and target_sha not in by_sha:
                entry.bump = _target_class(root, target_sha)
                entry.reverted_section = _commit_section(root, target_sha)
                continue
        if entry.parsed_type == "feat":
            entry.bump = Bump.MINOR
        elif entry.parsed_type in ("fix", "perf"):
            entry.bump = Bump.PATCH
        else:
            entry.bump = Bump.NONE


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


def unfinished_release(root: Path, prev: str | None, current: str) -> str | None:
    """Refuse when an earlier release is half done.

    A release commit landed since the last v tag whose v<version> tag is missing or points
    elsewhere means the tag step after the merge never finished; a version literal that differs
    from the one the last tag carries means the two disagree.
    """
    head = rev_parse(root, "HEAD")
    if head is not None:
        version = _release_version(root, head)
        if version is not None:
            tag = f"v{version}"
            tagged = rev_parse(root, f"refs/tags/{tag}^{{commit}}")
            if SEMVER_RE.match(version) is not None and tagged != head:
                return (
                    f"unfinished release: chore(release): {version} landed without tag {tag}; "
                    f"tag the landing commit and push refs/tags/{tag}, or discard the commit"
                )
    if prev is not None:
        tagged = read_version_at(root, prev)
        if tagged is not None and tagged != current:
            return (
                f"unfinished release: __version__ {current} differs from {tagged} at the "
                f"last tag {prev}; reconcile the version and tag before releasing"
            )
    return None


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


def _note_messages(entry: Entry) -> list[tuple[str, bool]]:
    """The conventional messages one commit contributes to the notes.

    A squash-merged pull request keeps its title as the commit subject and carries the pull
    request's own commits in the body as `* type(scope): description` bullets; the bullets
    are the messages when present, and the subject is the message otherwise.
    """
    bullets: list[tuple[str, bool]] = []
    for line in entry.body.splitlines():
        if not line.startswith(BULLET_PREFIX):
            continue
        text = line[len(BULLET_PREFIX) :].strip()
        parsed = SUBJECT_RE.match(text)
        if parsed is not None:
            bullets.append((text, bool(parsed.group("bang"))))
    if bullets:
        return bullets
    return [(entry.subject, entry.bang or entry.footer is not None)]


def _note_section(text: str, breaking: bool) -> str:
    if breaking:
        return "Breaking Changes"
    parsed = SUBJECT_RE.match(text)
    if parsed is None:
        return "Other"
    return SECTION_FOR_TYPE.get(parsed.group("type"), "Other")


def render_notes(root: Path, entries: list[Entry], prev: str | None, tag: str) -> str:
    grouped: dict[str, list[str]] = {name: [] for name in SECTIONS}
    seen: set[str] = set()
    for entry in entries:
        if entry.is_merge or entry.cancelled:
            continue
        for text, breaking in _note_messages(entry):
            if RELEASE_SUBJECT_RE.match(text):
                continue
            if text in seen:
                continue
            seen.add(text)
            if entry.reverted_section is not None and not breaking:
                section = entry.reverted_section
            else:
                section = _note_section(text, breaking)
            grouped[section].append(f"- {text}")
    blocks = [f"## {name}\n\n" + "\n".join(lines) for name, lines in grouped.items() if lines]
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
    sys.stdout.write(render_notes(root, entries, prev, tag))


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
    """Name the first local tag, reachable or not, that origin carries at another commit."""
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


def prepare_release(root: Path, *, dry_run: bool) -> None:
    """Write the next version on chore/release-<version>, commit it and push the branch."""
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
    release_branch = f"chore/release-{next_version}"

    if rev_parse(root, f"refs/tags/{tag}") is not None:
        raise ReleaseError(f"tag {tag} already exists locally")
    if rev_parse(root, f"refs/heads/{release_branch}") is not None:
        raise ReleaseError(f"branch {release_branch} already exists locally")

    if dry_run:
        lines = [f"range: {range_label}"]
        for entry in entries:
            short = entry.sha[:7]
            lines.append(f"  {short} {entry.subject} -> {_bump_label(entry)}")
        lines.append(f"version: {next_version}")
        lines.append(f"tag: {tag}")
        lines.append(f"branch: {release_branch}")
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
        raise ReleaseError(
            f"HEAD {head[:7]} is not origin/main {origin_main[:7]}; push or pull first"
        )

    remote_tags = _git(root, ["ls-remote", "--tags", "origin", f"refs/tags/{tag}"], check=False)
    if remote_tags.returncode != 0:
        raise ReleaseError("git ls-remote origin failed")
    if remote_tags.stdout.strip():
        raise ReleaseError(f"tag {tag} already exists on origin")
    remote_branch = _git(
        root, ["ls-remote", "--heads", "origin", f"refs/heads/{release_branch}"], check=False
    )
    if remote_branch.returncode != 0:
        raise ReleaseError("git ls-remote origin failed")
    if remote_branch.stdout.strip():
        raise ReleaseError(
            f"branch {release_branch} already exists on origin; delete it with "
            f"'git push origin --delete {release_branch}' if its pull request was closed"
        )

    write_version(root, next_version)
    switched = _git(root, ["switch", "--quiet", "-c", release_branch], check=False)
    if switched.returncode != 0:
        raise ReleaseError(f"could not switch to {release_branch}")
    _git(root, ["add", VERSION_FILE])
    committed = _git(
        root, ["commit", "--quiet", "-m", f"chore(release): {next_version}"], check=False
    )
    if committed.returncode != 0:
        # A commit that fails (no git identity, a refusing hook) would leave the checkout on
        # the release branch with the version literal rewritten and staged, so the failed
        # attempt is rolled back to main with the literal restored and the branch deleted.
        _git(root, ["switch", "--quiet", "main"], check=False)
        _git(
            root,
            ["restore", "--quiet", "--source=HEAD", "--staged", "--worktree", "--", VERSION_FILE],
            check=False,
        )
        _git(root, ["branch", "-D", release_branch], check=False)
        raise ReleaseError(f"git commit failed: {_error_text(committed, 'git commit refused')}")
    new_commit = rev_parse(root, "HEAD")
    if new_commit is None:
        raise ReleaseError("git commit produced no HEAD")
    refspec = f"refs/heads/{release_branch}:refs/heads/{release_branch}"
    pushed = _git(root, ["push", "--quiet", "origin", refspec], check=False)
    landed = pushed.returncode == 0 and (
        read_remote_ref(root, f"refs/heads/{release_branch}") == new_commit
    )
    if not landed:
        # A half-done prepare would leave the checkout on the release branch with a commit
        # the maintainer cannot rerun past, so the failed attempt is rolled back to main.
        _git(root, ["switch", "--quiet", "main"], check=False)
        _git(root, ["branch", "-D", release_branch], check=False)
        if pushed.returncode != 0:
            raise ReleaseError(f"push to refs/heads/{release_branch} failed")
        raise ReleaseError(f"refs/heads/{release_branch} did not land on origin")
    print(f"prepared {tag} on {release_branch}")
    with contextlib.suppress(ReleaseError):
        print(f"{repository_url(root)}/pull/new/{release_branch}")


def _error_text(completed: subprocess.CompletedProcess[str], fallback: str) -> str:
    """The first non-empty line of git's stderr, which is where a refusal states its cause."""
    for line in completed.stderr.splitlines():
        if line.strip():
            return " ".join(line.split())
    return fallback


def _release_version(root: Path, head: str) -> str | None:
    """The version a landed commit releases, or None when it is not a release.

    A squash or rebase merge leaves the release subject on HEAD itself. Otherwise the release
    is the newest `chore(release): <version>` subject landed since the previous v tag: that
    covers a merge commit whose merged side carries the release commit (including a release
    branch with follow-up commits or a merge of main into it), a rebase landing whose release
    commit is not the tip, and a release whose tag step was missed picked up on the next push
    to main. A tag at HEAD is looked past when the scan range is chosen, so a second
    `--tag-release` (a workflow re-run, or a local tag origin lacks) still finds the release
    commit that landed with it. A release commit whose version no longer matches the literal
    at HEAD is an abandoned landing (a reverted release) and is skipped.
    """
    subject = _git(root, ["log", "-1", "--format=%s", head]).stdout.strip()
    match = RELEASE_SUBJECT_RE.match(subject)
    if match is not None:
        return match.group("version")
    prev = None
    for tag in merged_tags(root, head):
        if rev_parse(root, f"refs/tags/{tag}^{{commit}}") != head:
            prev = tag
            break
    literal = read_version_at(root, head)
    spec = f"{prev}..{head}" if prev else head
    listed = _git(root, ["log", "--format=%H %s", spec]).stdout
    for line in listed.splitlines():
        sha, _, text = line.partition(" ")
        match = RELEASE_SUBJECT_RE.match(text.strip())
        if match is None:
            continue
        version = match.group("version")
        if (
            literal is not None
            and literal != version
            and read_version_at(root, sha) == version
            and read_version_at(root, f"{sha}^") == literal
        ):
            continue
        return version
    return None


def tag_release(root: Path) -> str:
    """Tag a landed release commit on main, or return an empty string when HEAD is not one.

    Every landing shape a merge produces is recognised: a squash merge, a rebase merge and a
    merge commit, including a release branch that carries later commits or a merge of main.
    The tag always points at HEAD, the commit that landed on main.
    """
    head = rev_parse(root, "HEAD")
    if head is None:
        raise ReleaseError("no HEAD to tag")
    version = _release_version(root, head)
    if version is None:
        return ""
    if SEMVER_RE.match(version) is None:
        raise ReleaseError(f"release subject names {version!r}, which is not SemVer")
    tag = f"v{version}"
    current = read_version(root)
    if current != version:
        raise ReleaseError(
            f"HEAD {head[:7]} names {version} but {VERSION_FILE} has __version__ {current}"
        )
    # Both sides are compared as commits: an annotated tag has its own object id, so the ref
    # itself says nothing about which commit the tag names.
    local_commit = rev_parse(root, f"refs/tags/{tag}^{{commit}}")
    if local_commit is not None and local_commit != head:
        raise ReleaseError(f"tag {tag} already exists at {local_commit[:7]}, not at HEAD {head[:7]}")
    plain, peeled = origin_tags(root)
    carried = peeled.get(tag, plain.get(tag))
    if carried is not None and carried != head:
        raise ReleaseError(f"tag {tag} already exists on origin at {carried[:7]}, not at HEAD")
    if carried == head:
        return tag
    if rev_parse(root, f"refs/tags/{tag}") is None:
        _git(root, ["tag", tag, head])
    pushed = _git(root, ["push", "--quiet", "origin", f"refs/tags/{tag}"], check=False)
    if pushed.returncode != 0:
        raise ReleaseError(f"push to refs/tags/{tag} failed")
    plain, peeled = origin_tags(root)
    if peeled.get(tag, plain.get(tag)) != head:
        raise ReleaseError(f"refs/tags/{tag} did not land on origin at {head[:7]}")
    return tag


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="release.py",
        description=(
            "Prepare a release pull request, tag a landed release commit, or print release notes."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the range, classification, version, tag and branch without writing anything",
    )
    parser.add_argument(
        "--notes",
        metavar="TAG",
        help="print the markdown release notes for the range ending at TAG",
    )
    parser.add_argument(
        "--tag-release",
        action="store_true",
        help=(
            "on main after a release pull request merged: tag the commit and print the tag, "
            "or print nothing when no release commit landed since the last tag"
        ),
    )
    arguments = parser.parse_args(argv)
    chosen = sum(bool(flag) for flag in (arguments.dry_run, arguments.notes, arguments.tag_release))
    if chosen > 1:
        parser.error("choose one of --dry-run, --notes TAG and --tag-release")
    try:
        root = repo_root()
        if arguments.notes:
            write_notes(root, arguments.notes)
        elif arguments.tag_release:
            tag = tag_release(root)
            if tag:
                print(tag)
        else:
            prepare_release(root, dry_run=arguments.dry_run)
    except ReleaseError as error:
        message = " ".join(str(error).split())
        print(f"release: {message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
