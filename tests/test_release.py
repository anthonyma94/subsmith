"""The release script: bump from commit subjects, tag the written version, and render notes.

Every case drives the real script inside a throwaway git repository whose origin is a local
bare repository, so the push order, the read-back and every refusal are exercised without a
network.
"""

import os
import re
import shutil
import subprocess
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "scripts" / "release.py"
COMMIT_HOOK = ROOT / ".githooks" / "commit-msg"
VERSION_FILE = "src/subsmith/__init__.py"
HOOK_SUBJECT = re.compile(
    r"^(feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert)"
    r"(\([a-z0-9._/-]+\))?!?: .+"
)


@dataclass
class Repo:
    path: Path
    remote: Path | None
    env: dict[str, str]


def _env(base: Path) -> dict[str, str]:
    home = base / "home"
    home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["HOME"] = str(home)
    env["USERPROFILE"] = str(home)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["PYTHONUTF8"] = "1"
    env.pop("GIT_DIR", None)
    return env


def git(
    cwd: Path, *args: str, env: dict[str, str], check: bool = True
) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    if check and completed.returncode != 0:
        raise AssertionError(
            f"git {' '.join(args)} failed ({completed.returncode}): "
            f"{completed.stdout}{completed.stderr}"
        )
    return completed


def write_version(repo: Path, version: str) -> None:
    path = repo / VERSION_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'"""test package."""\n\n__version__ = "{version}"\n', encoding="utf-8")


def init_repo(
    base: Path,
    version: str = "0.0.0",
    *,
    with_remote: bool = True,
    initial_subject: str = "chore: initial commit",
) -> Repo:
    env = _env(base)
    repo = base / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main", env=env)
    git(repo, "config", "user.name", "Release Test", env=env)
    git(repo, "config", "user.email", "release@example.test", env=env)
    git(repo, "config", "core.autocrlf", "false", env=env)
    write_version(repo, version)
    (repo / "README.md").write_text("# subsmith test\n", encoding="utf-8")
    git(repo, "add", "-A", env=env)
    git(repo, "commit", "-q", "-m", initial_subject, env=env)
    remote: Path | None = None
    if with_remote:
        remote = base / "remote.git"
        git(base, "init", "-q", "--bare", remote.as_posix(), env=env)
        git(repo, "remote", "add", "origin", remote.as_posix(), env=env)
        git(repo, "push", "-q", "-u", "origin", "main", env=env)
    return Repo(repo, remote, env)


def commit_file(
    repo: Repo,
    relative: str,
    content: str,
    subject: str,
    *,
    body: str | None = None,
) -> str:
    path = repo.path / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    git(repo.path, "add", relative, env=repo.env)
    args = ["commit", "-q", "-m", subject]
    if body is not None:
        args += ["-m", body]
    git(repo.path, *args, env=repo.env)
    return git(repo.path, "rev-parse", "HEAD", env=repo.env).stdout.strip()


def commit(repo: Repo, subject: str, *, body: str | None = None) -> str:
    name = f"file-{uuid.uuid4().hex}.txt"
    return commit_file(repo, name, f"{subject}\n", subject, body=body)


def rev(repo: Repo, ref: str) -> str:
    return git(repo.path, "rev-parse", ref, env=repo.env).stdout.strip()


def add_github_origin(repo: Repo, url: str = "https://github.com/example/release-test.git") -> None:
    git(repo.path, "remote", "add", "origin", url, env=repo.env)


def push_main(repo: Repo) -> None:
    git(repo.path, "push", "-q", "origin", "main", env=repo.env)


def remote_ref(repo: Repo, ref: str) -> str | None:
    output = git(repo.path, "ls-remote", "origin", ref, env=repo.env).stdout.split()
    return output[0] if output else None


def run_release(repo: Repo, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(RELEASE), *args],
        cwd=repo.path,
        env=repo.env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )


def snapshot(repo: Repo) -> dict[str, object]:
    remote: str | None = None
    if repo.remote is not None:
        remote = git(repo.path, "ls-remote", "origin", env=repo.env).stdout
    return {
        "head": rev(repo, "HEAD"),
        "refs": git(
            repo.path, "for-each-ref", "--format=%(refname) %(objectname)", env=repo.env
        ).stdout,
        "status": git(repo.path, "status", "--porcelain", env=repo.env).stdout,
        "version": (repo.path / VERSION_FILE).read_text(encoding="utf-8"),
        "remote": remote,
    }


def entry_line(stdout: str, sha: str) -> str:
    prefix = f"  {sha[:7]} "
    matches = [line for line in stdout.splitlines() if line.startswith(prefix)]
    assert len(matches) == 1, stdout
    return matches[0]


def assert_dry_run(stdout: str, version: str, tag: str) -> None:
    assert f"version: {version}" in stdout
    assert f"tag: {tag}" in stdout


def sections_of(text: str) -> dict[str, str]:
    sections: dict[str, str] = {}
    current: str | None = None
    buffer: list[str] = []
    for line in text.splitlines():
        if line.startswith("## "):
            if current is not None:
                sections[current] = "\n".join(buffer)
            current = line[3:].strip()
            buffer = []
        elif current is not None:
            buffer.append(line)
    if current is not None:
        sections[current] = "\n".join(buffer)
    return sections


def workflow_job(workflow: str, name: str) -> str:
    match = re.search(
        rf"^  {re.escape(name)}:\n(.*?)(?=^  [A-Za-z0-9_-]+:\n|\Z)",
        workflow,
        flags=re.MULTILINE | re.DOTALL,
    )
    assert match is not None, f"no workflow job named {name}"
    return match.group(0)


INTERNAL_SUBJECTS = (
    "docs: update the readme",
    "test: cover the writer",
    "build: bump a dependency",
    "ci: cache the models",
    "chore: tidy the tree",
    "refactor: split the module",
    "style: format the code",
)


# --- the bump comes from the commit subjects since the last v tag -------------------------


def test_a_feat_with_no_tag_yet_bumps_minor_from_zero(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0", with_remote=False)
    initial = rev(repo, "HEAD")
    feat = commit(repo, "feat(cli): add a status verb")

    result = run_release(repo, "--dry-run")

    assert result.returncode == 0, result.stderr
    assert "range: full history (no v tag yet)" in result.stdout
    assert "-> none" in entry_line(result.stdout, initial)
    assert "-> minor" in entry_line(result.stdout, feat)
    assert_dry_run(result.stdout, "0.1.0", "v0.1.0")


@pytest.mark.parametrize(
    "subject",
    ["fix(fit): keep cues inside the gap", "perf(transcribe): skip silent chunks"],
)
def test_only_fix_or_perf_commits_bump_patch(tmp_path: Path, subject: str) -> None:
    repo = init_repo(tmp_path, "1.2.3", with_remote=False)
    commit(repo, subject)

    result = run_release(repo, "--dry-run")

    assert result.returncode == 0, result.stderr
    assert_dry_run(result.stdout, "1.2.4", "v1.2.4")


def test_a_bang_feat_bumps_minor_while_major_is_zero(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0", with_remote=False)
    feat = commit(repo, "feat(api)!: drop the old endpoint")

    result = run_release(repo, "--dry-run")

    assert result.returncode == 0, result.stderr
    assert "-> breaking" in entry_line(result.stdout, feat)
    assert_dry_run(result.stdout, "0.1.0", "v0.1.0")


def test_a_breaking_footer_bumps_minor_while_major_is_zero(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0", with_remote=False)
    feat = commit(
        repo, "feat(api): rework the endpoint", body="BREAKING CHANGE: the v1 endpoint is gone"
    )

    result = run_release(repo, "--dry-run")

    assert result.returncode == 0, result.stderr
    assert "-> breaking" in entry_line(result.stdout, feat)
    assert_dry_run(result.stdout, "0.1.0", "v0.1.0")


@pytest.mark.parametrize(
    ("subject", "body"),
    [
        ("feat(api)!: drop the old endpoint", None),
        ("feat(api): rework the endpoint", "BREAKING CHANGE: the v1 endpoint is gone"),
    ],
)
def test_a_breaking_change_bumps_major_from_one_point_two_three(
    tmp_path: Path, subject: str, body: str | None
) -> None:
    repo = init_repo(tmp_path, "1.2.3", with_remote=False)
    git(repo.path, "tag", "v1.2.3", env=repo.env)
    breaking = commit(repo, subject, body=body)

    result = run_release(repo, "--dry-run")

    assert result.returncode == 0, result.stderr
    assert "range: v1.2.3..HEAD" in result.stdout
    assert "-> breaking" in entry_line(result.stdout, breaking)
    assert_dry_run(result.stdout, "2.0.0", "v2.0.0")


def test_the_highest_class_in_a_mixed_range_wins(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "1.2.3", with_remote=False)
    git(repo.path, "tag", "v1.2.3", env=repo.env)
    docs = commit(repo, "docs: describe the setup")
    fix = commit(repo, "fix(fit): keep cues inside the gap")
    feat = commit(repo, "feat(cli): add a status verb")

    result = run_release(repo, "--dry-run")

    assert result.returncode == 0, result.stderr
    assert "-> none" in entry_line(result.stdout, docs)
    assert "-> patch" in entry_line(result.stdout, fix)
    assert "-> minor" in entry_line(result.stdout, feat)
    assert_dry_run(result.stdout, "1.3.0", "v1.3.0")


def test_a_breaking_change_beats_a_feat_in_a_mixed_range(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "1.2.3", with_remote=False)
    git(repo.path, "tag", "v1.2.3", env=repo.env)
    commit(repo, "feat(cli): add a status verb")
    commit(repo, "fix(api)!: drop the old endpoint")

    result = run_release(repo, "--dry-run")

    assert result.returncode == 0, result.stderr
    assert_dry_run(result.stdout, "2.0.0", "v2.0.0")


# --- internal commits alone are refused ---------------------------------------------------


def test_a_range_of_only_internal_commits_is_refused_and_changes_nothing(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.1.0")
    git(repo.path, "tag", "v0.1.0", env=repo.env)
    git(repo.path, "push", "-q", "origin", "refs/tags/v0.1.0", env=repo.env)
    for subject in INTERNAL_SUBJECTS:
        commit(repo, subject)
    git(repo.path, "checkout", "-q", "-b", "topic", env=repo.env)
    commit(repo, "docs: document the topic")
    git(repo.path, "checkout", "-q", "main", env=repo.env)
    commit(repo, "test: cover the main branch")
    git(repo.path, "merge", "--no-ff", "-q", "-m", "Merge branch 'topic'", "topic", env=repo.env)
    before = snapshot(repo)

    result = run_release(repo)

    assert result.returncode != 0
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1, result.stderr
    assert "bumps" in lines[0]
    assert "v0.1.0..HEAD" in lines[0]
    assert snapshot(repo) == before


# --- a real run writes one file, commits and tags it ------------------------------------


def test_a_real_run_writes_the_one_literal_commits_and_tags_it(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    feat = commit(repo, "feat(cli): add a status verb")
    push_main(repo)

    result = run_release(repo)

    assert result.returncode == 0, result.stderr
    head = rev(repo, "HEAD")
    version_text = (repo.path / VERSION_FILE).read_text(encoding="utf-8")
    assert '__version__ = "0.1.0"' in version_text
    changed = git(
        repo.path, "show", "--name-only", "--format=", "HEAD", env=repo.env
    ).stdout.split()
    assert changed == [VERSION_FILE]
    subject = git(repo.path, "log", "-1", "--format=%s", env=repo.env).stdout.strip()
    assert subject == "chore(release): 0.1.0"
    assert HOOK_SUBJECT.match(subject)
    assert len(subject) <= 72
    assert not subject.endswith(".")
    assert git(repo.path, "log", "-1", "--format=%b", env=repo.env).stdout.strip() == ""
    assert rev(repo, "v0.1.0") == head
    assert rev(repo, "HEAD^") == feat
    assert git(repo.path, "status", "--porcelain", env=repo.env).stdout == ""
    assert remote_ref(repo, "refs/heads/main") == head
    assert remote_ref(repo, "refs/tags/v0.1.0") == head
    if os.name != "nt":
        bash = shutil.which("bash")
        assert bash is not None
        message = tmp_path / "commit-msg.txt"
        message.write_text(subject + "\n", encoding="utf-8")
        hooked = subprocess.run(
            [bash, str(COMMIT_HOOK), str(message)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert hooked.returncode == 0, hooked.stderr


# --- main is pushed before the tag, both read back --------------------------------------


def test_main_is_pushed_before_the_tag_even_when_the_tag_push_fails(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    assert repo.remote is not None
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    git(repo.remote, "config", "receive.hideRefs", "refs/tags", env=repo.env)

    result = run_release(repo)

    assert result.returncode != 0
    assert "refs/tags/v0.1.0" in result.stderr
    assert remote_ref(repo, "refs/heads/main") == rev(repo, "HEAD")
    assert remote_ref(repo, "refs/tags/v0.1.0") is None


def test_a_failed_main_push_names_the_ref_and_creates_no_tag(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    assert repo.remote is not None
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    old_main = remote_ref(repo, "refs/heads/main")
    git(repo.remote, "config", "receive.hideRefs", "refs/heads", env=repo.env)

    result = run_release(repo)

    assert result.returncode != 0
    assert "refs/heads/main" in result.stderr
    assert remote_ref(repo, "refs/heads/main") == old_main
    assert remote_ref(repo, "refs/tags/v0.1.0") is None
    tags = git(repo.path, "tag", "--list", env=repo.env).stdout.split()
    assert "v0.1.0" not in tags


@pytest.mark.skipif(os.name == "nt", reason="the post-receive hook script needs a POSIX shell")
def test_a_tag_missing_from_ls_remote_after_the_push_is_named(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    assert repo.remote is not None
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    hook = repo.remote / "hooks" / "post-receive"
    hook.write_text(
        "#!/bin/sh\n"
        "while read old new ref; do\n"
        '  case "$ref" in refs/tags/*) git update-ref -d "$ref" 2>/dev/null || true;; esac\n'
        "done\n"
        "exit 0\n",
        encoding="utf-8",
    )
    hook.chmod(0o755)

    result = run_release(repo)

    assert result.returncode != 0
    assert "refs/tags/v0.1.0" in result.stderr
    assert remote_ref(repo, "refs/heads/main") == rev(repo, "HEAD")
    assert remote_ref(repo, "refs/tags/v0.1.0") is None


@pytest.mark.skipif(os.name == "nt", reason="the post-receive hook script needs a POSIX shell")
def test_a_main_missing_from_ls_remote_after_the_push_is_named(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    assert repo.remote is not None
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    hook = repo.remote / "hooks" / "post-receive"
    hook.write_text(
        "#!/bin/sh\n"
        "while read old new ref; do\n"
        '  case "$ref" in refs/heads/*) git update-ref -d "$ref" 2>/dev/null || true;; esac\n'
        "done\n"
        "exit 0\n",
        encoding="utf-8",
    )
    hook.chmod(0o755)

    result = run_release(repo)

    assert result.returncode != 0
    assert "refs/heads/main" in result.stderr
    assert remote_ref(repo, "refs/tags/v0.1.0") is None
    tags = git(repo.path, "tag", "--list", env=repo.env).stdout.split()
    assert "v0.1.0" not in tags


# --- refusals name the condition and change nothing --------------------------------------


def test_a_dirty_tree_is_refused_and_changes_nothing(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    (repo.path / "README.md").write_text("dirty\n", encoding="utf-8")
    before = snapshot(repo)

    result = run_release(repo)

    assert result.returncode != 0
    assert "dirty" in result.stderr.lower()
    assert len(result.stderr.strip().splitlines()) == 1
    assert snapshot(repo) == before


def test_a_branch_other_than_main_is_refused_and_changes_nothing(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    git(repo.path, "checkout", "-q", "-b", "feature/release", env=repo.env)
    before = snapshot(repo)

    result = run_release(repo)

    assert result.returncode != 0
    assert "feature/release" in result.stderr
    assert "main" in result.stderr
    assert len(result.stderr.strip().splitlines()) == 1
    assert snapshot(repo) == before


def test_head_not_equal_to_origin_main_is_refused_and_changes_nothing(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    before = snapshot(repo)

    result = run_release(repo)

    assert result.returncode != 0
    assert "origin/main" in result.stderr
    assert len(result.stderr.strip().splitlines()) == 1
    assert snapshot(repo) == before


def test_an_existing_local_tag_is_refused_and_changes_nothing(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.1.0")
    git(repo.path, "tag", "v0.1.0", env=repo.env)
    git(repo.path, "push", "-q", "origin", "refs/tags/v0.1.0", env=repo.env)
    git(repo.path, "checkout", "-q", "-b", "side", env=repo.env)
    commit(repo, "chore: side work")
    git(repo.path, "tag", "v0.2.0", env=repo.env)
    git(repo.path, "checkout", "-q", "main", env=repo.env)
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    before = snapshot(repo)

    result = run_release(repo)

    assert result.returncode != 0
    assert "v0.2.0" in result.stderr
    assert "already exists" in result.stderr
    assert len(result.stderr.strip().splitlines()) == 1
    assert snapshot(repo) == before


def test_an_existing_remote_tag_is_refused_and_changes_nothing(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.1.0")
    initial = rev(repo, "HEAD")
    git(repo.path, "tag", "v0.1.0", env=repo.env)
    git(repo.path, "push", "-q", "origin", "refs/tags/v0.1.0", env=repo.env)
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    git(repo.path, "tag", "v0.2.0", initial, env=repo.env)
    git(repo.path, "push", "-q", "origin", "refs/tags/v0.2.0", env=repo.env)
    git(repo.path, "tag", "-d", "v0.2.0", env=repo.env)
    before = snapshot(repo)

    result = run_release(repo)

    assert result.returncode != 0
    assert "v0.2.0" in result.stderr
    assert "origin" in result.stderr
    assert len(result.stderr.strip().splitlines()) == 1
    assert snapshot(repo) == before


def test_a_non_semver_version_is_refused_and_changes_nothing(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "1.2")
    commit(repo, "feat(cli): add a status verb")
    git(repo.path, "push", "-q", "origin", "main", env=repo.env)
    before = snapshot(repo)

    result = run_release(repo)

    assert result.returncode != 0
    assert "SemVer" in result.stderr
    assert "1.2" in result.stderr
    assert len(result.stderr.strip().splitlines()) == 1
    assert snapshot(repo) == before


# --- --dry-run reports and touches nothing -----------------------------------------------


def test_dry_run_prints_the_range_classification_and_version_and_changes_nothing(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    initial = rev(repo, "HEAD")
    feat = commit(repo, "feat(cli): add a status verb")
    before = snapshot(repo)

    result = run_release(repo, "--dry-run")

    assert result.returncode == 0, result.stderr
    assert "range: full history (no v tag yet)" in result.stdout
    assert "-> none" in entry_line(result.stdout, initial)
    assert "-> minor" in entry_line(result.stdout, feat)
    assert_dry_run(result.stdout, "0.1.0", "v0.1.0")
    assert snapshot(repo) == before


# --- reverts cancel in-range commits and follow older ones ------------------------------


def test_an_in_range_revert_cancels_the_reverted_commit_and_itself(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.1.0", with_remote=False)
    git(repo.path, "tag", "v0.1.0", env=repo.env)
    feat = commit(repo, "feat(cli): add a temporary verb")
    git(repo.path, "revert", "--no-edit", feat, env=repo.env)
    revert = rev(repo, "HEAD")
    fix = commit(repo, "fix(cli): keep the existing verb")

    result = run_release(repo, "--dry-run")

    assert result.returncode == 0, result.stderr
    assert "-> cancelled" in entry_line(result.stdout, feat)
    assert "-> cancelled" in entry_line(result.stdout, revert)
    assert "-> patch" in entry_line(result.stdout, fix)
    assert_dry_run(result.stdout, "0.1.1", "v0.1.1")


@pytest.mark.parametrize(
    ("old_subject", "expected"),
    [
        ("feat(cli): add a temporary verb", "0.2.0"),
        ("fix(cli): keep the existing verb", "0.1.1"),
    ],
)
def test_a_revert_of_an_older_release_commit_follows_its_class(
    tmp_path: Path, old_subject: str, expected: str
) -> None:
    repo = init_repo(tmp_path, "0.1.0", with_remote=False)
    old = commit(repo, old_subject)
    git(repo.path, "tag", "v0.1.0", env=repo.env)
    git(repo.path, "revert", "--no-edit", old, env=repo.env)

    result = run_release(repo, "--dry-run")

    assert result.returncode == 0, result.stderr
    assert "range: v0.1.0..HEAD" in result.stdout
    assert_dry_run(result.stdout, expected, f"v{expected}")


# --- release notes from the same classifier ----------------------------------------------


def test_notes_render_the_sections_for_the_previous_tag_range(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.1.0", with_remote=False)
    commit(repo, "feat(cli): shipped before the first tag")
    git(repo.path, "tag", "v0.1.0", env=repo.env)
    commit(
        repo,
        "feat(api)!: drop the v1 endpoint",
        body="BREAKING CHANGE: the v1 endpoint is gone",
    )
    commit(
        repo,
        "fix(fit): keep cues inside the gap",
        body="BREAKING CHANGE: the fit contract changed",
    )
    commit(repo, "feat(cli): add a status verb")
    commit(repo, "fix(output): write the sidecar atomically")
    commit(repo, "perf(transcribe): skip silent chunks")
    for subject in INTERNAL_SUBJECTS:
        commit(repo, subject)
    commit(repo, "Update the docs by hand")
    temporary = commit(repo, "feat(temp): temporary thing")
    git(repo.path, "revert", "--no-edit", temporary, env=repo.env)
    git(repo.path, "tag", "v0.2.0", env=repo.env)
    add_github_origin(repo)

    result = run_release(repo, "--notes", "v0.2.0")

    assert result.returncode == 0, result.stderr
    output = result.stdout
    sections = sections_of(output)
    assert list(sections) == ["Breaking changes", "Features", "Fixes", "Performance", "Other"]
    assert "feat(api)!: drop the v1 endpoint" in sections["Breaking changes"]
    assert "BREAKING CHANGE: the v1 endpoint is gone" in sections["Breaking changes"]
    assert "fix(fit): keep cues inside the gap" in sections["Breaking changes"]
    assert "BREAKING CHANGE: the fit contract changed" in sections["Breaking changes"]
    assert "feat(api)!: drop the v1 endpoint" not in sections["Features"]
    assert "fix(fit): keep cues inside the gap" not in sections["Fixes"]
    assert "feat(cli): add a status verb" in sections["Features"]
    assert "fix(output): write the sidecar atomically" in sections["Fixes"]
    assert "perf(transcribe): skip silent chunks" in sections["Performance"]
    assert "Update the docs by hand" in sections["Other"]
    for subject in INTERNAL_SUBJECTS:
        assert subject not in output
    assert "feat(temp): temporary thing" not in output
    assert 'Revert "feat(temp): temporary thing"' not in output
    assert "shipped before the first tag" not in output
    last = output.rstrip().splitlines()[-1]
    assert last.startswith("**Full changelog**:")
    assert "https://github.com/example/release-test/compare/v0.1.0...v0.2.0" in last


def test_notes_for_the_first_tag_cover_the_whole_history(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.1.0", with_remote=False, initial_subject="Initial import")
    commit(repo, "feat(cli): add the first capability")
    commit(repo, "docs: describe the setup")
    git(repo.path, "tag", "v0.1.0", env=repo.env)
    add_github_origin(repo)

    result = run_release(repo, "--notes", "v0.1.0")

    assert result.returncode == 0, result.stderr
    output = result.stdout
    sections = sections_of(output)
    assert "add the first capability" in sections["Features"]
    assert "Initial import" in sections["Other"]
    assert "docs: describe the setup" not in output
    last = output.rstrip().splitlines()[-1]
    assert "https://github.com/example/release-test/commits/v0.1.0" in last


# --- the curated header above the generated body ----------------------------------------


def test_a_curated_header_at_the_tagged_commit_is_printed_above_the_body(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.1.0", with_remote=False)
    git(repo.path, "tag", "v0.1.0", env=repo.env)
    commit(repo, "fix(cli): correct one thing")
    header = "# subsmith v0.2.0\n\nThis is the curated header.\n\n- note from the maintainer\n"
    commit_file(repo, ".github/release-notes/v0.2.0.md", header, "docs: add the release header")
    git(repo.path, "tag", "v0.2.0", env=repo.env)
    (repo.path / ".github" / "release-notes" / "v0.2.0.md").write_text(
        "working tree text\n", encoding="utf-8"
    )
    add_github_origin(repo)

    result = run_release(repo, "--notes", "v0.2.0")

    assert result.returncode == 0, result.stderr
    output = result.stdout
    assert output.startswith(header)
    assert "working tree text" not in output
    sections = sections_of(output)
    assert "fix(cli): correct one thing" in sections["Fixes"]
    assert "docs: add the release header" not in output


def test_notes_without_a_curated_header_are_the_body_alone(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.1.0", with_remote=False)
    commit(repo, "feat(cli): add a status verb")
    git(repo.path, "tag", "v0.1.0", env=repo.env)
    add_github_origin(repo)

    result = run_release(repo, "--notes", "v0.1.0")

    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("## Features")
    assert "**Full changelog**:" in result.stdout


def test_a_curated_header_does_not_change_the_bump(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0", with_remote=False)
    commit(repo, "fix(cli): correct one thing")
    commit_file(
        repo,
        ".github/release-notes/v0.1.0.md",
        "# v0.1.0\n\nBREAKING CHANGE: this line is prose, not a commit footer\n\n"
        "feat(fake)!: not a commit\n",
        "docs: add the release header",
    )

    result = run_release(repo, "--dry-run")

    assert result.returncode == 0, result.stderr
    assert_dry_run(result.stdout, "0.0.1", "v0.0.1")
    assert "BREAKING CHANGE:" not in result.stdout


# --- nothing bumps on merge --------------------------------------------------------------


def test_nothing_bumps_on_merge() -> None:
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    check = (ROOT / ".github" / "workflows" / "check.yml").read_text(encoding="utf-8")
    on_block = release.split("\njobs:\n", 1)[0]
    assert "push:" in on_block
    assert "tags:" in on_block
    assert '"v*"' in on_block
    assert "branches:" not in on_block
    assert "pull_request" not in on_block
    assert "workflow_dispatch" not in on_block
    assert "schedule" not in on_block
    assert "scripts/release.py" not in check
    for line in release.splitlines():
        if "scripts/release.py" in line:
            assert "--notes" in line
    for hook in sorted((ROOT / ".githooks").iterdir()):
        if hook.is_file():
            assert "release.py" not in hook.read_text(encoding="utf-8")
    for path in (ROOT / "Makefile", ROOT / "scripts" / "check.sh"):
        assert "release.py" not in path.read_text(encoding="utf-8")


# --- the publish job uses the notes mode and --notes-file -------------------------------


def test_the_publish_job_checks_out_history_and_tags_and_uses_notes_file() -> None:
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    publish = workflow_job(workflow, "publish")
    assert "actions/checkout@v4" in publish
    assert "fetch-depth: 0" in publish
    assert "fetch-tags: true" in publish
    match = re.search(r"scripts/release\.py\s+--notes[^\n]*>\s*([A-Za-z0-9._-]+)", publish)
    assert match is not None, publish
    notes_file = match.group(1)
    assert f"--notes-file {notes_file}" in publish
    assert "--generate-notes" not in workflow
    assert (
        publish.index("actions/checkout@v4")
        < publish.index("scripts/release.py")
        < publish.index("gh release create")
    )


# --- a partial push leaves no half-finished release behind -------------------------------


def test_a_failed_main_push_rolls_back_and_a_rerun_releases_the_same_version(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    assert repo.remote is not None
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    old_head = rev(repo, "HEAD")
    old_version = (repo.path / VERSION_FILE).read_text(encoding="utf-8")
    git(repo.remote, "config", "receive.hideRefs", "refs/heads", env=repo.env)

    result = run_release(repo)

    assert result.returncode != 0
    assert "refs/heads/main" in result.stderr
    assert rev(repo, "HEAD") == old_head
    assert (repo.path / VERSION_FILE).read_text(encoding="utf-8") == old_version
    assert git(repo.path, "status", "--porcelain", env=repo.env).stdout == ""
    assert git(repo.path, "tag", "--list", env=repo.env).stdout.split() == []

    git(repo.remote, "config", "--unset", "receive.hideRefs", env=repo.env)
    rerun = run_release(repo)

    assert rerun.returncode == 0, rerun.stderr
    assert rev(repo, "v0.1.0") == rev(repo, "HEAD")
    assert remote_ref(repo, "refs/tags/v0.1.0") == rev(repo, "HEAD")


def test_a_rerun_after_a_failed_tag_push_names_the_local_tag_never_pushed(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    assert repo.remote is not None
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    git(repo.remote, "config", "receive.hideRefs", "refs/tags", env=repo.env)

    first = run_release(repo)

    assert first.returncode != 0
    assert remote_ref(repo, "refs/heads/main") == rev(repo, "HEAD")
    assert remote_ref(repo, "refs/tags/v0.1.0") is None
    assert "v0.1.0" in git(repo.path, "tag", "--list", env=repo.env).stdout.split()

    git(repo.remote, "config", "--unset", "receive.hideRefs", env=repo.env)
    rerun = run_release(repo)

    assert rerun.returncode != 0
    assert "v0.1.0" in rerun.stderr
    assert "origin" in rerun.stderr
    assert "never pushed" in rerun.stderr
    assert "no commit" not in rerun.stderr

    git(repo.path, "push", "-q", "origin", "refs/tags/v0.1.0", env=repo.env)
    settled = run_release(repo)

    assert settled.returncode != 0
    assert "no commit in v0.1.0..HEAD bumps the version" in settled.stderr


def test_a_local_tag_never_pushed_off_head_is_refused_before_the_next_release(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    assert repo.remote is not None
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    git(repo.remote, "config", "receive.hideRefs", "refs/tags", env=repo.env)

    first = run_release(repo)

    assert first.returncode != 0
    assert remote_ref(repo, "refs/heads/main") == rev(repo, "v0.1.0")
    assert remote_ref(repo, "refs/tags/v0.1.0") is None

    git(repo.remote, "config", "--unset", "receive.hideRefs", env=repo.env)
    commit(repo, "fix(cli): correct a typo")
    push_main(repo)
    assert rev(repo, "v0.1.0") != rev(repo, "HEAD")
    before = snapshot(repo)

    result = run_release(repo)

    assert result.returncode != 0
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1, result.stderr
    assert "v0.1.0" in lines[0]
    assert "never pushed" in lines[0]
    assert "push refs/tags/v0.1.0" in lines[0]
    assert snapshot(repo) == before


def test_an_annotated_tag_on_origin_at_the_same_commit_as_a_lightweight_local_tag_proceeds(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    assert repo.remote is not None
    baseline = rev(repo, "HEAD")
    git(repo.path, "tag", "-a", "v0.0.0", "-m", "release 0.0.0", baseline, env=repo.env)
    git(repo.path, "push", "-q", "origin", "refs/tags/v0.0.0", env=repo.env)
    git(repo.path, "tag", "-d", "v0.0.0", env=repo.env)
    git(repo.path, "tag", "v0.0.0", baseline, env=repo.env)
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)

    result = run_release(repo)

    assert result.returncode == 0, result.stderr
    assert "released v0.1.0" in result.stdout
    head = rev(repo, "HEAD")
    assert remote_ref(repo, "refs/heads/main") == head
    assert remote_ref(repo, "refs/tags/v0.1.0") == head
    assert rev(repo, "refs/tags/v0.0.0^{commit}") == baseline


def test_a_same_named_tag_on_origin_at_a_different_commit_is_refused_naming_both_commits(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path, "0.1.0")
    assert repo.remote is not None
    earlier = rev(repo, "HEAD")
    git(repo.path, "tag", "v0.1.0", earlier, env=repo.env)
    git(repo.path, "push", "-q", "origin", "refs/tags/v0.1.0", env=repo.env)
    git(repo.path, "tag", "-d", "v0.1.0", env=repo.env)
    local_commit = commit(repo, "feat(cli): add a status verb")
    git(repo.path, "tag", "v0.1.0", local_commit, env=repo.env)
    push_main(repo)
    before = snapshot(repo)

    result = run_release(repo)

    assert result.returncode != 0
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1, result.stderr
    assert "v0.1.0" in lines[0]
    assert earlier[:7] in lines[0]
    assert local_commit[:7] in lines[0]
    assert "never pushed" not in lines[0]
    assert "push refs/tags/" not in lines[0]
    assert snapshot(repo) == before


def test_a_local_tag_outside_the_release_window_colliding_with_an_origin_tag_is_refused(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    assert repo.remote is not None
    baseline = rev(repo, "HEAD")
    git(repo.path, "tag", "v0.5.0", baseline, env=repo.env)
    git(repo.path, "push", "-q", "origin", "refs/tags/v0.5.0", env=repo.env)
    git(repo.path, "tag", "-d", "v0.5.0", env=repo.env)
    git(repo.path, "checkout", "-q", "-b", "side", env=repo.env)
    side = commit(repo, "feat(cli): experiment on a side branch")
    git(repo.path, "tag", "v0.5.0", side, env=repo.env)
    git(repo.path, "checkout", "-q", "main", env=repo.env)
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    before = snapshot(repo)

    result = run_release(repo)

    assert result.returncode != 0
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1, result.stderr
    assert "v0.5.0" in lines[0]
    assert baseline[:7] in lines[0]
    assert side[:7] in lines[0]
    assert rev(repo, "refs/tags/v0.5.0") == side
    assert snapshot(repo) == before


def test_an_annotated_local_tag_at_the_same_commit_as_a_lightweight_origin_tag_proceeds(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    assert repo.remote is not None
    baseline = rev(repo, "HEAD")
    git(repo.path, "tag", "v0.0.0", baseline, env=repo.env)
    git(repo.path, "push", "-q", "origin", "refs/tags/v0.0.0", env=repo.env)
    git(repo.path, "tag", "-d", "v0.0.0", env=repo.env)
    git(repo.path, "tag", "-a", "v0.0.0", "-m", "release 0.0.0", baseline, env=repo.env)
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)

    result = run_release(repo)

    assert result.returncode == 0, result.stderr
    assert "released v0.1.0" in result.stdout
    head = rev(repo, "HEAD")
    assert remote_ref(repo, "refs/heads/main") == head
    assert remote_ref(repo, "refs/tags/v0.1.0") == head
    assert rev(repo, "refs/tags/v0.0.0^{commit}") == baseline


def test_an_untagged_release_commit_on_head_is_refused_as_unfinished(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    write_version(repo.path, "0.1.0")
    git(repo.path, "add", VERSION_FILE, env=repo.env)
    git(repo.path, "commit", "-q", "-m", "chore(release): 0.1.0", env=repo.env)
    push_main(repo)

    for args in ((), ("--dry-run",)):
        result = run_release(repo, *args)

        assert result.returncode != 0
        lines = result.stderr.strip().splitlines()
        assert len(lines) == 1, result.stderr
        assert "unfinished release" in lines[0]
        assert "0.1.0" in lines[0]
        assert "v0.1.0" in lines[0]
    assert git(repo.path, "tag", "--list", env=repo.env).stdout.split() == []


def test_an_untagged_release_commit_squashed_with_the_pull_request_number_is_refused(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    write_version(repo.path, "0.1.0")
    git(repo.path, "add", VERSION_FILE, env=repo.env)
    git(repo.path, "commit", "-q", "-m", "chore(release): 0.1.0 (#67)", env=repo.env)
    push_main(repo)

    for args in ((), ("--dry-run",)):
        result = run_release(repo, *args)

        assert result.returncode != 0
        lines = result.stderr.strip().splitlines()
        assert len(lines) == 1, result.stderr
        assert "unfinished release" in lines[0]
        assert "0.1.0" in lines[0]
        assert "v0.1.0" in lines[0]
    assert git(repo.path, "tag", "--list", env=repo.env).stdout.split() == []


def test_an_untagged_release_commit_landed_by_merge_commit_is_refused(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    git(repo.path, "checkout", "-q", "-b", "chore/release-0.1.0", env=repo.env)
    write_version(repo.path, "0.1.0")
    git(repo.path, "add", VERSION_FILE, env=repo.env)
    git(repo.path, "commit", "-q", "-m", "chore(release): 0.1.0", env=repo.env)
    git(repo.path, "checkout", "-q", "main", env=repo.env)
    commit(repo, "docs: note the upcoming release")
    git(
        repo.path,
        "merge",
        "-q",
        "--no-ff",
        "-m",
        "Merge pull request #67 from example/chore/release-0.1.0",
        "chore/release-0.1.0",
        env=repo.env,
    )
    push_main(repo)

    for args in ((), ("--dry-run",)):
        result = run_release(repo, *args)

        assert result.returncode != 0
        lines = result.stderr.strip().splitlines()
        assert len(lines) == 1, result.stderr
        assert "unfinished release" in lines[0]
        assert "0.1.0" in lines[0]
        assert "v0.1.0" in lines[0]
    assert git(repo.path, "tag", "--list", env=repo.env).stdout.split() == []


def test_an_untagged_release_commit_below_a_follow_up_commit_landed_by_merge_is_refused(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    git(repo.path, "checkout", "-q", "-b", "chore/release-0.1.0", env=repo.env)
    write_version(repo.path, "0.1.0")
    git(repo.path, "add", VERSION_FILE, env=repo.env)
    git(repo.path, "commit", "-q", "-m", "chore(release): 0.1.0", env=repo.env)
    release_commit = rev(repo, "HEAD")
    commit(repo, "docs(glossary): describe the release guard")
    git(repo.path, "checkout", "-q", "main", env=repo.env)
    commit(repo, "docs: note the upcoming release")
    git(
        repo.path,
        "merge",
        "-q",
        "--no-ff",
        "-m",
        "Merge pull request #67 from example/chore/release-0.1.0",
        "chore/release-0.1.0",
        env=repo.env,
    )
    push_main(repo)

    for args in ((), ("--dry-run",)):
        result = run_release(repo, *args)

        assert result.returncode != 0
        lines = result.stderr.strip().splitlines()
        assert len(lines) == 1, result.stderr
        assert "unfinished release" in lines[0]
        assert release_commit[:7] in lines[0]
        assert "0.1.0" in lines[0]
        assert "v0.1.0" in lines[0]
    assert git(repo.path, "tag", "--list", env=repo.env).stdout.split() == []


def test_a_version_write_under_a_non_release_subject_with_no_tag_is_refused(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    git(repo.path, "checkout", "-q", "-b", "chore/release-0.1.0", env=repo.env)
    write_version(repo.path, "0.1.0")
    git(repo.path, "add", VERSION_FILE, env=repo.env)
    git(
        repo.path, "commit", "-q", "-m", "chore(release): set 0.1.0 and name Japanese", env=repo.env
    )
    commit(repo, "docs(glossary): describe the release guard")
    git(repo.path, "checkout", "-q", "main", env=repo.env)
    commit(repo, "docs: note the upcoming release")
    git(
        repo.path,
        "merge",
        "-q",
        "--no-ff",
        "-m",
        "Merge pull request #67 from example/chore/release-0.1.0",
        "chore/release-0.1.0",
        env=repo.env,
    )
    push_main(repo)

    for args in ((), ("--dry-run",)):
        result = run_release(repo, *args)

        assert result.returncode != 0
        lines = result.stderr.strip().splitlines()
        assert len(lines) == 1, result.stderr
        assert "unfinished release" in lines[0]
        assert "0.1.0" in lines[0]
        assert "v0.1.0" in lines[0]
    assert git(repo.path, "tag", "--list", env=repo.env).stdout.split() == []


def test_a_release_commit_landed_by_merge_is_settled_once_its_tag_exists(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    git(repo.path, "checkout", "-q", "-b", "chore/release-0.1.0", env=repo.env)
    write_version(repo.path, "0.1.0")
    git(repo.path, "add", VERSION_FILE, env=repo.env)
    git(repo.path, "commit", "-q", "-m", "chore(release): 0.1.0", env=repo.env)
    commit(repo, "docs(glossary): describe the release guard")
    git(repo.path, "checkout", "-q", "main", env=repo.env)
    git(
        repo.path,
        "merge",
        "-q",
        "--no-ff",
        "-m",
        "Merge pull request #67 from example/chore/release-0.1.0",
        "chore/release-0.1.0",
        env=repo.env,
    )
    merge_commit = rev(repo, "HEAD")
    git(repo.path, "tag", "-a", "v0.1.0", "-m", "release 0.1.0", merge_commit, env=repo.env)
    git(repo.path, "push", "-q", "origin", "refs/tags/v0.1.0", env=repo.env)

    result = run_release(repo, "--dry-run")

    assert result.returncode != 0
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1, result.stderr
    assert "unfinished release" not in lines[0]
    assert "no commit in v0.1.0..HEAD bumps the version" in lines[0]


def test_a_release_commit_tagged_below_a_merge_commit_is_settled(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    git(repo.path, "checkout", "-q", "-b", "chore/release-0.1.0", env=repo.env)
    write_version(repo.path, "0.1.0")
    git(repo.path, "add", VERSION_FILE, env=repo.env)
    git(repo.path, "commit", "-q", "-m", "chore(release): 0.1.0", env=repo.env)
    release_commit = rev(repo, "HEAD")
    commit(repo, "docs(glossary): describe the release guard")
    git(repo.path, "checkout", "-q", "main", env=repo.env)
    git(
        repo.path,
        "merge",
        "-q",
        "--no-ff",
        "-m",
        "Merge pull request #67 from example/chore/release-0.1.0",
        "chore/release-0.1.0",
        env=repo.env,
    )
    git(repo.path, "tag", "-a", "v0.1.0", "-m", "release 0.1.0", release_commit, env=repo.env)
    git(repo.path, "push", "-q", "origin", "refs/tags/v0.1.0", env=repo.env)

    result = run_release(repo, "--dry-run")

    assert result.returncode != 0
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1, result.stderr
    assert "unfinished release" not in lines[0]
    assert "no commit in v0.1.0..HEAD bumps the version" in lines[0]


def test_a_version_ahead_of_the_last_tag_is_refused_as_unfinished(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.1.0")
    git(repo.path, "tag", "v0.1.0", env=repo.env)
    write_version(repo.path, "0.2.0")
    git(repo.path, "add", VERSION_FILE, env=repo.env)
    git(repo.path, "commit", "-q", "-m", "chore(release): 0.2.0", env=repo.env)
    commit(repo, "docs: describe the unfinished release")
    push_main(repo)

    result = run_release(repo)

    assert result.returncode != 0
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1, result.stderr
    assert "unfinished release" in lines[0]
    assert "0.2.0" in lines[0]
    assert "0.1.0" in lines[0]
    assert "v0.1.0" in lines[0]


# --- a revert of a revert restores the commit it cancelled -------------------------------


def test_a_revert_of_a_revert_restores_the_original_commit(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.1.0", with_remote=False)
    git(repo.path, "tag", "v0.1.0", env=repo.env)
    feat = commit(repo, "feat(cli): add a verb")
    git(repo.path, "revert", "--no-edit", feat, env=repo.env)
    first = rev(repo, "HEAD")
    git(repo.path, "revert", "--no-edit", first, env=repo.env)
    second = rev(repo, "HEAD")

    result = run_release(repo, "--dry-run")

    assert result.returncode == 0, result.stderr
    assert "-> minor" in entry_line(result.stdout, feat)
    assert "-> cancelled" in entry_line(result.stdout, first)
    assert "-> cancelled" in entry_line(result.stdout, second)
    assert_dry_run(result.stdout, "0.2.0", "v0.2.0")

    git(repo.path, "tag", "v0.2.0", env=repo.env)
    add_github_origin(repo)
    notes = run_release(repo, "--notes", "v0.2.0")
    assert notes.returncode == 0, notes.stderr
    sections = sections_of(notes.stdout)
    assert "feat(cli): add a verb" in sections["Features"]
    assert "Revert" not in notes.stdout


# --- BREAKING CHANGE: counts only in a trailing footer block -----------------------------


@pytest.mark.parametrize(
    ("body", "label", "version"),
    [
        (
            "Some prose about the change.\n"
            "BREAKING CHANGE: mentioned in passing\n"
            "More prose after.",
            "patch",
            "1.2.4",
        ),
        (
            "BREAKING CHANGE: the old API is gone\n\nThen more prose after the footer.",
            "patch",
            "1.2.4",
        ),
        ("Some prose.\nBREAKING CHANGE: quoted at the end of the prose.", "patch", "1.2.4"),
        (
            "Some prose about the change.\n\nBREAKING CHANGE: the old API is gone",
            "breaking",
            "2.0.0",
        ),
        (
            "Some prose about the change.\n\nRefs: #12\nBREAKING CHANGE: the old API is gone",
            "breaking",
            "2.0.0",
        ),
    ],
)
def test_breaking_change_counts_only_in_the_trailing_footer_block(
    tmp_path: Path, body: str, label: str, version: str
) -> None:
    repo = init_repo(tmp_path, "1.2.3", with_remote=False)
    git(repo.path, "tag", "v1.2.3", env=repo.env)
    fix = commit(repo, "fix(cli): tiny fix", body=body)

    result = run_release(repo, "--dry-run")

    assert result.returncode == 0, result.stderr
    assert f"-> {label}" in entry_line(result.stdout, fix)
    assert_dry_run(result.stdout, version, f"v{version}")


def test_notes_do_not_list_a_mid_body_breaking_quotation(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "1.2.3", with_remote=False)
    commit(
        repo,
        "fix(cli): tiny fix",
        body=(
            "Some prose about the change.\nBREAKING CHANGE: mentioned in passing\nMore prose after."
        ),
    )
    git(repo.path, "tag", "v1.2.4", env=repo.env)
    add_github_origin(repo)

    result = run_release(repo, "--notes", "v1.2.4")

    assert result.returncode == 0, result.stderr
    assert "## Breaking changes" not in result.stdout
    assert "fix(cli): tiny fix" in sections_of(result.stdout)["Fixes"]
