"""The release script: bump from commit subjects, tag a landed release, and render notes.

Every case drives the real script inside a throwaway git repository whose origin is a local
bare repository, so the branch push, the tag push and every refusal are exercised without a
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
    assert f"branch: chore/release-{version}" in stdout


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
    for subject in ("docs: update the readme", "chore: tidy the tree", "test: cover the writer"):
        commit(repo, subject)
    push_main(repo)
    before = snapshot(repo)

    result = run_release(repo)

    assert result.returncode != 0
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1, result.stderr
    assert "bumps" in lines[0]
    assert "v0.1.0..HEAD" in lines[0]
    assert snapshot(repo) == before


# --- a release is prepared on its own branch, main and the tags untouched -----------------


def test_a_release_is_prepared_on_its_branch_and_commits_the_one_literal(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    feat = commit(repo, "feat(cli): add a status verb")
    push_main(repo)

    result = run_release(repo)

    assert result.returncode == 0, result.stderr
    head = rev(repo, "HEAD")
    current_branch = git(repo.path, "symbolic-ref", "--short", "HEAD", env=repo.env).stdout.strip()
    assert current_branch == "chore/release-0.1.0"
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
    assert rev(repo, "HEAD^") == feat
    assert git(repo.path, "status", "--porcelain", env=repo.env).stdout == ""
    assert remote_ref(repo, "refs/heads/chore/release-0.1.0") == head
    assert remote_ref(repo, "refs/heads/main") == feat
    assert remote_ref(repo, "refs/tags/v0.1.0") is None
    assert git(repo.path, "tag", "--list", env=repo.env).stdout.strip() == ""
    assert "prepared v0.1.0 on chore/release-0.1.0" in result.stdout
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


def test_a_failed_branch_push_names_the_ref_and_leaves_no_remote_branch(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    assert repo.remote is not None
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    git(repo.remote, "config", "receive.hideRefs", "refs/heads/chore", env=repo.env)

    result = run_release(repo)

    assert result.returncode != 0
    assert "refs/heads/chore/release-0.1.0" in result.stderr
    assert remote_ref(repo, "refs/heads/chore/release-0.1.0") is None
    assert remote_ref(repo, "refs/heads/main") == rev(repo, "HEAD")
    assert git(repo.path, "tag", "--list", env=repo.env).stdout.strip() == ""


def test_a_failed_branch_push_returns_to_main_and_a_retry_prepares_the_release(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    assert repo.remote is not None
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    git(repo.remote, "config", "receive.hideRefs", "refs/heads/chore", env=repo.env)

    failed = run_release(repo)

    assert failed.returncode != 0
    assert "refs/heads/chore/release-0.1.0" in failed.stderr
    branch = git(repo.path, "symbolic-ref", "--short", "HEAD", env=repo.env).stdout.strip()
    assert branch == "main"
    local_branches = git(repo.path, "branch", "--list", "chore/release-0.1.0", env=repo.env).stdout
    assert local_branches.strip() == ""
    assert git(repo.path, "status", "--porcelain", env=repo.env).stdout == ""
    assert '__version__ = "0.0.0"' in (repo.path / VERSION_FILE).read_text(encoding="utf-8")

    git(repo.remote, "config", "--unset", "receive.hideRefs", env=repo.env)
    retried = run_release(repo)

    assert retried.returncode == 0, retried.stderr
    assert "prepared v0.1.0 on chore/release-0.1.0" in retried.stdout
    assert remote_ref(repo, "refs/heads/chore/release-0.1.0") == rev(repo, "HEAD")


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
    assert snapshot(repo)["head"] == before["head"]
    assert snapshot(repo)["status"] == before["status"]
    assert snapshot(repo)["version"] == before["version"]
    assert remote_ref(repo, "refs/heads/chore/release-0.2.0") is None


def test_an_existing_release_branch_is_refused_and_changes_nothing(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    git(repo.path, "branch", "chore/release-0.1.0", env=repo.env)
    before = snapshot(repo)

    result = run_release(repo)

    assert result.returncode != 0
    assert "chore/release-0.1.0" in result.stderr
    assert "already exists" in result.stderr
    assert snapshot(repo) == before


def test_a_remote_release_branch_without_a_local_one_is_refused(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    git(repo.path, "push", "-q", "origin", "HEAD:refs/heads/chore/release-0.1.0", env=repo.env)
    before = snapshot(repo)

    result = run_release(repo)

    assert result.returncode != 0
    assert "chore/release-0.1.0" in result.stderr
    assert "already exists on origin" in result.stderr
    assert "git push origin --delete chore/release-0.1.0" in result.stderr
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


def test_a_local_tag_at_head_never_pushed_is_refused_before_the_next_release(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    head = rev(repo, "HEAD")
    git(repo.path, "tag", "v0.1.0", head, env=repo.env)
    before = snapshot(repo)

    result = run_release(repo)

    assert result.returncode != 0
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1, result.stderr
    assert "v0.1.0" in lines[0]
    assert "never pushed" in lines[0]
    assert "push refs/tags/v0.1.0" in lines[0]
    assert snapshot(repo) == before


def test_a_same_named_tag_on_origin_at_a_different_commit_is_refused(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.1.0")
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


# --- --dry-run reports and touches nothing -----------------------------------------------


def test_dry_run_prints_the_range_classification_version_tag_and_branch_and_changes_nothing(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    initial = rev(repo, "HEAD")
    feat = commit(repo, "feat(cli): add a status verb")
    push_main(repo)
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


# --- --tag-release tags a landed release commit and ignores every other push ------------


def _squash_land(repo: Repo, subject: str, version: str) -> str:
    """Mimic a squash merge: one commit on main with the release subject and the literal."""
    git(repo.path, "checkout", "-q", "main", env=repo.env)
    write_version(repo.path, version)
    git(repo.path, "add", VERSION_FILE, env=repo.env)
    git(repo.path, "commit", "-q", "-m", subject, env=repo.env)
    head = rev(repo, "HEAD")
    push_main(repo)
    return head


def test_tag_release_tags_a_squash_merged_release_commit_and_pushes_the_tag(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    head = _squash_land(repo, "chore(release): 0.1.0 (#67)", "0.1.0")

    result = run_release(repo, "--tag-release")

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "v0.1.0"
    assert rev(repo, "refs/tags/v0.1.0") == head
    assert remote_ref(repo, "refs/tags/v0.1.0") == head


def test_tag_release_also_tags_a_bare_release_subject(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    head = _squash_land(repo, "chore(release): 0.1.0", "0.1.0")

    result = run_release(repo, "--tag-release")

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "v0.1.0"
    assert rev(repo, "refs/tags/v0.1.0") == head


def test_tag_release_prints_nothing_for_an_ordinary_commit(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    before = snapshot(repo)

    result = run_release(repo, "--tag-release")

    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert snapshot(repo) == before


def test_tag_release_refuses_a_subject_whose_version_disagrees_with_the_literal(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    _squash_land(repo, "chore(release): 0.1.0 (#67)", "0.2.0")
    before = snapshot(repo)

    result = run_release(repo, "--tag-release")

    assert result.returncode != 0
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1, result.stderr
    assert "0.1.0" in lines[0]
    assert "0.2.0" in lines[0]
    assert snapshot(repo) == before


def test_tag_release_is_idempotent_when_the_tag_already_points_at_head(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    head = _squash_land(repo, "chore(release): 0.1.0 (#67)", "0.1.0")
    first = run_release(repo, "--tag-release")
    assert first.returncode == 0, first.stderr

    second = run_release(repo, "--tag-release")

    assert second.returncode == 0, second.stderr
    assert second.stdout.strip() == "v0.1.0"
    assert rev(repo, "refs/tags/v0.1.0") == head


def test_tag_release_refuses_a_tag_that_exists_at_another_commit(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    earlier = rev(repo, "HEAD")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    git(repo.path, "tag", "v0.1.0", earlier, env=repo.env)
    _squash_land(repo, "chore(release): 0.1.0 (#67)", "0.1.0")

    result = run_release(repo, "--tag-release")

    assert result.returncode != 0
    assert "v0.1.0" in result.stderr
    assert "already exists" in result.stderr
    assert rev(repo, "refs/tags/v0.1.0") == earlier


def test_tag_release_refuses_a_release_subject_that_is_not_semver(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    _squash_land(repo, "chore(release): one (#67)", "0.1.0")

    result = run_release(repo, "--tag-release")

    assert result.returncode != 0
    assert "SemVer" in result.stderr
    assert git(repo.path, "tag", "--list", env=repo.env).stdout.strip() == ""


def _merge_land(repo: Repo, version: str, *, subject: str | None = None) -> str:
    """Mimic a merge-commit landing: a release branch merged into main with --no-ff."""
    branch = f"chore/release-{version}"
    git(repo.path, "switch", "-q", "-c", branch, env=repo.env)
    write_version(repo.path, version)
    git(repo.path, "add", VERSION_FILE, env=repo.env)
    git(repo.path, "commit", "-q", "-m", subject or f"chore(release): {version}", env=repo.env)
    git(repo.path, "switch", "-q", "main", env=repo.env)
    git(
        repo.path,
        "merge",
        "-q",
        "--no-ff",
        "-m",
        f"Merge pull request #67 from example/{branch}",
        branch,
        env=repo.env,
    )
    head = rev(repo, "HEAD")
    push_main(repo)
    return head


def _merge_land_branch(repo: Repo, version: str) -> str:
    """A release branch with the release commit plus one later commit, merged with --no-ff."""
    branch = f"chore/release-{version}"
    git(repo.path, "switch", "-q", "-c", branch, env=repo.env)
    write_version(repo.path, version)
    git(repo.path, "add", VERSION_FILE, env=repo.env)
    git(repo.path, "commit", "-q", "-m", f"chore(release): {version}", env=repo.env)
    commit(repo, "fix(docs): correct a release note line")
    git(repo.path, "switch", "-q", "main", env=repo.env)
    git(
        repo.path,
        "merge",
        "-q",
        "--no-ff",
        "-m",
        f"Merge pull request #67 from example/{branch}",
        branch,
        env=repo.env,
    )
    head = rev(repo, "HEAD")
    push_main(repo)
    return head


def test_tag_release_tags_a_merge_commit_that_lands_a_release_commit(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    head = _merge_land(repo, "0.1.0")

    result = run_release(repo, "--tag-release")

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "v0.1.0"
    assert rev(repo, "refs/tags/v0.1.0") == head
    assert remote_ref(repo, "refs/tags/v0.1.0") == head


def test_tag_release_refuses_a_merge_commit_whose_release_version_disagrees_with_the_literal(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    _merge_land(repo, "0.2.0", subject="chore(release): 0.1.0")
    before = snapshot(repo)

    result = run_release(repo, "--tag-release")

    assert result.returncode != 0
    assert "0.1.0" in result.stderr
    assert "0.2.0" in result.stderr
    assert snapshot(repo) == before


def test_tag_release_tags_nothing_for_a_merge_commit_that_lands_no_release(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    git(repo.path, "switch", "-q", "-c", "feature/status", env=repo.env)
    commit(repo, "feat(cli): add a second verb")
    git(repo.path, "switch", "-q", "main", env=repo.env)
    git(
        repo.path,
        "merge",
        "-q",
        "--no-ff",
        "-m",
        "Merge pull request #68 from example/feature/status",
        "feature/status",
        env=repo.env,
    )
    push_main(repo)
    before = snapshot(repo)

    result = run_release(repo, "--tag-release")

    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert snapshot(repo) == before


def test_tag_release_pushes_a_local_tag_at_head_that_origin_lacks(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    head = _squash_land(repo, "chore(release): 0.1.0 (#67)", "0.1.0")
    git(repo.path, "tag", "v0.1.0", head, env=repo.env)
    assert remote_ref(repo, "refs/tags/v0.1.0") is None

    result = run_release(repo, "--tag-release")

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "v0.1.0"
    assert remote_ref(repo, "refs/tags/v0.1.0") == head


def test_tag_release_refuses_a_local_tag_at_head_that_origin_carries_at_another_commit(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    earlier = rev(repo, "HEAD")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    git(repo.path, "tag", "v0.1.0", earlier, env=repo.env)
    git(repo.path, "push", "-q", "origin", "refs/tags/v0.1.0", env=repo.env)
    head = _squash_land(repo, "chore(release): 0.1.0 (#67)", "0.1.0")
    git(repo.path, "tag", "-f", "v0.1.0", head, env=repo.env)

    result = run_release(repo, "--tag-release")

    assert result.returncode != 0
    assert "v0.1.0" in result.stderr
    assert "origin" in result.stderr


def test_a_merge_commit_landing_an_untagged_release_blocks_the_next_prepare(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    _merge_land(repo, "0.1.0")
    before = snapshot(repo)

    result = run_release(repo, "--dry-run")

    assert result.returncode != 0
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1, result.stderr
    assert "unfinished release" in lines[0]
    assert "v0.1.0" in lines[0]
    assert snapshot(repo) == before


def test_tag_release_tags_a_merge_commit_carrying_a_commit_after_the_release_commit(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    head = _merge_land_branch(repo, "0.1.0")

    result = run_release(repo, "--tag-release")

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "v0.1.0"
    assert rev(repo, "refs/tags/v0.1.0") == head
    assert remote_ref(repo, "refs/tags/v0.1.0") == head


def test_tag_release_tags_a_merge_of_main_into_the_release_branch(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    owner = rev(repo, "HEAD")
    created = git(repo.path, "switch", "-q", "-c", "chore/release-0.1.0", env=repo.env)
    assert created.returncode == 0, created.stderr
    write_version(repo.path, "0.1.0")
    git(repo.path, "add", VERSION_FILE, env=repo.env)
    git(repo.path, "commit", "-q", "-m", "chore(release): 0.1.0", env=repo.env)
    git(repo.path, "switch", "-q", "main", env=repo.env)
    commit(repo, "fix(cli): repair a verb")
    assert rev(repo, "HEAD") != owner
    git(repo.path, "switch", "-q", "chore/release-0.1.0", env=repo.env)
    merged_main = git(
        repo.path,
        "merge",
        "-q",
        "--no-ff",
        "-m",
        "Merge branch 'main' into chore/release-0.1.0",
        "main",
        env=repo.env,
    )
    assert merged_main.returncode == 0, merged_main.stderr
    git(repo.path, "switch", "-q", "main", env=repo.env)
    landed = git(
        repo.path,
        "merge",
        "-q",
        "--no-ff",
        "-m",
        "Merge pull request #67 from example/chore/release-0.1.0",
        "chore/release-0.1.0",
        env=repo.env,
    )
    assert landed.returncode == 0, landed.stderr
    head = rev(repo, "HEAD")
    push_main(repo)

    result = run_release(repo, "--tag-release")

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "v0.1.0"
    assert rev(repo, "refs/tags/v0.1.0") == head


def test_tag_release_tags_a_rebase_landing_whose_release_commit_is_not_the_tip(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    owner = rev(repo, "HEAD")
    git(repo.path, "switch", "-q", "-c", "chore/release-0.1.0", env=repo.env)
    write_version(repo.path, "0.1.0")
    git(repo.path, "add", VERSION_FILE, env=repo.env)
    git(repo.path, "commit", "-q", "-m", "chore(release): 0.1.0", env=repo.env)
    commit(repo, "fix(docs): correct a release note line")
    rebased = git(repo.path, "rebase", "-q", "main", env=repo.env)
    assert rebased.returncode == 0, rebased.stderr
    git(repo.path, "switch", "-q", "main", env=repo.env)
    fast_forward = git(repo.path, "merge", "-q", "--ff-only", "chore/release-0.1.0", env=repo.env)
    assert fast_forward.returncode == 0, fast_forward.stderr
    head = rev(repo, "HEAD")
    assert rev(repo, "HEAD^") != owner
    tip_subject = git(repo.path, "log", "-1", "--format=%s", env=repo.env).stdout.strip()
    assert tip_subject == "fix(docs): correct a release note line"
    push_main(repo)

    result = run_release(repo, "--tag-release")

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "v0.1.0"
    assert rev(repo, "refs/tags/v0.1.0") == head
    assert remote_ref(repo, "refs/tags/v0.1.0") == head


def _rebase_land_branch(repo: Repo, version: str) -> str:
    """A rebase landing whose release commit is followed by one later commit, fast-forwarded."""
    git(repo.path, "switch", "-q", "-c", f"chore/release-{version}", env=repo.env)
    write_version(repo.path, version)
    git(repo.path, "add", VERSION_FILE, env=repo.env)
    git(repo.path, "commit", "-q", "-m", f"chore(release): {version}", env=repo.env)
    commit(repo, "fix(docs): correct a release note line")
    rebased = git(repo.path, "rebase", "-q", "main", env=repo.env)
    assert rebased.returncode == 0, rebased.stderr
    git(repo.path, "switch", "-q", "main", env=repo.env)
    fast_forward = git(
        repo.path, "merge", "-q", "--ff-only", f"chore/release-{version}", env=repo.env
    )
    assert fast_forward.returncode == 0, fast_forward.stderr
    head = rev(repo, "HEAD")
    push_main(repo)
    return head


def test_tag_release_tags_a_merge_commit_again_on_a_second_run(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    head = _merge_land(repo, "0.1.0")
    first = run_release(repo, "--tag-release")
    assert first.returncode == 0, first.stderr
    assert first.stdout.strip() == "v0.1.0"

    second = run_release(repo, "--tag-release")

    assert second.returncode == 0, second.stderr
    assert second.stdout.strip() == "v0.1.0"
    assert rev(repo, "refs/tags/v0.1.0") == head
    assert remote_ref(repo, "refs/tags/v0.1.0") == head


def test_tag_release_tags_a_merge_landing_with_a_follow_up_commit_again_on_a_second_run(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    head = _merge_land_branch(repo, "0.1.0")
    first = run_release(repo, "--tag-release")
    assert first.returncode == 0, first.stderr
    assert first.stdout.strip() == "v0.1.0"

    second = run_release(repo, "--tag-release")

    assert second.returncode == 0, second.stderr
    assert second.stdout.strip() == "v0.1.0"
    assert rev(repo, "refs/tags/v0.1.0") == head


def test_tag_release_tags_a_rebase_landing_again_on_a_second_run(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    head = _rebase_land_branch(repo, "0.1.0")
    first = run_release(repo, "--tag-release")
    assert first.returncode == 0, first.stderr
    assert first.stdout.strip() == "v0.1.0"

    second = run_release(repo, "--tag-release")

    assert second.returncode == 0, second.stderr
    assert second.stdout.strip() == "v0.1.0"
    assert rev(repo, "refs/tags/v0.1.0") == head


def test_tag_release_pushes_a_local_tag_at_head_after_a_merge_commit_landing(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    head = _merge_land(repo, "0.1.0")
    git(repo.path, "tag", "v0.1.0", head, env=repo.env)
    assert remote_ref(repo, "refs/tags/v0.1.0") is None

    result = run_release(repo, "--tag-release")

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "v0.1.0"
    assert remote_ref(repo, "refs/tags/v0.1.0") == head


def test_tag_release_pushes_a_local_tag_at_head_after_a_rebase_landing(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    head = _rebase_land_branch(repo, "0.1.0")
    git(repo.path, "tag", "v0.1.0", head, env=repo.env)
    assert remote_ref(repo, "refs/tags/v0.1.0") is None

    result = run_release(repo, "--tag-release")

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "v0.1.0"
    assert remote_ref(repo, "refs/tags/v0.1.0") == head


def test_a_reverted_untagged_merge_landing_lets_the_next_prepare_rerun(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    _merge_land(repo, "0.1.0")
    git(repo.path, "branch", "-D", "chore/release-0.1.0", env=repo.env)
    reverted = git(repo.path, "revert", "--no-edit", "-m", "1", "HEAD", env=repo.env)
    assert reverted.returncode == 0, reverted.stderr
    push_main(repo)

    tagged = run_release(repo, "--tag-release")

    assert tagged.returncode == 0, tagged.stderr
    assert tagged.stdout == ""
    assert remote_ref(repo, "refs/tags/v0.1.0") is None

    dry = run_release(repo, "--dry-run")

    assert dry.returncode == 0, dry.stderr
    assert_dry_run(dry.stdout, "0.1.0", "v0.1.0")


def test_a_reverted_untagged_squash_landing_lets_the_next_prepare_rerun(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    _squash_land(repo, "chore(release): 0.1.0 (#67)", "0.1.0")
    reverted = git(repo.path, "revert", "--no-edit", "HEAD", env=repo.env)
    assert reverted.returncode == 0, reverted.stderr
    push_main(repo)

    tagged = run_release(repo, "--tag-release")

    assert tagged.returncode == 0, tagged.stderr
    assert tagged.stdout == ""
    assert remote_ref(repo, "refs/tags/v0.1.0") is None

    dry = run_release(repo, "--dry-run")

    assert dry.returncode == 0, dry.stderr
    assert_dry_run(dry.stdout, "0.1.0", "v0.1.0")


def test_a_release_landing_without_its_tag_blocks_the_next_prepare_after_a_follow_up_commit(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    _merge_land_branch(repo, "0.1.0")
    before = snapshot(repo)

    result = run_release(repo, "--dry-run")

    assert result.returncode != 0
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1, result.stderr
    assert "unfinished release" in lines[0]
    assert "v0.1.0" in lines[0]
    assert snapshot(repo) == before


def test_a_failed_release_commit_returns_to_main_restores_the_literal_and_a_retry_succeeds(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    assert repo.remote is not None
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    hook = repo.path / ".git" / "hooks" / "pre-commit"
    hook.parent.mkdir(parents=True, exist_ok=True)
    hook.write_text("#!/bin/sh\necho 'pre-commit hook refuses the release commit' >&2\nexit 1\n")
    os.chmod(hook, 0o755)

    failed = run_release(repo)

    assert failed.returncode != 0
    lines = failed.stderr.strip().splitlines()
    assert len(lines) == 1, failed.stderr
    assert "git commit failed" in lines[0]
    assert "pre-commit hook refuses the release commit" in lines[0]
    branch = git(repo.path, "symbolic-ref", "--short", "HEAD", env=repo.env).stdout.strip()
    assert branch == "main"
    local_branches = git(repo.path, "branch", "--list", "chore/release-0.1.0", env=repo.env).stdout
    assert local_branches.strip() == ""
    assert git(repo.path, "status", "--porcelain", env=repo.env).stdout == ""
    assert '__version__ = "0.0.0"' in (repo.path / VERSION_FILE).read_text(encoding="utf-8")
    assert remote_ref(repo, "refs/heads/chore/release-0.1.0") is None
    hook.unlink()

    retried = run_release(repo)

    assert retried.returncode == 0, retried.stderr
    assert "prepared v0.1.0 on chore/release-0.1.0" in retried.stdout
    assert remote_ref(repo, "refs/heads/chore/release-0.1.0") == rev(repo, "HEAD")


def test_a_release_commit_with_no_git_identity_rolls_back_and_names_the_cause(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    git(repo.path, "config", "user.useConfigOnly", "true", env=repo.env)
    git(repo.path, "config", "--unset", "user.name", env=repo.env)
    git(repo.path, "config", "--unset", "user.email", env=repo.env)

    failed = run_release(repo)

    assert failed.returncode != 0
    lines = failed.stderr.strip().splitlines()
    assert len(lines) == 1, failed.stderr
    assert "git commit failed" in lines[0]
    assert "Author identity unknown" in lines[0]
    branch = git(repo.path, "symbolic-ref", "--short", "HEAD", env=repo.env).stdout.strip()
    assert branch == "main"
    assert (
        git(repo.path, "branch", "--list", "chore/release-0.1.0", env=repo.env).stdout.strip() == ""
    )
    assert git(repo.path, "status", "--porcelain", env=repo.env).stdout == ""
    assert '__version__ = "0.0.0"' in (repo.path / VERSION_FILE).read_text(encoding="utf-8")

    git(repo.path, "config", "user.name", "Release Test", env=repo.env)
    git(repo.path, "config", "user.email", "release@example.test", env=repo.env)
    retried = run_release(repo)

    assert retried.returncode == 0, retried.stderr
    assert "prepared v0.1.0 on chore/release-0.1.0" in retried.stdout


def test_tag_release_pushes_an_annotated_tag_at_head_and_accepts_it_once_it_landed(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    head = _squash_land(repo, "chore(release): 0.1.0 (#67)", "0.1.0")
    git(repo.path, "tag", "-a", "v0.1.0", "-m", "subsmith 0.1.0", head, env=repo.env)
    assert remote_ref(repo, "refs/tags/v0.1.0") is None

    first = run_release(repo, "--tag-release")

    assert first.returncode == 0, first.stderr
    assert first.stdout.strip() == "v0.1.0"
    peeled = git(repo.path, "rev-parse", "refs/tags/v0.1.0^{commit}", env=repo.env).stdout.strip()
    assert peeled == head
    assert remote_ref(repo, "refs/tags/v0.1.0") is not None

    second = run_release(repo, "--tag-release")

    assert second.returncode == 0, second.stderr
    assert second.stdout.strip() == "v0.1.0"


def test_tag_release_accepts_an_annotated_tag_on_origin_at_head_without_a_local_tag(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    head = _squash_land(repo, "chore(release): 0.1.0 (#67)", "0.1.0")
    git(repo.path, "tag", "-a", "v0.1.0", "-m", "subsmith 0.1.0", head, env=repo.env)
    git(repo.path, "push", "-q", "origin", "refs/tags/v0.1.0", env=repo.env)
    git(repo.path, "tag", "-d", "v0.1.0", env=repo.env)

    result = run_release(repo, "--tag-release")

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "v0.1.0"


def test_prepare_does_not_call_an_annotated_tagged_release_unfinished(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    head = _squash_land(repo, "chore(release): 0.1.0 (#67)", "0.1.0")
    git(repo.path, "tag", "-a", "v0.1.0", "-m", "subsmith 0.1.0", head, env=repo.env)
    git(repo.path, "push", "-q", "origin", "refs/tags/v0.1.0", env=repo.env)

    result = run_release(repo, "--dry-run")

    assert result.returncode != 0
    assert "unfinished release" not in result.stderr
    assert "no commit in v0.1.0..HEAD bumps the version" in result.stderr


def test_prepare_accepts_an_annotated_tag_at_head_on_origin(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    head = _squash_land(repo, "chore(release): 0.1.0 (#67)", "0.1.0")
    git(repo.path, "tag", "-a", "v0.1.0", "-m", "subsmith 0.1.0", head, env=repo.env)
    git(repo.path, "push", "-q", "origin", "refs/tags/v0.1.0", env=repo.env)
    commit(repo, "feat(cli): add a second verb")
    push_main(repo)

    result = run_release(repo, "--dry-run")

    assert result.returncode == 0, result.stderr
    assert "unfinished release" not in result.stderr
    assert_dry_run(result.stdout, "0.2.0", "v0.2.0")


def test_tag_release_refuses_an_annotated_tag_at_another_commit(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.0.0")
    earlier = rev(repo, "HEAD")
    commit(repo, "feat(cli): add a status verb")
    push_main(repo)
    git(repo.path, "tag", "-a", "v0.1.0", "-m", "subsmith 0.1.0", earlier, env=repo.env)
    _squash_land(repo, "chore(release): 0.1.0 (#67)", "0.1.0")

    result = run_release(repo, "--tag-release")

    assert result.returncode != 0
    assert "v0.1.0" in result.stderr
    assert "already exists" in result.stderr
    assert rev(repo, "refs/tags/v0.1.0^{commit}") == earlier


# --- release notes from the same classifier ----------------------------------------------


def test_notes_render_every_conventional_message_under_its_section(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.1.0", with_remote=False)
    commit(repo, "feat(cli): shipped before the first tag")
    git(repo.path, "tag", "v0.1.0", env=repo.env)
    commit(repo, "feat(api)!: drop the v1 endpoint")
    commit(repo, "feat(cli): add a status verb")
    commit(repo, "fix(output): write the sidecar atomically")
    commit(repo, "perf(transcribe): skip silent chunks")
    commit(repo, "docs: describe the setup")
    commit(repo, "test: cover the writer")
    commit(repo, "build: bump a dependency")
    commit(repo, "ci: cache the models")
    commit(repo, "chore: tidy the tree")
    commit(repo, "refactor: split the module")
    commit(repo, "style: format the code")
    commit(repo, "Update the docs by hand")
    temporary = commit(repo, "feat(temp): temporary thing")
    git(repo.path, "revert", "--no-edit", temporary, env=repo.env)
    git(repo.path, "tag", "v0.2.0", env=repo.env)
    add_github_origin(repo)

    result = run_release(repo, "--notes", "v0.2.0")

    assert result.returncode == 0, result.stderr
    output = result.stdout
    sections = sections_of(output)
    assert list(sections) == [
        "Breaking Changes",
        "Features",
        "Bug Fixes",
        "Performance Improvements",
        "Documentation",
        "Styles",
        "Code Refactoring",
        "Tests",
        "Build System",
        "Continuous Integration",
        "Chores",
        "Other",
    ]
    assert "- feat(api)!: drop the v1 endpoint" in sections["Breaking Changes"]
    assert "- fix(output): write the sidecar atomically" in sections["Bug Fixes"]
    assert "- perf(transcribe): skip silent chunks" in sections["Performance Improvements"]
    assert "- docs: describe the setup" in sections["Documentation"]
    assert "- style: format the code" in sections["Styles"]
    assert "- refactor: split the module" in sections["Code Refactoring"]
    assert "- test: cover the writer" in sections["Tests"]
    assert "- build: bump a dependency" in sections["Build System"]
    assert "- ci: cache the models" in sections["Continuous Integration"]
    assert "- chore: tidy the tree" in sections["Chores"]
    assert "- Update the docs by hand" in sections["Other"]
    assert "shipped before the first tag" not in output
    assert "temporary thing" not in output
    assert 'Revert "' not in output
    last = output.rstrip().splitlines()[-1]
    assert last.startswith("**Full changelog**:")
    assert "https://github.com/example/release-test/compare/v0.1.0...v0.2.0" in last


def test_notes_list_the_bullets_of_a_squash_merged_pull_request(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.1.0", with_remote=False)
    git(repo.path, "tag", "v0.1.0", env=repo.env)
    commit(
        repo,
        "feat(languages): ship Japanese as a source profile (#65)",
        body=(
            "* feat(languages): ship Japanese source profile and on-screen rules\n"
            "\n"
            "* fix(fit): read clause marks from the target language profile\n"
            "\n"
            "Some prose about why the clause marks live in the profile.\n"
            "\n"
            "* docs(glossary): name the new profile slot\n"
            "\n"
            "---------\n"
            "\n"
            "Co-authored-by: someone <someone@example.test>\n"
        ),
    )
    git(repo.path, "tag", "v0.2.0", env=repo.env)
    add_github_origin(repo)

    result = run_release(repo, "--notes", "v0.2.0")

    assert result.returncode == 0, result.stderr
    sections = sections_of(result.stdout)
    assert (
        "- feat(languages): ship Japanese source profile and on-screen rules"
        in sections["Features"]
    )
    assert "- fix(fit): read clause marks from the target language profile" in sections["Bug Fixes"]
    assert "- docs(glossary): name the new profile slot" in sections["Documentation"]
    assert "ship Japanese as a source profile (#65)" not in result.stdout
    assert "Some prose" not in result.stdout
    assert "Co-authored-by" not in result.stdout


def test_notes_use_the_commit_subject_when_a_squash_body_carries_no_bullets(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.1.0", with_remote=False)
    git(repo.path, "tag", "v0.1.0", env=repo.env)
    commit(
        repo,
        "fix(cli): keep the existing verb (#70)",
        body="A paragraph without any conventional commit bullets.\n",
    )
    git(repo.path, "tag", "v0.2.0", env=repo.env)
    add_github_origin(repo)

    result = run_release(repo, "--notes", "v0.2.0")

    assert result.returncode == 0, result.stderr
    sections = sections_of(result.stdout)
    assert "- fix(cli): keep the existing verb (#70)" in sections["Bug Fixes"]


def test_notes_leave_out_the_landed_release_commit(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.1.0", with_remote=False)
    git(repo.path, "tag", "v0.1.0", env=repo.env)
    commit(repo, "feat(cli): add a status verb")
    write_version(repo.path, "0.2.0")
    git(repo.path, "add", VERSION_FILE, env=repo.env)
    git(repo.path, "commit", "-q", "-m", "chore(release): 0.2.0 (#71)", env=repo.env)
    git(repo.path, "tag", "v0.2.0", env=repo.env)
    add_github_origin(repo)

    result = run_release(repo, "--notes", "v0.2.0")

    assert result.returncode == 0, result.stderr
    assert "chore(release)" not in result.stdout
    assert "- feat(cli): add a status verb" in sections_of(result.stdout)["Features"]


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
    assert "- feat(cli): add the first capability" in sections["Features"]
    assert "- docs: describe the setup" in sections["Documentation"]
    assert "- Initial import" in sections["Other"]
    last = output.rstrip().splitlines()[-1]
    assert "https://github.com/example/release-test/commits/v0.1.0" in last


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
    assert "## Breaking Changes" not in result.stdout
    assert "- fix(cli): tiny fix" in sections_of(result.stdout)["Bug Fixes"]


@pytest.mark.parametrize(
    ("old_subject", "section"),
    [
        ("feat(cli): add a status verb", "Features"),
        ("feat(api)!: drop the v1 endpoint", "Breaking Changes"),
        ("fix(cli): keep the existing verb", "Bug Fixes"),
        ("perf(transcribe): skip silent chunks", "Performance Improvements"),
        ("docs: describe the setup", "Documentation"),
        ("Update the docs by hand", "Other"),
    ],
)
def test_notes_file_a_revert_of_an_older_commit_under_the_reverted_commits_section(
    tmp_path: Path, old_subject: str, section: str
) -> None:
    repo = init_repo(tmp_path, "0.1.0", with_remote=False)
    old = commit(repo, old_subject)
    git(repo.path, "tag", "v0.1.0", env=repo.env)
    commit(repo, "fix(cli): keep the existing verb")
    git(repo.path, "revert", "--no-edit", old, env=repo.env)
    git(repo.path, "tag", "v0.2.0", env=repo.env)
    add_github_origin(repo)

    result = run_release(repo, "--notes", "v0.2.0")

    assert result.returncode == 0, result.stderr
    sections = sections_of(result.stdout)
    assert f'- Revert "{old_subject}"' in sections[section]


def test_notes_list_a_message_repeated_across_stacked_squash_bodies_once(tmp_path: Path) -> None:
    repo = init_repo(tmp_path, "0.1.0", with_remote=False)
    git(repo.path, "tag", "v0.1.0", env=repo.env)
    commit(
        repo,
        "feat(cli): add a status verb (#65)",
        body="* feat(cli): add a status verb\n",
    )
    commit(
        repo,
        "feat(cli): add a second verb (#66)",
        body=(
            "* feat(cli): add a second verb\n\n"
            "* feat(cli): add a status verb\n\n"
            "Prose explaining the stacked branch.\n"
        ),
    )
    git(repo.path, "tag", "v0.2.0", env=repo.env)
    add_github_origin(repo)

    result = run_release(repo, "--notes", "v0.2.0")

    assert result.returncode == 0, result.stderr
    sections = sections_of(result.stdout)
    assert sections["Features"].count("- feat(cli): add a status verb") == 1
    assert sections["Features"].count("- feat(cli): add a second verb") == 1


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
    assert "- feat(cli): add a verb" in sections["Features"]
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


# --- the workflow tags a landed release and ignores every other push to main -------------


def test_the_release_workflow_triggers_on_main_and_guards_every_job_on_the_tag() -> None:
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    check = (ROOT / ".github" / "workflows" / "check.yml").read_text(encoding="utf-8")
    on_block = workflow.split("\njobs:\n", 1)[0]
    assert "  push:\n    branches: [main]" in on_block
    assert "tags:" not in on_block
    assert "pull_request" not in on_block
    assert "workflow_dispatch" not in on_block
    assert "schedule" not in on_block

    tag = workflow_job(workflow, "tag")
    assert "fetch-depth: 0" in tag
    assert "fetch-tags: true" in tag
    assert "scripts/release.py --tag-release" in tag
    assert "outputs:\n      tag:" in tag
    for job in ("ci", "archives", "images", "publish"):
        assert "needs.tag.outputs.tag != ''" in workflow_job(workflow, job)
    ci = workflow_job(workflow, "ci")
    assert "uses: ./.github/workflows/check.yml" in ci
    assert "\n  workflow_call:\n" in check
    archives = workflow_job(workflow, "archives")
    assert "packaging/build.py" in archives
    assert "subsmith-windows-x64.zip" in archives
    assert "ubuntu-latest" in archives
    assert "windows-latest" in archives
    images = workflow_job(workflow, "images")
    assert "packages: write" in workflow.split("\njobs:\n", 1)[0]
    assert "docker login ghcr.io" in images
    assert "Dockerfile.$variant" in images
    assert "docker push" in images
    assert "ghcr.io" in images
    publish = workflow_job(workflow, "publish")
    assert "scripts/release.py --notes" in publish
    assert "gh release create" in publish
    assert "--notes-file release-notes.md" in publish
    assert "--generate-notes" not in workflow
    assert "secrets." not in workflow
    assert "environment:" not in workflow
    assert "scripts/release.py" not in check
    for hook in sorted((ROOT / ".githooks").iterdir()):
        if hook.is_file():
            assert "release.py" not in hook.read_text(encoding="utf-8")
    for path in (ROOT / "Makefile", ROOT / "scripts" / "check.sh"):
        assert "release.py" not in path.read_text(encoding="utf-8")


def test_the_release_archive_jobs_install_nasm_unless_x86asm_is_disabled() -> None:
    script = (ROOT / "packaging" / "ffmpeg.sh").read_text(encoding="utf-8")
    if "--disable-x86asm" in script:
        return
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    steps = re.split(r"(?m)^      - ", workflow_job(workflow, "archives"))[1:]
    linux_build = next(
        index
        for index, step in enumerate(steps)
        if "packaging/ffmpeg.sh" in step and "runner.os == 'Linux'" in step
    )
    assert any(
        "runner.os == 'Linux'" in step and re.search(r"apt-get install\b.*\bnasm\b", step)
        for step in steps[:linux_build]
    ), "the Linux archive job must install nasm before building ffmpeg"
    windows_build = next(
        index
        for index, step in enumerate(steps)
        if "packaging/ffmpeg.sh" in step and "runner.os == 'Windows'" in step
    )
    msys = next(index for index, step in enumerate(steps) if "msys2/setup-msys2" in step)
    assert msys < windows_build
    assert re.search(r"^\s+install:.*\bmingw-w64-x86_64-nasm\b", steps[msys], flags=re.MULTILINE), (
        "the Windows archive job's MSYS2 packages must include nasm"
    )
