"""Publishing a release: pin commit, tag, GitHub release, verification and main advance.

The script is exercised against a generated git repository with a bare remote and fake
``gh``, ``curl`` and ``nix`` executables on PATH, so no network or GitHub API is touched.
The fakes create and delete the tag in the bare remote the way the release API does, record
each release, and serve the published archive bytes, which makes the whole flow including a
failed check and a repair run observable.
"""

import base64
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PUBLISH = ROOT / "scripts" / "publish_release.py"
PIN_FILE = "packaging/release-archive.json"
LINUX = "subsmith-linux-x64.tar.gz"
WINDOWS = "subsmith-windows-x64.zip"
SLUG = "anthonyma94/subsmith"
VERSION = "0.3.0"
TAG = f"v{VERSION}"

pytestmark = pytest.mark.integration

FAKE_GH = """#!/usr/bin/env python3
import json
import subprocess
import sys
from pathlib import Path

state = Path(__import__("os").environ["FAKE_GH_DIR"])
remote = __import__("os").environ["REMOTE_GIT"]
args = sys.argv[1:]
with (state / "calls.jsonl").open("a", encoding="utf-8") as handle:
    handle.write(json.dumps(args) + "\\n")


def release_path(tag: str) -> Path:
    return state / "releases" / f"{tag}.json"


if args[0] != "release":
    sys.exit(2)
command = args[1]
if command == "view":
    tag = args[2]
    path = release_path(tag)
    if not path.exists():
        print(f"release not found: {tag}", file=sys.stderr)
        sys.exit(1)
    data = json.loads(path.read_text(encoding="utf-8"))
    if "--jq" in args:
        for name in data["assets"]:
            print(name)
    else:
        print(json.dumps({"tagName": data["tag"]}))
    sys.exit(0)
if command == "delete":
    tag = args[2]
    release_path(tag).unlink(missing_ok=True)
    subprocess.run(
        ["git", "--git-dir", remote, "update-ref", "-d", f"refs/tags/{tag}"], check=False
    )
    sys.exit(0)
if command == "create":
    rest = args[2:]
    tag = rest[0]
    assets: list[str] = []
    options: dict[str, str] = {}
    index = 1
    while index < len(rest):
        item = rest[index]
        if item in ("--target", "--title", "--notes-file"):
            options[item] = rest[index + 1]
            index += 2
        elif item.startswith("--"):
            index += 1
        else:
            assets.append(item)
            index += 1
    for asset in assets:
        if not Path(asset).is_file():
            print(f"asset missing: {asset}", file=sys.stderr)
            sys.exit(1)
    notes = Path(options["--notes-file"]).read_text(encoding="utf-8")
    data = {
        "tag": tag,
        "target": options.get("--target", ""),
        "assets": [Path(asset).name for asset in assets],
        "notes": notes,
    }
    release_path(tag).parent.mkdir(parents=True, exist_ok=True)
    release_path(tag).write_text(json.dumps(data), encoding="utf-8")
    target = options.get("--target")
    if target:
        made = subprocess.run(
            ["git", "--git-dir", remote, "update-ref", f"refs/tags/{tag}", target],
            capture_output=True,
            text=True,
        )
        if made.returncode != 0:
            print(made.stderr, file=sys.stderr)
            sys.exit(1)
    sys.exit(0)
sys.exit(2)
"""

FAKE_CURL = """#!/usr/bin/env python3
import os
import shutil
import subprocess
import sys
from pathlib import Path

args = sys.argv[1:]
url = next((item for item in args if item.startswith("https://")), "")
output = args[args.index("-o") + 1]
if "/releases/download/" not in url:
    print(f"unexpected url: {url}", file=sys.stderr)
    sys.exit(22)
tag = url.split("/releases/download/")[1].split("/")[0]
release = Path(os.environ["FAKE_GH_DIR"]) / "releases" / f"{tag}.json"
source = Path(os.environ["FAKE_CURL_DIR"]) / f"{tag}.tar.gz"
if not release.exists() or not source.exists():
    print(f"404: {url}", file=sys.stderr)
    sys.exit(22)
shutil.copyfile(source, output)
moved = os.environ.get("FAKE_CURL_MOVE_MAIN")
if moved:
    subprocess.run(
        ["git", "--git-dir", os.environ["REMOTE_GIT"], "update-ref", "refs/heads/main", moved],
        check=True,
    )
sys.exit(0)
"""

FAKE_NIX = """#!/usr/bin/env python3
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

args = sys.argv[1:]
remote = os.environ["REMOTE_GIT"]


def tag_version(tag: str) -> str:
    shown = subprocess.run(
        ["git", "--git-dir", remote, "show", f"refs/tags/{tag}:packaging/release-archive.json"],
        capture_output=True,
        text=True,
    )
    if shown.returncode != 0:
        print(shown.stderr, file=sys.stderr)
        sys.exit(1)
    return str(json.loads(shown.stdout)["version"])


if args[0] == "build":
    flake = args[-1]
    tag = flake.rsplit("/", 1)[1]
    version = os.environ.get("FAKE_NIX_REPORT_VERSION") or tag_version(tag)
    out = Path(tempfile.mkdtemp(dir=os.environ["FAKE_NIX_DIR"]))
    binary = out / "bin" / "subsmith-cli"
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\\necho \\"subsmith-cli " + version + "\\"\\n", encoding="utf-8")
    binary.chmod(0o755)
    print(str(out))
    sys.exit(0)
if args[0] == "eval":
    tag = args[-1].split("#")[0].rsplit("/", 1)[1]
    version = os.environ.get("FAKE_NIX_EVAL_VERSION") or tag_version(tag)
    sys.stdout.write(version)
    sys.exit(0)
sys.exit(2)
"""


@dataclass
class Repo:
    path: Path
    remote: Path
    env: dict[str, str]
    release_commit: str
    assets: Path
    gh_state: Path
    curl_dir: Path
    nix_dir: Path
    linux_bytes: bytes

    def with_env(self, **extra: str) -> dict[str, str]:
        environment = dict(self.env)
        environment.update(extra)
        return environment


def run_git(
    cwd: Path, args: list[str], env: dict[str, str], check: bool = True
) -> subprocess.CompletedProcess[str]:
    completed = subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    if check and completed.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: {completed.stdout}{completed.stderr}")
    return completed


def fake_bin(base: Path) -> Path:
    binaries = base / "bin"
    binaries.mkdir()
    for name, body in (("gh", FAKE_GH), ("curl", FAKE_CURL), ("nix", FAKE_NIX)):
        path = binaries / name
        path.write_text(body, encoding="utf-8")
        path.chmod(0o755)
    return binaries


def make_repo(base: Path) -> Repo:
    home = base / "home"
    home.mkdir()
    env = dict(os.environ)
    env["HOME"] = str(home)
    env["USERPROFILE"] = str(home)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["PYTHONUTF8"] = "1"
    env["GITHUB_REPOSITORY"] = SLUG

    binaries = fake_bin(base)
    gh_state = base / "gh-state"
    curl_dir = base / "curl"
    nix_dir = base / "nix"
    for folder in (gh_state, gh_state / "releases", curl_dir, nix_dir):
        folder.mkdir(parents=True, exist_ok=True)
    env["FAKE_GH_DIR"] = str(gh_state)
    env["FAKE_CURL_DIR"] = str(curl_dir)
    env["FAKE_NIX_DIR"] = str(nix_dir)
    env["PATH"] = f"{binaries}{os.pathsep}{env['PATH']}"

    path = base / "repo"
    path.mkdir()
    run_git(path, ["init", "-q", "-b", "main"], env)
    run_git(path, ["config", "user.name", "Release Test"], env)
    run_git(path, ["config", "user.email", "release@example.test"], env)
    run_git(path, ["config", "core.autocrlf", "false"], env)
    (path / "src" / "subsmith").mkdir(parents=True)
    (path / "src" / "subsmith" / "__init__.py").write_text(
        '__version__ = "0.2.0"\n', encoding="utf-8"
    )
    (path / "packaging").mkdir()
    old_pin = {
        "version": "0.2.0",
        "url": "https://github.com/example/release-test/releases/download/v0.2.0/"
        "subsmith-linux-x64.tar.gz",
        "sha256": "sha256-" + base64.b64encode(b"old" * 10).decode("ascii") + "=",
    }
    (path / PIN_FILE).write_text(json.dumps(old_pin, indent=2) + "\n", encoding="utf-8")
    (path / "README.md").write_text("# subsmith test\n", encoding="utf-8")
    run_git(path, ["add", "-A"], env)
    run_git(path, ["commit", "-q", "-m", "chore: initial commit"], env)
    run_git(path, ["tag", "v0.2.0"], env)

    remote = base / "remote.git"
    run_git(base, ["init", "-q", "--bare", remote.as_posix()], env)
    run_git(path, ["remote", "add", "origin", remote.as_posix()], env)
    run_git(path, ["push", "-q", "-u", "origin", "main"], env)
    run_git(path, ["push", "-q", "origin", "refs/tags/v0.2.0"], env)
    env["REMOTE_GIT"] = str(remote)

    (path / "feature.txt").write_text("status verb\n", encoding="utf-8")
    run_git(path, ["add", "feature.txt"], env)
    run_git(path, ["commit", "-q", "-m", "feat(cli): add a status verb"], env)
    (path / "src" / "subsmith" / "__init__.py").write_text(
        '__version__ = "0.3.0"\n', encoding="utf-8"
    )
    run_git(path, ["add", "src/subsmith/__init__.py"], env)
    run_git(path, ["commit", "-q", "-m", "chore(release): 0.3.0 (#80)"], env)
    run_git(path, ["push", "-q", "origin", "main"], env)
    release_commit = run_git(path, ["rev-parse", "HEAD"], env).stdout.strip()

    assets = base / "release"
    assets.mkdir()
    linux_bytes = b"subsmith linux archive 0.3.0 bytes\n"
    (assets / LINUX).write_bytes(linux_bytes)
    (assets / WINDOWS).write_bytes(b"windows zip bytes\n")
    (curl_dir / f"{TAG}.tar.gz").write_bytes(linux_bytes)

    return Repo(path, remote, env, release_commit, assets, gh_state, curl_dir, nix_dir, linux_bytes)


def run_publish(
    repo: Repo, *, version: str = VERSION, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(PUBLISH), version, str(repo.assets)],
        cwd=repo.path,
        env=env if env is not None else repo.env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )


def remote_ref(repo: Repo, ref: str) -> str | None:
    listed = run_git(repo.path, ["ls-remote", "origin", ref], repo.env).stdout.split()
    return listed[0] if listed else None


def remote_tag_commit(repo: Repo, tag: str) -> str | None:
    lines = run_git(
        repo.path, ["ls-remote", "origin", f"refs/tags/{tag}", f"refs/tags/{tag}^{{}}"], repo.env
    ).stdout.splitlines()
    plain = peeled = None
    for line in lines:
        sha, _, name = line.partition("\t")
        if name.endswith("^{}"):
            peeled = sha
        else:
            plain = sha
    return peeled or plain


def release_state(repo: Repo, tag: str = TAG) -> dict[str, object] | None:
    path = repo.gh_state / "releases" / f"{tag}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def sri_of(data: bytes) -> str:
    return "sha256-" + base64.b64encode(hashlib.sha256(data).digest()).decode("ascii")


def checkout_remote_main(repo: Repo) -> None:
    run_git(repo.path, ["fetch", "-q", "origin", "main"], repo.env)
    run_git(repo.path, ["switch", "--quiet", "--force", "main"], repo.env)
    run_git(repo.path, ["reset", "--quiet", "--hard", "refs/remotes/origin/main"], repo.env)


def assert_published(repo: Repo) -> None:
    main_sha = remote_ref(repo, "refs/heads/main")
    assert main_sha is not None
    assert main_sha != repo.release_commit
    assert remote_tag_commit(repo, TAG) == main_sha
    subject = run_git(repo.path, ["log", "-1", "--format=%s", main_sha], repo.env).stdout.strip()
    assert subject == f"build(packaging): pin the {TAG} release archive"
    parent = run_git(repo.path, ["rev-parse", f"{main_sha}^"], repo.env).stdout.strip()
    assert parent == repo.release_commit
    pin = json.loads(run_git(repo.path, ["show", f"{main_sha}:{PIN_FILE}"], repo.env).stdout)
    assert pin == {
        "version": VERSION,
        "url": f"https://github.com/{SLUG}/releases/download/{TAG}/{LINUX}",
        "sha256": sri_of(repo.linux_bytes),
    }
    assert remote_ref(repo, f"refs/heads/chore/release-pin-{TAG}") is None
    state = release_state(repo)
    assert state is not None
    assert state["target"] == main_sha
    assert state["assets"] == [WINDOWS, LINUX]
    notes = str(state["notes"])
    assert "- feat(cli): add a status verb" in notes
    assert "build(packaging)" not in notes
    assert run_git(repo.path, ["status", "--porcelain"], repo.env).stdout == ""
    branch = run_git(repo.path, ["symbolic-ref", "--short", "HEAD"], repo.env).stdout.strip()
    assert branch == "main"


def test_publish_creates_the_pin_commit_tag_and_release_then_advances_main(
    tmp_path: Path,
) -> None:
    repo = make_repo(tmp_path)

    result = run_publish(repo)

    assert result.returncode == 0, result.stderr
    assert f"published {TAG}" in result.stdout
    assert_published(repo)


@pytest.mark.parametrize("failure", ["wrong-version", "sha-mismatch"])
def test_a_failed_check_removes_the_release_and_leaves_main_for_a_repair_run(
    tmp_path: Path, failure: str
) -> None:
    repo = make_repo(tmp_path)
    if failure == "wrong-version":
        broken = repo.with_env(FAKE_NIX_REPORT_VERSION="0.2.0")
        expected = "not 0.3.0"
    else:
        (repo.curl_dir / f"{TAG}.tar.gz").write_bytes(b"tampered archive bytes\n")
        broken = repo.env
        expected = "differs from the pin"

    failed = run_publish(repo, env=broken)

    assert failed.returncode != 0
    assert expected in failed.stderr
    assert remote_ref(repo, "refs/heads/main") == repo.release_commit
    assert remote_tag_commit(repo, TAG) is None
    assert release_state(repo) is None
    assert remote_ref(repo, f"refs/heads/chore/release-pin-{TAG}") is None
    assert run_git(repo.path, ["status", "--porcelain"], repo.env).stdout == ""
    assert json.loads((repo.path / PIN_FILE).read_text(encoding="utf-8"))["version"] == "0.2.0"
    (repo.curl_dir / f"{TAG}.tar.gz").write_bytes(repo.linux_bytes)

    repaired = run_publish(repo)

    assert repaired.returncode == 0, repaired.stderr
    assert_published(repo)


def test_a_re_run_after_publication_reports_it_and_changes_nothing(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    first = run_publish(repo)
    assert first.returncode == 0, first.stderr
    checkout_remote_main(repo)
    before = remote_ref(repo, "refs/heads/main")
    calls = (repo.gh_state / "calls.jsonl").read_text(encoding="utf-8").count('"create"')

    second = run_publish(repo)

    assert second.returncode == 0, second.stderr
    assert f"{TAG} already published" in second.stdout
    assert remote_ref(repo, "refs/heads/main") == before
    assert remote_tag_commit(repo, TAG) == before
    assert (repo.gh_state / "calls.jsonl").read_text(encoding="utf-8").count('"create"') == calls


def test_main_moving_during_verification_keeps_the_release_and_a_re_run_repairs_it(
    tmp_path: Path,
) -> None:
    repo = make_repo(tmp_path)
    run_git(repo.path, ["switch", "-q", "-c", "moved"], repo.env)
    (repo.path / "other.txt").write_text("landed while releasing\n", encoding="utf-8")
    run_git(repo.path, ["add", "other.txt"], repo.env)
    run_git(repo.path, ["commit", "-q", "-m", "fix(cli): repair a verb"], repo.env)
    moved = run_git(repo.path, ["rev-parse", "HEAD"], repo.env).stdout.strip()
    run_git(repo.path, ["push", "-q", "origin", "moved"], repo.env)
    run_git(repo.path, ["switch", "-q", "main"], repo.env)

    blocked = run_publish(repo, env=repo.with_env(FAKE_CURL_MOVE_MAIN=moved))

    assert blocked.returncode != 0
    assert "re-run the release workflow" in blocked.stderr
    assert remote_ref(repo, "refs/heads/main") == moved
    tag_commit = remote_tag_commit(repo, TAG)
    assert tag_commit is not None and tag_commit != moved
    assert release_state(repo) is not None

    checkout_remote_main(repo)
    repaired = run_publish(repo)

    assert repaired.returncode == 0, repaired.stderr
    main_sha = remote_ref(repo, "refs/heads/main")
    assert main_sha is not None and main_sha != moved
    assert remote_tag_commit(repo, TAG) == main_sha
    parent = run_git(repo.path, ["rev-parse", f"{main_sha}^"], repo.env).stdout.strip()
    assert parent == moved
    state = release_state(repo)
    assert state is not None and state["target"] == main_sha
