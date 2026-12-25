"""Where the CLI puts the Hugging Face cache, and that it does not change verbosity.

`huggingface_hub` reads `HF_HOME` once, when the package is first imported, and ignores
later changes to the variable. `main` therefore points `HF_HOME` at `<data>/models/hf`
before the verb dispatch imports the hub, for every verb that can load or download a
whisper model. These tests start from a module table without the hub, drive `main` for
those verbs, and read the directory and logging level the hub itself resolved.
"""

import logging
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from subsmith import paths as paths_module
from subsmith.cli import main
from subsmith.models import WHISPER_ALLOW_PATTERNS
from subsmith.paths import app_paths

HUB_MODULE = "huggingface_hub"

# What each verb needs to run past dispatch: `run` refuses a missing video with exit 2,
# `watch --once` reconciles one pass and exits 0, `models dir` prints and exits 0.
MODEL_VERBS = ("run", "watch", "models")
VERB_ARGUMENTS: dict[str, tuple[str, ...]] = {
    "run": (),
    "watch": ("--once",),
    "models": ("dir",),
}
VERB_EXITS: dict[str, int] = {"run": 2, "watch": 0, "models": 0}

SETTINGS = """\
[translate]
base_url = "https://example.test/v1"
model = "test-model"
api_key = "sk-test"

[transcribe]
model = "tiny"
device = "cpu"

[output]
format = "both"
name = "plex"
location = "same_dir"
target_languages = ["en"]

[onscreen]
engine = "off"

[watch]
include = ["{media}"]
reconcile_interval_s = 900
"""


def write_settings(config: Path, media: Path) -> None:
    """A settings file whose watch include points at an empty throwaway directory."""
    path = config / "settings.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(SETTINGS.format(media=media.as_posix()), encoding="utf-8")


def redirect_platform_dirs(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    """Point `app_paths()` at `root` on every platform, Windows known folders included.

    `platformdirs` on Windows resolves the user directories through the Win32 known-folder
    APIs and ignores `APPDATA`, `LOCALAPPDATA`, `USERPROFILE` and `XDG_*`, so setting only
    environment variables still reads and writes the real profile there. Replacing the
    `PlatformDirs` constructor keeps `write_settings`, the verb dispatch and the assertions
    inside `tmp_path` on Linux, macOS and Windows.
    """

    class RedirectedDirs:
        def __init__(self, appname: str = "", appauthor: str | bool = "") -> None:
            self._root = root

        @property
        def user_data_dir(self) -> str:
            return str(self._root / "data")

        @property
        def user_config_dir(self) -> str:
            return str(self._root / "config")

        @property
        def user_state_dir(self) -> str:
            return str(self._root / "state")

    stub: Any = RedirectedDirs
    monkeypatch.setattr(paths_module, "PlatformDirs", stub)


def seed_hub_cache(cache: Path, repo_id: str) -> Path:
    """A cached whisper snapshot the hub can resolve without any traffic."""
    folder = cache / "hub" / f"models--{repo_id.replace('/', '--')}"
    revision = "0" * 40
    snapshot = folder / "snapshots" / revision
    snapshot.mkdir(parents=True)
    for name in ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt"):
        (snapshot / name).write_bytes(b"cached")
    refs = folder / "refs"
    refs.mkdir(parents=True)
    (refs / "main").write_text(revision, encoding="utf-8")
    return snapshot


def _hub_module_names() -> list[str]:
    return [key for key in sys.modules if key == HUB_MODULE or key.startswith(f"{HUB_MODULE}.")]


def _forget_hub() -> dict[str, ModuleType]:
    saved: dict[str, ModuleType] = {}
    for name in _hub_module_names():
        module = sys.modules.pop(name)
        if module is not None:
            saved[name] = module
    return saved


def _restore_hub(saved: dict[str, ModuleType]) -> None:
    for name in _hub_module_names():
        del sys.modules[name]
    sys.modules.update(saved)


@contextmanager
def first_hub_import() -> Iterator[None]:
    """Run the block as a process whose first import of the hub has not happened yet."""
    saved = _forget_hub()
    try:
        yield
    finally:
        _restore_hub(saved)


@pytest.mark.parametrize("verb", MODEL_VERBS)
def test_each_model_verb_points_the_hub_cache_into_a_home_data_directory(
    verb: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`--home` puts the hub cache at `<home>/data/models/hf` before the hub loads."""
    home = tmp_path / "home"
    media = tmp_path / "media"
    media.mkdir()
    write_settings(home / "config", media)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    expected = home.resolve() / "data" / "models" / "hf"

    with first_hub_import():
        code = main(["--home", str(home), verb, *VERB_ARGUMENTS[verb]])
        capsys.readouterr()
        from huggingface_hub import constants

        assert code == VERB_EXITS[verb]
        assert Path(constants.HF_HOME).resolve() == expected
        assert Path(constants.HF_HUB_CACHE).resolve() == expected / "hub"


@pytest.mark.parametrize("verb", MODEL_VERBS)
def test_each_model_verb_points_the_hub_cache_into_the_platform_data_directory(
    verb: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Without `--home` the hub cache still lands under the platform data directory."""
    root = tmp_path / "root"
    root.mkdir()
    redirect_platform_dirs(monkeypatch, root)
    media = tmp_path / "media"
    media.mkdir()
    write_settings(app_paths().config, media)
    expected = app_paths().model_cache
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    with first_hub_import():
        code = main([verb, *VERB_ARGUMENTS[verb]])
        capsys.readouterr()
        from huggingface_hub import constants

        assert code == VERB_EXITS[verb]
        assert root.resolve() in expected.resolve().parents
        assert Path(constants.HF_HOME).resolve() == expected.resolve()


def test_a_download_already_under_the_data_directory_is_reused_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The hub serves a cached whisper snapshot from `<home>/data/models/hf` offline.

    `HF_HUB_OFFLINE=1` refuses every request, so a resolved snapshot can only come from
    the cache `HF_HOME` points at; a cache set after the hub import would miss it.
    """
    home = tmp_path / "home"
    snapshot = seed_hub_cache(home / "data" / "models" / "hf", "Systran/faster-whisper-tiny")
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    with first_hub_import():
        code = main(["--home", str(home), "models", "dir"])
        capsys.readouterr()
        from huggingface_hub import snapshot_download

        location = snapshot_download(
            "Systran/faster-whisper-tiny", allow_patterns=list(WHISPER_ALLOW_PATTERNS)
        )

        assert code == 0
        assert Path(location).resolve() == snapshot.resolve()


@pytest.mark.parametrize(
    "flag", ["--help", "-h", "--h", "--he", "--hel", "-help", "-hel", "-hx", "-hh"]
)
@pytest.mark.parametrize("verb", MODEL_VERBS)
def test_a_verb_help_request_leaves_the_home_directory_and_the_hub_alone(
    verb: str,
    flag: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A help request loads no model, so it sets no cache and creates no data directory.

    argparse resolves any prefix of `--help` to the help flag and reads a single-dash token
    as concatenated short options, so `run --he`, `run -help` and `run -hx` all print help
    and must leave the cache and the hub alone just like `run --help`.
    """
    home = tmp_path / "home"
    monkeypatch.delenv("HF_HOME", raising=False)

    with first_hub_import():
        try:
            code = main(["--home", str(home), verb, flag])
        except SystemExit as exit_request:
            code = int(exit_request.code or 0)
        captured = capsys.readouterr()

        assert code == 0
        assert "usage: subsmith-cli" in captured.out
        assert not (home / "data").exists()
        assert "HF_HOME" not in os.environ
        assert HUB_MODULE not in sys.modules


@pytest.mark.parametrize("flag", ["--he", "-help", "-hel"])
def test_a_subcommand_help_flag_leaves_the_home_directory_and_the_hub_alone(
    flag: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`models status --he` and `models status -help` reach the subcommand parser's help."""
    home = tmp_path / "home"
    monkeypatch.delenv("HF_HOME", raising=False)

    with first_hub_import():
        try:
            code = main(["--home", str(home), "models", "status", flag])
        except SystemExit as exit_request:
            code = int(exit_request.code or 0)
        captured = capsys.readouterr()

        assert code == 0
        assert "usage: subsmith-cli models status" in captured.out
        assert not (home / "data").exists()
        assert "HF_HOME" not in os.environ
        assert HUB_MODULE not in sys.modules


@pytest.mark.parametrize("flag", ["--help", "-h", "--h", "--he", "-help", "-hx"])
def test_a_help_flag_after_the_separator_is_an_operand_and_still_configures_the_cache(
    flag: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`run -- --help` and `run -- -help` ask to run a file with that name, so the cache is set."""
    home = tmp_path / "home"
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    expected = home.resolve() / "data" / "models" / "hf"

    with first_hub_import():
        code = main(["--home", str(home), "run", "--", flag])
        capsys.readouterr()
        from huggingface_hub import constants

        assert code == 2
        assert expected.is_dir()
        assert Path(constants.HF_HOME).resolve() == expected


@pytest.mark.parametrize("verbose", [False, True], ids=["default", "verbose"])
@pytest.mark.parametrize("verb", MODEL_VERBS)
def test_each_model_verb_keeps_the_hub_quiet_by_default_and_shows_it_verbose(
    verb: str,
    verbose: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Setting `HF_HOME` early leaves the verbosity the hub was given alone.

    The default hides hub warnings and progress bars; `--verbose` shows both, for every
    verb that can load a model.
    """
    home = tmp_path / "home"
    media = tmp_path / "media"
    media.mkdir()
    write_settings(home / "config", media)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_DISABLE_PROGRESS_BARS", "sentinel")
    flags = ["--verbose"] if verbose else []
    expected_level = logging.WARNING if verbose else logging.ERROR
    expected_cache = home.resolve() / "data" / "models" / "hf"

    with first_hub_import():
        code = main(["--home", str(home), *flags, verb, *VERB_ARGUMENTS[verb]])
        capsys.readouterr()
        from huggingface_hub import constants
        from huggingface_hub.utils import logging as hub_logging

        assert code == VERB_EXITS[verb]
        assert Path(constants.HF_HOME).resolve() == expected_cache
        assert hub_logging.get_verbosity() == expected_level
        assert constants.HF_HUB_DISABLE_PROGRESS_BARS is (not verbose)
