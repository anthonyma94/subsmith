"""What one watch run watches: `watch.include` plus the paths given on the command line.

A command-line path is a glob appended to `include` for that run and is not written to the
settings file. No pattern and no argument exits 2 naming `watch.include`, and a pattern
with no static root is refused naming the pattern.
"""

import json
from pathlib import Path

import pytest

from subsmith.paths import app_paths
from subsmith.settings import load_settings
from subsmith.watch.settings import load_run, main

CONNECTION = '[translate]\nbase_url = "https://x.test/v1"\nmodel = "m"\n'


def write_settings(home: Path, watch: str = "") -> Path:
    path = home / "config" / "settings.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(CONNECTION + watch, encoding="utf-8")
    return path


def test_a_command_line_path_is_appended_to_include_and_not_written_to_the_file(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    include = tmp_path / "tv"
    command_line = tmp_path / "movies"
    path = write_settings(home, f"[watch]\ninclude = [{json.dumps(str(include))}]\n")
    original = path.read_text(encoding="utf-8")
    run = load_run([str(command_line)], paths=app_paths(home=home))
    assert run.include == (str(include), str(command_line))
    assert path.read_text(encoding="utf-8") == original
    assert load_settings(path).watch.include == [str(include)]


def test_no_pattern_and_no_argument_exits_two_naming_watch_include(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    write_settings(home)
    code = main([], paths=app_paths(home=home))
    captured = capsys.readouterr()
    assert code == 2
    assert "watch.include" in captured.err
    assert "Traceback" not in captured.err


def test_a_pattern_with_no_static_root_is_refused_at_load_naming_the_pattern(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for index, pattern in enumerate(("**/*.mkv", "*.mkv")):
        home = tmp_path / f"home{index}"
        write_settings(home, f"[watch]\ninclude = [{json.dumps(pattern)}]\n")
        code = main([], paths=app_paths(home=home))
        captured = capsys.readouterr()
        assert code == 2
        assert pattern in captured.err
        assert "static root" in captured.err


def test_a_relative_include_is_refused_as_not_absolute(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for index, pattern in enumerate(("media/tv/**", "tv", "./tv", ".", "./")):
        home = tmp_path / f"home{index}"
        write_settings(home, f"[watch]\ninclude = [{json.dumps(pattern)}]\n")
        code = main([], paths=app_paths(home=home))
        captured = capsys.readouterr()
        assert code == 2
        assert pattern in captured.err
        assert "absolute" in captured.err
        assert "wildcard" not in captured.err


def test_an_unusable_exclude_exits_two_naming_watch_exclude(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    include = tmp_path / "tv"
    write_settings(home, f'[watch]\ninclude = [{json.dumps(str(include))}]\nexclude = [""]\n')
    code = main([], paths=app_paths(home=home))
    captured = capsys.readouterr()
    assert code == 2
    assert "watch.exclude" in captured.err
    assert "Traceback" not in captured.err


def test_a_configured_include_resolves_and_exits_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    include = tmp_path / "tv"
    write_settings(home, f"[watch]\ninclude = [{json.dumps(str(include))}]\n")
    assert main([str(tmp_path / "movies")], paths=app_paths(home=home)) == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
