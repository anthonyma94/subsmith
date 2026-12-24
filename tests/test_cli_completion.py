"""Shell tab completion for `subsmith-cli`.

The completion scripts are generated from the CLI's command table and each verb's own
argparse parser. These tests compare every emitted script with those definitions in both
directions, assert the reviewed flags and path options are completed, and launch a real
shell when one is installed to check the script parses and answers a completion.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from subsmith.cli import main
from subsmith.cli.commands import COMMANDS, GLOBAL_OPTIONS, command_parser
from subsmith.cli.completion import (
    SHELLS,
    bash_script,
    fish_script,
    verb_specs,
    zsh_script,
)

REVIEWED_VERBS = {
    "run",
    "watch",
    "settings",
    "models",
    "languages",
    "probe",
    "inspect",
    "status",
    "completion",
}
REVIEWED_SUBCOMMANDS = {"init", "check", "show", "dir", "status", "install"}
REVIEWED_PATH_FLAGS = {"--job", "--job-dir", "--home", "--models-dir", "--lock", "--source"}
GLOBAL_FLAGS = {option.flag for option in GLOBAL_OPTIONS}
GLOBAL_PATH_FLAGS = {option.flag for option in GLOBAL_OPTIONS if option.takes_path}


def invoke(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(arguments)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _walk_parser(parser: argparse.ArgumentParser) -> tuple[set[str], set[str], set[str]]:
    """Options, subcommands and path options one parser tree defines."""
    options: set[str] = set()
    subcommands: set[str] = set()
    paths: set[str] = set()
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, subparser in (action.choices or {}).items():
                subcommands.add(name)
                sub_options, sub_commands, sub_paths = _walk_parser(subparser)
                options |= sub_options
                subcommands |= sub_commands
                paths |= sub_paths
            continue
        for option in action.option_strings:
            options.add(option)
        if action.option_strings and action.type is Path:
            paths.update(action.option_strings)
    return options, subcommands, paths


def cli_definitions() -> tuple[set[str], set[str], set[str], set[str]]:
    """Verbs, subcommands, options and path options from the CLI's own parser definitions."""
    verbs = {command.name for command in COMMANDS}
    options = set(GLOBAL_FLAGS)
    subcommands: set[str] = set()
    paths = set(GLOBAL_PATH_FLAGS)
    for command in COMMANDS:
        command_options, command_subcommands, command_paths = _walk_parser(command_parser(command))
        options |= command_options
        subcommands |= command_subcommands
        paths |= command_paths
    return verbs, subcommands, options, paths


def _bash_assignments(script: str, name: str) -> list[list[str]]:
    return [match.split() for match in re.findall(rf'{name}="([^"]*)"', script)]


def bash_inventory(script: str) -> tuple[set[str], set[str], set[str], set[str]]:
    verbs_match = re.search(r'subsmith_cli_verbs="([^"]*)"', script)
    assert verbs_match is not None
    verbs = set(verbs_match.group(1).split())
    global_match = re.search(r'compgen -W "\$subsmith_cli_verbs ([^"]*)"', script)
    assert global_match is not None
    options = set(global_match.group(1).split())
    for name in ("options", "path_options", "value_options"):
        for words in _bash_assignments(script, name):
            options.update(words)
    subcommands: set[str] = set()
    for words in _bash_assignments(script, "subcommands"):
        subcommands.update(words)
    assert 'if [ "$prev" = "--home" ]; then' in script
    paths = set(GLOBAL_PATH_FLAGS) if "--home" in GLOBAL_PATH_FLAGS else set()
    for words in _bash_assignments(script, "path_options"):
        paths.update(words)
    return verbs, subcommands, options, paths


def _zsh_arrays(script: str, name: str) -> list[list[str]]:
    return [match.split() for match in re.findall(rf"{name}=\(([^)]*)\)", script)]


def zsh_inventory(script: str) -> tuple[set[str], set[str], set[str], set[str]]:
    verbs: set[str] = set()
    for words in _zsh_arrays(script, "verbs"):
        verbs.update(words)
    assert "local -a verbs global_options" in script
    options: set[str] = set()
    global_arrays = _zsh_arrays(script, "global_options")
    assert len(global_arrays) == 1
    options.update(global_arrays[0])
    for name in ("options", "path_options", "value_options"):
        for words in _zsh_arrays(script, name):
            options.update(words)
    subcommands: set[str] = set()
    for words in _zsh_arrays(script, "subcommands"):
        subcommands.update(words)
    assert 'if [[ "$prev" == "--home" ]]; then' in script
    paths = set(GLOBAL_PATH_FLAGS) if "--home" in GLOBAL_PATH_FLAGS else set()
    for words in _zsh_arrays(script, "path_options"):
        paths.update(words)
    return verbs, subcommands, options, paths


def fish_inventory(script: str) -> tuple[set[str], set[str], set[str], set[str]]:
    verbs: set[str] = set()
    subcommands: set[str] = set()
    options: set[str] = set()
    paths: set[str] = set()
    for line in script.splitlines():
        if not line.startswith("complete -c subsmith-cli"):
            continue
        condition_match = re.search(r"-n '([^']*)'", line)
        condition = condition_match.group(1) if condition_match else ""
        long_match = re.search(r" -l ([A-Za-z0-9-]+)", line)
        short_match = re.search(r" -s ([A-Za-z0-9])", line)
        if long_match is not None:
            option = "--" + long_match.group(1)
            options.add(option)
            if " -r" in line and " -F" in line:
                paths.add(option)
            continue
        if short_match is not None:
            options.add("-" + short_match.group(1))
            continue
        argument_match = re.search(r" -a ([A-Za-z][A-Za-z0-9-]*)", line)
        if argument_match is None:
            continue
        if condition == "__subs_cli_no_verb":
            verbs.add(argument_match.group(1))
        elif "__subs_cli_no_sub" in condition:
            subcommands.add(argument_match.group(1))
    return verbs, subcommands, options, paths


INVENTORIES = {
    "bash": bash_inventory,
    "zsh": zsh_inventory,
    "fish": fish_inventory,
}


@pytest.mark.parametrize("shell", SHELLS)
def test_each_shell_prints_a_script_naming_every_verb_flag_and_subcommand(
    shell: str, capsys: pytest.CaptureFixture[str]
) -> None:
    verbs, subcommands, options, _ = cli_definitions()

    code, out, err = invoke(["completion", shell], capsys)

    assert code == 0, err
    assert err == ""
    assert verbs == REVIEWED_VERBS
    assert subcommands == REVIEWED_SUBCOMMANDS
    script_verbs, script_subcommands, script_options, _ = INVENTORIES[shell](out)
    assert script_verbs == verbs
    assert script_subcommands == subcommands
    assert script_options == options


@pytest.mark.parametrize("shell", SHELLS)
def test_each_shell_script_completes_files_for_path_options_and_positionals(
    shell: str, capsys: pytest.CaptureFixture[str]
) -> None:
    _, _, _, paths = cli_definitions()
    assert paths >= REVIEWED_PATH_FLAGS
    file_positionals = sum(
        1 for spec in verb_specs() if any(positional.path for positional in spec.parser.positionals)
    )

    code, out, err = invoke(["completion", shell], capsys)

    assert code == 0, err
    assert file_positionals == 3
    _, _, _, script_paths = INVENTORIES[shell](out)
    assert script_paths == paths
    if shell == "fish":
        positional_lines = [
            line
            for line in out.splitlines()
            if line.startswith("complete -c subsmith-cli") and " -F" in line and " -r" not in line
        ]
        assert len(positional_lines) == file_positionals
    else:
        assert out.count("positional_files=1") == file_positionals


def test_completion_for_an_unknown_shell_exits_two_naming_the_supported_shells(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out, err = invoke(["completion", "tcsh"], capsys)

    assert code == 2
    assert out == ""
    for shell in SHELLS:
        assert shell in err


def test_completion_with_no_shell_named_exits_two(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = invoke(["completion"], capsys)

    assert code == 2
    assert out == ""
    assert "shell" in err


@pytest.mark.integration
def test_bash_completion_script_is_valid_and_answers_verbs_subcommands_and_options(
    tmp_path: Path,
) -> None:
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not installed")
    script = bash_script(verb_specs())
    path = tmp_path / "subsmith-cli.bash"
    path.write_text(script, encoding="utf-8")

    syntax = subprocess.run([bash, "-n", str(path)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr

    probe = tmp_path / "probe.sh"
    probe.write_text(
        f'source "{path}"\n'
        "COMP_WORDS=(subsmith-cli settings sh)\nCOMP_CWORD=2\n"
        "_subsmith_cli_completion\n"
        'printf "settings:%s\\n" "${COMPREPLY[*]}"\n'
        "COMP_WORDS=(subsmith-cli run --ov)\nCOMP_CWORD=2\n"
        "_subsmith_cli_completion\n"
        'printf "option:%s\\n" "${COMPREPLY[*]}"\n',
        encoding="utf-8",
    )
    completed = subprocess.run([bash, str(probe)], capture_output=True, text=True, check=False)

    assert completed.returncode == 0, completed.stderr
    assert "settings:show" in completed.stdout
    assert "option:--overwrite" in completed.stdout


@pytest.mark.integration
def test_fish_completion_script_is_valid_and_answers_verbs_and_subcommands(
    tmp_path: Path,
) -> None:
    fish = shutil.which("fish")
    if fish is None:
        pytest.skip("fish is not installed")
    script = fish_script(verb_specs())
    path = tmp_path / "subsmith-cli.fish"
    path.write_text(script, encoding="utf-8")

    syntax = subprocess.run([fish, "-n", str(path)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, syntax.stderr

    probe = tmp_path / "probe.fish"
    probe.write_text(
        f'source "{path}"\n'
        'echo "verb:" (complete -C "subsmith-cli ru")\n'
        'echo "sub:" (complete -C "subsmith-cli settings sh")\n'
        'echo "models:" (complete -C "subsmith-cli models in")\n',
        encoding="utf-8",
    )
    completed = subprocess.run([fish, str(probe)], capture_output=True, text=True, check=False)

    assert completed.returncode == 0, completed.stderr
    assert "verb: run\t" in completed.stdout
    assert "sub: show\t" in completed.stdout
    assert "models: install\t" in completed.stdout


@pytest.mark.integration
def test_zsh_completion_script_is_valid_when_zsh_is_installed(tmp_path: Path) -> None:
    zsh = shutil.which("zsh")
    if zsh is None:
        pytest.skip("zsh is not installed")
    script = zsh_script(verb_specs())
    path = tmp_path / "_subsmith-cli"
    path.write_text(script, encoding="utf-8")

    syntax = subprocess.run([zsh, "-n", str(path)], capture_output=True, text=True, check=False)

    assert syntax.returncode == 0, syntax.stderr
