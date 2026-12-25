"""`subsmith-cli completion <shell>`: completion scripts built from the CLI's own parsers.

Each script is self-contained, so opening a completion never runs subsmith-cli. The
verb list comes from the CLI's command table and every verb's flags, subcommands and path
arguments come from the argparse parser that verb parses its own command line with, so a
verb or a flag added there appears in the completion without a second list to maintain.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from subsmith.cli.commands import COMMANDS, GLOBAL_OPTIONS, command_parser

SHELLS = ("bash", "zsh", "fish")


@dataclass(frozen=True, slots=True)
class OptionSpec:
    """One option string, and how its value is read."""

    name: str
    takes_value: bool
    path: bool
    summary: str = ""


@dataclass(frozen=True, slots=True)
class PositionalSpec:
    """One positional argument; a Path type means the shell completes file paths."""

    name: str
    path: bool
    choices: tuple[str, ...]
    summary: str = ""


@dataclass(frozen=True, slots=True)
class SubcommandSpec:
    """One subcommand of a verb such as `settings` or `models`."""

    name: str
    summary: str
    parser: ParserSpec


@dataclass(frozen=True, slots=True)
class ParserSpec:
    """The flags, positionals and subcommands of one argparse parser."""

    options: tuple[OptionSpec, ...]
    positionals: tuple[PositionalSpec, ...]
    subcommands: tuple[SubcommandSpec, ...]

    @property
    def option_names(self) -> tuple[str, ...]:
        return tuple(option.name for option in self.options)

    @property
    def path_options(self) -> tuple[str, ...]:
        return tuple(option.name for option in self.options if option.path)

    @property
    def value_options(self) -> tuple[str, ...]:
        return tuple(option.name for option in self.options if option.takes_value)

    @property
    def subcommand_names(self) -> tuple[str, ...]:
        return tuple(subcommand.name for subcommand in self.subcommands)

    @property
    def takes_files(self) -> bool:
        return any(positional.path for positional in self.positionals)

    @property
    def choice_values(self) -> tuple[str, ...]:
        for positional in self.positionals:
            if positional.choices:
                return positional.choices
        return ()


@dataclass(frozen=True, slots=True)
class VerbSpec:
    """One top-level verb: its name, its one-line summary and its parser."""

    name: str
    summary: str
    parser: ParserSpec


def _help_text(help_value: str | None) -> str:
    if help_value is None or help_value == argparse.SUPPRESS:
        return ""
    return str(help_value)


def parser_spec(parser: argparse.ArgumentParser) -> ParserSpec:
    """Read one argparse parser into the option, positional and subcommand inventory."""
    options: list[OptionSpec] = []
    positionals: list[PositionalSpec] = []
    subcommands: list[SubcommandSpec] = []
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            summaries = {choice.dest: _help_text(choice.help) for choice in action._choices_actions}
            for name, subparser in (action.choices or {}).items():
                subcommands.append(
                    SubcommandSpec(name, summaries.get(name, ""), parser_spec(subparser))
                )
            continue
        if action.help == argparse.SUPPRESS:
            continue
        summary = _help_text(action.help)
        if action.option_strings:
            takes_value = action.nargs != 0
            for option in action.option_strings:
                options.append(OptionSpec(option, takes_value, action.type is Path, summary))
            continue
        choices = tuple(str(choice) for choice in action.choices) if action.choices else ()
        positionals.append(PositionalSpec(action.dest, action.type is Path, choices, summary))
    return ParserSpec(tuple(options), tuple(positionals), tuple(subcommands))


def verb_specs() -> tuple[VerbSpec, ...]:
    """Every verb in the command table, with its parser read from the verb's own module."""
    specs: list[VerbSpec] = []
    for command in COMMANDS:
        specs.append(VerbSpec(command.name, command.summary, parser_spec(command_parser(command))))
    return tuple(specs)


def _combined_option_names(parent: ParserSpec, child: ParserSpec | None) -> tuple[str, ...]:
    names = list(parent.option_names)
    if child is not None:
        names.extend(name for name in child.option_names if name not in names)
    return tuple(names)


def _combined_path_options(parent: ParserSpec, child: ParserSpec | None) -> tuple[str, ...]:
    names = list(parent.path_options)
    if child is not None:
        names.extend(name for name in child.path_options if name not in names)
    return tuple(names)


def _combined_value_options(parent: ParserSpec, child: ParserSpec | None) -> tuple[str, ...]:
    names = list(parent.value_options)
    if child is not None:
        names.extend(name for name in child.value_options if name not in names)
    return tuple(names)


# --- bash -------------------------------------------------------------------------------


def bash_script(verbs: Sequence[VerbSpec]) -> str:
    """A self-contained bash completion function for subsmith-cli."""
    verb_words = " ".join(verb.name for verb in verbs)
    subcommand_verbs = "|".join(verb.name for verb in verbs if verb.parser.subcommands)
    global_scan: list[str] = []
    for option in GLOBAL_OPTIONS:
        if option.takes_value and option.takes_path:
            global_scan.append(
                f"            {option.flag})\n"
                '                if [ "$index" -eq "$((COMP_CWORD - 1))" ]; then\n'
                '                    COMPREPLY=( $(compgen -f -- "$cur") )\n'
                "                    return 0\n"
                "                fi\n"
                "                index=$((index + 2))\n"
                "                continue\n"
                "                ;;\n"
                f"            {option.flag}=*)\n"
                "                index=$((index + 1))\n"
                "                continue\n"
                "                ;;"
            )
        elif option.takes_value:
            global_scan.append(
                f"            {option.flag})\n"
                "                index=$((index + 2))\n"
                "                continue\n"
                "                ;;\n"
                f"            {option.flag}=*)\n"
                "                index=$((index + 1))\n"
                "                continue\n"
                "                ;;"
            )
    no_value_flags = "|".join(option.flag for option in GLOBAL_OPTIONS if not option.takes_value)
    if no_value_flags:
        global_scan.append(
            f"            {no_value_flags})\n"
            "                index=$((index + 1))\n"
            "                continue\n"
            "                ;;"
        )
    global_words = " ".join(option.flag for option in GLOBAL_OPTIONS)
    lines = [
        "# bash completion for subsmith-cli",
        "# generated by: subsmith-cli completion bash",
        "",
        f'subsmith_cli_verbs="{verb_words}"',
        "",
        "_subsmith_cli_context() {",
        '    verb="$1"',
        '    sub="$2"',
        '    options=""',
        '    subcommands=""',
        '    path_options=""',
        '    value_options=""',
        "    positional_files=0",
        '    positional_choices=""',
        '    case "$verb" in',
    ]
    for verb in verbs:
        parser = verb.parser
        lines.append(f"        {verb.name})")
        if parser.subcommands:
            lines.append('            subcommands="' + " ".join(parser.subcommand_names) + '"')
            lines.append('            case "$sub" in')
            lines.append('                "") options="' + " ".join(parser.option_names) + '" ;;')
            for subcommand in parser.subcommands:
                options = _combined_option_names(parser, subcommand.parser)
                paths = _combined_path_options(parser, subcommand.parser)
                values = _combined_value_options(parser, subcommand.parser)
                lines.append(f"                {subcommand.name})")
                lines.append('                    options="' + " ".join(options) + '"')
                lines.append('                    path_options="' + " ".join(paths) + '"')
                lines.append('                    value_options="' + " ".join(values) + '"')
                lines.append("                    ;;")
            lines.append("                *)")
            lines.append('                    options="' + " ".join(parser.option_names) + '"')
            lines.append("                    ;;")
            lines.append("            esac")
        else:
            lines.append('            options="' + " ".join(parser.option_names) + '"')
            lines.append('            path_options="' + " ".join(parser.path_options) + '"')
            lines.append('            value_options="' + " ".join(parser.value_options) + '"')
            if parser.takes_files:
                lines.append("            positional_files=1")
            if parser.choice_values:
                lines.append(
                    '            positional_choices="' + " ".join(parser.choice_values) + '"'
                )
        lines.append("            ;;")
    lines += [
        "        *)",
        "            ;;",
        "    esac",
        "}",
        "",
        "_subsmith_cli_completion() {",
        "    local cur prev word flag index verb verb_index sub",
        "    local options subcommands path_options value_options positional_files",
        "    local positional_choices",
        "    COMPREPLY=()",
        '    cur="${COMP_WORDS[COMP_CWORD]}"',
        '    prev=""',
        '    if [ "$COMP_CWORD" -gt 0 ]; then',
        '        prev="${COMP_WORDS[$((COMP_CWORD - 1))]}"',
        "    fi",
        "",
        '    if [ "$prev" = "--home" ]; then',
        '        COMPREPLY=( $(compgen -f -- "$cur") )',
        "        return 0",
        "    fi",
        '    case "$cur" in',
        "        --home=*)",
        '            COMPREPLY=( $(compgen -P "--home=" -f -- "${cur#*=}") )',
        "            return 0",
        "            ;;",
        "    esac",
        "",
        '    verb=""',
        "    verb_index=0",
        "    index=1",
        '    while [ "$index" -lt "$COMP_CWORD" ]; do',
        '        word="${COMP_WORDS[$index]}"',
        '        case "$word" in',
        *global_scan,
        "            -*)",
        "                index=$((index + 1))",
        "                continue",
        "                ;;",
        "            *)",
        '                verb="$word"',
        "                verb_index=$index",
        "                break",
        "                ;;",
        "        esac",
        "    done",
        "",
        '    if [ -z "$verb" ]; then',
        '        COMPREPLY=( $(compgen -W "$subsmith_cli_verbs ' + global_words + '" -- "$cur") )',
        "        return 0",
        "    fi",
        "",
        '    sub=""',
        "    index=$((verb_index + 1))",
        '    while [ "$index" -lt "$COMP_CWORD" ]; do',
        '        word="${COMP_WORDS[$index]}"',
        '        case "$word" in',
        "            -*)",
        "                index=$((index + 1))",
        "                continue",
        "                ;;",
        "            *)",
        '                case "$verb" in',
        f"                    {subcommand_verbs})",
        '                        sub="$word"',
        "                        ;;",
        "                esac",
        "                break",
        "                ;;",
        "        esac",
        "    done",
        "",
        '    _subsmith_cli_context "$verb" "$sub"',
        "",
        '    case "$cur" in',
        "        --*=*)",
        '            flag="${cur%%=*}"',
        "            for word in $path_options; do",
        '                if [ "$flag" = "$word" ]; then',
        '                    COMPREPLY=( $(compgen -P "$flag=" -f -- "${cur#*=}") )',
        "                    return 0",
        "                fi",
        "            done",
        "            ;;",
        "    esac",
        "",
        "    for word in $path_options; do",
        '        if [ "$prev" = "$word" ]; then',
        '            COMPREPLY=( $(compgen -f -- "$cur") )',
        "            return 0",
        "        fi",
        "    done",
        "    for word in $value_options; do",
        '        if [ "$prev" = "$word" ]; then',
        "            return 0",
        "        fi",
        "    done",
        "",
        '    if [ "${cur#-}" != "$cur" ]; then',
        '        COMPREPLY=( $(compgen -W "$options" -- "$cur") )',
        "        return 0",
        "    fi",
        '    if [ -n "$subcommands" ] && [ -z "$sub" ]; then',
        '        COMPREPLY=( $(compgen -W "$subcommands" -- "$cur") )',
        "        return 0",
        "    fi",
        '    if [ -n "$positional_choices" ]; then',
        '        COMPREPLY=( $(compgen -W "$positional_choices" -- "$cur") )',
        "        return 0",
        "    fi",
        '    if [ "$positional_files" = "1" ]; then',
        '        COMPREPLY=( $(compgen -f -- "$cur") )',
        "        return 0",
        "    fi",
        "    return 0",
        "}",
        "",
        "complete -F _subsmith_cli_completion subsmith-cli",
        "",
    ]
    return "\n".join(lines)


# --- zsh --------------------------------------------------------------------------------


def zsh_script(verbs: Sequence[VerbSpec]) -> str:
    """A self-contained zsh completion function for subsmith-cli."""
    verb_words = " ".join(verb.name for verb in verbs)
    subcommand_verbs = "|".join(verb.name for verb in verbs if verb.parser.subcommands)
    global_scan: list[str] = []
    for global_option in GLOBAL_OPTIONS:
        if global_option.takes_value:
            global_scan.append(
                f"            ({global_option.flag})\n"
                "                index=$((index + 2))\n"
                "                continue\n"
                "                ;;\n"
                f"            ({global_option.flag}=*)\n"
                "                index=$((index + 1))\n"
                "                continue\n"
                "                ;;"
            )
    no_value_flags = "|".join(
        global_option.flag for global_option in GLOBAL_OPTIONS if not global_option.takes_value
    )
    if no_value_flags:
        global_scan.append(
            f"            ({no_value_flags})\n"
            "                index=$((index + 1))\n"
            "                continue\n"
            "                ;;"
        )
    global_words = " ".join(option.flag for option in GLOBAL_OPTIONS)
    lines = [
        "#compdef subsmith-cli",
        "# zsh completion for subsmith-cli",
        "# generated by: subsmith-cli completion zsh",
        "",
        "_subsmith_cli_context() {",
        '    local verb="$1"',
        '    local sub="$2"',
        "    options=()",
        "    subcommands=()",
        "    path_options=()",
        "    value_options=()",
        "    positional_files=0",
        "    positional_choices=()",
        '    case "$verb" in',
    ]
    for verb in verbs:
        parser = verb.parser
        lines.append(f"        ({verb.name})")
        if parser.subcommands:
            lines.append("            subcommands=(" + " ".join(parser.subcommand_names) + ")")
            lines.append('            case "$sub" in')
            lines.append('                ("") options=(' + " ".join(parser.option_names) + ") ;;")
            for subcommand in parser.subcommands:
                options = _combined_option_names(parser, subcommand.parser)
                paths = _combined_path_options(parser, subcommand.parser)
                values = _combined_value_options(parser, subcommand.parser)
                lines.append(f"                ({subcommand.name})")
                lines.append("                    options=(" + " ".join(options) + ")")
                lines.append("                    path_options=(" + " ".join(paths) + ")")
                lines.append("                    value_options=(" + " ".join(values) + ")")
                lines.append("                    ;;")
            lines.append("                (*)")
            lines.append("                    options=(" + " ".join(parser.option_names) + ")")
            lines.append("                    ;;")
            lines.append("            esac")
        else:
            lines.append("            options=(" + " ".join(parser.option_names) + ")")
            lines.append("            path_options=(" + " ".join(parser.path_options) + ")")
            lines.append("            value_options=(" + " ".join(parser.value_options) + ")")
            if parser.takes_files:
                lines.append("            positional_files=1")
            if parser.choice_values:
                lines.append(
                    "            positional_choices=(" + " ".join(parser.choice_values) + ")"
                )
        lines.append("            ;;")
    lines += [
        "        (*)",
        "            ;;",
        "    esac",
        "}",
        "",
        "_subsmith_cli_complete() {",
        "    local cur prev word flag index verb sub",
        "    local -a options subcommands path_options value_options positional_choices",
        "    local -a verbs global_options",
        "    local positional_files",
        f"    verbs=({verb_words})",
        f"    global_options=({global_words})",
        '    cur="${words[CURRENT]}"',
        '    prev=""',
        "    if (( CURRENT > 1 )); then",
        '        prev="${words[CURRENT-1]}"',
        "    fi",
        "",
        '    if [[ "$prev" == "--home" ]]; then',
        "        _files",
        "        return",
        "    fi",
        '    if [[ "$cur" == --home=* ]]; then',
        "        compset -P '*='",
        "        _files",
        "        return",
        "    fi",
        "",
        '    verb=""',
        "    verb_index=0",
        "    index=2",
        "    while (( index < CURRENT )); do",
        '        word="${words[index]}"',
        '        case "$word" in',
        *global_scan,
        "            (-*)",
        "                index=$((index + 1))",
        "                continue",
        "                ;;",
        "            (*)",
        '                verb="$word"',
        "                verb_index=$index",
        "                break",
        "                ;;",
        "        esac",
        "    done",
        "",
        '    if [[ -z "$verb" ]]; then',
        '        compadd -- "${global_options[@]}" "${verbs[@]}"',
        "        return",
        "    fi",
        "",
        '    sub=""',
        "    index=$((verb_index + 1))",
        "    while (( index < CURRENT )); do",
        '        word="${words[index]}"',
        '        case "$word" in',
        "            (-*)",
        "                index=$((index + 1))",
        "                continue",
        "                ;;",
        "            (*)",
        '                case "$verb" in',
        f"                    {subcommand_verbs})",
        '                        sub="$word"',
        "                        ;;",
        "                esac",
        "                break",
        "                ;;",
        "        esac",
        "    done",
        "",
        '    _subsmith_cli_context "$verb" "$sub"',
        "",
        '    if [[ "$cur" == --*=* ]]; then',
        '        flag="${cur%%=*}"',
        "        if (( ${path_options[(Ie)$flag]} )); then",
        "            compset -P '*='",
        "            _files",
        "            return",
        "        fi",
        "    fi",
        "    if (( ${path_options[(Ie)$prev]} )); then",
        "        _files",
        "        return",
        "    fi",
        "    if (( ${value_options[(Ie)$prev]} )); then",
        "        return",
        "    fi",
        "",
        '    if [[ "$cur" == -* ]]; then',
        '        compadd -- "${options[@]}"',
        "        return",
        "    fi",
        '    if (( ${#subcommands} > 0 )) && [[ -z "$sub" ]]; then',
        '        compadd -- "${subcommands[@]}"',
        "        return",
        "    fi",
        "    if (( ${#positional_choices} > 0 )); then",
        '        compadd -- "${positional_choices[@]}"',
        "        return",
        "    fi",
        '    if [[ "$positional_files" == "1" ]]; then',
        "        _files",
        "        return",
        "    fi",
        "    return",
        "}",
        "",
        'if [ "$funcstack[1]" = "_subsmith-cli" ]; then',
        '    _subsmith_cli_complete "$@"',
        "else",
        "    compdef _subsmith_cli_complete subsmith-cli",
        "fi",
        "",
    ]
    return "\n".join(lines)


# --- fish -------------------------------------------------------------------------------


def _fish_string(text: str) -> str:
    """One fish double-quoted argument with its escapes in place."""
    escaped = text.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$")
    return f'"{escaped}"'


def _fish_condition(verb: str, sub: str | None) -> str:
    """The verb's own rules, or one subcommand's rules, apply while that word is the verb."""
    condition = f"__subs_cli_verb_is {verb}"
    if sub is not None:
        condition += f"; and __subs_cli_sub_is {sub}"
    return condition


def _fish_parent_condition(verb: str) -> str:
    """A parent option or subcommand name of a verb with subcommands, before one is typed."""
    return f"__subs_cli_verb_is {verb}; and __subs_cli_no_sub"


def _fish_line(condition: str, flag_text: str, summary: str) -> str:
    parts = ["complete -c subsmith-cli", f"-n '{condition}'", flag_text]
    if summary:
        parts.append(f"-d {_fish_string(summary)}")
    return " ".join(parts)


def _fish_option_line(condition: str, option: OptionSpec) -> str:
    flag_text = f"-l {option.name[2:]}" if option.name.startswith("--") else f"-s {option.name[1:]}"
    if option.takes_value:
        flag_text += " -r"
    if option.path:
        flag_text += " -F"
    return _fish_line(condition, flag_text, option.summary)


def fish_script(verbs: Sequence[VerbSpec]) -> str:
    """Self-contained fish completions for subsmith-cli."""
    lines = [
        "# fish completion for subsmith-cli",
        "# generated by: subsmith-cli completion fish",
        "",
        "function __subs_cli_verb",
        "    set -l tokens (commandline -opc)",
        "    if test (count $tokens) -gt 0",
        "        set -e tokens[1]",
        "    end",
        "    set -l skip 0",
        "    for token in $tokens",
        "        if test $skip -eq 1",
        "            set skip 0",
        "            continue",
        "        end",
        "        switch $token",
        "            case --home",
        "                set skip 1",
        "            case '--home=*' --verbose --version",
        "                continue",
        "            case '-*'",
        "                continue",
        "            case '*'",
        "                echo $token",
        "                return",
        "        end",
        "    end",
        "end",
        "",
        "function __subs_cli_sub",
        "    set -l tokens (commandline -opc)",
        "    if test (count $tokens) -gt 0",
        "        set -e tokens[1]",
        "    end",
        "    set -l skip 0",
        "    set -l seen_verb 0",
        "    for token in $tokens",
        "        if test $skip -eq 1",
        "            set skip 0",
        "            continue",
        "        end",
        "        switch $token",
        "            case --home",
        "                set skip 1",
        "            case '-*'",
        "                continue",
        "            case '*'",
        "                if test $seen_verb -eq 0",
        "                    set seen_verb 1",
        "                else",
        "                    echo $token",
        "                    return",
        "                end",
        "        end",
        "    end",
        "end",
        "",
        "function __subs_cli_no_verb",
        "    set -l verb (__subs_cli_verb)",
        "    test (count $verb) -eq 0",
        "end",
        "",
        "function __subs_cli_verb_is",
        "    set -l verb (__subs_cli_verb)",
        '    test (count $verb) -gt 0; and test "$verb[1]" = "$argv[1]"',
        "end",
        "",
        "function __subs_cli_no_sub",
        "    set -l sub (__subs_cli_sub)",
        "    test (count $sub) -eq 0",
        "end",
        "",
        "function __subs_cli_sub_is",
        "    set -l sub (__subs_cli_sub)",
        '    test (count $sub) -gt 0; and test "$sub[1]" = "$argv[1]"',
        "end",
        "",
        "complete -c subsmith-cli -f",
        "",
        "# verbs and global options before the verb",
    ]
    for verb in verbs:
        lines.append(
            f"complete -c subsmith-cli -n '__subs_cli_no_verb' "
            f"-a {verb.name} -d {_fish_string(verb.summary)}"
        )
    for global_option in GLOBAL_OPTIONS:
        flag_text = (
            f"-l {global_option.flag[2:]}"
            if global_option.flag.startswith("--")
            else f"-s {global_option.flag[1:]}"
        )
        if global_option.takes_value:
            flag_text += " -r"
        if global_option.takes_path:
            flag_text += " -F"
        lines.append(_fish_line("__subs_cli_no_verb", flag_text, global_option.summary))
    lines.append("")
    for verb in verbs:
        parser = verb.parser
        condition = _fish_condition(verb.name, None) if not parser.subcommands else None
        lines.append(f"# {verb.name}")
        if parser.subcommands:
            parent_condition = _fish_parent_condition(verb.name)
            for option in parser.options:
                lines.append(_fish_option_line(parent_condition, option))
            for subcommand in parser.subcommands:
                sub_condition = _fish_condition(verb.name, subcommand.name)
                lines.append(
                    f"complete -c subsmith-cli "
                    f"-n '{parent_condition}' "
                    f"-a {subcommand.name} "
                    f"-d {_fish_string(subcommand.summary)}"
                )
                for option in subcommand.parser.options:
                    lines.append(_fish_option_line(sub_condition, option))
                for positional in subcommand.parser.positionals:
                    if positional.path:
                        lines.append(
                            f"complete -c subsmith-cli -n '{sub_condition}' -F "
                            f"-d {_fish_string(positional.summary or positional.name)}"
                        )
                    elif positional.choices:
                        lines.append(
                            f"complete -c subsmith-cli -n '{sub_condition}' "
                            f"-a {_fish_string(' '.join(positional.choices))} "
                            f"-d {_fish_string(positional.summary or positional.name)}"
                        )
        else:
            assert condition is not None
            for option in parser.options:
                lines.append(_fish_option_line(condition, option))
            for positional in parser.positionals:
                if positional.path:
                    lines.append(
                        f"complete -c subsmith-cli -n '{condition}' -F "
                        f"-d {_fish_string(positional.summary or positional.name)}"
                    )
                elif positional.choices:
                    lines.append(
                        f"complete -c subsmith-cli -n '{condition}' "
                        f"-a {_fish_string(' '.join(positional.choices))} "
                        f"-d {_fish_string(positional.summary or positional.name)}"
                    )
        lines.append("")
    return "\n".join(lines) + "\n"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="subsmith-cli completion",
        description="Print a shell completion script for subsmith-cli.",
    )
    parser.add_argument(
        "shell",
        choices=SHELLS,
        help="the shell to print a completion script for: bash, zsh or fish",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Print the completion script for one shell; an unknown shell exits 2 naming shells."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        options = _parser().parse_args(arguments)
    except SystemExit as exit_request:
        return int(exit_request.code or 0)
    renderers = {"bash": bash_script, "zsh": zsh_script, "fish": fish_script}
    sys.stdout.write(renderers[options.shell](verb_specs()))
    return 0


__all__ = [
    "SHELLS",
    "bash_script",
    "fish_script",
    "main",
    "parser_spec",
    "verb_specs",
    "zsh_script",
]


if __name__ == "__main__":  # pragma: no cover - the console script is the entry point
    raise SystemExit(main())
