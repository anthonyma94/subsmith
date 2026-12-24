"""The top-level help page: every verb, global flags, examples and exit codes.

`subsmith-cli --help`, `-h` and `help` print this page. `help <verb>` hands off to that
verb's own argparse parser, so a verb's help is written once, beside its flags, and cannot
drift from what the parser actually accepts.
"""

from __future__ import annotations

VERBS: tuple[str, ...] = (
    "run",
    "watch",
    "settings",
    "models",
    "languages",
    "probe",
    "inspect",
    "status",
    "help",
)

_HELP = """\
usage: subsmith-cli [global flags] <verb> [options]

verbs:
  run <video>...        transcribe and translate videos into subtitles
  watch [path]...       subtitle new videos under watch.include as they arrive
  settings <command>    write, check or show settings.toml (init, check, show)
  models <command>      install or inspect model weights (dir, status, install)
  languages [target]    list the runnable source-target pairs
  probe <video>         print a video's streams and the skip verdict, without a job
  inspect <job-dir>     check a job directory's artifacts and print its QA fields
  status                report whether every watched root reconciled recently
  help [verb]           print this page, or one verb's help

global flags (before the verb):
  --home <dir>          keep config, data and state under <dir>
  --verbose             debug detail: third-party logs and per-step timings
  --quiet               errors and final paths only
  --version             print the version and exit
  --help, -h            print this page and exit

examples:
  subsmith-cli run --source ko --target en /media/drama/episode.mkv
  subsmith-cli run --job job.json --overwrite
  subsmith-cli settings init
  subsmith-cli models install --lang ko
  subsmith-cli watch --once
  subsmith-cli probe /media/drama/episode.mkv --target en

exit codes:
  0    finished
  1    the pipeline refused the input (no audio, no speech, an existing file)
  2    bad usage, job description or settings
  4    the provider refused a request on content policy
  130  interrupted
"""


def help_text() -> str:
    """The top-level help page, ending in one newline."""
    return _HELP


def unknown_verb_message(verb: str | None = None) -> str:
    """The one line for an unknown or missing verb, naming every valid verb."""
    named = f"{verb!r}: " if verb else ""
    return f"subsmith-cli: {named}name a verb: {', '.join(VERBS[:-1])} or help"


__all__ = ["VERBS", "help_text", "unknown_verb_message"]
