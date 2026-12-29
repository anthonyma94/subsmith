"""`subsmith-cli probe`: the container's streams and the skip verdict, with no job.

Probing reads the container through ffprobe and asks the skip rule what already exists
for each requested target, beside the video or inside it. It writes nothing: no job
directory, no `probe.json` and no audio are created, so a person can see what a video
holds and which requested targets already exist before any work starts. `run` does not
consult this verdict and always generates every requested target.
"""

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from subsmith.languages import LanguageProfile, ProfileError, Tag
from subsmith.languages.profiles import REGISTRY, LanguageRegistry
from subsmith.paths import AppPaths
from subsmith.pipeline.ingest import IngestError, Runner, probe_media
from subsmith.pipeline.skip import Decision, decide
from subsmith.pipeline.types import Probe
from subsmith.settings import SettingsError, load_settings


class ProbeCommandError(Exception):
    """The command cannot probe the input or the settings it was given."""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="subsmith-cli probe",
        description="Print a video's streams and the skip verdict without running a job.",
    )
    parser.add_argument("video", type=Path, help="the video to probe")
    parser.add_argument(
        "--target",
        action="append",
        default=[],
        metavar="TAG",
        help="target language tag; repeat for several targets",
    )
    parser.add_argument("--json", action="store_true", help="print one JSON object")
    return parser


def _targets(
    options: argparse.Namespace, settings_tags: Sequence[Tag], registry: LanguageRegistry
) -> list[LanguageProfile]:
    tags = list(options.target) or [str(tag) for tag in settings_tags]
    profiles: list[LanguageProfile] = []
    for tag in tags:
        profile = registry.profile(tag)
        if not profile.prompt.target_rules.strip():
            raise ProfileError(
                f"{profile.tag} has no prompt.target_rules, so it cannot be the target"
            )
        profiles.append(profile)
    return profiles


def _report(probe: Probe, decision: Decision, targets: Sequence[LanguageProfile]) -> str:
    """The human form: the stream table, one line per target, then the verdict."""
    lines = [
        f"video: {decision.video}",
        f"container: {probe.container}",
        f"duration_ms: {probe.duration_ms}",
        f"audio_start_ms: {probe.audio_start_time_ms}",
    ]
    for stream in probe.streams:
        lines.append(
            f"stream {stream.index}: {stream.codec_type} {stream.codec_name}"
            f" language={stream.language or '-'}"
            f" ietf={stream.language_ietf or '-'}"
            f" title={stream.title or '-'}"
            f" usable={str(stream.usable).lower()}"
            f" forced={str(stream.forced).lower()}"
            f" commentary={str(stream.commentary).lower()}"
        )
    present = {str(item.target.tag): item for item in decision.existing}
    for target in targets:
        tag = str(target.tag)
        match = present.get(tag)
        if match is None:
            lines.append(f"target {tag}: missing")
        else:
            lines.append(f"target {tag}: present ({match.evidence.describe(target)})")
    lines.append(f"verdict: {'skip' if decision.skip else 'run'}")
    return "\n".join(lines)


def _document(
    probe: Probe, decision: Decision, targets: Sequence[LanguageProfile]
) -> dict[str, Any]:
    present = {str(item.target.tag) for item in decision.existing}
    return {
        "video": str(decision.video),
        "probe": probe.to_dict(),
        "targets": [
            {"tag": str(target.tag), "present": str(target.tag) in present} for target in targets
        ],
        "verdict": "skip" if decision.skip else "run",
    }


def main(
    argv: Sequence[str] | None = None,
    *,
    paths: AppPaths,
    environ: Mapping[str, str] | None = None,
    runner: Runner | None = None,
    registry: LanguageRegistry = REGISTRY,
) -> int:
    """Probe one video and print its inventory and skip verdict."""
    try:
        options = _parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    except SystemExit as exit_request:  # argparse already printed the usage problem
        return int(exit_request.code or 0)
    try:
        settings = load_settings(paths.settings, environ=environ)
        targets = _targets(options, settings.output.target_languages, registry)
        video = options.video
        if not video.is_file():
            raise ProbeCommandError(f"input file not found: {video}")
        probe = probe_media(video, runner)
        if not probe.has_audio:
            raise ProbeCommandError(f"{video} has no audio stream; there is nothing to transcribe")
        decision = decide(video, targets, probe=probe)
    except (ProbeCommandError, SettingsError, ProfileError, IngestError) as error:
        print(f"subsmith-cli: {error}", file=sys.stderr)
        return 1 if isinstance(error, (ProbeCommandError, IngestError)) else 2
    if options.json:
        print(json.dumps(_document(probe, decision, targets), ensure_ascii=False))
    else:
        print(_report(probe, decision, targets))
    return 0


__all__ = ["ProbeCommandError", "main"]
