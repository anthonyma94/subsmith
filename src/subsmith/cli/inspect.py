"""`subsmith-cli inspect`: each artifact of a job directory, and the fields of `qa.json`.

Inspection only reads files: it runs no stage, writes nothing and needs no model, so a
person can see where a job stopped and whether what it left behind still parses. Validity
means the artifact is read back through the same type or loader the pipeline uses, and a
missing required artifact is reported as missing rather than as an error.
"""

import argparse
import json
import sys
import wave
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from subsmith.onscreen.types import ONSCREEN_FILENAME, Card
from subsmith.pipeline.glossary import GLOSSARY_FILENAME, load_glossary
from subsmith.pipeline.ingest import AUDIO_FILENAME, PROBE_FILENAME
from subsmith.pipeline.output import CUES_FILENAME, QA_FILENAME, SEGMENTS_FILENAME
from subsmith.pipeline.run import JOB_FILENAME
from subsmith.pipeline.translate import TRANSLATED_FILENAME
from subsmith.pipeline.types import Cue, JobConfig, Probe, Segment


class ArtifactError(ValueError):
    """One artifact cannot be read as the shape its stage writes."""


@dataclass(frozen=True, slots=True)
class Check:
    """One artifact's verdict: present and parsable, absent, or refused with the reason."""

    name: str
    status: str
    detail: str = ""

    def line(self, prefix: str = "") -> str:
        text = f"{prefix}{self.name}: {self.status}"
        return f"{text} ({self.detail})" if self.detail else text

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "status": self.status, "detail": self.detail}


@dataclass(frozen=True, slots=True)
class TargetReport:
    """One working directory's artifacts: the job directory itself or a target subdirectory."""

    tag: str | None
    checks: tuple[Check, ...]
    qa: Mapping[str, Any] | None


@dataclass(frozen=True, slots=True)
class JobReport:
    """The whole job directory: shared artifacts and every target's working artifacts."""

    job_dir: Path
    artifacts: tuple[Check, ...]
    targets: tuple[TargetReport, ...]


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ArtifactError(str(error)) from error


def _object(payload: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise ArtifactError(f"{name} must hold a JSON object")
    return payload


def _validate_job(path: Path) -> str:
    payload = _object(_read_json(path), path.name)
    job = JobConfig.from_dict(payload)
    return f"{job.source_lang} -> {job.target_lang}"


def _validate_probe(path: Path) -> str:
    probe = Probe.from_dict(_object(_read_json(path), path.name))
    return f"{len(probe.streams)} streams"


def _validate_audio(path: Path) -> str:
    try:
        with wave.open(str(path), "rb") as stream:
            channels = stream.getnchannels()
            width = stream.getsampwidth()
            rate = stream.getframerate()
            frames = stream.getnframes()
    except (OSError, wave.Error, ValueError) as error:
        raise ArtifactError(str(error)) from error
    if (channels, width, rate) != (1, 2, 16000):
        raise ArtifactError(
            f"expected 1 channel, s16, 16000 Hz; got {channels} channels,"
            f" {width * 8}-bit, {rate} Hz"
        )
    return f"{channels}ch {rate}Hz {round(frames * 1000 / max(rate, 1))}ms"


def _validate_segments(path: Path) -> str:
    payload = _object(_read_json(path), path.name)
    raw = payload.get("segments")
    if not isinstance(raw, list):
        raise ArtifactError('segments.json needs a "segments" list')
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise ArtifactError(f"segments[{index}] must be an object")
        Segment.from_dict(item, f"segments[{index}]")
    return f"{len(raw)} segments"


def _validate_glossary(path: Path) -> str:
    try:
        glossary = load_glossary(path)
    except (OSError, ValueError) as error:
        raise ArtifactError(str(error)) from error
    return f"{len(glossary)} terms"


def _validate_translated(path: Path) -> str:
    payload = _object(_read_json(path), path.name)
    for key in ("source_lang", "target_lang"):
        if not isinstance(payload.get(key), str):
            raise ArtifactError(f"translated.json field {key!r} must be a string")
    translations = payload.get("translations")
    if not isinstance(translations, Mapping):
        raise ArtifactError('translated.json needs a "translations" object')
    for key, entry in translations.items():
        if not isinstance(key, str) or not key.isdigit():
            raise ArtifactError(f"translated.json key {key!r} is not a segment id")
        if not isinstance(entry, Mapping) or not isinstance(entry.get("text"), str):
            raise ArtifactError(f"translation {key} needs a string 'text'")
    chunks = payload.get("chunks")
    if not isinstance(chunks, list) or not all(isinstance(item, Mapping) for item in chunks):
        raise ArtifactError('translated.json needs a "chunks" list of objects')
    return f"{len(translations)} lines"


def _validate_cues(path: Path) -> str:
    payload = _object(_read_json(path), path.name)
    raw = payload.get("cues")
    if not isinstance(raw, list):
        raise ArtifactError('cues.json needs a "cues" list')
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping):
            raise ArtifactError(f"cues[{index}] must be an object")
        Cue.from_dict(item, f"cues[{index}]")
    adjustments = payload.get("adjustments", [])
    if not isinstance(adjustments, list):
        raise ArtifactError('cues.json "adjustments" must be a list')
    return f"{len(raw)} cues"


def _validate_qa(path: Path) -> str:
    payload = _object(_read_json(path), path.name)
    return f"{len(payload)} fields"


def _validate_onscreen(path: Path) -> str:
    payload = _read_json(path)
    if not isinstance(payload, list):
        raise ArtifactError("onscreen.json must hold a list of cards")
    for index, item in enumerate(payload):
        if not isinstance(item, Mapping):
            raise ArtifactError(f"card[{index}] must be an object")
        Card.from_dict(item, f"card[{index}]")
    return f"{len(payload)} cards"


JOB_VALIDATORS: tuple[tuple[str, Callable[[Path], str]], ...] = (
    (JOB_FILENAME, _validate_job),
    (PROBE_FILENAME, _validate_probe),
    (AUDIO_FILENAME, _validate_audio),
    (SEGMENTS_FILENAME, _validate_segments),
    (GLOSSARY_FILENAME, _validate_glossary),
)

WORK_VALIDATORS: tuple[tuple[str, Callable[[Path], str]], ...] = (
    (TRANSLATED_FILENAME, _validate_translated),
    (CUES_FILENAME, _validate_cues),
    (QA_FILENAME, _validate_qa),
)

WORK_NAMES: tuple[str, ...] = tuple(name for name, _ in WORK_VALIDATORS)


def _check(path: Path, validator: Callable[[Path], str]) -> Check:
    if not path.is_file():
        return Check(name=path.name, status="missing")
    try:
        detail = validator(path)
    except (OSError, ValueError) as error:
        return Check(name=path.name, status="invalid", detail=str(error))
    return Check(name=path.name, status="valid", detail=detail)


def _work_names(directory: Path) -> list[str]:
    """Work artifact names present in `directory`; an unreadable directory raises OSError.

    Listing the entries instead of testing each name with `Path.exists()` keeps a
    target subdirectory that cannot be listed from looking like one with no artifacts.
    """
    try:
        entries = {entry.name for entry in directory.iterdir()}
    except OSError as error:
        raise OSError(str(error)) from error
    return [name for name in WORK_NAMES if name in entries]


def _work_dirs(directory: Path) -> list[tuple[str | None, Path]]:
    """The working directories holding translated, cues and qa: root or one per target."""
    if _work_names(directory):
        return [(None, directory)]
    try:
        children = sorted(
            (child for child in directory.iterdir() if child.is_dir()),
            key=lambda path: path.name,
        )
    except OSError as error:
        raise OSError(str(error)) from error
    targets: list[tuple[str | None, Path]] = [
        (child.name, child) for child in children if _work_names(child)
    ]
    return targets or [(None, directory)]


def inspect_job(directory: Path) -> JobReport:
    """Read every artifact under `directory` and return its checks and QA fields."""
    artifacts = [_check(directory / name, validator) for name, validator in JOB_VALIDATORS]
    onscreen_path = directory / ONSCREEN_FILENAME
    if onscreen_path.is_file():
        artifacts.append(_check(onscreen_path, _validate_onscreen))
    targets: list[TargetReport] = []
    for tag, work_dir in _work_dirs(directory):
        checks = tuple(_check(work_dir / name, validator) for name, validator in WORK_VALIDATORS)
        qa: Mapping[str, Any] | None = None
        qa_path = work_dir / QA_FILENAME
        if qa_path.is_file():
            try:
                loaded = _read_json(qa_path)
            except ArtifactError:
                loaded = None
            if isinstance(loaded, Mapping):
                qa = loaded
        targets.append(TargetReport(tag=tag, checks=checks, qa=qa))
    return JobReport(job_dir=directory, artifacts=tuple(artifacts), targets=tuple(targets))


def render(report: JobReport) -> str:
    """The human form: every artifact's verdict, then each QA field of every target."""
    lines = [f"job directory: {report.job_dir}"]
    lines.extend(check.line() for check in report.artifacts)
    for target in report.targets:
        prefix = f"{target.tag}/" if target.tag is not None else ""
        if target.tag is not None:
            lines.append(f"target {target.tag}:")
        lines.extend(check.line(prefix) for check in target.checks)
        if target.qa is not None:
            for key, value in target.qa.items():
                shown = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
                lines.append(f"{prefix}qa.{key}: {shown}")
    return "\n".join(lines)


def document(report: JobReport) -> dict[str, Any]:
    """The JSON form: one object with every artifact's verdict and each target's QA map."""
    return {
        "job_dir": str(report.job_dir),
        "artifacts": [check.to_dict() for check in report.artifacts],
        "targets": [
            {
                "tag": target.tag,
                "artifacts": [check.to_dict() for check in target.checks],
                "qa": dict(target.qa) if target.qa is not None else None,
            }
            for target in report.targets
        ],
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="subsmith-cli inspect",
        description="Report each artifact of a job directory and the fields of qa.json.",
    )
    parser.add_argument("job_dir", type=Path, help="the job directory to inspect")
    parser.add_argument("--json", action="store_true", help="print one JSON object")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Inspect one job directory; an absent directory is exit 2, a bad artifact is a report."""
    try:
        options = _parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    except SystemExit as exit_request:  # argparse already printed the usage problem
        return int(exit_request.code or 0)
    directory = options.job_dir
    try:
        if not directory.is_dir():
            print(f"subsmith-cli: {directory} is not a directory", file=sys.stderr)
            return 2
        report = inspect_job(directory)
    except OSError as error:
        print(f"subsmith-cli: cannot inspect job directory {directory}: {error}", file=sys.stderr)
        return 2
    if options.json:
        print(json.dumps(document(report), ensure_ascii=False))
    else:
        print(render(report))
    return 0


__all__ = ["ArtifactError", "Check", "JobReport", "TargetReport", "inspect_job", "main"]
