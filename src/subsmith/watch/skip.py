"""The skip rule: does a requested target already exist, beside the video or inside it.

For each target, in cost order, the rule asks three questions before any job directory
exists: is there a sidecar beside the video, is the same name inside `Subs/` or
`Subtitles/`, and is there an embedded subtitle stream whose marker resolves to the
target. A target with any of them is not missing, so its job is not run; the remaining
targets are what the caller queues.

The vocabulary is the language resolver's (lane 11): the tag's language subtag, the
profile's declared aliases and its English name, matched on whole tokens. Nothing in this
module names a language, so the rule answers for a profile added tomorrow.

Evidence is part of the verdict, not a formatting detail. Every skip line carries the raw
value that was read and the tag it resolved to (`language="eng" -> en`), because a silent
skip is indistinguishable from a bug. `force` returns every target as missing while still
recording what the rule saw, which is what `--force` means: process the file anyway.

W13.13, W13.14, W13.15 and W13.18 in `lanes/watch.md` are the assertions behind this file.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from subsmith.languages.marker import QUALIFIERS, MarkerSource, MarkerVerdict, resolve_marker
from subsmith.languages.profile import LanguageProfile
from subsmith.pipeline.types import Probe, Stream

# The extensions a subtitle sidecar carries, and the folders beside a video that hold one.
SIDECAR_SUFFIXES = frozenset({".ass", ".srt"})
SIDECAR_FOLDERS = ("", "Subs", "Subtitles")


@dataclass(frozen=True, slots=True)
class Evidence:
    """What the rule read and where: a sidecar's name, or one field of one track."""

    kind: str
    """`sidecar` or `embedded`."""

    where: str
    """The sidecar's path, or `stream 3`."""

    field: str
    """`name` for a sidecar, or the track field that matched."""

    raw: str
    """The value as the file or the container wrote it."""

    def describe(self, target: LanguageProfile) -> str:
        """The evidence as a log fragment: what was read, and what it resolved to."""
        return f'{self.kind} {self.where}: {self.field}="{self.raw}" -> {target.tag}'


@dataclass(frozen=True, slots=True)
class Existing:
    """One target the rule found, and the evidence that satisfied it."""

    target: LanguageProfile
    evidence: Evidence


@dataclass(frozen=True, slots=True)
class Decision:
    """One video's verdict: the targets already present, and the ones still missing."""

    video: Path
    targets: tuple[LanguageProfile, ...]
    existing: tuple[Existing, ...] = ()
    near_misses: tuple[Existing, ...] = ()
    forced: bool = False

    @property
    def missing(self) -> tuple[LanguageProfile, ...]:
        """The targets a job still has to generate; `force` names every one of them."""
        if self.forced:
            return self.targets
        found = {str(match.target.tag) for match in self.existing}
        return tuple(target for target in self.targets if str(target.tag) not in found)

    @property
    def skip(self) -> bool:
        """Whether the file has nothing left to generate."""
        return not self.missing and bool(self.existing)

    def lines(self) -> tuple[str, ...]:
        """One `skip` line per target already present, unless `force` overrode the rule."""
        if self.forced:
            return ()
        return tuple(
            f"skip {self.video} {match.target.tag}: {match.evidence.describe(match.target)}"
            for match in self.existing
        )


def decide(
    video: str | Path,
    targets: Sequence[LanguageProfile],
    *,
    probe: Probe | None = None,
    force: bool = False,
) -> Decision:
    """Which of `targets` the file already carries, with the evidence for each.

    The probe is optional: the sidecar checks need only the directory, and a caller that
    has not probed the container yet gets a sidecar-only answer instead of a probe it did
    not ask for.
    """
    path = Path(video)
    found: list[Existing] = []
    near: list[Existing] = []
    for target in targets:
        verdict, evidence = _sidecar(path, target)
        if verdict is not MarkerVerdict.MATCH:
            track_verdict, track_evidence = _embedded(probe, target)
            if track_verdict is MarkerVerdict.MATCH or (
                track_verdict is MarkerVerdict.NEAR_MISS and verdict is not MarkerVerdict.NEAR_MISS
            ):
                verdict, evidence = track_verdict, track_evidence
        if evidence is None:
            continue
        record = Existing(target=target, evidence=evidence)
        if verdict is MarkerVerdict.MATCH:
            found.append(record)
        else:
            near.append(record)
    return Decision(
        video=path,
        targets=tuple(targets),
        existing=tuple(found),
        near_misses=tuple(near),
        forced=force,
    )


def _sidecar(video: Path, target: LanguageProfile) -> tuple[MarkerVerdict, Evidence | None]:
    """The first sidecar beside the video, in `Subs/` or in `Subtitles/` that names it.

    A folder the process cannot list is a miss, not a failure: the remaining folders and
    the embedded tracks still decide the file.
    """
    best: tuple[MarkerVerdict, Evidence | None] = (MarkerVerdict.NO_MATCH, None)
    for folder in SIDECAR_FOLDERS:
        directory = video.parent / folder if folder else video.parent
        if not directory.is_dir():
            continue
        try:
            candidates = sorted(directory.iterdir())
        except OSError:
            continue
        for candidate in candidates:
            marker = _marker_of(candidate, video.stem)
            if marker is None:
                continue
            verdict, evidence = _read(
                (("name", marker),),
                target,
                kind="sidecar",
                where=str(candidate),
                source=MarkerSource.SIDECAR,
            )
            if verdict is MarkerVerdict.MATCH:
                return verdict, evidence
            if verdict is MarkerVerdict.NEAR_MISS and best[0] is MarkerVerdict.NO_MATCH:
                best = (verdict, evidence)
    return best


def _marker_of(candidate: Path, stem: str) -> str | None:
    """The marker a sidecar spells between the video's stem and its extension.

    A name is accepted when it starts with the video's own stem, ends in a subtitle
    extension, and carries only qualifier tokens after the marker. The qualifier check is
    what keeps `Movie.2020.en.srt` from reading as English for `Movie.mkv`: the token
    before the marker belongs to a different title, not to this file.
    """
    suffix = candidate.suffix.lower()
    if suffix not in SIDECAR_SUFFIXES:
        return None
    prefix = f"{stem}."
    if not candidate.name.startswith(prefix):
        return None
    remainder = candidate.name[len(prefix) : len(candidate.name) - len(candidate.suffix)]
    marker, *qualifiers = remainder.split(".")
    if not marker:
        return None
    if any(token.lower() not in QUALIFIERS for token in qualifiers):
        return None
    return marker


def _embedded(
    probe: Probe | None, target: LanguageProfile
) -> tuple[MarkerVerdict, Evidence | None]:
    """The first subtitle stream in the probe whose marker names the target.

    Text and bitmap tracks both count: a viewer with a PGS track has subtitles even
    though this pipeline never reads its cues. A forced or commentary track is refused
    before any field is read, and the resolver refuses one whose title says the same,
    because either way it carries only part of the dialogue.
    """
    if probe is None:
        return MarkerVerdict.NO_MATCH, None
    best: tuple[MarkerVerdict, Evidence | None] = (MarkerVerdict.NO_MATCH, None)
    for stream in probe.streams:
        if stream.codec_type != "subtitle":
            continue
        if stream.forced or stream.commentary:
            continue
        verdict, evidence = _read(
            _fields(stream),
            target,
            kind="embedded",
            where=f"stream {stream.index}",
            source=MarkerSource.TRACK,
        )
        if verdict is MarkerVerdict.MATCH:
            return verdict, evidence
        if verdict is MarkerVerdict.NEAR_MISS and best[0] is MarkerVerdict.NO_MATCH:
            best = (verdict, evidence)
    return best


def _fields(stream: Stream) -> tuple[tuple[str, str], ...]:
    """A track's marker fields in candidate order: IETF tag, language element, title."""
    candidates = (
        ("language_ietf", stream.language_ietf),
        ("language", stream.language),
        ("title", stream.title),
    )
    return tuple((name, value) for name, value in candidates if value)


def _read(
    fields: Sequence[tuple[str, str]],
    target: LanguageProfile,
    *,
    kind: str,
    where: str,
    source: MarkerSource,
) -> tuple[MarkerVerdict, Evidence | None]:
    """Read one name or one track's fields, naming the field that answered.

    The fields are resolved together first, so a refusal on any one of them (a title
    saying `Forced`) refuses the whole track even when another field names the target.
    Only then is each field read alone, to say which one matched.
    """
    if not fields:
        return MarkerVerdict.NO_MATCH, None
    verdict = resolve_marker(tuple(value for _, value in fields), target, source=source)
    if verdict is MarkerVerdict.NO_MATCH:
        return verdict, None
    for name, value in fields:
        if resolve_marker(value, target, source=source) is verdict:
            return verdict, Evidence(kind=kind, where=where, field=name, raw=value)
    return verdict, None


__all__ = ["SIDECAR_FOLDERS", "SIDECAR_SUFFIXES", "Decision", "Evidence", "Existing", "decide"]
