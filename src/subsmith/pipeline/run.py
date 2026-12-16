"""One job, one directory: probe, extract, transcribe twice, glossary, translate, fit, write.

This is the headless chain the CLI and (later) the worker process both drive. It owns the
order and nothing else: every stage is its own module, every heavy dependency arrives
through a seam, and the job directory it leaves behind is the evidence.

Three decisions live here because they span stages:

- The container offset is recorded once at probe and applied to the SRT and the ASS at
  write time only, so `cues.json` stays on the audio timeline.
- The second recognition pass runs with the glossary as hotwords, and a segment
  the two passes disagree about keeps the pass-two spelling while the disagreement is
  noted in the QA report.
- Probe, extraction, recognition and the picture happen once; translation, fitting and
  writing happen once per target. A job with three targets pays for recognition once,
  which is the whole reason the head and the tail are separate functions.

A fixture with no recognition is refused by name before anything is written: an
empty SRT is a failure the user cannot see, so it must not be produced.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from subsmith.languages.profile import (
    CueSettings,
    LanguagePair,
    LanguageProfile,
    require_role_fragments,
)
from subsmith.onscreen.run import OnscreenResult, OnscreenStage, resolve_engine, run_onscreen
from subsmith.paths import JobLock, JobLockedError
from subsmith.pipeline.ass import write_ass
from subsmith.pipeline.cues import CondenseHook, CuePolicy, FitResult, fit_cues
from subsmith.pipeline.glossary import (
    GLOSSARY_FILENAME,
    Glossary,
    NominatedTerm,
    NominatorError,
    load_glossary,
    merge_glossary,
    write_glossary,
)
from subsmith.pipeline.ingest import AudioFile, MediaReading, Runner, ingest
from subsmith.pipeline.naming import NameStyle, deliverable_stem
from subsmith.pipeline.output import (
    CUES_FILENAME,
    QA_FILENAME,
    SEGMENTS_FILENAME,
    first_speech_onset_ms,
    measure_qa,
    write_json,
)
from subsmith.pipeline.protocols import TermNominator, Transcriber, Translator
from subsmith.pipeline.qa import write_qa
from subsmith.pipeline.srt import write_srt
from subsmith.pipeline.translate import TRANSLATED_FILENAME, TranslationResult, translate_segments
from subsmith.pipeline.types import (
    PASS_ONE,
    PASS_TWO,
    FieldError,
    JobConfig,
    Probe,
    Segment,
)

JOB_FILENAME = "job.json"

# The stages a caller hears about, in order. `transcribe` appears twice: pass one is raw,
# pass two is the glossary pass.
STAGES: tuple[str, ...] = (
    "probe",
    "extract",
    "transcribe",
    "glossary",
    "transcribe",
    "onscreen",
    "translate",
    "fit",
    "write",
)

# The two files a deliverable can be.
DELIVERABLE_FORMATS: tuple[str, ...] = ("srt", "ass")

StageCallback = Callable[[str, str], None]


class RunError(RuntimeError):
    """A job cannot produce a subtitle file a person should receive."""


class EmptyTranscriptError(RunError):
    """Recognition returned nothing, so there is no cue to write."""


@dataclass(frozen=True, slots=True)
class Deliverables:
    """Where one target's deliverables go, which files, and the shape of their names."""

    directory: Path
    formats: tuple[str, ...] = DELIVERABLE_FORMATS
    naming: NameStyle = NameStyle.PLAIN

    def __post_init__(self) -> None:
        if not isinstance(self.directory, Path):
            raise FieldError(
                f"a deliverable directory must be a Path, got {type(self.directory).__name__}"
            )
        unknown = [name for name in self.formats if name not in DELIVERABLE_FORMATS]
        if unknown:
            raise FieldError(f"deliverable formats must be srt or ass, got {', '.join(unknown)}")
        if not self.formats:
            raise FieldError("a run writes at least one deliverable format")
        if not isinstance(self.naming, NameStyle):
            raise FieldError(
                f"a naming style must be a NameStyle, got {type(self.naming).__name__}"
            )


@dataclass(frozen=True, slots=True)
class RunResult:
    """What one finished target left behind, for the caller and for the report."""

    job: JobConfig
    probe: Probe
    audio: AudioFile
    segments: tuple[Segment, ...]
    glossary: Glossary
    translation: TranslationResult
    fit: FitResult
    srt_path: Path | None
    qa_path: Path
    disagreements: tuple[int, ...]
    onscreen: OnscreenResult | None = None
    ass_path: Path | None = None
    work_dir: Path | None = None

    @property
    def deliverables(self) -> tuple[Path, ...]:
        """The files a person keeps for this target: the formats this run selected."""
        return tuple(path for path in (self.srt_path, self.ass_path) if path is not None)


@dataclass(frozen=True, slots=True)
class RunSet:
    """One job's shared head and one finished result per target."""

    job: JobConfig
    probe: Probe
    audio: AudioFile
    segments: tuple[Segment, ...]
    glossary: Glossary
    onscreen: OnscreenResult | None
    disagreements: tuple[int, ...]
    targets: tuple[RunResult, ...]

    @property
    def deliverables(self) -> tuple[Path, ...]:
        """The files a person keeps, in target order, never a working file."""
        return tuple(path for result in self.targets for path in result.deliverables)

    @property
    def qa_reports(self) -> tuple[Path, ...]:
        """One QA report per target, in target order, kept in the job directory."""
        return tuple(result.qa_path for result in self.targets)


@dataclass(frozen=True, slots=True)
class _Head:
    """Everything the targets share: the probe, the audio, the segments, the picture."""

    job: JobConfig
    probe: Probe
    audio: AudioFile
    segments: tuple[Segment, ...]
    glossary: Glossary
    disagreements: tuple[int, ...]
    onscreen: OnscreenResult | None
    glossary_warning: str
    device: str
    model: str


def merge_passes(
    pass_one: Sequence[Segment], pass_two: Sequence[Segment]
) -> tuple[tuple[Segment, ...], tuple[int, ...]]:
    """Keep agreement, take the glossary pass's spelling on a disagreement.

    Two passes over the same audio can segment differently. There is no honest way to
    pair those lists, so the first pass is kept as a whole and the mismatch is left
    unmerged rather than guessed at.
    """
    if len(pass_one) != len(pass_two):
        return tuple(pass_one), ()
    kept: list[Segment] = []
    disagreements: list[int] = []
    for first, second in zip(pass_one, pass_two, strict=True):
        if first.text == second.text:
            kept.append(first)
        else:
            kept.append(second)
            disagreements.append(second.id)
    return tuple(kept), tuple(disagreements)


def _reporter(on_stage: StageCallback | None) -> Callable[[str], None]:
    def report(stage: str) -> None:
        if on_stage is not None:
            on_stage(stage, "ok")

    return report


def _head(
    job: JobConfig,
    *,
    transcriber: Transcriber,
    nominator: TermNominator | None,
    source: LanguageProfile,
    runner: Runner | None,
    on_stage: StageCallback | None,
    onscreen: OnscreenStage | None,
    source_path: Path | None,
    reading: MediaReading | None = None,
) -> _Head:
    """Probe, extract, recognize twice, build the glossary and read the picture: once."""
    job_dir = job.job_dir
    report = _reporter(on_stage)
    snapshot = (job_dir / JOB_FILENAME).resolve()
    source_file = source_path.resolve() if source_path is not None else None
    if source_file != snapshot:
        payload = job.to_dict()
        payload.pop("overwrite", None)  # a CLI switch, not job state
        write_json(snapshot, payload)

    # Probe and extraction are one call because ingest commits them together: probe.json
    # exists only if the audio beside it passed verification.
    ingested = ingest(
        job.input_path,
        job_dir,
        device=transcriber.device,
        model=transcriber.model,
        runner=runner,
        reading=reading,
    )
    report("probe")
    report("extract")

    language = source.whisper
    first_pass = tuple(
        transcriber.transcribe(ingested.audio.path, language=language, pass_index=PASS_ONE)
    )
    if not first_pass:
        raise EmptyTranscriptError(
            f"no speech was recognized in {job.input_path}; the file is silent or carries"
            " no speech, so no subtitle file was written"
        )
    report("transcribe")

    glossary = load_glossary(job_dir / GLOSSARY_FILENAME)
    nominated: Sequence[NominatedTerm] = ()
    glossary_warning = ""
    if nominator is not None:
        try:
            nominated = tuple(nominator.nominate(first_pass, context=job.context))
        except NominatorError as error:
            glossary_warning = str(error)
    glossary = merge_glossary(
        glossary,
        nominated,
        transcript=" ".join(segment.text for segment in first_pass),
    )
    write_glossary(job_dir / GLOSSARY_FILENAME, glossary)
    report("glossary")

    second_pass = tuple(
        transcriber.transcribe(
            ingested.audio.path,
            language=language,
            hotwords=glossary.hotwords,
            pass_index=PASS_TWO,
        )
    )
    segments, disagreements = merge_passes(first_pass, second_pass)
    report("transcribe")

    write_json(
        job_dir / SEGMENTS_FILENAME,
        {"segments": [segment.to_dict() for segment in segments]},
    )

    # The picture's text is read once the speech that classifies it exists, and before
    # translation, which is where the cards it keeps would go next.
    onscreen_result: OnscreenResult | None = None
    if onscreen is not None:
        onscreen_result = run_onscreen(
            ingested.probe,
            segments,
            job_dir,
            profile=source,
            engine=onscreen.engine,
            ocr=onscreen.ocr,
            frames=onscreen.frames,
        )
        report("onscreen")

    return _Head(
        job=job,
        probe=ingested.probe,
        audio=ingested.audio,
        segments=segments,
        glossary=glossary,
        disagreements=disagreements,
        onscreen=onscreen_result,
        glossary_warning=glossary_warning,
        device=transcriber.device,
        model=transcriber.model,
    )


def _tail(
    head: _Head,
    *,
    job: JobConfig,
    pair: LanguagePair,
    translator: Translator,
    cue: CueSettings,
    condenser: CondenseHook | None,
    on_stage: StageCallback | None,
    work_dir: Path,
    deliverables: Deliverables,
) -> RunResult:
    """Translate, fit and write one target, into its own working directory."""
    report = _reporter(on_stage)
    work_dir.mkdir(parents=True, exist_ok=True)
    deliverables.directory.mkdir(parents=True, exist_ok=True)

    translation = translate_segments(
        head.segments,
        translator,
        source_lang=job.source_lang,
        target_lang=job.target_lang,
        output_path=work_dir / TRANSLATED_FILENAME,
        context=job.context,
        glossary=head.glossary.pairs,
    )
    report("translate")

    policy = CuePolicy(**cue.model_dump())
    fitted = fit_cues(
        head.segments,
        translation.translations,
        policy,
        condenser=condenser,
        glossary=head.glossary.targets,
    )
    report("fit")

    write_json(
        work_dir / CUES_FILENAME,
        {
            "cues": [finished.to_dict() for finished in fitted.cues],
            "adjustments": [adjustment.to_dict() for adjustment in fitted.adjustments],
        },
    )

    stem = deliverable_stem(job.input_path, pair.target.tag, deliverables.naming)
    written: dict[str, Path] = {}
    for name in deliverables.formats:
        destination = deliverables.directory / f"{stem}.{name}"
        if name == "srt":
            written["srt"] = write_srt(
                fitted.cues,
                destination,
                offset_ms=head.probe.start_offset_ms,
                overwrite=job.overwrite,
            )
        else:
            written["ass"] = write_ass(
                fitted.cues,
                destination,
                offset_ms=head.probe.start_offset_ms,
                overwrite=job.overwrite,
            )
    report("write")

    qa: dict[str, Any] = measure_qa(
        fitted.cues,
        head.segments,
        source_tag=str(pair.source.tag),
        target_tag=str(pair.target.tag),
        device=head.device,
        model=head.model,
        glossary=head.glossary.pairs,
        untranslated=translation.failed_ids,
        disagreements=head.disagreements,
        onset_ms=first_speech_onset_ms(head.audio.path),
        offset_ms=head.probe.start_offset_ms,
        glossary_warning=head.glossary_warning,
    )
    if head.onscreen is not None:
        block = head.onscreen.qa.to_dict()
        block["untranslated_attribution"] = sum(
            1 for card in head.onscreen.cards if card.kind == "attribution"
        )
        qa["onscreen"] = block
    qa_path = write_qa(work_dir / QA_FILENAME, qa)

    return RunResult(
        job=job,
        probe=head.probe,
        audio=head.audio,
        segments=head.segments,
        glossary=head.glossary,
        translation=translation,
        fit=fitted,
        srt_path=written.get("srt"),
        qa_path=qa_path,
        disagreements=head.disagreements,
        onscreen=head.onscreen,
        ass_path=written.get("ass"),
        work_dir=work_dir,
    )


def _target_cue(target: LanguageProfile) -> CueSettings:
    """The cue policy a target gets when the caller passes none: its own profile's."""
    return target.cue


def run_targets(
    job: JobConfig,
    *,
    source: LanguageProfile,
    targets: Sequence[LanguageProfile],
    transcriber: Transcriber,
    translator_for: Callable[[LanguageProfile], Translator],
    nominator: TermNominator | None = None,
    cue_for: Callable[[LanguageProfile], CueSettings] | None = None,
    runner: Runner | None = None,
    condenser: CondenseHook | None = None,
    on_stage: StageCallback | None = None,
    onscreen: OnscreenStage | None = None,
    source_path: Path | None = None,
    deliverables: Deliverables | None = None,
    reading: MediaReading | None = None,
) -> RunSet:
    """Run recognition once and translate, fit and write once per target.

    `translator_for` builds one translator per target, because a translator carries the
    pair's two profiles. `cue_for` answers the four numbers the fit stage uses for a tag,
    which is how the settings object reaches it; the target's own profile answers when the
    caller passes none.

    `reading` is an ffprobe answer the caller already holds (the CLI's existing-target
    gate); passing it lets ingest reuse that read instead of probing the input again.

    An engine this build does not run is refused here, before the job directory exists and
    before a frame is decoded, so a refused setting costs nothing and sends no picture
    anywhere.
    """
    if onscreen is not None:
        resolve_engine(onscreen.engine)
    pairs = tuple(LanguagePair(source=source, target=target) for target in targets)
    if not pairs:
        raise RunError("a job needs at least one target language")
    for pair in pairs:
        require_role_fragments(pair)
    if job.source_lang != str(source.tag):
        raise RunError(
            f"the job asks for source {job.source_lang}, but this run carries {source.tag}"
        )
    if job.target_lang != str(pairs[0].target.tag):
        raise RunError(
            f"the job asks for target {job.target_lang}, but this run starts with"
            f" {pairs[0].target.tag}"
        )
    job.job_dir.mkdir(parents=True, exist_ok=True)
    try:
        with JobLock(job.job_dir):
            head = _head(
                job,
                transcriber=transcriber,
                nominator=nominator,
                source=source,
                runner=runner,
                on_stage=on_stage,
                onscreen=onscreen,
                source_path=source_path,
                reading=reading,
            )
            shared = len(pairs) > 1
            results: list[RunResult] = []
            for pair in pairs:
                tag = str(pair.target.tag)
                results.append(
                    _tail(
                        head,
                        job=replace(job, target_lang=tag),
                        pair=pair,
                        translator=translator_for(pair.target),
                        cue=(cue_for or _target_cue)(pair.target),
                        condenser=condenser,
                        on_stage=on_stage,
                        work_dir=job.job_dir / tag if shared else job.job_dir,
                        deliverables=deliverables or Deliverables(job.input_path.parent),
                    )
                )
            return RunSet(
                job=head.job,
                probe=head.probe,
                audio=head.audio,
                segments=head.segments,
                glossary=head.glossary,
                onscreen=head.onscreen,
                disagreements=head.disagreements,
                targets=tuple(results),
            )
    except JobLockedError as error:
        raise RunError(str(error)) from error


def run_job(
    job: JobConfig,
    *,
    transcriber: Transcriber,
    translator: Translator,
    nominator: TermNominator | None = None,
    pair: LanguagePair,
    cue: CueSettings | None = None,
    runner: Runner | None = None,
    condenser: CondenseHook | None = None,
    on_stage: StageCallback | None = None,
    onscreen: OnscreenStage | None = None,
    source_path: Path | None = None,
    reading: MediaReading | None = None,
) -> RunResult:
    """Run one job into its own directory, refusing a second live run.

    This is the single-target shape the pipeline's own tests and the job-file contract
    drive: the subtitle lands beside the video and the working files stay in the job
    directory. The CLI writes the deliverables a person keeps through `run_targets`, which
    is the same head and tail.
    """
    if onscreen is not None:
        resolve_engine(onscreen.engine)
    if job.source_lang != pair.source.tag or job.target_lang != pair.target.tag:
        raise RunError(
            f"the job asks for {job.source_lang}->{job.target_lang}, but this pair is"
            f" {pair.source.tag}->{pair.target.tag}"
        )
    resolved_cue = pair.target.cue if cue is None else cue
    job.job_dir.mkdir(parents=True, exist_ok=True)
    try:
        with JobLock(job.job_dir):
            head = _head(
                job,
                transcriber=transcriber,
                nominator=nominator,
                source=pair.source,
                runner=runner,
                on_stage=on_stage,
                onscreen=onscreen,
                source_path=source_path,
                reading=reading,
            )
            return _tail(
                head,
                job=job,
                pair=pair,
                translator=translator,
                cue=resolved_cue,
                condenser=condenser,
                on_stage=on_stage,
                work_dir=job.job_dir,
                deliverables=Deliverables(job.input_path.parent, ("srt",)),
            )
    except JobLockedError as error:
        raise RunError(str(error)) from error


__all__ = [
    "DELIVERABLE_FORMATS",
    "JOB_FILENAME",
    "STAGES",
    "Deliverables",
    "EmptyTranscriptError",
    "RunError",
    "RunResult",
    "RunSet",
    "StageCallback",
    "merge_passes",
    "run_job",
    "run_targets",
]
