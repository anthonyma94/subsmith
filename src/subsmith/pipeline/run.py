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

A target whose tag equals the source's writes the recognised text as that language's
subtitles: translation and glossary nomination are skipped, because the text is already in
the language being written.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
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
    GlossaryError,
    NominatedTerm,
    NominatorError,
    load_glossary,
    merge_glossary,
    write_glossary,
)
from subsmith.pipeline.ingest import AudioFile, MediaReading, Runner, ingest, load_ingested
from subsmith.pipeline.interpretation import (
    DroppedSpan,
    InterpretationError,
    SpeechRun,
    interpret_runs,
)
from subsmith.pipeline.naming import NameStyle, deliverable_stem
from subsmith.pipeline.output import (
    CUES_FILENAME,
    QA_FILENAME,
    SEGMENTS_FILENAME,
    cue_fingerprint,
    first_speech_onset_ms,
    load_cues,
    load_segments,
    measure_qa,
    write_json,
)
from subsmith.pipeline.protocols import (
    LanguageDetector,
    PhaseCallback,
    ProgressCallback,
    TermNominator,
    Transcriber,
    Translator,
)
from subsmith.pipeline.qa import write_qa
from subsmith.pipeline.srt import write_srt
from subsmith.pipeline.translate import (
    TRANSLATED_FILENAME,
    TranslationEntry,
    TranslationResult,
    load_translated,
    translate_segments,
)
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


@dataclass(frozen=True, slots=True)
class StageProgress:
    """How far a running stage is, in whatever units that stage measures.

    `current`/`total` are comparable only within one stage (transcription milliseconds
    against the media duration, on-screen frames against the sample count, translation
    chunks against the planned count, download bytes against the file's size). `total` at
    or below zero means the source could not say, and `pass_index` names which recognition
    pass reported. `phase` names the named phase inside the stage this sample belongs to
    (the transcribe adapter's download, load and recognition phases), empty when the
    stage has no named phases; a report with `current` and `total` both zero announces
    the phase change itself.
    """

    stage: str
    current: int
    total: int
    pass_index: int = 0
    target: str = ""
    phase: str = ""


ProgressSink = Callable[[StageProgress], None]


class RunError(RuntimeError):
    """A job cannot produce a subtitle file a person should receive."""


class JobHeldError(RunError):
    """Another run holds the job directory, so this one must not write into it."""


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
    dropped: tuple[DroppedSpan, ...] = ()

    @property
    def deliverables(self) -> tuple[Path, ...]:
        """The files a person keeps for this target, the formats this run selected."""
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
    dropped: tuple[DroppedSpan, ...] = ()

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
    resumed: bool
    dropped: tuple[DroppedSpan, ...] = ()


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


def _same_job_snapshot(snapshot: Path, job: JobConfig) -> bool:
    """Whether the job directory's snapshot describes the same input and machine settings.

    The head artifacts are shared by every target, so the target language is not part of
    the match; everything that changes what recognition produced is. A snapshot that is
    missing, corrupt or from another input leaves the directory's artifacts untrusted.
    """
    if not snapshot.is_file():
        return False
    try:
        payload: Any = json.loads(snapshot.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            return False
        stored = JobConfig.from_dict(payload)
    except OSError, UnicodeDecodeError, json.JSONDecodeError, FieldError:
        return False
    base = snapshot.parent
    stored_input = (
        stored.input_path if stored.input_path.is_absolute() else base / stored.input_path
    )
    return (
        stored_input.resolve() == job.input_path.resolve()
        and stored.source_lang == job.source_lang
        and stored.context == job.context
        and stored.model == job.model
        and stored.device == job.device
    )


def _read_working_glossary(path: Path) -> tuple[Glossary | None, str]:
    """Read `glossary.tsv`, returning None and the parse error when the file is malformed.

    The working file is user-editable, so a malformed row is an input problem rather
    than a reason to abort after recognition: the caller rebuilds the glossary and
    records the parse error in the run's glossary warning.
    """
    try:
        return load_glossary(path), ""
    except GlossaryError as error:
        return None, str(error)


def _transcribe_callbacks(
    sink: ProgressSink | None, pass_index: int
) -> tuple[ProgressCallback | None, PhaseCallback | None]:
    """Forward one recognition pass's samples and named phases with the pass attached.

    The adapter names a phase before it reports samples inside it, so the phase stays in
    the closure and tags every sample that follows; an announced phase is itself a report
    with no sample, which is how a phase with no measurable progress reaches the view.
    """
    if sink is None:
        return None, None
    phase = ""

    def report_phase(name: str) -> None:
        nonlocal phase
        phase = name
        sink(
            StageProgress(
                stage="transcribe",
                current=0,
                total=0,
                pass_index=pass_index,
                phase=name,
            )
        )

    def report(current: int, total: int) -> None:
        sink(
            StageProgress(
                stage="transcribe",
                current=current,
                total=total,
                pass_index=pass_index,
                phase=phase,
            )
        )

    return report, report_phase


def _progress_callback(
    sink: ProgressSink | None, stage: str, target: str = ""
) -> Callable[[int, int], None] | None:
    """Adapt a `(current, total)` stage callback to the run's progress sink."""
    if sink is None:
        return None

    def report(current: int, total: int) -> None:
        sink(StageProgress(stage=stage, current=current, total=total, target=target))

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
    detector: LanguageDetector | None = None,
    language_tag_for: Callable[[str], str | None] | None = None,
    on_progress: ProgressSink | None = None,
) -> _Head:
    """Probe, extract, recognize twice, build the glossary and read the picture: once."""
    job_dir = job.job_dir
    report = _reporter(on_stage)
    snapshot = (job_dir / JOB_FILENAME).resolve()
    source_file = source_path.resolve() if source_path is not None else None
    resume_snapshot = _same_job_snapshot(snapshot, job)
    if source_file != snapshot:
        payload = job.to_dict()
        payload.pop("overwrite", None)  # a CLI switch, not job state
        write_json(snapshot, payload)

    # Probe and extraction are one call because ingest commits them together: probe.json
    # exists only if the audio beside it passed verification, so resuming reads a validated
    # artifact and skips both stages instead of re-probing the container.
    ingested = load_ingested(job_dir, source=job.input_path) if resume_snapshot else None
    reused_ingest = ingested is not None
    if ingested is None:
        # The old segments describe audio that is no longer the job's input (a replaced
        # file or a changed snapshot). Drop them before ingest writes the new pair, so a
        # failed, interrupted or killed recognition cannot leave them for a later resume.
        (job_dir / SEGMENTS_FILENAME).unlink(missing_ok=True)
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

    # Recognition and the glossary are committed together: glossary.tsv is written before
    # the second pass and segments.json after the merge, so a valid pair skips both stages.
    # When ingest had to run again, the old segments describe audio that is no longer the
    # job's input, so recognition runs again too.
    glossary_path = job_dir / GLOSSARY_FILENAME
    glossary: Glossary | None = None
    glossary_warning = ""
    resumed = False
    segments: tuple[Segment, ...] = ()
    disagreements: tuple[int, ...] = ()
    dropped: tuple[DroppedSpan, ...] = ()
    if reused_ingest:
        loaded = load_segments(job_dir)
        if loaded is not None and glossary_path.is_file():
            glossary, _ = _read_working_glossary(glossary_path)
            if glossary is not None:
                segments, disagreements, glossary_warning, dropped = loaded
                resumed = True
    if not resumed:
        language = source.whisper
        # Every speech run is classified against the declared source before decoding:
        # only the runs spoken in the source language are recognized, and the rest are
        # recorded as dropped spans. A file the detector says is entirely another
        # language is refused here, before any recognition or deliverable.
        spans: tuple[SpeechRun, ...] | None = None
        if detector is not None:
            runs = tuple(detector.speech_runs(ingested.audio.path))
            detect_progress, detect_phase = _transcribe_callbacks(on_progress, PASS_ONE)
            tokens = tuple(
                detector.detect_language(
                    ingested.audio.path,
                    run,
                    on_progress=detect_progress,
                    on_phase=detect_phase,
                )
                for run in runs
            )
            try:
                interpretation = interpret_runs(
                    runs,
                    tokens,
                    source_language=language,
                    tag_for=language_tag_for,
                )
            except InterpretationError as error:
                raise InterpretationError(f"{job.input_path}: {error}") from error
            dropped = interpretation.dropped
            # With nothing dropped the whole audio is decoded exactly as before; a
            # dropped span restricts both passes to the runs kept as the source.
            if dropped:
                spans = interpretation.kept
        first_progress, first_phase = _transcribe_callbacks(on_progress, PASS_ONE)
        first_pass = tuple(
            transcriber.transcribe(
                ingested.audio.path,
                language=language,
                pass_index=PASS_ONE,
                spans=spans,
                on_progress=first_progress,
                on_phase=first_phase,
            )
        )
        if not first_pass:
            raise EmptyTranscriptError(
                f"no speech was recognized in {job.input_path}; the file is silent or carries"
                " no speech, so no subtitle file was written"
            )
        report("transcribe")

        glossary, glossary_problem = _read_working_glossary(glossary_path)
        if glossary is None:
            glossary = Glossary()
        warnings: list[str] = []
        if glossary_problem:
            warnings.append(
                f"the working {GLOSSARY_FILENAME} could not be read and was rebuilt:"
                f" {glossary_problem}"
            )
        nominated: Sequence[NominatedTerm] = ()
        if nominator is not None:
            try:
                nominated = tuple(nominator.nominate(first_pass, context=job.context))
            except NominatorError as error:
                warnings.append(str(error))
        glossary_warning = "; ".join(warnings)
        glossary = merge_glossary(
            glossary,
            nominated,
            transcript=" ".join(segment.text for segment in first_pass),
        )
        write_glossary(glossary_path, glossary)
        report("glossary")

        second_progress, second_phase = _transcribe_callbacks(on_progress, PASS_TWO)
        second_pass = tuple(
            transcriber.transcribe(
                ingested.audio.path,
                language=language,
                hotwords=glossary.hotwords,
                pass_index=PASS_TWO,
                spans=spans,
                on_progress=second_progress,
                on_phase=second_phase,
            )
        )
        segments, disagreements = merge_passes(first_pass, second_pass)
        # Commit the merged segments before the completion event: a caller's stage
        # callback may stop the run on a pending interrupt, and the finished recognition
        # pair must survive that stop for the next run to resume from.
        write_json(
            job_dir / SEGMENTS_FILENAME,
            {
                "segments": [segment.to_dict() for segment in segments],
                "disagreements": list(disagreements),
                "glossary_warning": glossary_warning,
                "dropped": [span.to_dict() for span in dropped],
            },
        )
        report("transcribe")
    assert glossary is not None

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
            on_progress=_progress_callback(on_progress, "onscreen"),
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
        resumed=resumed,
        dropped=dropped,
    )


def _recognised_as_target(
    segments: Sequence[Segment], *, source_lang: str, target_lang: str
) -> TranslationResult:
    """The recognised text already in the target language, with no request or chunk.

    Chunk 0 and attempt 0 mark that no request produced these entries, and a same-language
    run writes no `translated.json`.
    """
    return TranslationResult(
        source_lang=source_lang,
        target_lang=target_lang,
        entries={
            segment.id: TranslationEntry(text=segment.text, chunk=0, attempt=0)
            for segment in segments
        },
        chunks=(),
        calls=0,
    )


def _tail(
    head: _Head,
    *,
    job: JobConfig,
    pair: LanguagePair,
    translator: Translator | None,
    cue: CueSettings,
    condenser: CondenseHook | None,
    on_stage: StageCallback | None,
    work_dir: Path,
    deliverables: Deliverables,
    on_progress: ProgressSink | None = None,
) -> RunResult:
    """Translate, fit and write one target, into its own working directory."""
    report = _reporter(on_stage)
    try:
        work_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise RunError(f"cannot create working directory {work_dir}: {error}") from error
    try:
        deliverables.directory.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise RunError(
            f"cannot create deliverable directory {deliverables.directory}: {error}"
        ) from error

    translation: TranslationResult
    reuse = head.resumed
    if pair.translates:
        assert translator is not None
        loaded_translation = (
            load_translated(
                work_dir / TRANSLATED_FILENAME,
                segments=head.segments,
                source_lang=job.source_lang,
                target_lang=job.target_lang,
                context=job.context,
                glossary=head.glossary.pairs,
            )
            if reuse
            else None
        )
        if loaded_translation is None:
            reuse = False
            translation = translate_segments(
                head.segments,
                translator,
                source_lang=job.source_lang,
                target_lang=job.target_lang,
                output_path=work_dir / TRANSLATED_FILENAME,
                context=job.context,
                glossary=head.glossary.pairs,
                on_progress=_progress_callback(on_progress, "translate", str(pair.target.tag)),
            )
            report("translate")
        else:
            translation = loaded_translation
    else:
        translation = _recognised_as_target(
            head.segments, source_lang=job.source_lang, target_lang=job.target_lang
        )

    policy = CuePolicy(**cue.model_dump())
    fit_glossary = head.glossary.targets if pair.translates else ()
    fingerprint = cue_fingerprint(
        head.segments,
        translation.translations,
        policy,
        fit_glossary,
    )
    fitted: FitResult | None = load_cues(work_dir, fingerprint=fingerprint) if reuse else None
    ran_fit = fitted is None
    if fitted is None:
        fitted = fit_cues(
            head.segments,
            translation.translations,
            policy,
            condenser=condenser,
            glossary=fit_glossary,
        )
    # The fit artifact is committed before its completion event: a caller's stage
    # callback may stop the run on a pending interrupt, and the finished cues must
    # survive that stop for the next run to resume from.
    write_json(
        work_dir / CUES_FILENAME,
        {
            "cues": [finished.to_dict() for finished in fitted.cues],
            "adjustments": [adjustment.to_dict() for adjustment in fitted.adjustments],
            "fingerprint": fingerprint,
        },
    )
    if ran_fit:
        report("fit")

    stem = deliverable_stem(job.input_path, pair.target.tag, deliverables.naming)
    written: dict[str, Path] = {}
    for name in deliverables.formats:
        destination = deliverables.directory / f"{stem}.{name}"
        try:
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
        except OSError as error:
            raise RunError(f"cannot write deliverable {destination}: {error}") from error

    qa: dict[str, Any] = measure_qa(
        fitted.cues,
        head.segments,
        source_tag=str(pair.source.tag),
        target_tag=str(pair.target.tag),
        device=head.device,
        model=head.model,
        glossary=head.glossary.pairs if pair.translates else (),
        untranslated=translation.failed_ids,
        disagreements=head.disagreements,
        onset_ms=first_speech_onset_ms(head.audio.path),
        offset_ms=head.probe.start_offset_ms,
        glossary_warning=head.glossary_warning,
        dropped=head.dropped,
    )
    if head.onscreen is not None:
        block = head.onscreen.qa.to_dict()
        block["untranslated_attribution"] = sum(
            1 for card in head.onscreen.cards if card.kind == "attribution"
        )
        qa["onscreen"] = block
    qa_path = write_qa(work_dir / QA_FILENAME, qa)
    # The write stage covers the QA report as well as the deliverables, so its completion
    # event comes after both are committed; a caller's callback may stop the run on a
    # pending interrupt.
    report("write")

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
        dropped=head.dropped,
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
    translator_for: Callable[[LanguageProfile], Translator] | None = None,
    nominator: TermNominator | None = None,
    cue_for: Callable[[LanguageProfile], CueSettings] | None = None,
    runner: Runner | None = None,
    condenser: CondenseHook | None = None,
    on_stage: StageCallback | None = None,
    onscreen: OnscreenStage | None = None,
    source_path: Path | None = None,
    deliverables: Deliverables | None = None,
    on_target: Callable[[RunResult], None] | None = None,
    checkpoint: Callable[[], None] | None = None,
    reading: MediaReading | None = None,
    detector: LanguageDetector | None = None,
    language_tag_for: Callable[[str], str | None] | None = None,
    on_progress: ProgressSink | None = None,
) -> RunSet:
    """Run recognition once and translate, fit and write once per target.

    `translator_for` builds one translator per target, because a translator carries the
    pair's two profiles; it may be omitted when no target differs from the source, and a
    job that needs one without it is refused. `cue_for` answers the cue values the fit
    stage uses for a tag, which is how the settings object reaches it; the target's own
    profile answers when the caller passes none. `on_target` receives each finished
    target's result after its artifacts are committed, and `checkpoint` runs before the
    first target and again after that handoff, so a caller can emit a finished target's
    deliverables and then stop a multi-target job between targets without the pipeline
    knowing what a signal is.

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
    translates = any(pair.translates for pair in pairs)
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
                nominator=nominator if translates else None,
                source=source,
                runner=runner,
                on_stage=on_stage,
                onscreen=onscreen,
                source_path=source_path,
                reading=reading,
                detector=detector,
                language_tag_for=language_tag_for,
                on_progress=on_progress,
            )
            shared = len(pairs) > 1
            results: list[RunResult] = []
            if checkpoint is not None:
                checkpoint()
            for pair in pairs:
                tag = str(pair.target.tag)
                translator: Translator | None = None
                if pair.translates:
                    if translator_for is None:
                        raise RunError(
                            f"the target {tag} differs from {source.tag} and needs a translator"
                        )
                    translator = translator_for(pair.target)
                result = _tail(
                    head,
                    job=replace(job, target_lang=tag),
                    pair=pair,
                    translator=translator,
                    cue=(cue_for or _target_cue)(pair.target),
                    condenser=condenser,
                    on_stage=on_stage,
                    work_dir=job.job_dir / tag if shared else job.job_dir,
                    deliverables=deliverables or Deliverables(job.input_path.parent),
                    on_progress=on_progress,
                )
                results.append(result)
                if on_target is not None:
                    on_target(result)
                if checkpoint is not None:
                    checkpoint()
            return RunSet(
                job=head.job,
                probe=head.probe,
                audio=head.audio,
                segments=head.segments,
                glossary=head.glossary,
                onscreen=head.onscreen,
                disagreements=head.disagreements,
                targets=tuple(results),
                dropped=head.dropped,
            )
    except JobLockedError as error:
        raise JobHeldError(str(error)) from error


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
    detector: LanguageDetector | None = None,
    language_tag_for: Callable[[str], str | None] | None = None,
    on_progress: ProgressSink | None = None,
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
                nominator=nominator if pair.translates else None,
                source=pair.source,
                runner=runner,
                on_stage=on_stage,
                onscreen=onscreen,
                source_path=source_path,
                reading=reading,
                detector=detector,
                language_tag_for=language_tag_for,
                on_progress=on_progress,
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
                on_progress=on_progress,
            )
    except JobLockedError as error:
        raise JobHeldError(str(error)) from error


__all__ = [
    "DELIVERABLE_FORMATS",
    "JOB_FILENAME",
    "STAGES",
    "Deliverables",
    "EmptyTranscriptError",
    "JobHeldError",
    "RunError",
    "RunResult",
    "RunSet",
    "StageCallback",
    "StageProgress",
    "merge_passes",
    "run_job",
    "run_targets",
]
