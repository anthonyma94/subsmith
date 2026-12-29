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

A target whose tag equals the spoken line's language keeps that line as spoken and writes
the recognised text as subtitles for it, without translating it, because the text is
already in the language being written.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from subsmith.languages.profile import (
    CueSettings,
    LanguagePair,
    LanguageProfile,
)
from subsmith.languages.profiles import REGISTRY
from subsmith.languages.script import LATIN
from subsmith.onscreen.run import OnscreenResult, OnscreenStage, resolve_engine, run_onscreen
from subsmith.paths import JobLock, JobLockedError
from subsmith.pipeline import timing
from subsmith.pipeline.ass import write_ass
from subsmith.pipeline.audit import (
    AUDIT_MEANING,
    AUDIT_RETRY_LIMIT,
    AUDIT_UNCOVERED,
    FIX_TRANSLATED,
    AuditFlag,
    EarlierFlag,
    GlossaryRow,
    LanguageAuditor,
    OutputReviewer,
    audit_cues,
    audit_language,
    audit_text,
    correction_conflicts,
    mark_fixed,
    recheck_evidence,
)
from subsmith.pipeline.concurrency import (
    POOL_WORKERS,
    DecodeGate,
    WorkPool,
    reset_limiters,
)
from subsmith.pipeline.context import compose_scene_context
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
from subsmith.pipeline.ingest import AudioFile, Runner, ingest, load_ingested
from subsmith.pipeline.interpretation import (
    DroppedSpan,
    InterpretationError,
    Routing,
    route_lines,
)
from subsmith.pipeline.labelling import (
    LabellingError,
    apply_labels,
    detector_labels,
    validate_labels,
)
from subsmith.pipeline.localization import LineFlag, LocalizationError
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
    LanguageLabeller,
    LineLocalizer,
    PhaseCallback,
    ProgressCallback,
    TermNominator,
    Transcriber,
    Translator,
)
from subsmith.pipeline.qa import write_qa
from subsmith.pipeline.repair import (
    REPAIR_RETRY_LIMIT,
    MeaningPicker,
    Repairer,
    RepairOutcome,
    repair_flagged,
)
from subsmith.pipeline.rescue import (
    FIX_RESCUED,
    ListenAndTranslate,
    RescueModel,
    RescueTools,
    rescuable,
    rescue_lines,
)
from subsmith.pipeline.srt import write_srt
from subsmith.pipeline.transcribe import (
    FasterWhisperLanguageAuditor,
    FasterWhisperListener,
    FasterWhisperRepairer,
    FasterWhisperTranscriber,
)
from subsmith.pipeline.translate import (
    FALLBACK_ATTEMPT,
    PREVIOUS_LINE_LIMIT,
    TRANSLATED_FILENAME,
    TranslationEntry,
    TranslationResult,
    load_translated,
    retranslate_line,
    source_lang_header,
    translate_segments,
    write_translated,
)
from subsmith.pipeline.types import (
    PASS_ONE,
    PASS_TWO,
    EngineName,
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
    flagged: tuple[tuple[int, str, str, str, str], ...] = ()
    audit: tuple[AuditFlag, ...] = ()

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
    """Everything the targets share: the probe, the audio, the labelled segments, the picture."""

    job: JobConfig
    probe: Probe
    audio: AudioFile
    segments: tuple[Segment, ...]
    shipped: tuple[str, ...]
    glossary: Glossary
    disagreements: tuple[int, ...]
    glossary_warning: str
    device: str
    model: str
    resumed: bool
    kept: tuple[Segment, ...]
    reference: LanguageProfile
    # The composed scene context every gateway consumer receives: the user's typed text
    # beside the input file's name and the container's stored title. Derived at run time,
    # never written into the job directory.
    scene_context: str
    flagged: tuple[LineFlag, ...] = ()
    repairs: tuple[RepairOutcome, ...] = ()
    audit: tuple[AuditFlag, ...] = ()
    listener: Any | None = None


class _OnscreenRun:
    """The on-screen read started on its own thread and joined before QA is written.

    The worker produces the result, its progress samples and then its own stage report,
    because the stage's elapsed time is its read duration, not the wait until the run
    joins it. The report runs on the worker thread and is serialized with the run's other
    stage reports by the view's lock; a failure leaves the stage unreported and is raised
    by `wait`.
    """

    def __init__(
        self,
        *,
        probe: Probe,
        segments: Sequence[Segment],
        job_dir: Path,
        profile: LanguageProfile,
        engine: EngineName,
        ocr: Any | None,
        frames: Any | None,
        on_progress: Callable[[int, int], None] | None,
        report: Callable[[str], None],
    ) -> None:
        self._probe = probe
        self._segments = tuple(segments)
        self._job_dir = job_dir
        self._profile = profile
        self._engine = engine
        self._ocr = ocr
        self._frames = frames
        self._on_progress = on_progress
        self._report = report
        self._result: OnscreenResult | None = None
        self._error: BaseException | None = None
        self._started = False
        self._joined = False
        self._thread = threading.Thread(target=self._run, name="subsmith-onscreen", daemon=True)

    def start(self) -> None:
        self._started = True
        self._thread.start()

    def _run(self) -> None:
        try:
            with timing.timed("onscreen"):
                self._result = run_onscreen(
                    self._probe,
                    self._segments,
                    self._job_dir,
                    profile=self._profile,
                    engine=self._engine,
                    ocr=self._ocr,
                    frames=self._frames,
                    on_progress=self._on_progress,
                )
            self._report("onscreen")
        except BaseException as error:
            self._error = error

    def wait(self) -> OnscreenResult | None:
        """Join the worker once and return its result, raising what it raised."""
        if self._started and not self._joined:
            self._thread.join()
            self._joined = True
        if self._error is not None:
            raise self._error
        return self._result

    def close(self) -> None:
        """Join the worker without raising, for a run that is already failing."""
        if self._started and not self._joined:
            self._thread.join()
            self._joined = True


def _overlaps(first: Segment, second: Segment) -> int:
    """The overlap of two segments in milliseconds, zero when they do not overlap."""
    return max(0, min(first.end_ms, second.end_ms) - max(first.start_ms, second.start_ms))


def _plausible_correction(first: Segment, second: Segment, hotwords: Sequence[str]) -> bool:
    """Whether pass two's text is a correction worth taking over pass one's.

    Pass two was decoded with the glossary as hints. On non-speech or very short windows
    the decoder sometimes writes the hint string itself into a line, or collapses every
    word onto one time; neither is a correction. A line that carries two or more glossary
    terms verbatim is a hint echo, a line whose words share one end time is collapsed, and
    an all-Latin line replacing a line that carried kana or hangul is the recogniser
    spelling the sounds out in the wrong script.
    """
    text = second.text.strip()
    if not text or text == first.text.strip():
        return False
    folded = text.casefold()
    hits = sum(1 for term in hotwords if term and term.casefold() in folded)
    if hits >= 2:
        return False
    if len(second.words) >= 3:
        ends = {word.end_ms for word in second.words}
        if len(ends) == 1:
            return False

    def has_kana_or_hangul(value: str) -> bool:
        return any("\u3040" <= ch <= "\u30ff" or "\uac00" <= ch <= "\ud7af" for ch in value)

    return has_kana_or_hangul(text) or not has_kana_or_hangul(first.text)


def merge_passes(
    pass_one: Sequence[Segment],
    pass_two: Sequence[Segment],
    *,
    hotwords: Sequence[str] = (),
) -> tuple[tuple[Segment, ...], tuple[int, ...]]:
    """Take the glossary pass's text where it overlaps a line and looks like a correction.

    The two passes segment differently, so lines are paired by greatest time overlap, not
    by index. A paired line keeps pass one's timing and language label (the label came
    from pass one's text and the timings are the ones every cue edge derives from) and
    takes pass two's wording only when `_plausible_correction` accepts it; the overlap must
    cover at least half of the shorter segment. A line with no overlapping pass-two segment
    keeps pass one's text.
    """
    if not pass_two:
        return tuple(pass_one), ()
    kept: list[Segment] = []
    disagreements: list[int] = []
    used: set[int] = set()
    for first in pass_one:
        best: Segment | None = None
        best_overlap = 0
        for second in pass_two:
            if second.id in used:
                continue
            overlap = _overlaps(first, second)
            if overlap > best_overlap:
                best, best_overlap = second, overlap
        if best is None:
            kept.append(first)
            continue
        used.add(best.id)
        shorter = max(1, min(first.end_ms - first.start_ms, best.end_ms - best.start_ms))
        if best_overlap * 2 < shorter:
            kept.append(first)
            continue
        if _plausible_correction(first, best, hotwords):
            kept.append(replace(first, text=best.text, pass_index=best.pass_index))
            disagreements.append(first.id)
        else:
            kept.append(first)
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


def _label_segments(
    segments: Sequence[Segment],
    *,
    labeller: LanguageLabeller | None,
    detector: LanguageDetector | None,
    audio_path: Path,
    context: str,
    shipped: Sequence[str],
    tag_for: Callable[[str], str | None] | None,
    on_progress: ProgressSink | None,
) -> tuple[Segment, ...]:
    """Give every decoded line one routing label.

    The gateway model reads the transcript text with the job's context and answers one
    label per line, validated to exactly the decoded ids and the shipped tags plus
    `other`. A failed or unavailable gateway falls back to the local speech-run detector,
    which labels each line from the run it sits in. With neither seam wired, a line keeps
    the label the decoder supplied and a line without one is refused.
    """
    ids = tuple(segment.id for segment in segments)
    labels: dict[int, str] | None = None
    if labeller is not None:
        try:
            labels = validate_labels(
                labeller.label(segments, context=context),
                ids,
                allowed=(*shipped, "other"),
            )
        except LabellingError:
            labels = None
    if labels is None and detector is not None:
        runs = tuple(detector.speech_runs(audio_path))
        detect_progress, detect_phase = _transcribe_callbacks(on_progress, PASS_ONE)
        tokens = tuple(
            detector.detect_language(
                audio_path,
                run,
                on_progress=detect_progress,
                on_phase=detect_phase,
            )
            for run in runs
        )
        labels = detector_labels(segments, runs, tokens, tag_for=tag_for, shipped=shipped)
    if labels is None:
        carried = {segment.id: segment.language for segment in segments}
        missing = sorted(segment.id for segment in segments if segment.language is None)
        if missing:
            raise RunError(
                "no language labeller or detector is wired and segment(s)"
                f" {', '.join(str(value) for value in missing)} carry no language label"
            )
        labels = {key: (value or "").strip().lower() for key, value in carried.items()}
    return apply_labels(segments, labels)


def _route(
    job: JobConfig,
    segments: Sequence[Segment],
    *,
    targets: Sequence[str],
    shipped: Sequence[str],
) -> Routing:
    """Route decoded lines, naming the input file when the speech is refused."""
    try:
        return route_lines(segments, targets=targets, shipped=shipped)
    except InterpretationError as error:
        raise InterpretationError(f"{job.input_path}: {error}") from error


def _needs_translation(
    kept: Sequence[Segment], targets: Sequence[str], shipped: Sequence[str] = ()
) -> bool:
    """Whether any kept line is translated into at least one target.

    A line is translated only when its label names a shipped profile and differs from the
    target; a target-language line and an unsupported label are written as spoken.
    """
    target_set = {tag.strip().lower() for tag in targets}
    shipped_set = {tag.strip().lower() for tag in shipped}
    return any(
        (segment.language or "").strip().lower() in shipped_set
        and (segment.language or "").strip().lower() != target
        for segment in kept
        for target in target_set
    )


def _source_tag(kept: Sequence[Segment]) -> str:
    """The `source_tag` a target's QA report names: the kept lines' distinct labels."""
    return source_lang_header(kept) or "unknown"


def _reference_profile(
    kept: Sequence[Segment],
    profiles: Mapping[str, LanguageProfile],
    fallback: LanguageProfile,
) -> LanguageProfile:
    """The profile the on-screen stage reads the picture for: the speech's own language.

    Routing runs after recognition, so the source language is the label that carries the
    most kept lines (the earliest line breaks a tie); the first target answers only when
    no kept line names a shipped profile.
    """
    counts: dict[str, int] = {}
    first_seen: dict[str, int] = {}
    for index, segment in enumerate(kept):
        label = (segment.language or "").strip().lower()
        if not label or label not in profiles:
            continue
        counts[label] = counts.get(label, 0) + 1
        first_seen.setdefault(label, index)
    if not counts:
        return fallback
    label = max(counts, key=lambda tag: (counts[tag], -first_seen[tag]))
    return profiles.get(label, fallback)


def _head(
    job: JobConfig,
    *,
    transcriber: Transcriber,
    nominator: TermNominator | None,
    profiles: Mapping[str, LanguageProfile],
    targets: Sequence[str],
    fallback: LanguageProfile,
    runner: Runner | None,
    on_stage: StageCallback | None,
    source_path: Path | None,
    labeller: LanguageLabeller | None = None,
    detector: LanguageDetector | None = None,
    localizer: LineLocalizer | None = None,
    picker: MeaningPicker | None = None,
    repairer: Repairer | None = None,
    language_auditor: LanguageAuditor | None = None,
    language_tag_for: Callable[[str], str | None] | None = None,
    on_progress: ProgressSink | None = None,
    pool: WorkPool | None = None,
    decode_gate: DecodeGate | None = None,
) -> _Head:
    """Probe, extract, recognize twice unforced, label, route, check and repair the lines."""
    job_dir = job.job_dir
    report = _reporter(on_stage)
    snapshot = (job_dir / JOB_FILENAME).resolve()
    source_file = source_path.resolve() if source_path is not None else None
    resume_snapshot = _same_job_snapshot(snapshot, job)
    if source_file != snapshot:
        payload = job.to_dict()
        payload.pop("overwrite", None)  # a CLI switch, not job state
        write_json(snapshot, payload)

    shipped = tuple(profiles)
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
        )
        report("probe")
        report("extract")

    # The composed scene context is built once here, after ingest has probed the file and
    # before the first gateway call: the user's own text beside the file name and the
    # container's stored title. Every gateway stage below and in the tail receives it in
    # place of the user's text alone.
    scene_context = compose_scene_context(
        job.input_path,
        video_title=ingested.probe.video_title,
        user_context=job.context,
    )

    # Recognition, labelling and the glossary are committed together: glossary.tsv is
    # written before the second pass and segments.json after the merge, so a valid pair
    # skips both stages.
    glossary_path = job_dir / GLOSSARY_FILENAME
    glossary: Glossary | None = None
    glossary_warning = ""
    resumed = False
    segments: tuple[Segment, ...] = ()
    disagreements: tuple[int, ...] = ()
    routing: Routing | None = None
    if reused_ingest:
        loaded = load_segments(job_dir)
        if loaded is not None and glossary_path.is_file():
            loaded_segments, loaded_disagreements, loaded_warning, _stored = loaded
            glossary, _ = _read_working_glossary(glossary_path)
            if glossary is not None:
                segments = loaded_segments
                disagreements = loaded_disagreements
                glossary_warning = loaded_warning
                routing = _route(job, segments, targets=targets, shipped=shipped)
                resumed = True
    if not resumed:
        first_progress, first_phase = _transcribe_callbacks(on_progress, PASS_ONE)
        with timing.timed("whisper_pass1"):
            first_pass = tuple(
                transcriber.transcribe(
                    ingested.audio.path,
                    pass_index=PASS_ONE,
                    on_progress=first_progress,
                    on_phase=first_phase,
                )
            )
        if not first_pass:
            raise EmptyTranscriptError(
                f"no speech was recognized in {job.input_path}; the file is silent or carries"
                " no speech, so no subtitle file was written"
            )
        labelled_first = _label_segments(
            first_pass,
            labeller=labeller,
            detector=detector,
            audio_path=ingested.audio.path,
            context=scene_context,
            shipped=shipped,
            tag_for=language_tag_for,
            on_progress=on_progress,
        )
        # Routing the first pass decides the kept lines before the glossary is nominated
        # and refuses a file whose speech has no shipped profile before any pass two.
        first_routing = _route(job, labelled_first, targets=targets, shipped=shipped)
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
        target_set = {tag.strip().lower() for tag in targets}
        shipped_set = {tag.strip().lower() for tag in shipped}

        def _translatable(segment: Segment) -> bool:
            label = (segment.language or "").strip().lower()
            return label in shipped_set and label not in target_set

        translatable = tuple(segment for segment in first_routing.kept if _translatable(segment))
        nominated: Sequence[NominatedTerm] = ()
        if nominator is not None and _needs_translation(first_routing.kept, targets, shipped):
            try:
                with timing.timed("glossary_nominate"):
                    nominated = tuple(nominator.nominate(translatable, context=scene_context))
            except NominatorError as error:
                warnings.append(str(error))
        glossary_warning = "; ".join(warnings)
        kept_transcript = " ".join(segment.text for segment in translatable)
        glossary = merge_glossary(
            glossary,
            nominated,
            transcript=kept_transcript,
            context=scene_context,
        )
        write_glossary(glossary_path, glossary)
        report("glossary")

        # Pass two is one unforced decode over the whole audio, so every glossary row is a
        # hotword for that pass, as the glossary property documents.
        hotwords = glossary.hotwords
        second_progress, second_phase = _transcribe_callbacks(on_progress, PASS_TWO)

        def _window_hotwords(start_ms: int, end_ms: int) -> tuple[str, ...]:
            return glossary.hotwords_for_window(start_ms, end_ms, labelled_first)

        with timing.timed("whisper_pass2"):
            second_pass = tuple(
                transcriber.transcribe(
                    ingested.audio.path,
                    hotwords=hotwords,
                    window_hotwords=_window_hotwords,
                    pass_index=PASS_TWO,
                    on_progress=second_progress,
                    on_phase=second_phase,
                )
            )
        segments, disagreements = merge_passes(
            labelled_first, second_pass, hotwords=glossary.hotwords
        )
        routing = _route(job, segments, targets=targets, shipped=shipped)
        # Commit the merged segments before the completion event: a caller's stage
        # callback may stop the run on a pending interrupt, and the finished recognition
        # pair must survive that stop for the next run to resume from.
        write_json(
            job_dir / SEGMENTS_FILENAME,
            {
                "segments": [segment.to_dict() for segment in segments],
                "disagreements": list(disagreements),
                "glossary_warning": glossary_warning,
                "dropped": [span.to_dict() for span in routing.dropped],
            },
        )
        report("transcribe")
    assert glossary is not None
    assert routing is not None

    # The localization check and the repair of its flagged lines run here, on the kept
    # recognised lines, before translation: a repaired line is what gets translated. A
    # repaired line goes back to the localizer: a repair is accepted only when the
    # localizer no longer flags that line, up to REPAIR_RETRY_LIMIT tries, each retry
    # carrying the new reason. A line still flagged after the last try keeps its latest
    # candidate and becomes an unfixed meaning flag, which is what the rescue tool gets.
    audit_flags: list[AuditFlag] = []
    repairer_engine: Repairer | None = repairer
    if repairer_engine is None and isinstance(transcriber, FasterWhisperTranscriber):
        repairer_engine = FasterWhisperRepairer(transcriber)
    flagged: list[LineFlag] = []
    repairs: list[RepairOutcome] = []
    if localizer is not None and routing.kept:
        try:
            with timing.timed("localizer_check"):
                flagged = list(localizer.check(routing.kept, context=scene_context))
        except LocalizationError:
            flagged = []
    if flagged and repairer_engine is not None:
        repaired_kept = list(routing.kept)
        by_id = {segment.id: index for index, segment in enumerate(repaired_kept)}
        work: list[tuple[int, Segment, LineFlag]] = []
        for flag in flagged:
            index = by_id.get(flag.line_id)
            if index is None:
                continue
            work.append((index, repaired_kept[index], flag))

        routed_kept = routing.kept

        def repair_one(
            item: tuple[int, Segment, LineFlag],
        ) -> tuple[int, Segment | None, RepairOutcome | None, bool, LineFlag, LineFlag]:
            index, base, flag = item
            hotwords = glossary.hotwords_for_window(base.start_ms, base.end_ms, routed_kept)
            current_flag = flag
            latest: Segment | None = None
            latest_outcome: RepairOutcome | None = None
            accepted = False
            for _attempt in range(REPAIR_RETRY_LIMIT):
                with timing.timed("repair_attempt"):
                    new_segment, outcome = repair_flagged(
                        base,
                        flag=current_flag,
                        repairer=repairer_engine,
                        picker=picker,
                        context=scene_context,
                        hotwords=hotwords,
                        decode_gate=decode_gate,
                    )
                if outcome is None:
                    break
                latest = new_segment
                latest_outcome = outcome
                if localizer is None:
                    accepted = True
                    break
                try:
                    with timing.timed("localizer_recheck"):
                        recheck = localizer.check([new_segment], context=scene_context)
                except LocalizationError:
                    accepted = True
                    break
                still = [item for item in recheck if item.line_id == flag.line_id]
                if not still:
                    accepted = True
                    break
                current_flag = still[0]
            return index, latest, latest_outcome, accepted, current_flag, flag

        if pool is None:
            repaired_outcomes = [repair_one(item) for item in work]
        else:
            repaired_outcomes = pool.map_ordered(work, repair_one)
        for index, latest, latest_outcome, accepted, current_flag, flag in repaired_outcomes:
            if latest is not None and latest_outcome is not None:
                repaired_kept[index] = latest
                repairs.append(latest_outcome)
                if not accepted:
                    audit_flags.append(AuditFlag(flag.line_id, AUDIT_MEANING, current_flag.reason))
            else:
                audit_flags.append(AuditFlag(flag.line_id, AUDIT_MEANING, flag.reason))
        if repairs:
            segments = tuple(repaired_kept)
            routing = _route(job, segments, targets=targets, shipped=shipped)
            write_json(
                job_dir / SEGMENTS_FILENAME,
                {
                    "segments": [segment.to_dict() for segment in segments],
                    "disagreements": list(disagreements),
                    "glossary_warning": glossary_warning,
                    "dropped": [span.to_dict() for span in routing.dropped],
                },
            )
    elif flagged:
        # No repairer engine is wired (a non-whisper transcriber or no injected seam):
        # each localizer flag keeps its latest text and becomes an unfixed meaning flag,
        # which is what the rescue helper is offered.
        for flag in flagged:
            audit_flags.append(AuditFlag(flag.line_id, AUDIT_MEANING, flag.reason))

    # The final-output audit's language check: a line whose own audio fits another shipped
    # language better than its label is re-decoded in that language here, before the
    # picture is read and before translation, so the replaced line is what is translated.
    if language_auditor is None and isinstance(transcriber, FasterWhisperTranscriber):
        candidates = tuple(
            (profile.whisper, profile.script)
            for profile in profiles.values()
            if profile.script != LATIN
        )
        if candidates:
            language_auditor = FasterWhisperLanguageAuditor(transcriber, candidates)
    if language_auditor is not None and routing.kept:
        with timing.timed("audit_language"):
            language_flags, replacements = audit_language(
                routing.kept, language_auditor, decode_gate=decode_gate
            )
        audit_flags.extend(language_flags)
        if replacements:
            replaced = {segment.id: segment for segment in replacements}
            segments = tuple(replaced.get(segment.id, segment) for segment in segments)
            routing = _route(job, segments, targets=targets, shipped=shipped)
            write_json(
                job_dir / SEGMENTS_FILENAME,
                {
                    "segments": [segment.to_dict() for segment in segments],
                    "disagreements": list(disagreements),
                    "glossary_warning": glossary_warning,
                    "dropped": [span.to_dict() for span in routing.dropped],
                },
            )

    # The profile the on-screen stage reads the picture for is the language routing kept,
    # not the first target: a Korean video aimed at English reads its picture with the
    # Korean recognisers and attribution rule. The caller starts that read in its own
    # thread so it overlaps translation instead of running here first.
    reference = _reference_profile(routing.kept, profiles, fallback)

    return _Head(
        job=job,
        probe=ingested.probe,
        audio=ingested.audio,
        segments=segments,
        shipped=shipped,
        glossary=glossary,
        disagreements=disagreements,
        glossary_warning=glossary_warning,
        device=transcriber.device,
        model=transcriber.model,
        resumed=resumed,
        kept=routing.kept,
        reference=reference,
        scene_context=scene_context,
        flagged=tuple(flagged),
        repairs=tuple(repairs),
        audit=tuple(audit_flags),
        listener=FasterWhisperListener(transcriber)
        if isinstance(transcriber, FasterWhisperTranscriber)
        else None,
    )


def _tail(
    head: _Head,
    *,
    job: JobConfig,
    routing: Routing,
    target: LanguageProfile,
    translator: Translator | None,
    cue: CueSettings,
    condenser: CondenseHook | None,
    on_stage: StageCallback | None,
    work_dir: Path,
    deliverables: Deliverables,
    reviewer: OutputReviewer | None = None,
    rescue_model: RescueModel | None = None,
    rescue_tools: RescueTools | None = None,
    on_progress: ProgressSink | None = None,
    pool: WorkPool | None = None,
    decode_gate: DecodeGate | None = None,
    onscreen_job: _OnscreenRun | None = None,
) -> RunResult:
    """Translate, audit, rescue, fit and write one target, into its own working directory."""
    report = _reporter(on_stage)
    target_tag = str(target.tag)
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

    kept = routing.kept
    shipped_set = {tag.strip().lower() for tag in head.shipped}

    def _translatable(segment: Segment) -> bool:
        label = (segment.language or "").strip().lower()
        return label in shipped_set and label != target_tag

    to_translate = tuple(segment for segment in kept if _translatable(segment))
    spoken = tuple(segment for segment in kept if not _translatable(segment))
    entries: dict[int, TranslationEntry] = {
        segment.id: TranslationEntry(text=segment.text, chunk=0, attempt=0) for segment in spoken
    }

    def _write_translated(result: TranslationResult) -> None:
        """Write `translated.json` for the translated lines only.

        `entries` holds a spoken line too, so fit and QA can read its subtitle text, but
        `load_translated` accepts the file only when its ids are exactly `to_translate`;
        a spoken id in it would make a resumed run reject a fingerprint-matching file and
        translate the job again. A target with nothing to translate writes no file.
        """
        if not to_translate:
            return
        translated_ids = {segment.id for segment in to_translate}
        written = replace(
            result,
            entries={key: entry for key, entry in result.entries.items() if key in translated_ids},
        )
        write_translated(work_dir / TRANSLATED_FILENAME, written)

    translation: TranslationResult
    reuse = head.resumed
    if to_translate:
        if translator is None:
            raise RunError(f"the target {target_tag} needs a translator for this speech")
        loaded_translation = (
            load_translated(
                work_dir / TRANSLATED_FILENAME,
                segments=to_translate,
                target_lang=target_tag,
                context=head.scene_context,
                glossary=head.glossary.pairs,
            )
            if reuse
            else None
        )
        if loaded_translation is None:
            reuse = False
            translate_progress = _progress_callback(on_progress, "translate", target_tag)
            if translate_progress is not None:
                # The start sample marks the step's own clock: translation runs beside the
                # on-screen read, so its elapsed must not be measured from either join.
                translate_progress(0, 0)
            with timing.timed("translate_chunks"):
                translated = translate_segments(
                    to_translate,
                    translator,
                    target_lang=target_tag,
                    output_path=work_dir / TRANSLATED_FILENAME,
                    context=head.scene_context,
                    glossary=head.glossary.pairs,
                    on_progress=translate_progress,
                )
            report("translate")
            entries.update(translated.entries)
            translation = TranslationResult(
                source_lang=translated.source_lang,
                target_lang=translated.target_lang,
                entries=dict(entries),
                chunks=translated.chunks,
                calls=translated.calls,
                fingerprint=translated.fingerprint,
            )
        else:
            entries.update(loaded_translation.entries)
            translation = TranslationResult(
                source_lang=loaded_translation.source_lang,
                target_lang=loaded_translation.target_lang,
                entries=dict(entries),
                chunks=loaded_translation.chunks,
                calls=loaded_translation.calls,
                fingerprint=loaded_translation.fingerprint,
            )
    else:
        translation = TranslationResult(
            source_lang=_source_tag(kept),
            target_lang=target_tag,
            entries=entries,
            chunks=(),
            calls=0,
        )

    # The final-output audit's text check: the subtitle text of every translated line is
    # shown beside the recognised source line in one gateway call; a flagged line is asked
    # of the translator again with the reason as feedback, and the new text replaces it
    # only when it differs. A line with no text at all is flagged without a call. A line
    # written as spoken (already in the target language) is not reviewed: its subtitle is
    # its source by design.
    audit_flags = list(head.audit)
    glossary_rows = tuple(
        GlossaryRow(entry.source_term, entry.target_term, entry.note)
        for entry in head.glossary.entries
    )
    target_language = str(target.name)
    text_flags: tuple[AuditFlag, ...] = ()
    retranslate: tuple[EarlierFlag, ...] = ()
    if to_translate:
        with timing.timed("audit_text"):
            text_flags, retranslate = audit_text(
                to_translate,
                translation.translations,
                reviewer=reviewer,
                context=head.scene_context,
                target_language=target_language,
                glossary=glossary_rows,
            )
    audit_flags.extend(text_flags)
    changed_text = False
    if retranslate and translator is not None:
        order = [segment.id for segment in kept]
        by_id = {item.id: item for item in kept}
        initial_texts = translation.translations
        work: list[tuple[EarlierFlag, Segment, list[str]]] = []
        for task in retranslate:
            segment = by_id.get(task.line_id)
            if segment is None:
                continue
            position = order.index(task.line_id)
            previous = [
                initial_texts.get(earlier, segment.text)
                for earlier in order[max(0, position - PREVIOUS_LINE_LIMIT) : position]
            ]
            work.append((task, segment, previous))

        def retranslate_one(
            item: tuple[EarlierFlag, Segment, list[str]],
        ) -> tuple[int, str | None, int, bool]:
            task, segment, previous = item
            line_id = task.line_id
            current = initial_texts.get(line_id, segment.text)
            feedback = task.reason
            latest: str | None = None
            replacements = 0
            fixed = False
            # Each re-translation goes back to the reviewer: a text is accepted only when
            # the reviewer no longer flags the line, not merely because it changed. The
            # recheck sees the candidate line, its neighbours and the transcript lines
            # carrying glossary rows of the flagged row's kind, and it answers the
            # earlier flag (`task`). Up to AUDIT_RETRY_LIMIT tries; a line still flagged
            # afterwards, or one whose recheck contradicts the earlier correction (the
            # text cannot settle the choice), is left unfixed for the rescue tool.
            for _attempt in range(AUDIT_RETRY_LIMIT):
                with timing.timed("retranslate_line"):
                    replacement = retranslate_line(
                        segment,
                        translator,
                        target_lang=target_tag,
                        current=current,
                        feedback=feedback,
                        context=head.scene_context,
                        glossary=head.glossary.pairs,
                        previous_lines=previous,
                    )
                if replacement is None:
                    break
                current = replacement
                latest = replacement
                replacements += 1
                if reviewer is None:
                    fixed = True
                    break
                recheck_texts = dict(initial_texts)
                recheck_texts[line_id] = replacement
                evidence = recheck_evidence(
                    kept,
                    recheck_texts,
                    line_id,
                    earlier=task,
                    glossary=glossary_rows,
                )
                try:
                    with timing.timed("audit_recheck"):
                        recheck = reviewer.review(
                            evidence,
                            context=head.scene_context,
                            target_language=target_language,
                            glossary=glossary_rows,
                            earlier=task,
                        )
                except Exception:
                    fixed = True
                    break
                still = [flag for flag in recheck if flag.line_id == line_id]
                if not still:
                    fixed = True
                    break
                if correction_conflicts(task, still[0]):
                    break
                feedback = still[0].reason
            return line_id, latest, replacements, fixed

        if pool is None:
            retranslated = [retranslate_one(item) for item in work]
        else:
            retranslated = pool.map_ordered(work, retranslate_one)
        added_calls = 0
        for line_id, latest, replacements, fixed in retranslated:
            if replacements == 0 or latest is None:
                continue
            entries[line_id] = TranslationEntry(text=latest, chunk=0, attempt=FALLBACK_ATTEMPT)
            added_calls += replacements
            changed_text = True
            if fixed:
                audit_flags = list(mark_fixed(audit_flags, line_id, FIX_TRANSLATED))
        if added_calls:
            translation = TranslationResult(
                source_lang=translation.source_lang,
                target_lang=translation.target_lang,
                entries=dict(entries),
                chunks=translation.chunks,
                calls=translation.calls + added_calls,
                fingerprint=translation.fingerprint,
            )
    if changed_text:
        _write_translated(translation)

    # The rescue tool: a bounded orchestrator loop over the lines the audit flagged and
    # left unfixed, with the audio (listen) and the translator (translate) as its two
    # tools. It runs after the automatic re-translation and before fit, so an accepted
    # text is what fit and write produce; a line the loop gives up on, or one whose
    # model or tool fails, keeps the text the audit left and its flag unfixed. A
    # same-language target builds no translator, and its tools still listen and accept.
    rescue: RescueTools | None = rescue_tools
    if rescue is None and head.listener is not None:
        rescue = ListenAndTranslate(
            head.listener,
            translator,
            target_lang=target_tag,
            context=head.scene_context,
            glossary=head.glossary.pairs,
        )
    if rescue_model is not None and rescue is not None:
        pending = rescuable(audit_flags)
        if pending:
            with timing.timed("rescue_loop"):
                accepted, outcomes = rescue_lines(
                    kept,
                    translation.translations,
                    pending,
                    tools=rescue,
                    model=rescue_model,
                    pool=pool,
                    decode_gate=decode_gate,
                )
            if accepted:
                for line_id, text in accepted.items():
                    entries[line_id] = TranslationEntry(
                        text=text, chunk=0, attempt=FALLBACK_ATTEMPT
                    )
                    audit_flags = list(mark_fixed(audit_flags, line_id, FIX_RESCUED))
                translation = TranslationResult(
                    source_lang=translation.source_lang,
                    target_lang=translation.target_lang,
                    entries=dict(entries),
                    chunks=translation.chunks,
                    calls=translation.calls + sum(outcome.steps for outcome in outcomes),
                    fingerprint=translation.fingerprint,
                )
                # A same-language target has nothing to translate, so it runs no
                # translation stage and writes no translated.json; the rescued text
                # reaches the cues and the SRT through the fit stage.
                _write_translated(translation)

    # The on-screen read has been running beside translation, review, re-translation and
    # rescue; join it here, before fit and before the QA report exists. Its own stage
    # report was made by its worker when the read finished, so only the result is joined.
    onscreen_result: OnscreenResult | None = None
    if onscreen_job is not None:
        onscreen_result = onscreen_job.wait()

    policy = CuePolicy(**cue.model_dump())
    fit_glossary = head.glossary.targets if to_translate else ()
    fingerprint = cue_fingerprint(
        kept,
        translation.translations,
        policy,
        fit_glossary,
    )
    fitted: FitResult | None = load_cues(work_dir, fingerprint=fingerprint) if reuse else None
    ran_fit = fitted is None
    if fitted is None:
        with timing.timed("fit"):
            fitted = fit_cues(
                kept,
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

    # The audit's coverage checks need the finished cues: every kept line must sit under a
    # cue and every cue over a kept line. Coverage flags left unfixed are offered to the
    # rescue helper like the audit's meaning flags: an accepted text is fitted again, and
    # the coverage check is re-run, so a flag records `rescued` only when the new text
    # leaves the line under a cue.
    coverage = audit_cues(kept, fitted.cues)
    offered = rescuable(coverage)
    if rescue_model is not None and rescue is not None and offered:
        with timing.timed("rescue_loop"):
            accepted, outcomes = rescue_lines(
                kept,
                translation.translations,
                offered,
                tools=rescue,
                model=rescue_model,
                pool=pool,
                decode_gate=decode_gate,
            )
        if accepted:
            for line_id, text in accepted.items():
                entries[line_id] = TranslationEntry(text=text, chunk=0, attempt=FALLBACK_ATTEMPT)
            translation = TranslationResult(
                source_lang=translation.source_lang,
                target_lang=translation.target_lang,
                entries=dict(entries),
                chunks=translation.chunks,
                calls=translation.calls + sum(outcome.steps for outcome in outcomes),
                fingerprint=translation.fingerprint,
            )
            # Same-language targets write no translated.json, as above.
            _write_translated(translation)
            fingerprint = cue_fingerprint(
                kept,
                translation.translations,
                policy,
                fit_glossary,
            )
            with timing.timed("fit"):
                fitted = fit_cues(
                    kept,
                    translation.translations,
                    policy,
                    condenser=condenser,
                    glossary=fit_glossary,
                )
            write_json(
                work_dir / CUES_FILENAME,
                {
                    "cues": [finished.to_dict() for finished in fitted.cues],
                    "adjustments": [adjustment.to_dict() for adjustment in fitted.adjustments],
                    "fingerprint": fingerprint,
                },
            )
            fresh = audit_cues(kept, fitted.cues)
            uncovered = {flag.line_id for flag in fresh if flag.kind == AUDIT_UNCOVERED}
            rescued = tuple(
                replace(flag, fix=FIX_RESCUED)
                for flag in offered
                if flag.line_id in accepted and flag.line_id not in uncovered
            )
            coverage = (*fresh, *rescued)
    audit_flags.extend(coverage)

    stem = deliverable_stem(job.input_path, target.tag, deliverables.naming)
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

    repair_by_id = {outcome.line_id: outcome for outcome in head.repairs}
    flagged: tuple[tuple[int, str, str, str, str], ...] = tuple(
        (
            flag.line_id,
            flag.reason,
            flag.term,
            flag.rendering,
            repair_by_id[flag.line_id].chosen if flag.line_id in repair_by_id else "",
        )
        for flag in head.flagged
    )
    qa: dict[str, Any] = measure_qa(
        fitted.cues,
        kept,
        source_tag=_source_tag(kept),
        target_tag=target_tag,
        device=head.device,
        model=head.model,
        glossary=head.glossary.pairs if to_translate else (),
        untranslated=translation.failed_ids,
        disagreements=head.disagreements,
        onset_ms=first_speech_onset_ms(head.audio.path),
        offset_ms=head.probe.start_offset_ms,
        glossary_warning=head.glossary_warning,
        dropped=routing.dropped,
        flagged=flagged,
        audit=tuple(audit_flags),
    )
    if onscreen_result is not None:
        block = onscreen_result.qa.to_dict()
        block["untranslated_attribution"] = sum(
            1 for card in onscreen_result.cards if card.kind == "attribution"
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
        segments=kept,
        glossary=head.glossary,
        translation=translation,
        fit=fitted,
        srt_path=written.get("srt"),
        qa_path=qa_path,
        disagreements=head.disagreements,
        onscreen=onscreen_result,
        ass_path=written.get("ass"),
        work_dir=work_dir,
        dropped=routing.dropped,
        flagged=flagged,
        audit=tuple(audit_flags),
    )


def _target_cue(target: LanguageProfile) -> CueSettings:
    """The cue policy a target gets when the caller passes none: its own profile's."""
    return target.cue


def _profiles(
    profiles: Mapping[str, LanguageProfile] | None,
    targets: Sequence[LanguageProfile],
) -> dict[str, LanguageProfile]:
    """The shipped profiles a run routes against: the registry plus any injected target."""
    mapping: dict[str, LanguageProfile] = {
        str(profile.tag): profile for profile in REGISTRY.profiles.values()
    }
    if profiles is not None:
        mapping = {tag.strip().lower(): profile for tag, profile in profiles.items()}
    for target in targets:
        mapping.setdefault(str(target.tag), target)
    return mapping


def _start_onscreen(
    onscreen: OnscreenStage | None,
    head: _Head,
    *,
    on_progress: ProgressSink | None,
    on_stage: StageCallback | None,
) -> _OnscreenRun | None:
    """Build the on-screen worker for this job and start it; None with no stage."""
    if onscreen is None:
        return None
    ocr = onscreen.ocr
    if ocr is None and onscreen.ocr_for is not None and onscreen.engine != EngineName.OFF:
        ocr = onscreen.ocr_for(head.reference)
    onscreen_progress = _progress_callback(on_progress, "onscreen")
    if onscreen_progress is not None:
        # The start sample opens the step's own clock before the read begins, so its
        # elapsed is the read's duration even while translation runs beside it.
        onscreen_progress(0, 0)
    run = _OnscreenRun(
        probe=head.probe,
        segments=head.kept,
        job_dir=head.job.job_dir,
        profile=head.reference,
        engine=onscreen.engine,
        ocr=ocr,
        frames=onscreen.frames,
        on_progress=onscreen_progress,
        report=_reporter(on_stage),
    )
    run.start()
    return run


def run_targets(
    job: JobConfig,
    *,
    targets: Sequence[LanguageProfile],
    transcriber: Transcriber,
    profiles: Mapping[str, LanguageProfile] | None = None,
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
    labeller: LanguageLabeller | None = None,
    detector: LanguageDetector | None = None,
    localizer: LineLocalizer | None = None,
    picker: MeaningPicker | None = None,
    repairer: Repairer | None = None,
    language_auditor: LanguageAuditor | None = None,
    reviewer: OutputReviewer | None = None,
    rescue_model: RescueModel | None = None,
    rescue_tools: RescueTools | None = None,
    language_tag_for: Callable[[str], str | None] | None = None,
    on_progress: ProgressSink | None = None,
) -> RunSet:
    """Run recognition once and translate, fit and write once per target.

    Recognition decodes once without a forced language, every decoded line is labelled
    and routed against the target set, and each target translates only the kept lines
    whose language differs from its own. `translator_for` builds one translator per target
    and is called only for a target that has a line to translate; a target whose lines are
    all already in its language runs the same-language path with no call. `cue_for`
    answers the cue values the fit stage uses for a tag, which is how the settings object
    reaches it; the target's own profile answers when the caller passes none. `on_target`
    receives each finished target's result after its artifacts are committed, and
    `checkpoint` runs before the first target and again after that handoff, so a caller
    can emit a finished target's deliverables and then stop a multi-target job between
    targets without the pipeline knowing what a signal is.

    An engine this build does not run is refused here, before the job directory exists and
    before a frame is decoded, so a refused setting costs nothing and sends no picture
    anywhere.
    """
    if onscreen is not None:
        resolve_engine(onscreen.engine)
    target_list = tuple(targets)
    if not target_list:
        raise RunError("a job needs at least one target language")
    target_tags = tuple(str(target.tag) for target in target_list)
    if job.target_lang != target_tags[0]:
        raise RunError(
            f"the job asks for target {job.target_lang}, but this run starts with {target_tags[0]}"
        )
    profile_map = _profiles(profiles, target_list)
    job.job_dir.mkdir(parents=True, exist_ok=True)
    timing.reset()
    reset_limiters()
    try:
        with WorkPool(POOL_WORKERS) as pool:
            decode_gate = DecodeGate()
            onscreen_run: _OnscreenRun | None = None
            try:
                with JobLock(job.job_dir):
                    head = _head(
                        job,
                        transcriber=transcriber,
                        nominator=nominator,
                        profiles=profile_map,
                        targets=target_tags,
                        fallback=target_list[0],
                        runner=runner,
                        on_stage=on_stage,
                        source_path=source_path,
                        labeller=labeller,
                        detector=detector,
                        localizer=localizer,
                        picker=picker,
                        repairer=repairer,
                        language_auditor=language_auditor,
                        language_tag_for=language_tag_for,
                        on_progress=on_progress,
                        pool=pool,
                        decode_gate=decode_gate,
                    )
                    onscreen_run = _start_onscreen(
                        onscreen, head, on_progress=on_progress, on_stage=on_stage
                    )
                    shared = len(target_list) > 1
                    results: list[RunResult] = []
                    if checkpoint is not None:
                        checkpoint()
                    for target in target_list:
                        tag = str(target.tag)
                        routing = _route(job, head.segments, targets=(tag,), shipped=head.shipped)
                        translator: Translator | None = None
                        if _needs_translation(routing.kept, (tag,), head.shipped):
                            if translator_for is None:
                                raise RunError(
                                    f"the target {tag} needs a translator for the speech"
                                    " in this file"
                                )
                            translator = translator_for(target)
                        result = _tail(
                            head,
                            job=replace(job, target_lang=tag),
                            routing=routing,
                            target=target,
                            translator=translator,
                            cue=(cue_for or _target_cue)(target),
                            condenser=condenser,
                            on_stage=on_stage,
                            work_dir=job.job_dir / tag if shared else job.job_dir,
                            deliverables=deliverables or Deliverables(job.input_path.parent),
                            reviewer=reviewer,
                            rescue_model=rescue_model,
                            rescue_tools=rescue_tools,
                            on_progress=on_progress,
                            pool=pool,
                            decode_gate=decode_gate,
                            onscreen_job=onscreen_run,
                        )
                        results.append(result)
                        if on_target is not None:
                            on_target(result)
                        if checkpoint is not None:
                            checkpoint()
                    timing.write(job.job_dir)
                    return RunSet(
                        job=head.job,
                        probe=head.probe,
                        audio=head.audio,
                        segments=head.segments,
                        glossary=head.glossary,
                        onscreen=results[0].onscreen if results else None,
                        disagreements=head.disagreements,
                        targets=tuple(results),
                    )
            finally:
                if onscreen_run is not None:
                    onscreen_run.close()
    except JobLockedError as error:
        raise JobHeldError(str(error)) from error


def run_job(
    job: JobConfig,
    *,
    transcriber: Transcriber,
    translator: Translator | None,
    nominator: TermNominator | None = None,
    pair: LanguagePair | None = None,
    target: LanguageProfile | None = None,
    profiles: Mapping[str, LanguageProfile] | None = None,
    cue: CueSettings | None = None,
    runner: Runner | None = None,
    condenser: CondenseHook | None = None,
    on_stage: StageCallback | None = None,
    onscreen: OnscreenStage | None = None,
    source_path: Path | None = None,
    labeller: LanguageLabeller | None = None,
    detector: LanguageDetector | None = None,
    localizer: LineLocalizer | None = None,
    picker: MeaningPicker | None = None,
    repairer: Repairer | None = None,
    language_auditor: LanguageAuditor | None = None,
    reviewer: OutputReviewer | None = None,
    rescue_model: RescueModel | None = None,
    rescue_tools: RescueTools | None = None,
    language_tag_for: Callable[[str], str | None] | None = None,
    on_progress: ProgressSink | None = None,
) -> RunResult:
    """Run one job into its own directory, refusing a second live run.

    This is the single-target shape the pipeline's own tests and the job-file contract
    drive: the subtitle lands beside the video and the working files stay in the job
    directory. The CLI writes the deliverables a person keeps through `run_targets`, which
    is the same head and tail. `pair` is accepted as the target profile plus one reference
    profile placed in the routing table; neither half decides which lines are kept or which
    profile the on-screen stage reads, because routing reads every line's label.
    """
    if onscreen is not None:
        resolve_engine(onscreen.engine)
    resolved_target = target if target is not None else pair.target if pair is not None else None
    if resolved_target is None:
        resolved_target = REGISTRY.profile(job.target_lang)
    if job.target_lang != str(resolved_target.tag):
        raise RunError(
            f"the job asks for target {job.target_lang}, but this run carries {resolved_target.tag}"
        )
    reference = pair.source if pair is not None else resolved_target
    profile_map = _profiles(profiles, (resolved_target,))
    profile_map.setdefault(str(reference.tag), reference)
    resolved_cue = resolved_target.cue if cue is None else cue
    job.job_dir.mkdir(parents=True, exist_ok=True)
    timing.reset()
    reset_limiters()
    try:
        with WorkPool(POOL_WORKERS) as pool:
            decode_gate = DecodeGate()
            onscreen_run: _OnscreenRun | None = None
            try:
                with JobLock(job.job_dir):
                    head = _head(
                        job,
                        transcriber=transcriber,
                        nominator=nominator,
                        profiles=profile_map,
                        targets=(str(resolved_target.tag),),
                        fallback=resolved_target,
                        runner=runner,
                        on_stage=on_stage,
                        source_path=source_path,
                        labeller=labeller,
                        detector=detector,
                        localizer=localizer,
                        picker=picker,
                        repairer=repairer,
                        language_auditor=language_auditor,
                        language_tag_for=language_tag_for,
                        on_progress=on_progress,
                        pool=pool,
                        decode_gate=decode_gate,
                    )
                    onscreen_run = _start_onscreen(
                        onscreen, head, on_progress=on_progress, on_stage=on_stage
                    )
                    routing = _route(
                        job,
                        head.segments,
                        targets=(str(resolved_target.tag),),
                        shipped=head.shipped,
                    )
                    result = _tail(
                        head,
                        job=job,
                        routing=routing,
                        target=resolved_target,
                        translator=translator,
                        cue=resolved_cue,
                        condenser=condenser,
                        on_stage=on_stage,
                        work_dir=job.job_dir,
                        deliverables=Deliverables(job.input_path.parent, ("srt",)),
                        reviewer=reviewer,
                        rescue_model=rescue_model,
                        rescue_tools=rescue_tools,
                        on_progress=on_progress,
                        pool=pool,
                        decode_gate=decode_gate,
                        onscreen_job=onscreen_run,
                    )
                    timing.write(job.job_dir)
                    return result
            finally:
                if onscreen_run is not None:
                    onscreen_run.close()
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
