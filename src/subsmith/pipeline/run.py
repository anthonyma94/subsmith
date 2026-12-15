"""One job, one directory: probe, extract, transcribe twice, glossary, translate, fit, write.

This is the headless chain the CLI and (later) the worker process both drive. It owns the
order and nothing else: every stage is its own module, every heavy dependency arrives
through a seam, and the job directory it leaves behind is the evidence.

Two decisions live here because they span stages:

- The container offset is recorded once at probe and applied to the SRT at write time
  only, so `cues.json` stays on the audio timeline.
- The second recognition pass runs with the glossary as hotwords, and a segment
  the two passes disagree about keeps the pass-two spelling while the disagreement is
  noted in the QA report.

A fixture with no recognition is refused by name before anything is written: an
empty SRT is a failure the user cannot see, so it must not be produced.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from subsmith.languages.profile import CueSettings, LanguagePair
from subsmith.onscreen.run import OnscreenResult, OnscreenStage, resolve_engine, run_onscreen
from subsmith.paths import JobLock, JobLockedError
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
from subsmith.pipeline.ingest import AudioFile, Runner, ingest
from subsmith.pipeline.output import (
    CUES_FILENAME,
    QA_FILENAME,
    SEGMENTS_FILENAME,
    first_speech_onset_ms,
    measure_qa,
    write_artifacts,
    write_json,
)
from subsmith.pipeline.protocols import TermNominator, Transcriber, Translator
from subsmith.pipeline.srt import write_srt
from subsmith.pipeline.translate import TRANSLATED_FILENAME, TranslationResult, translate_segments
from subsmith.pipeline.types import (
    PASS_ONE,
    PASS_TWO,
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

StageCallback = Callable[[str, str], None]


class RunError(RuntimeError):
    """A job cannot produce a subtitle file a person should receive."""


class EmptyTranscriptError(RunError):
    """Recognition returned nothing, so there is no cue to write."""


@dataclass(frozen=True, slots=True)
class RunResult:
    """What one finished job left behind, for the caller and for the report."""

    job: JobConfig
    probe: Probe
    audio: AudioFile
    segments: tuple[Segment, ...]
    glossary: Glossary
    translation: TranslationResult
    fit: FitResult
    srt_path: Path
    qa_path: Path
    disagreements: tuple[int, ...]
    onscreen: OnscreenResult | None = None

    @property
    def paths(self) -> dict[str, Path]:
        """Every artifact of the job, by name, for a caller that wants to list them."""
        paths = {
            "job": self.job.job_dir / JOB_FILENAME,
            "probe": self.job.job_dir / "probe.json",
            "audio": self.audio.path,
            "segments": self.job.job_dir / SEGMENTS_FILENAME,
            "glossary": self.job.job_dir / GLOSSARY_FILENAME,
            "translated": self.job.job_dir / TRANSLATED_FILENAME,
            "cues": self.job.job_dir / CUES_FILENAME,
            "qa": self.qa_path,
            "srt": self.srt_path,
        }
        if self.onscreen is not None:
            paths["onscreen"] = self.onscreen.path
        return paths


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


def _run_job(
    job: JobConfig,
    *,
    transcriber: Transcriber,
    translator: Translator,
    nominator: TermNominator | None = None,
    pair: LanguagePair,
    cue: CueSettings,
    runner: Runner | None = None,
    condenser: CondenseHook | None = None,
    on_stage: StageCallback | None = None,
    onscreen: OnscreenStage | None = None,
    source_path: Path | None = None,
) -> RunResult:
    """Run the whole chain for one job description and return what it wrote."""
    job_dir = job.job_dir
    job_dir.mkdir(parents=True, exist_ok=True)
    report = _reporter(on_stage)
    snapshot = (job_dir / JOB_FILENAME).resolve()
    source = source_path.resolve() if source_path is not None else None
    if source != snapshot:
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
    )
    report("probe")
    report("extract")

    language = pair.source.whisper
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

    # The picture's text is read once the speech that classifies it exists, and before
    # translation, which is where the cards it keeps would go next.
    onscreen_result: OnscreenResult | None = None
    if onscreen is not None:
        onscreen_result = run_onscreen(
            ingested.probe,
            segments,
            job_dir,
            profile=pair.source,
            engine=onscreen.engine,
            ocr=onscreen.ocr,
            frames=onscreen.frames,
        )
        report("onscreen")

    translation = translate_segments(
        segments,
        translator,
        source_lang=job.source_lang,
        target_lang=job.target_lang,
        output_path=job_dir / TRANSLATED_FILENAME,
        context=job.context,
        glossary=glossary.pairs,
    )
    report("translate")

    policy = CuePolicy(**cue.model_dump())
    fitted = fit_cues(
        segments,
        translation.translations,
        policy,
        condenser=condenser,
        glossary=glossary.targets,
    )
    report("fit")

    write_artifacts(
        job_dir,
        segments=segments,
        cues=fitted.cues,
        adjustments=fitted.adjustments,
    )
    srt_path = write_srt(
        fitted.cues,
        job_dir / f"{job.input_path.stem}.{job.target_lang}.srt",
        offset_ms=ingested.probe.start_offset_ms,
        overwrite=job.overwrite,
    )
    report("write")

    qa: dict[str, Any] = measure_qa(
        fitted.cues,
        segments,
        device=transcriber.device,
        model=transcriber.model,
        glossary=glossary.pairs,
        untranslated=translation.failed_ids,
        disagreements=disagreements,
        onset_ms=first_speech_onset_ms(ingested.audio.path),
        offset_ms=ingested.probe.start_offset_ms,
        glossary_warning=glossary_warning,
    )
    if onscreen_result is not None:
        qa["onscreen"] = onscreen_result.qa.to_dict()
    qa_path = write_json(job_dir / QA_FILENAME, qa)

    return RunResult(
        job=job,
        probe=ingested.probe,
        audio=ingested.audio,
        segments=segments,
        glossary=glossary,
        translation=translation,
        fit=fitted,
        srt_path=srt_path,
        qa_path=qa_path,
        disagreements=disagreements,
        onscreen=onscreen_result,
    )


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
) -> RunResult:
    """Run one job under its directory's lock, refusing a second live run.

    `cue` is the four numbers the fit stage fits against: the caller passes the target
    language's table from the in-memory settings (`settings.cue_for(job.target_lang)`),
    and the target profile's own numbers stand in when it passes none.
    
    An engine this build does not run is refused here, before the job directory exists and
    before a frame is decoded, so a refused setting costs nothing and sends no picture
    anywhere.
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
            return _run_job(
                job,
                transcriber=transcriber,
                translator=translator,
                nominator=nominator,
                pair=pair,
                cue=resolved_cue,
                runner=runner,
                condenser=condenser,
                on_stage=on_stage,
                onscreen=onscreen,
                source_path=source_path,
            )
    except JobLockedError as error:
        raise RunError(str(error)) from error


__all__ = [
    "JOB_FILENAME",
    "STAGES",
    "EmptyTranscriptError",
    "RunError",
    "RunResult",
    "StageCallback",
    "merge_passes",
    "run_job",
]
