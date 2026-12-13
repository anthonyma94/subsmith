"""One job, one directory: probe, extract, transcribe twice, glossary, translate, fit, write.

This is the headless chain the CLI and (later) the worker process both drive. It owns the
order and nothing else: every stage is its own module, every heavy dependency arrives
through a seam, and the job directory it leaves behind is the evidence.

Three decisions live here because they span stages:

- The container offset is recorded once at probe and applied to the SRT at write time
  only (IN1.5, FT5.7), so `cues.json` stays on the audio timeline.
- The second recognition pass runs with the glossary as hotwords (TR2.6), and a segment
  the two passes disagree about keeps the pass-two spelling while the disagreement is
  noted in the QA report (TR2.3).
- A matching embedded text track replaces recognition (IN1.3). Its own cues are the
  delivered cues, translated per cue and written with the track's times and no display
  offset, so the recognition pass, the glossary nomination and the fit stage do not run;
  a job on that path reports `probe`, `extract`, `translate` and `write`.

A fixture with no recognition is refused by name before anything is written (TR2.4): an
empty SRT is a failure the user cannot see, so it must not be produced.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from subsmith.languages.profile import LanguagePair
from subsmith.paths import JobLock, JobLockedError
from subsmith.pipeline.cues import CondenseHook, CuePolicy, FitResult, fit_cues
from subsmith.pipeline.embedded import (
    EmbeddedError,
    TrackCue,
    fold_empty_cues,
    read_track_cues,
    segments_for_translation,
    shape_cues,
    source_is_usable,
)
from subsmith.pipeline.glossary import (
    GLOSSARY_FILENAME,
    Glossary,
    NominatedTerm,
    NominatorError,
    load_glossary,
    merge_glossary,
    write_glossary,
)
from subsmith.pipeline.ingest import AudioFile, IngestResult, Runner, ingest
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
    "translate",
    "fit",
    "write",
)

StageCallback = Callable[[str, str], None]


class RunError(RuntimeError):
    """A job cannot produce a subtitle file a person should receive."""


class EmptyTranscriptError(RunError):
    """TR2.4: recognition returned nothing, so there is no cue to write."""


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
    # IN1.3: the cues came from the container's own track, so nothing listened to the
    # audio. `source_declined` carries the reason no embedded track was used: none matched
    # the source language, the conversion could not be read back, or the track did not
    # carry the dialogue (the coverage floor). It is empty only when a track was used.
    skips_recognition: bool = False
    source_declined: str = ""

    @property
    def paths(self) -> dict[str, Path]:
        """Every artifact of the job, by name, for a caller that wants to list them."""
        return {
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


def merge_passes(
    pass_one: Sequence[Segment], pass_two: Sequence[Segment]
) -> tuple[tuple[Segment, ...], tuple[int, ...]]:
    """TR2.3: keep agreement, take the glossary pass's spelling on a disagreement.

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
    runner: Runner | None = None,
    condenser: CondenseHook | None = None,
    on_stage: StageCallback | None = None,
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
    # exists only if the audio beside it passed verification (IN1.4, IN1.6, IN1.7). The
    # source language goes in so a container that already carries the dialogue as text can
    # replace recognition (IN1.3).
    ingested = ingest(
        job.input_path,
        job_dir,
        device=transcriber.device,
        model=transcriber.model,
        runner=runner,
        source_lang=job.source_lang,
    )
    report("probe")
    report("extract")

    source_declined = ingested.source_declined
    if ingested.source is not None:
        try:
            cues = fold_empty_cues(read_track_cues(ingested.source.path))
        except EmbeddedError as error:
            # A conversion that cannot be read back is not worth dying over: the audio is
            # already extracted, so the job stays on the recognition path and records why.
            source_declined = str(error)
            cues = ()
        else:
            usable, declined = source_is_usable(cues, ingested.audio.duration_ms)
            if usable:
                return _embedded_job(
                    job,
                    ingested=ingested,
                    cues=cues,
                    translator=translator,
                    pair=pair,
                    report=report,
                )
            source_declined = declined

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

    policy = CuePolicy(**pair.target.cue.model_dump())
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
        source_declined=source_declined,
    )


def _embedded_job(
    job: JobConfig,
    *,
    ingested: IngestResult,
    cues: Sequence[TrackCue],
    translator: Translator,
    pair: LanguagePair,
    report: Callable[[str], None],
) -> RunResult:
    """Deliver the container's own cues, translated, with the track's own times (IN1.3).

    No recognition runs, so the glossary has no transcript to nominate terms from: the
    file on disk is loaded and passed to the translator as it stands. The cues are written
    with a zero display offset, because the converted track is already on the timeline an
    external subtitle is placed on; adding `probe.start_offset_ms` would shift every cue
    by the audio's lead-in (see `embedded.py`).
    """
    job_dir = job.job_dir
    segments = segments_for_translation(cues)
    glossary = load_glossary(job_dir / GLOSSARY_FILENAME)
    write_glossary(job_dir / GLOSSARY_FILENAME, glossary)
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

    policy = CuePolicy(**pair.target.cue.model_dump())
    delivered = shape_cues(cues, translation.translations, policy)
    adjustments = tuple(adjustment for cue in delivered for adjustment in cue.adjustments)
    fit = FitResult(cues=delivered, adjustments=adjustments)
    write_artifacts(job_dir, segments=segments, cues=delivered, adjustments=adjustments)
    srt_path = write_srt(
        delivered,
        job_dir / f"{job.input_path.stem}.{job.target_lang}.srt",
        offset_ms=0,
        overwrite=job.overwrite,
    )
    report("write")

    qa: dict[str, Any] = measure_qa(
        delivered,
        segments,
        device=ingested.probe.device,
        model=ingested.probe.model,
        glossary=glossary.pairs,
        untranslated=translation.failed_ids,
        onset_ms=first_speech_onset_ms(ingested.audio.path),
        offset_ms=0,
    )
    qa_path = write_json(job_dir / QA_FILENAME, qa)

    return RunResult(
        job=job,
        probe=ingested.probe,
        audio=ingested.audio,
        segments=segments,
        glossary=glossary,
        translation=translation,
        fit=fit,
        srt_path=srt_path,
        qa_path=qa_path,
        disagreements=(),
        skips_recognition=True,
    )


def run_job(
    job: JobConfig,
    *,
    transcriber: Transcriber,
    translator: Translator,
    nominator: TermNominator | None = None,
    pair: LanguagePair,
    runner: Runner | None = None,
    condenser: CondenseHook | None = None,
    on_stage: StageCallback | None = None,
    source_path: Path | None = None,
) -> RunResult:
    """Run one job under its directory's lock, refusing a second live run."""
    if job.source_lang != pair.source.tag or job.target_lang != pair.target.tag:
        raise RunError(
            f"the job asks for {job.source_lang}->{job.target_lang}, but this pair is"
            f" {pair.source.tag}->{pair.target.tag}"
        )
    job.job_dir.mkdir(parents=True, exist_ok=True)
    try:
        with JobLock(job.job_dir):
            return _run_job(
                job,
                transcriber=transcriber,
                translator=translator,
                nominator=nominator,
                pair=pair,
                runner=runner,
                condenser=condenser,
                on_stage=on_stage,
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
