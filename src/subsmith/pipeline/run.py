"""One job, one directory: probe, extract, transcribe twice, glossary, translate, fit, write.

This is the headless chain the CLI and (later) the worker process both drive. It owns the
order and nothing else: every stage is a lane module, every heavy dependency arrives
through a seam, and the job directory it leaves behind is the evidence.

Two decisions live here because they span lanes:

- The container offset is recorded once at probe and applied to the SRT at write time
  only (IN1.5, FT5.7), so `cues.json` stays on the audio timeline.
- The second recognition pass runs with the glossary as hotwords (TR2.6), and a segment
  the two passes disagree about keeps the pass-two spelling while the disagreement is
  noted in the QA report (TR2.3).

A fixture with no recognition is refused by name before anything is written (TR2.4): an
empty SRT is a failure the user cannot see, so it must not be produced.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from subsmith.languages.profile import LanguagePair
from subsmith.pipeline.cues import CondenseHook, CuePolicy, FitResult, fit_cues
from subsmith.pipeline.glossary import (
    GLOSSARY_FILENAME,
    Glossary,
    extract_candidates,
    load_glossary,
    merge_glossary,
    request_renderings,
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
from subsmith.pipeline.protocols import Transcriber, TranslationRequest, TranslationUnit, Translator
from subsmith.pipeline.srt import write_srt
from subsmith.pipeline.translate import (
    TRANSLATED_FILENAME,
    TranslationError,
    TranslationResult,
    translate_segments,
)
from subsmith.pipeline.types import PASS_ONE, PASS_TWO, JobConfig, Probe, Segment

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

# The id a condense request carries. One cue, one unit, and the answer is read back under
# the same key; the cue's own id stays out of it because a condense rewrites text only.
CONDENSE_UNIT_ID = 1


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


def condense_instruction(policy: CuePolicy) -> str:
    """What a condense request asks for, in the profile's own numbers (FT5.6).

    `TranslationRequest` has no condense field, so the instruction travels in `context`,
    the one free-text slot the prompt composer renders. It states the budget and the two
    things a condense may not lose; whether the answer obeys is judged in `cues.condense`.
    """
    budget = policy.max_lines * policy.max_chars_per_line
    return (
        "Condense the single subtitle line in this request so it fits"
        f" {policy.max_lines} line(s) of at most {policy.max_chars_per_line} characters"
        f" ({budget} characters in total), reading at no more than {policy.max_cps:g}"
        " characters per second. Keep every number, name and glossary term exactly as it"
        " is written. Answer with one JSON object keyed by the id you were given."
    )


def endpoint_condenser(translator: Translator, pair: LanguagePair) -> CondenseHook:
    """The `CondenseHook` a job uses when the caller injects none.

    One request, one unit, holding exactly the cue's translated line; its answer is the
    candidate the fit chain judges. A request that could not be answered, or an answer
    that is not a string under the requested id, is `None`: no candidate, so the chain
    falls through to `trim` and that trim is logged rather than the job failing.
    """

    def ask(text: str, policy: CuePolicy) -> str | None:
        request = TranslationRequest(
            units=(TranslationUnit(id=CONDENSE_UNIT_ID, text=text),),
            source_lang=pair.source.code,
            target_lang=pair.target.code,
            context=condense_instruction(policy),
        )
        try:
            answer = translator.translate(request)
        except TranslationError:
            return None
        candidate = answer.get(str(CONDENSE_UNIT_ID))
        return candidate if isinstance(candidate, str) else None

    return ask


def run_job(
    job: JobConfig,
    *,
    transcriber: Transcriber,
    translator: Translator,
    pair: LanguagePair,
    runner: Runner | None = None,
    condenser: CondenseHook | None = None,
    on_stage: StageCallback | None = None,
) -> RunResult:
    """Run the whole chain for one job description and return what it wrote."""
    if job.source_lang != pair.source.code or job.target_lang != pair.target.code:
        raise RunError(
            f"the job asks for {job.source_lang}->{job.target_lang}, but this pair is"
            f" {pair.source.code}->{pair.target.code}"
        )
    job_dir = job.job_dir
    job_dir.mkdir(parents=True, exist_ok=True)
    report = _reporter(on_stage)
    write_json(job_dir / JOB_FILENAME, job.to_dict())

    # Probe and extraction are one call because ingest commits them together: probe.json
    # exists only if the audio beside it passed verification (IN1.4, IN1.6, IN1.7).
    ingested = ingest(
        job.input_path,
        job_dir,
        device=transcriber.device,
        model=transcriber.model,
        runner=runner,
    )
    report("probe")
    report("extract")

    language = pair.source.whisper_language
    first_pass = tuple(
        transcriber.transcribe(ingested.audio.path, language=language, pass_index=PASS_ONE)
    )
    if not first_pass:
        raise EmptyTranscriptError(
            f"no speech was recognized in {job.input_path}; the file is silent or carries"
            " no speech, so no subtitle file was written"
        )
    report("transcribe")

    existing = load_glossary(job_dir / GLOSSARY_FILENAME)
    candidates = extract_candidates(first_pass)
    glossary = merge_glossary(existing, candidates)
    # GL3.3: the target renderings are asked for once per batch, after pass one and
    # before the file is written, so pass two and every translation chunk see them.
    # Only the terms this run added are asked about; a loaded row is never rewritten.
    known = {entry.source_term for entry in existing.entries}
    glossary = request_renderings(
        glossary,
        translator,
        source_lang=job.source_lang,
        target_lang=job.target_lang,
        context=job.context,
        terms=[term for term in candidates if term not in known],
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
    if condenser is None:
        # Lane 05 step 4: a cue that still overflows asks for one shorter line before any
        # trim. An injected condenser stays the caller's, so a test or a worker can own it.
        condenser = endpoint_condenser(translator, pair)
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
    )


__all__ = [
    "CONDENSE_UNIT_ID",
    "JOB_FILENAME",
    "STAGES",
    "EmptyTranscriptError",
    "RunError",
    "RunResult",
    "StageCallback",
    "condense_instruction",
    "endpoint_condenser",
    "merge_passes",
    "run_job",
]
