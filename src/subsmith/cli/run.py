"""`subsmith-cli run`: a video or a job file into the deliverables the settings select.

`run <video>` builds a job from the settings file loaded once at start and the flags on the
command line; `run --job <file>` keeps the `job.json` contract and resolves relative paths
against the file's directory. Both go through one runner, so a scripted run and a typed one
cannot drift.

Exit codes follow the check script's contract: 0 the job finished, 1 the pipeline refused
the input (no audio, no speech, an existing file without `--overwrite`), 2 the job
description or the settings cannot be used, 4 the provider refused a request on content
policy, 130 interrupted.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, TextIO

from subsmith.cli import log
from subsmith.cli.interrupts import InterruptGuard
from subsmith.cli.progress import (
    ONSCREEN,
    PRELUDE_DEVICE,
    PRELUDE_ONSCREEN,
    Prelude,
    Progress,
    ProgressView,
    build_plan,
    format_duration,
    json_printer,
)
from subsmith.cuda_runtime import CudaError, prepare_cuda_runtime
from subsmith.languages import LanguagePair, LanguageRegistry, ProfileError
from subsmith.languages.profile import (
    CueSettings,
    LanguageProfile,
)
from subsmith.languages.profiles import REGISTRY
from subsmith.models import ModelError, resolve_for_pair
from subsmith.onscreen.device import ocr_fallback_warning, plan_ocr_device
from subsmith.onscreen.engine import OcrEngine
from subsmith.onscreen.frames import FfmpegFrameSource
from subsmith.onscreen.onnx_engine import OnnxOcrEngine
from subsmith.onscreen.run import OnscreenError, OnscreenStage, resolve_engine
from subsmith.paths import (
    AppPaths,
    app_paths,
    configure_model_cache,
    new_job_id,
    resolve_user_path,
)
from subsmith.pipeline.ass import AssError, AssExistsError
from subsmith.pipeline.cues import FitError
from subsmith.pipeline.glossary import GlossaryError, NominatedTerm
from subsmith.pipeline.ingest import (
    IngestError,
    MediaReading,
    NoAudioStreamError,
    Runner,
    read_media,
)
from subsmith.pipeline.interpretation import DroppedSpan, InterpretationError
from subsmith.pipeline.labelling import LabellerUnavailable
from subsmith.pipeline.localization import LocalizationUnavailable
from subsmith.pipeline.naming import Location, NameStyle, deliverable_directory
from subsmith.pipeline.openai_client import (
    OpenAIChatClient,
    OpenAILanguageLabeller,
    OpenAILineLocalizer,
    OpenAIMeaningPicker,
    OpenAIOutputReviewer,
    OpenAIRescueModel,
    OpenAITermNominator,
    OpenAITranslator,
    chat_client_from_settings,
)
from subsmith.pipeline.output import OutputError
from subsmith.pipeline.protocols import (
    LanguageDetector,
    LanguageLabeller,
    LineLocalizer,
    TermNominator,
    Transcriber,
    Translator,
)
from subsmith.pipeline.run import (
    Deliverables,
    JobHeldError,
    RunError,
    RunResult,
    StageCallback,
    StageProgress,
    run_targets,
)
from subsmith.pipeline.skip import Existing, decide
from subsmith.pipeline.srt import SrtError, SrtExistsError
from subsmith.pipeline.transcribe import FasterWhisperTranscriber, TranscriptionError
from subsmith.pipeline.translate import ProviderRefusal, TranslationError
from subsmith.pipeline.types import EngineName, FieldError, JobConfig, Segment
from subsmith.settings import Settings, SettingsError, load_settings

# Everything the pipeline itself can refuse: exit 1 with the reason, never a traceback.
PIPELINE_ERRORS = (
    RunError,
    IngestError,
    OnscreenError,
    SrtError,
    AssError,
    TranslationError,
    OutputError,
    FitError,
    GlossaryError,
    TranscriptionError,
    InterpretationError,
)

# What `output.format` selects, in the order the files are written.
FORMAT_FILES: dict[str, tuple[str, ...]] = {
    "both": ("srt", "ass"),
    "srt": ("srt",),
    "ass": ("ass",),
}

# One notice when the default device falls back because no CUDA runtime is usable.
CPU_FALLBACK_WARNING = "subsmith-cli: warning: no usable CUDA runtime; transcribing on the CPU"

TranslatorFactory = Callable[[LanguageProfile], Translator]


def _cpu_fallback_line(failure: str | None, attempted: bool) -> str:
    """The one line printed when `auto` resolved to the CPU, naming the cause it knows."""
    detail = failure
    if detail is None and attempted:
        # Card present and libraries provisioned, yet CTranslate2 sees no device: the
        # driver is the part that is broken, not the card and not the libraries.
        detail = "CUDA driver reports no device"
    if detail is None:
        return CPU_FALLBACK_WARNING
    return f"subsmith-cli: warning: no usable CUDA runtime ({detail}); transcribing on the CPU"


@dataclass(frozen=True, slots=True)
class _RealTranscriber:
    """The real speech adapter, and what the CUDA provisioning attempt knew about it."""

    transcriber: FasterWhisperTranscriber
    cuda_failure: str | None = None
    cuda_attempted: bool = False


def _build_transcriber(
    job: JobConfig,
    paths: AppPaths,
    *,
    progress: Callable[[str, int, int], None] | None = None,
) -> _RealTranscriber:
    """Provision and preload the CUDA runtime before CTranslate2 resolves or loads a model.

    The provisioning call comes first so the preloaded libraries are visible to
    `get_cuda_device_count` when the adapter constructs and to CTranslate2 when the model
    loads. An `auto` fallback keeps going after a provisioning failure so the run warns
    and uses the CPU; an explicit `cuda` request refuses with the named missing library.
    `progress` receives each CUDA wheel's bytes while it downloads, so the startup line
    can show the wheel, its percent and its ETA.
    """
    configure_model_cache(paths)
    failure: str | None = None
    attempted = False
    try:
        provision = prepare_cuda_runtime(job.device, paths, progress=progress)
    except CudaError as error:
        if job.device == "cuda":
            raise ConfigurationError(f"cannot provision the CUDA runtime: {error}") from error
        failure = str(error)
        attempted = True
    else:
        attempted = provision is not None
    model = FasterWhisperTranscriber(job.model, device=job.device)
    return _RealTranscriber(transcriber=model, cuda_failure=failure, cuda_attempted=attempted)


class ConfigurationError(Exception):
    """The command cannot use the job description or the settings file."""


def load_job(path: Path) -> JobConfig:
    """Read `job.json` and validate it, naming the file and the field that is wrong.

    A relative `input_path` or `job_dir` is resolved against the directory holding the
    file, never the process working directory, so `subsmith-cli run --job` behaves the same
    from a cron entry and from a shell.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise ConfigurationError(f"cannot read the job description {path}: {error}") from error
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise ConfigurationError(f"{path} is not valid JSON: {error.msg}") from error
    if not isinstance(payload, dict):
        raise ConfigurationError(f"{path} must hold a JSON object, got {type(payload).__name__}")
    try:
        job = JobConfig.from_dict(payload)
    except FieldError as error:
        raise ConfigurationError(f"{path}: {error}") from error
    try:
        return replace(
            job,
            input_path=resolve_user_path(job.input_path, path.parent),
            job_dir=resolve_user_path(job.job_dir, path.parent),
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise ConfigurationError(f"{path}: cannot resolve a path: {error}") from error


class _FallbackWarnings:
    """Invocation-level gate so a fallback line prints once across every video."""

    def __init__(self) -> None:
        self._printed: set[str] = set()

    def announce(self, line: str, emit: Callable[[str], None]) -> None:
        if line in self._printed:
            return
        self._printed.add(line)
        emit(line)


def build_onscreen(
    job: JobConfig,
    paths: AppPaths | None = None,
    *,
    stream: TextIO | None = None,
    progress: Callable[[str, int, int], None] | None = None,
    notice: Callable[[str], None] | None = None,
    warnings: _FallbackWarnings | None = None,
) -> OnscreenStage:
    """The local on-screen stage for one job, resolving its device and OCR engine.

    The device is resolved once here, before the stage runs: `cpu` asks for the CPU provider
    only and fetches nothing; `auto` provisions the shared CUDA runtime and the pinned GPU
    ONNX Runtime wheel when an NVIDIA card is present, and otherwise prints one warning and
    reads on the CPU; an explicit `cuda` raises instead of falling back, before a frame is
    read. The recognisers and the attribution rule belong to the language the speech is in,
    which is only known once recognition and routing have run, so the stage carries an
    `ocr_for` factory instead of an engine built for a guessed language. `resolve_for_pair`
    names the models and the resolved device picks the variant: a GPU run takes the server
    build where the profile names one, a CPU run or an `auto` fallback the mobile one. Each
    pinned file gets one line saying whether this run wrote it, under the step's own caption,
    when the engine is built. `paths` is the resolved app layout, so `--home` puts the models
    where the rest of the run keeps its state. The frame source decodes stills from the job's
    own video. `stream` is where those human lines go when no `notice` is given: stdout by
    default, stderr when stdout carries JSON. `notice` is how the caller routes each notice
    through its own view, so a line printed while the step is on screen breaks the live
    progress line first instead of landing on it.
    """
    layout = paths if paths is not None else app_paths()
    destination = sys.stdout if stream is None else stream

    def emit(text: str) -> None:
        if notice is not None:
            notice(text)
        else:
            print(text, file=destination)

    notices = _FallbackWarnings() if warnings is None else warnings

    def announce(line: str) -> None:
        if not log.is_quiet():
            notices.announce(line, emit)

    try:
        plan = plan_ocr_device(job.onscreen_device, layout, progress=progress)
    except ModelError as error:
        raise ConfigurationError(str(error)) from error
    engine_device = (
        "auto" if plan.requested == "auto" and plan.resolved == "cuda" else plan.resolved
    )

    def ocr_for(profile: LanguageProfile) -> OcrEngine:
        if plan.fallback_reason is not None:
            announce(ocr_fallback_warning(plan.fallback_reason))
        fallback_reason: str | None = None
        try:
            resolved = resolve_for_pair(
                LanguagePair(source=profile, target=profile),
                directory=layout.models,
                server=plan.resolved == "cuda",
                progress=progress,
            )
            ocr = OnnxOcrEngine.for_language(
                profile.tag,
                files=resolved.files,
                device=engine_device,
                logger_severity=log.onnx_severity(),
            )
            if engine_device == "auto" and plan.resolved == "cuda" and ocr.provider == "cpu":
                # An `auto` run whose CUDA session raised or registered no CUDA falls
                # back on the CPU, and a CPU run resolves the mobile build: re-resolve
                # the pair so a fallback never keeps the server recogniser or its width.
                fallback_reason = getattr(ocr, "fallback_reason", None)
                resolved = resolve_for_pair(
                    LanguagePair(source=profile, target=profile),
                    directory=layout.models,
                    server=False,
                    progress=progress,
                )
                ocr = OnnxOcrEngine.for_language(
                    profile.tag,
                    files=resolved.files,
                    device="cpu",
                    logger_severity=log.onnx_severity(),
                )
        except (ModelError, OnscreenError) as error:
            raise ConfigurationError(str(error)) from error
        if engine_device == "auto" and ocr.provider == "cpu":
            reason = fallback_reason or getattr(ocr, "fallback_reason", None)
            announce(ocr_fallback_warning(reason or "the CUDA session fell back to the CPU"))
        if not log.is_quiet():
            for line in resolved.lines():
                emit(f"subsmith-cli: {ONSCREEN.caption}: {line}")
        return ocr

    return OnscreenStage(
        engine=EngineName.LOCAL,
        ocr_for=ocr_for,
        frames=FfmpegFrameSource(job.input_path),
    )


class _ClientSlot:
    """The settings chat client, built on first use so a run that needs no call needs no key."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: OpenAIChatClient | None = None
        self._lock = threading.Lock()

    def get(self) -> OpenAIChatClient:
        with self._lock:
            if self._client is None:
                self._client = chat_client_from_settings(self._settings.translate)
            return self._client


class _LazyLabeller:
    """The gateway labeller over the slot, building its client when first asked."""

    def __init__(self, slot: _ClientSlot, allowed: tuple[str, ...]) -> None:
        self._slot = slot
        self._allowed = allowed

    def label(self, segments: Sequence[Segment], *, context: str = "") -> Mapping[int, str]:
        try:
            client = self._slot.get()
        except FieldError as error:
            # No usable key or endpoint is a labeller that is unavailable, not a job that
            # cannot run: the speech-run detector labels the lines instead.
            raise LabellerUnavailable(str(error)) from error
        return OpenAILanguageLabeller(client=client, allowed=self._allowed).label(
            segments, context=context
        )


class _LazyLocalizer:
    """The gateway line checker over the slot, building its client when first asked."""

    def __init__(self, slot: _ClientSlot) -> None:
        self._slot = slot

    def check(
        self,
        segments: Sequence[Segment],
        *,
        context: str = "",
        translations: Mapping[int, str] | None = None,
    ) -> Sequence[Any]:
        try:
            client = self._slot.get()
        except FieldError as error:
            raise LocalizationUnavailable(str(error)) from error
        return OpenAILineLocalizer(client=client).check(
            segments, context=context, translations=translations
        )


class _LazyPicker:
    """The gateway meaning picker over the slot, building its client when first asked."""

    def __init__(self, slot: _ClientSlot) -> None:
        self._slot = slot

    def pick(
        self,
        segment: Segment,
        candidates: Sequence[Any],
        *,
        context: str = "",
        hotwords: Sequence[str] = (),
    ) -> int | None:
        try:
            client = self._slot.get()
        except FieldError:
            return None
        return OpenAIMeaningPicker(client=client).pick(
            segment, candidates, context=context, hotwords=hotwords
        )


class _LazyReviewer:
    """The gateway output reviewer over the slot, building its client when first asked."""

    def __init__(self, slot: _ClientSlot) -> None:
        self._slot = slot

    def review(self, lines: Sequence[Any], *, context: str = "") -> Sequence[Any]:
        try:
            client = self._slot.get()
        except FieldError:
            return ()
        return OpenAIOutputReviewer(client=client).review(lines, context=context)


class _LazyRescueModel:
    """The gateway rescue orchestrator over the slot, building its client when asked."""

    def __init__(self, slot: _ClientSlot) -> None:
        self._slot = slot

    def act(self, request: Any) -> Any:
        from subsmith.pipeline.rescue import RescueAction

        try:
            client = self._slot.get()
        except FieldError:
            return RescueAction(kind="give_up")
        return OpenAIRescueModel(client=client).act(request)


class _LazyNominator:
    """The gateway glossary nominator over the slot, building its client when first asked."""

    def __init__(self, slot: _ClientSlot) -> None:
        self._slot = slot

    def nominate(
        self, segments: Sequence[Segment], *, context: str = ""
    ) -> Sequence[NominatedTerm]:
        return OpenAITermNominator(client=self._slot.get()).nominate(segments, context=context)


def _translator_factory(
    slot: _ClientSlot, profiles: Mapping[str, LanguageProfile]
) -> TranslatorFactory:
    """One translator per target, over the client slot built on first translation."""

    def build(target: LanguageProfile) -> Translator:
        return OpenAITranslator(client=slot.get(), target=target, sources=profiles)

    return build


def _run_ocr_override(value: str | None) -> EngineName | None:
    """The engine `--run-ocr` selects for this invocation, checked before settings load.

    `resolve_engine` owns the engine vocabulary so the flag and `[onscreen] engine` cannot
    drift; `llm` keeps its not-in-this-build refusal, and any other word is a usage error
    that names the flag, its two values and the word given.
    """
    if value is None:
        return None
    try:
        return resolve_engine(value)
    except OnscreenError as error:
        if value == EngineName.LLM:
            raise ConfigurationError(str(error)) from error
        raise ConfigurationError(f"--run-ocr must be local or off, got {value!r}") from error


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="subsmith-cli run",
        description="Turn one or more videos into translated subtitles without a window.",
    )
    parser.add_argument("videos", nargs="*", type=Path, help="one or more video files")
    parser.add_argument("--job", type=Path, help="run from a job.json instead of a video")
    # Accepted for one release as a no-op so existing commands keep working; the language
    # of every spoken line is detected and labelled automatically.
    parser.add_argument("--source", help=argparse.SUPPRESS)
    parser.add_argument(
        "--target",
        action="append",
        default=[],
        metavar="TAG",
        help="target language tag; repeat for several targets",
    )
    parser.add_argument("--context", help="scene context for the translator")
    parser.add_argument("--job-dir", type=Path, help="directory for this job's working files")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing deliverable, keeping the previous file as .bak",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="generate even when the video already carries an embedded track for a target",
    )
    parser.add_argument(
        "--run-ocr",
        metavar="{local,off}",
        help="read on-screen text for this run only, overriding [onscreen] engine",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit one JSON object per event on stdout; human lines move to stderr",
    )
    return parser


def _is_terminal() -> bool:
    """Whether stdin is an interactive terminal a person can answer a question on."""
    return bool(sys.stdin.isatty())


class _Events:
    """The run's line writer: plain lines on stdout, or JSON events plus human stderr.

    Under `--json` stdout carries nothing but the event stream, so a script can parse every
    line as one object; the human rendering still goes out, on stderr, for an operator
    watching a terminal. A declined skip event is the exception: it prints its JSON object
    and nothing else, because declining is a successful outcome and stderr stays empty.
    Stage progress is written by the progress view; this class owns the outcome lines a
    run finishes with: wrote, dropped, skip and finished. Under `--quiet` the human stream
    carries only the written paths in non-JSON mode, and the structured outcome events
    still go out under `--json`.
    """

    def __init__(self, *, json_mode: bool) -> None:
        self._json_mode = json_mode

    def wrote(self, path: Path) -> None:
        self._emit({"event": "wrote", "path": str(path)}, f"wrote {path}", is_path=True)

    def dropped(self, spans: Sequence[DroppedSpan], *, target: str = "") -> None:
        """Print one line naming every span the routing rule kept out of one target's file."""
        if not spans:
            return
        payload: dict[str, object] = {
            "event": "dropped",
            "spans": [span.to_dict() for span in spans],
        }
        places = ", ".join(f"{span.start_ms}-{span.end_ms} ms {span.language}" for span in spans)
        noun = "span" if len(spans) == 1 else "spans"
        reasons = "; ".join(sorted({span.reason for span in spans}))
        subject = f" for {target}" if target else ""
        if target:
            payload["target"] = target
        self._emit(payload, f"dropped {len(spans)} {noun}{subject}: {places} ({reasons})")

    def skip(self, video: Path, matches: Sequence[Existing], *, hint: bool) -> None:
        """Report each target already carried as an embedded track, with its evidence."""
        evidence = tuple((match, match.evidence.describe(match.target)) for match in matches)
        if self._json_mode:
            payload: dict[str, object] = {
                "event": "skip",
                "video": str(video),
                "targets": [
                    {"tag": str(match.target.tag), "evidence": described}
                    for match, described in evidence
                ],
            }
            if hint:
                payload["hint"] = "--regenerate generates without asking"
            print(json.dumps(payload, ensure_ascii=False))
            return
        if log.is_quiet():
            return
        suffix = "; pass --regenerate to generate anyway" if hint else ""
        for match, described in evidence:
            print(f"skip {video} {match.target.tag}: {described}{suffix}")

    def finished(self, elapsed_ms: int) -> None:
        """Report the wall time of the whole invocation after the last outcome line."""
        self._emit(
            {"event": "finished", "elapsed_ms": elapsed_ms},
            f"subsmith-cli: finished in {format_duration(elapsed_ms)}",
        )

    def _emit(self, payload: Mapping[str, object], human: str, *, is_path: bool = False) -> None:
        if self._json_mode:
            print(json.dumps(payload, ensure_ascii=False))
            if not log.is_quiet():
                print(human, file=sys.stderr)
            return
        if is_path or not log.is_quiet():
            print(human)


def _stage_printer(view: ProgressView, interrupts: InterruptGuard) -> StageCallback:
    """The stage boundary: finish the step, then honour a pending interrupt.

    Recognition runs twice inside the transcribe stage (raw, then biased by the glossary),
    and the plan has one spec per pass, so the two `transcribe` reports complete the two
    transcriber steps in pass order. After each stage the guard is checked, so a SIGINT
    that arrived during the stage stops the run before the next one starts. Probe defers
    to extract because ingestion commits both together, and write defers to the pipeline's
    target boundary, which runs after the wrote events for its deliverables.
    """

    def report(stage: str, status: str) -> None:
        view.advance(stage)
        if stage in ("probe", "write"):
            return
        interrupts.check()

    return report


def _progress_printer(view: ProgressView) -> Callable[[StageProgress], None]:
    """Forward the pipeline's stage progress and named phases to the view."""

    def report(item: StageProgress) -> None:
        view.update(
            item.stage,
            item.current,
            item.total,
            pass_index=item.pass_index or None,
            phase=item.phase or None,
        )

    return report


def _is_stdout_terminal() -> bool:
    """Whether stdout is a terminal the single updating progress line can be drawn on."""
    return bool(getattr(sys.stdout, "isatty", lambda: False)())


def _wrote_printer(events: _Events, *, multi_target: bool = False) -> Callable[[RunResult], None]:
    """Emit one wrote event per deliverable as each target finishes.

    Routing runs per target, so a target's dropped spans are its own; they are reported as
    that target finishes, and the line names the target only when the job has several.
    """

    def report(result: RunResult) -> None:
        for path in result.deliverables:
            events.wrote(path)
        if result.dropped:
            tag = str(result.job.target_lang) if multi_target else ""
            events.dropped(result.dropped, target=tag)

    return report


@dataclass(frozen=True, slots=True)
class _EmbeddedCheck:
    """One video's gate result: the probe reading the pipeline reuses, and the matches."""

    reading: MediaReading
    matches: tuple[Existing, ...]


def _embedded_matches(
    job: JobConfig,
    targets: Sequence[LanguageProfile],
    *,
    runner: Runner | None,
) -> _EmbeddedCheck:
    """The requested targets the video already carries as an embedded subtitle track.

    The probe runs once here, before any job directory exists, and the shared skip rule
    answers. The reading travels on to ingest, so the input is probed only once per run.
    Only an embedded match is this question: an existing sidecar stays the write stage's
    `--overwrite` refusal.
    """
    path = job.input_path
    if not path.is_file():
        raise IngestError(f"input file not found: {path}")
    reading = read_media(path, runner)
    if not reading.probe.has_audio:
        raise NoAudioStreamError(f"{path} has no audio stream; there is nothing to transcribe")
    decision = decide(path, targets, probe=reading.probe)
    matches = tuple(match for match in decision.existing if match.evidence.kind == "embedded")
    return _EmbeddedCheck(reading=reading, matches=matches)


def _ask_generate(video: Path, matches: Sequence[Existing]) -> bool:
    """Ask on a terminal whether to generate over a target track the video already has.

    Enter or `n` declines; only `y` or `yes` proceeds with the usual workflow.
    """
    evidence = "\n".join(
        f"skip {video} {match.target.tag}: {match.evidence.describe(match.target)}"
        for match in matches
    )
    answer = input(f"{evidence}\nGenerate a new subtitle anyway? [y/N] ")
    return answer.strip().lower() in {"y", "yes"}


def _cue_for(settings: Settings, target: LanguageProfile) -> CueSettings:
    """The cue numbers for one target: its language table's when the file has one.

    The settings object seeds each language table from the shipped profile, so a target
    with no table of its own (a profile from an injected registry in a test) keeps the
    numbers its own profile declares.
    """
    if target.tag in settings.language:
        return settings.cue_for(target.tag)
    return target.cue


def _deliverables(settings: Settings, video: Path) -> Deliverables:
    """The directory, files and naming the `[output]` table selects for one video."""
    return Deliverables(
        directory=deliverable_directory(video, Location(settings.output.location)),
        formats=FORMAT_FILES[settings.output.format],
        naming=NameStyle(settings.output.name),
    )


def _job_from_settings(
    options: argparse.Namespace, settings: Settings, video: Path, paths: AppPaths
) -> JobConfig:
    """Build a job for one video from the settings file and the flags of this invocation."""
    targets = list(options.target) or [str(tag) for tag in settings.output.target_languages]
    if not targets:
        raise ConfigurationError("no target language: pass --target or set output.target_languages")
    if options.job_dir is not None:
        directory = resolve_user_path(options.job_dir, Path.cwd())
    else:
        directory = paths.jobs / new_job_id()
    try:
        return JobConfig(
            input_path=resolve_user_path(video, Path.cwd()),
            job_dir=directory,
            target_lang=targets[0],
            context=options.context or "",
            model=settings.transcribe.model,
            device=settings.transcribe.device,
            onscreen_device=settings.onscreen.device,
            overwrite=bool(options.overwrite),
        )
    except FieldError as error:
        raise ConfigurationError(str(error)) from error


def _job_from_file(options: argparse.Namespace) -> tuple[JobConfig, list[str]]:
    """Read `--job <file>` and apply the flags of this invocation over it."""
    job = load_job(options.job)
    targets = list(options.target) or [job.target_lang]
    fields: dict[str, object] = {"target_lang": targets[0]}
    if options.context is not None:
        fields["context"] = options.context
    if options.job_dir is not None:
        fields["job_dir"] = resolve_user_path(options.job_dir, Path.cwd())
    if options.overwrite:
        fields["overwrite"] = True
    return replace(job, **fields), targets  # type: ignore[arg-type]


def _execute(
    job: JobConfig,
    *,
    target_tags: Sequence[str],
    settings: Settings,
    paths: AppPaths,
    onscreen_engine: EngineName,
    options: argparse.Namespace,
    events: _Events,
    interrupts: InterruptGuard,
    registry: LanguageRegistry,
    transcriber: Transcriber | None,
    translator_for: TranslatorFactory | None,
    nominator: TermNominator | None,
    runner: Runner | None,
    onscreen: OnscreenStage | None,
    reading: MediaReading | None,
    warn_cpu_fallback: bool = True,
    onscreen_warnings: _FallbackWarnings | None = None,
    labeller: LanguageLabeller | None = None,
    detector: LanguageDetector | None = None,
    localizer: LineLocalizer | None = None,
    picker: Any = None,
    reviewer: Any = None,
    rescue_model: Any = None,
) -> bool:
    """Resolve the targets, wire the stages and run one job into its deliverables.

    Returns whether this call printed the CPU fallback warning, so a multi-video invocation
    can print the same one line once instead of once per video. `labeller` labels every
    decoded line from the transcript text; when omitted the gateway labeller is built over
    the settings client. `detector` is the fallback seam: when omitted, the speech model
    this call builds is also the detector; an injected transcriber answers only what it
    was handed.
    """
    targets = [registry.profile(tag) for tag in target_tags]
    profiles = {str(profile.tag): profile for profile in (*registry.profiles.values(), *targets)}

    warned = False
    fallback_line: str | None = None
    human_stream = sys.stderr if options.json else sys.stdout
    terminal = _is_stdout_terminal() and not options.json
    view: ProgressView | None = None

    def notice(line: str) -> None:
        """Write one human notice, letting a live progress line end itself first."""
        if view is not None:
            view.notice(line)
        else:
            print(line, file=human_stream, flush=True)

    prelude = Prelude(
        human_stream=human_stream,
        terminal=terminal,
        enabled=not log.is_quiet(),
    )
    prelude.start(PRELUDE_DEVICE)
    identifying: LanguageDetector | None
    slot: _ClientSlot | None = None
    try:
        if transcriber is not None:
            engine = transcriber
            identifying = detector
        else:
            prepared = _build_transcriber(job, paths, progress=prelude.download)
            model = prepared.transcriber
            engine = model
            identifying = detector if detector is not None else model
            if warn_cpu_fallback and job.device == "auto" and model.device == "cpu":
                if not log.is_quiet():
                    fallback_line = _cpu_fallback_line(
                        prepared.cuda_failure, prepared.cuda_attempted
                    )
                warned = True
        if translator_for is None or labeller is None or nominator is None or localizer is None:
            slot = _ClientSlot(settings)
            if translator_for is None:
                translator_for = _translator_factory(slot, profiles)
            if labeller is None:
                labeller = _LazyLabeller(slot, tuple(sorted(profiles)))
            if nominator is None:
                nominator = _LazyNominator(slot)
        # Last of the wiring, so a run that a setting already refuses pays for no model set.
        # `off` is the one engine that reads nothing: the stage is absent rather than built
        # and then skipped, so a run with it resolves no model. The resolved engine is the
        # `--run-ocr` value when passed, else the settings value; `llm` was refused by
        # whichever supplied it.
        if onscreen is None and onscreen_engine != EngineName.OFF:
            prelude.phase(PRELUDE_ONSCREEN)
            onscreen = build_onscreen(
                job,
                paths,
                stream=human_stream,
                progress=prelude.download,
                notice=notice,
                warnings=onscreen_warnings,
            )
    finally:
        prelude.close()
    if localizer is None:
        localizer = _LazyLocalizer(slot if slot is not None else _ClientSlot(settings))
    if picker is None:
        picker = _LazyPicker(slot if slot is not None else _ClientSlot(settings))
    if reviewer is None:
        reviewer = _LazyReviewer(slot if slot is not None else _ClientSlot(settings))
    if rescue_model is None:
        rescue_model = _LazyRescueModel(slot if slot is not None else _ClientSlot(settings))
    if fallback_line is not None:
        print(fallback_line, file=sys.stderr)
    # A line's language is unknown until it is labelled, so the plan names a translate
    # step for every target; a target that runs the same-language path skips it.
    plan = build_plan(
        [(str(target.tag), True) for target in targets],
        onscreen=onscreen is not None,
    )
    progress = Progress(plan)
    view = ProgressView(
        progress,
        human_stream=human_stream,
        json_emit=json_printer(sys.stdout) if options.json else None,
        terminal=terminal,
        enabled=not log.is_quiet(),
        verbose=log.is_verbose(),
    )
    view.start()
    try:
        run_targets(
            job,
            targets=targets,
            profiles=profiles,
            transcriber=engine,
            translator_for=translator_for,
            nominator=nominator,
            cue_for=lambda target: _cue_for(settings, target),
            runner=runner,
            on_stage=_stage_printer(view, interrupts),
            onscreen=onscreen,
            source_path=options.job,
            deliverables=_deliverables(settings, job.input_path),
            on_target=_wrote_printer(events, multi_target=len(targets) > 1),
            checkpoint=interrupts.check,
            reading=reading,
            labeller=labeller,
            detector=identifying,
            localizer=localizer,
            picker=picker,
            reviewer=reviewer,
            rescue_model=rescue_model,
            language_tag_for=registry.tag_for_whisper,
            on_progress=_progress_printer(view),
        )
    except ProviderRefusal as refusal:
        raise ProviderRefusal(
            f"the provider refused a {refusal.call or 'translation'} request for"
            f" {job.input_path}: {refusal}",
            call=refusal.call,
        ) from refusal
    finally:
        view.close()
    return warned


def _interrupted() -> int:
    """Report an interrupt on stderr and return the documented interrupt exit code."""
    print("subsmith-cli: interrupted", file=sys.stderr)
    return 130


def main(
    argv: Sequence[str] | None = None,
    *,
    paths: AppPaths,
    environ: Mapping[str, str] | None = None,
    transcriber: Transcriber | None = None,
    translator_for: TranslatorFactory | None = None,
    nominator: TermNominator | None = None,
    runner: Runner | None = None,
    onscreen: OnscreenStage | None = None,
    registry: LanguageRegistry = REGISTRY,
    labeller: LanguageLabeller | None = None,
    detector: LanguageDetector | None = None,
    localizer: LineLocalizer | None = None,
    picker: Any = None,
    reviewer: Any = None,
    rescue_model: Any = None,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """Run `run` and return the exit code the lane maps.

    The seams are injectable so the wiring itself is testable without a model, a socket or
    a media file; `settings` is always the real loader over `paths.settings`. `clock` is
    read at entry before argument parsing and again after the run, so the wall time of the
    whole invocation is reported without a test depending on real time.
    """
    started = clock()
    try:
        options = _parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    except SystemExit as exit_request:  # argparse already printed the usage problem
        return int(exit_request.code or 0)
    interrupts = InterruptGuard()
    events = _Events(json_mode=bool(options.json))
    try:
        with interrupts:
            processed = _run(
                options,
                paths=paths,
                environ=environ,
                events=events,
                interrupts=interrupts,
                transcriber=transcriber,
                translator_for=translator_for,
                nominator=nominator,
                runner=runner,
                onscreen=onscreen,
                registry=registry,
                labeller=labeller,
                detector=detector,
                localizer=localizer,
                picker=picker,
                reviewer=reviewer,
                rescue_model=rescue_model,
            )
    except KeyboardInterrupt:
        return _interrupted()
    except (ConfigurationError, SettingsError, ProfileError, FieldError, JobHeldError) as error:
        if interrupts.requested:
            return _interrupted()
        print(f"subsmith-cli: {error}", file=sys.stderr)
        return 2
    except ProviderRefusal as error:
        if interrupts.requested:
            return _interrupted()
        print(f"subsmith-cli: {error}", file=sys.stderr)
        return 4
    except (SrtExistsError, AssExistsError) as error:
        if interrupts.requested:
            return _interrupted()
        print(
            f"subsmith-cli: {error.path} already exists; pass --overwrite to replace it",
            file=sys.stderr,
        )
        return 1
    except PIPELINE_ERRORS as error:
        if interrupts.requested:
            return _interrupted()
        print(f"subsmith-cli: {error}", file=sys.stderr)
        return 1
    if processed:
        events.finished(round((clock() - started) * 1000))
    return 0


def _run(
    options: argparse.Namespace,
    *,
    paths: AppPaths,
    environ: Mapping[str, str] | None,
    events: _Events,
    interrupts: InterruptGuard,
    transcriber: Transcriber | None,
    translator_for: TranslatorFactory | None,
    nominator: TermNominator | None,
    runner: Runner | None,
    onscreen: OnscreenStage | None,
    registry: LanguageRegistry,
    labeller: LanguageLabeller | None,
    detector: LanguageDetector | None,
    localizer: LineLocalizer | None = None,
    picker: Any = None,
    reviewer: Any = None,
    rescue_model: Any = None,
) -> bool:
    """Run every named job and report whether at least one video was processed."""
    override = _run_ocr_override(options.run_ocr)
    if options.job is not None and options.videos:
        raise ConfigurationError("give either a video or --job <file>, not both")
    if options.job is None and not options.videos:
        raise ConfigurationError("name a video or --job <file>")
    if options.job_dir is not None and len(options.videos) > 1:
        raise ConfigurationError(
            "--job-dir names one working directory, so several videos would share and"
            " overwrite each other's job state; pass --job-dir with one video, or run each"
            " video in its own invocation"
        )
    settings = load_settings(paths.settings, environ=environ)
    onscreen_engine = override if override is not None else settings.onscreen.engine
    jobs: list[tuple[JobConfig, list[str]]] = []
    if options.job is not None:
        job, targets = _job_from_file(options)
        jobs.append((job, targets))
    else:
        for video in options.videos:
            job = _job_from_settings(options, settings, video, paths)
            targets = list(options.target) or [str(tag) for tag in settings.output.target_languages]
            jobs.append((job, targets))
    warned_cpu_fallback = False
    onscreen_warnings = _FallbackWarnings()
    processed = False
    for job, targets in jobs:
        target_profiles = [registry.profile(tag) for tag in targets]
        check = _embedded_matches(job, target_profiles, runner=runner)
        # The pre-flight probe runs outside the pipeline, so its pending interrupt is
        # checked here: the skip branches below leave the loop without reaching the
        # job-boundary check, and a skipped video must still exit 130 when interrupted.
        interrupts.check()
        if check.matches and not options.regenerate:
            if not options.json and _is_terminal():
                generate = _ask_generate(job.input_path, check.matches)
                # The prompt waits on a terminal, so a SIGINT there only sets the guard
                # flag; check it before acting on the answer, or a declined prompt would
                # print the skip line and exit 0, and an accepted one would start the job.
                interrupts.check()
                if not generate:
                    events.skip(job.input_path, check.matches, hint=False)
                    continue
            else:
                events.skip(job.input_path, check.matches, hint=True)
                continue
        processed = True
        printed_warning = _execute(
            job,
            target_tags=targets,
            settings=settings,
            paths=paths,
            onscreen_engine=onscreen_engine,
            options=options,
            events=events,
            interrupts=interrupts,
            registry=registry,
            transcriber=transcriber,
            translator_for=translator_for,
            nominator=nominator,
            runner=runner,
            onscreen=onscreen,
            reading=check.reading,
            warn_cpu_fallback=not warned_cpu_fallback,
            onscreen_warnings=onscreen_warnings,
            labeller=labeller,
            detector=detector,
            localizer=localizer,
            picker=picker,
            reviewer=reviewer,
            rescue_model=rescue_model,
        )
        warned_cpu_fallback = warned_cpu_fallback or printed_warning
        # The last target checkpoint ran inside the pipeline, after that target's wrote
        # events; a SIGINT that arrived after it is still pending, and the job boundary is
        # where it ends the run instead of being reported as a success.
        interrupts.check()
    return processed


__all__ = ["ConfigurationError", "build_onscreen", "load_job", "main"]
