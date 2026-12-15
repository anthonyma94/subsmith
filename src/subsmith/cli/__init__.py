"""The console command: one job description in, one SRT and its artifacts out.

`subsmith-cli job.json` runs the whole pipeline without a window, which is what CI
and a scripted revision of an existing job need. The job description is `job.json`
(`JobConfig`): input path, job directory, source and target language, context, model,
device, overwrite.

The translation endpoint is not part of the job file yet. It comes from three environment
variables (`SUBSMITH_TRANSLATE_BASE_URL`, `SUBSMITH_TRANSLATE_API_KEY`,
`SUBSMITH_TRANSLATE_MODEL`), which is the scripting override a settings file
will later replace. A job that cannot answer where to translate to exits 2 with the
variables named, not with a traceback.

Exit codes follow the check script's contract: 0 the job finished, 1 the pipeline refused
the input (no audio, no speech, an existing SRT without `--overwrite`), 2 the command
cannot use the job description or its own configuration.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

from subsmith.languages import LanguagePair, ProfileError, load_pair
from subsmith.model_lock import Fetcher
from subsmith.models import ModelError, prefer_server, resolve_for_pair
from subsmith.onscreen.frames import FfmpegFrameSource
from subsmith.onscreen.onnx_engine import OnnxOcrEngine
from subsmith.onscreen.run import OnscreenError, OnscreenStage
from subsmith.paths import AppPaths, PathError, app_paths, configure_model_cache, resolve_user_path
from subsmith.pipeline.cues import FitError
from subsmith.pipeline.glossary import GlossaryError
from subsmith.pipeline.ingest import IngestError, Runner
from subsmith.pipeline.openai_client import (
    OpenAIChatClient,
    OpenAITermNominator,
    OpenAITranslator,
)
from subsmith.pipeline.output import OutputError
from subsmith.pipeline.protocols import TermNominator, Transcriber, Translator
from subsmith.pipeline.run import RunError, run_job
from subsmith.pipeline.srt import SrtError, SrtExistsError
from subsmith.pipeline.transcribe import FasterWhisperTranscriber, TranscriptionError
from subsmith.pipeline.translate import TranslationError
from subsmith.pipeline.types import EngineName, FieldError, JobConfig

BASE_URL_ENV = "SUBSMITH_TRANSLATE_BASE_URL"
API_KEY_ENV = "SUBSMITH_TRANSLATE_API_KEY"
MODEL_ENV = "SUBSMITH_TRANSLATE_MODEL"
ENDPOINT_ENV = (BASE_URL_ENV, API_KEY_ENV, MODEL_ENV)

# Everything the pipeline itself can refuse: exit 1 with the reason, never a traceback.
PIPELINE_ERRORS = (
    RunError,
    IngestError,
    OnscreenError,
    SrtError,
    TranslationError,
    OutputError,
    FitError,
    GlossaryError,
    TranscriptionError,
)


class ConfigurationError(Exception):
    """The command cannot use the job description or the endpoint settings."""


def load_job(path: Path) -> JobConfig:
    """Read `job.json` and validate it, naming the file and the field that is wrong."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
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


def build_endpoint(environ: Mapping[str, str]) -> OpenAIChatClient:
    """Build the chat client from the environment, naming every missing variable."""
    values = {name: environ.get(name, "").strip() for name in ENDPOINT_ENV}
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise ConfigurationError(
            "the translation endpoint is not configured; set " + ", ".join(missing)
        )
    return OpenAIChatClient(
        base_url=values[BASE_URL_ENV],
        api_key=values[API_KEY_ENV],
        model=values[MODEL_ENV],
    )


def build_translator(pair: LanguagePair, environ: Mapping[str, str]) -> Translator:
    """Build the endpoint translator from the environment, naming what is missing."""
    return OpenAITranslator(
        client=build_endpoint(environ),
        source=pair.source,
        target=pair.target,
    )


def build_nominator(pair: LanguagePair, environ: Mapping[str, str]) -> TermNominator:
    """Build the glossary nominator from the same endpoint settings."""
    return OpenAITermNominator(client=build_endpoint(environ), source=pair.source)


def build_onscreen(
    pair: LanguagePair, job: JobConfig, paths: AppPaths | None = None
) -> OnscreenStage:
    """The local on-screen stage for one job, after stating what it installed.

    The pair names the models and this machine picks the variant, so nothing here asks the
    user to choose or fetch a file; each pinned file gets one line saying whether this run
    wrote it. `paths` is the resolved app layout, so `--home` puts the models where the rest
    of the run keeps its state. The frame source decodes stills from the job's own video.
    """
    layout = paths if paths is not None else app_paths()
    try:
        resolved = resolve_for_pair(pair, directory=layout.models)
        ocr = OnnxOcrEngine.for_language(
            pair.source.tag, files=resolved.files, server=prefer_server()
        )
        stage = OnscreenStage(
            engine=EngineName.LOCAL, ocr=ocr, frames=FfmpegFrameSource(job.input_path)
        )
    except (ModelError, OnscreenError) as error:
        raise ConfigurationError(str(error)) from error
    for line in resolved.lines():
        print(line)
    return stage


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="subsmith-cli",
        description="Turn one video into a translated SRT without a window.",
    )
    parser.add_argument("job", type=Path, help="path to a job.json")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing SRT, keeping the previous file as .bak",
    )
    return parser.parse_args(argv)


def _strip_global_flags(arguments: Sequence[str]) -> tuple[list[str], str | None]:
    """Take `--home` and `--verbose` before the verb, as the command line specifies."""
    remaining = list(arguments)
    home: str | None = None
    index = 0
    while index < len(remaining):
        argument = remaining[index]
        if argument == "--home":
            if index + 1 >= len(remaining):
                raise ConfigurationError("--home requires a directory")
            home = remaining[index + 1]
            index += 2
            continue
        if argument.startswith("--home="):
            home = argument.split("=", 1)[1]
            index += 1
            continue
        if argument == "--verbose":
            index += 1
            continue
        break
    return remaining[index:], home


def main(
    argv: Sequence[str] | None = None,
    *,
    transcriber: Transcriber | None = None,
    translator: Translator | None = None,
    nominator: TermNominator | None = None,
    runner: Runner | None = None,
    environ: Mapping[str, str] | None = None,
    fetcher: Fetcher | None = None,
    onscreen: OnscreenStage | None = None,
) -> int:
    """Run one job. The seams are injectable so the wiring itself is testable.

    `models` and `settings` before the job path are their own commands
    (`subsmith-cli models status`, `subsmith-cli settings show`), so a machine can be
    provisioned and a file validated without a job; every other first argument is a path.
    `onscreen` is the on-screen stage; left out, the command builds the local one over the
    pair's models, which is the engine this build runs by default. That build happens after
    the translation endpoint is validated, so a run that is going to be refused for a
    setting pays for no model.
    """
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        arguments, home = _strip_global_flags(arguments)
    except ConfigurationError as error:
        print(f"subsmith-cli: {error}", file=sys.stderr)
        return 2
    paths: AppPaths | None = None
    if home is not None:
        try:
            paths = app_paths(home=home)
        except PathError as error:
            print(f"subsmith-cli: --home: {error}", file=sys.stderr)
            return 2
    if arguments[:1] == ["settings"]:
        from subsmith.cli.settings import main as settings_main

        return settings_main(
            arguments[1:],
            paths=paths if paths is not None else app_paths(),
            environ=environ,
        )
    if arguments[:1] == ["models"]:
        from subsmith.models_cli import main as models_main

        return models_main(arguments[1:], fetcher=fetcher, paths=paths)
    parsed = _parse(arguments)
    try:
        job = load_job(parsed.job)
        if parsed.overwrite and not job.overwrite:
            job = replace(job, overwrite=True)
        pair = load_pair(job.source_lang, job.target_lang)
        if transcriber is not None:
            engine = transcriber
        else:
            configure_model_cache(paths if paths is not None else app_paths())
            engine = FasterWhisperTranscriber(job.model, device=job.device)
        if translator is not None:
            endpoint = translator
        else:
            client = build_endpoint(os.environ if environ is None else environ)
            endpoint = OpenAITranslator(client=client, source=pair.source, target=pair.target)
            if nominator is None:
                nominator = OpenAITermNominator(client=client, source=pair.source)
        # Last of the wiring, so a run that a setting already refuses pays for no model set.
        if onscreen is None:
            onscreen = build_onscreen(pair, job, paths)
        result = run_job(
            job,
            transcriber=engine,
            translator=endpoint,
            nominator=nominator,
            pair=pair,
            runner=runner,
            onscreen=onscreen,
            on_stage=lambda stage, status: print(f"{stage}: {status}"),
            source_path=parsed.job,
        )
    except (ConfigurationError, ProfileError) as error:
        print(f"subsmith-cli: {error}", file=sys.stderr)
        return 2
    except SrtExistsError as error:
        print(
            f"subsmith-cli: {error.path} already exists; pass --overwrite to replace it",
            file=sys.stderr,
        )
        return 1
    except PIPELINE_ERRORS as error:
        print(f"subsmith-cli: {error}", file=sys.stderr)
        return 1
    print(f"wrote {result.srt_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover - the console script is the entry point
    raise SystemExit(main())


__all__ = [
    "API_KEY_ENV",
    "BASE_URL_ENV",
    "ENDPOINT_ENV",
    "MODEL_ENV",
    "ConfigurationError",
    "build_endpoint",
    "build_nominator",
    "build_onscreen",
    "build_translator",
    "load_job",
    "main",
]
