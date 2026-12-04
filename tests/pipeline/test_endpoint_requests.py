"""The two endpoint requests the headless chain must make, written before they exist.

Lane 03 GL3.3/GL3.4 (a target rendering per candidate, carried into every translation
prompt) and lane 05 step 4 (a dedicated single-cue condense before any trim). These are
the failing tests the implementation cards are measured against, so they use only the
stable surface: `run_job`, the `Translator` seam, the written `glossary.tsv`, and the
`cues.json`/`qa.json` artifacts. No production import that does not exist yet, so a red
test means the behaviour is absent rather than the module being absent.

Both requests travel through `Translator.translate` as `TranslationRequest`s, the same
seam a chunk uses. The fake below recognises them by shape:

- a rendering request carries only glossary candidate terms as its units, and its answer
  may be partial: a candidate the answer leaves out keeps an empty target;
- a condense request carries exactly one unit, holding the cue's translated line.

No network, no model, no media file: `FakeMediaRunner` and `FakeTranscriber` stand in.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from subsmith.languages.profile import load_pair
from subsmith.pipeline.cues import CuePolicy, text_fits
from subsmith.pipeline.prompt import compose_prompt
from subsmith.pipeline.protocols import TranslationRequest
from subsmith.pipeline.run import RunResult, run_job
from subsmith.pipeline.types import JobConfig, Segment, Word
from tests.fakes import FakeMediaRunner, FakeTranscriber, FakeTranslator

# A 145-character English line over the cue's 7 s span: it needs three display lines at
# the English profile's 42 by 2, and its word gaps leave no 120 ms pause to split inside.
LONG_TEXT = (
    "A translation that is far too long for two lines has to be split, extended, "
    "condensed, or finally trimmed, and the log says which one happened."
)

# Shorter than LONG_TEXT, keeps its budget, and is what an accepted condense looks like.
CONDENSED_TEXT = "Too long for two lines, so it is condensed for the screen."

# Carries a number and a glossary term, so a condense may not rewrite it away.
DIGIT_TEXT = (
    "It costs 42 dollars and Subsmith needs to keep every number and term in the final "
    "line of this very long translation."
)

# Shorter than DIGIT_TEXT but it turns 42 into words: the guard must reject it.
DROPS_THE_NUMBER = "It costs forty dollars and Subsmith stays."


class EndpointFakeTranslator(FakeTranslator):
    """`FakeTranslator` plus the two request shapes this card specifies.

    A rendering request is one whose every unit is a glossary candidate term; a chunk
    request never looks like that because its units are transcript lines. A condense
    request is one unit whose text is exactly the cue's translated line. Both are
    recorded separately, and both bump the inherited `requests`/`responses` logs so a
    test can assert request order across all three kinds.
    """

    def __init__(
        self,
        canned: Mapping[int, str] | None = None,
        *,
        candidate_terms: tuple[str, ...] = (),
        renderings: Mapping[str, str] | None = None,
        condense_of: str | None = None,
        condensed: str | None = None,
    ) -> None:
        super().__init__(canned)
        self.candidate_terms = frozenset(candidate_terms)
        self.renderings = dict(renderings or {})
        self.condense_of = condense_of
        self.condensed = condensed
        self.rendering_requests: list[TranslationRequest] = []
        self.condense_requests: list[TranslationRequest] = []

    def translate(self, request: TranslationRequest) -> Mapping[str, object]:
        texts = tuple(unit.text for unit in request.units)
        if self.candidate_terms and all(text in self.candidate_terms for text in texts):
            self.requests.append(request)
            answer: dict[str, object] = {
                str(unit.id): self.renderings[unit.text]
                for unit in request.units
                if unit.text in self.renderings
            }
            self.responses.append(answer)
            self.rendering_requests.append(request)
            return answer
        if self.condensed is not None and len(texts) == 1 and texts[0] == self.condense_of:
            self.requests.append(request)
            answer = {str(request.units[0].id): self.condensed}
            self.responses.append(answer)
            self.condense_requests.append(request)
            return answer
        return super().translate(request)


def make_job(tmp_path: Path) -> JobConfig:
    source = tmp_path / "input.mkv"
    source.write_bytes(b"not really media")
    return JobConfig(
        input_path=source,
        job_dir=tmp_path / "job",
        source_lang="ko",
        target_lang="en",
        model="tiny",
        device="cpu",
    )


def run(tmp_path: Path, *, segments: tuple[Segment, ...], translator: FakeTranslator) -> RunResult:
    return run_job(
        make_job(tmp_path),
        transcriber=FakeTranscriber(segments),
        translator=translator,
        pair=load_pair("ko", "en"),
        runner=FakeMediaRunner(),
    )


def transcript(*texts: str) -> tuple[Segment, ...]:
    """One segment per line, words 20 ms apart, consecutive segments 400 ms apart."""
    segments: list[Segment] = []
    cursor = 0
    for segment_id, text in enumerate(texts, start=1):
        words = tuple(
            Word(
                text=token,
                start_ms=cursor + position * 200,
                end_ms=cursor + position * 200 + 180,
            )
            for position, token in enumerate(text.split())
        )
        segments.append(
            Segment(
                id=segment_id,
                start_ms=words[0].start_ms,
                end_ms=words[-1].end_ms,
                text=text,
                words=words,
            )
        )
        cursor = words[-1].end_ms + 400
    return tuple(segments)


def long_cue(*, words: int = 18, duration_ms: int = 7000) -> Segment:
    """One source segment whose span is `duration_ms` with no 120 ms pause inside it."""
    step = duration_ms // words
    times = tuple(
        Word(text=f"말{index}", start_ms=index * step, end_ms=(index + 1) * step - 20)
        for index in range(words)
    )
    return Segment(
        id=1,
        start_ms=times[0].start_ms,
        end_ms=times[-1].end_ms,
        text="아주 긴 문장입니다.",
        words=times,
    )


def glossary_rows(job_dir: Path) -> list[tuple[str, str]]:
    """`glossary.tsv` as (source, target) rows, header dropped."""
    lines = (job_dir / "glossary.tsv").read_text(encoding="utf-8").splitlines()
    return [tuple(line.split("\t")[:2]) for line in lines[1:] if line.strip()]  # type: ignore[misc]


def chunk_requests(translator: EndpointFakeTranslator) -> list[TranslationRequest]:
    """Requests that are neither rendering nor condense requests, in call order."""
    special = {
        id(request) for request in (*translator.rendering_requests, *translator.condense_requests)
    }
    return [request for request in translator.requests if id(request) not in special]


# --- GL3.3: a rendering reaches the file and every chunk prompt ------------------------


def test_a_glossary_rendering_lands_in_the_file_and_in_every_chunk_prompt(
    tmp_path: Path,
) -> None:
    # Twenty-one lines make two chunks, so "every chunk" is more than one prompt.
    segments = transcript("오늘 Minjun을 만났어요.", *("그냥 그래요." for _ in range(20)))
    translator = EndpointFakeTranslator(
        {segment.id: f"Line {segment.id}." for segment in segments},
        candidate_terms=("Minjun",),
        renderings={"Minjun": "민준"},
    )

    result = run(tmp_path, segments=segments, translator=translator)

    assert translator.rendering_requests, "the pipeline asked for no target rendering"
    asked = {unit.text for request in translator.rendering_requests for unit in request.units}
    assert asked == {"Minjun"}
    assert all(len(request.units) <= 20 for request in translator.rendering_requests)
    assert glossary_rows(result.job.job_dir) == [("Minjun", "민준")]

    profiles = load_pair("ko", "en")
    pair = ("Minjun", "민준")
    chunks = chunk_requests(translator)
    assert len(chunks) == 2
    for request in chunks:
        assert pair in request.glossary
        prompt = compose_prompt(
            profiles.source,
            profiles.target,
            context=request.context,
            glossary=request.glossary,
            previous_lines=request.previous_lines,
        )
        assert "- Minjun = 민준" in prompt

    first_chunk = translator.requests.index(chunks[0])
    last_rendering = translator.requests.index(translator.rendering_requests[-1])
    assert last_rendering < first_chunk


# --- GL3.4: a candidate the answer omits is context only -------------------------------


def test_a_candidate_the_answer_omits_keeps_an_empty_target_and_stays_out_of_the_prompt(
    tmp_path: Path,
) -> None:
    segments = transcript("오늘 Minjun과 Seoul에 갔어요.", "다음 날 또 갔어요.")
    translator = EndpointFakeTranslator(
        {segment.id: f"Line {segment.id}." for segment in segments},
        candidate_terms=("Minjun", "Seoul"),
        renderings={"Minjun": "민준"},
    )

    result = run(tmp_path, segments=segments, translator=translator)

    assert translator.rendering_requests, "the pipeline asked for no target rendering"
    asked = {unit.text for request in translator.rendering_requests for unit in request.units}
    assert asked == {"Minjun", "Seoul"}
    assert glossary_rows(result.job.job_dir) == [("Minjun", "민준"), ("Seoul", "")]

    profiles = load_pair("ko", "en")
    chunks = chunk_requests(translator)
    assert chunks
    for request in chunks:
        assert request.glossary == (("Minjun", "민준"),)
        prompt = compose_prompt(
            profiles.source,
            profiles.target,
            context=request.context,
            glossary=request.glossary,
            previous_lines=request.previous_lines,
        )
        assert "- Minjun = 민준" in prompt
        assert "Seoul" not in prompt


# --- lane 05 step 4: condense before trim ----------------------------------------------


def test_a_cue_too_long_for_its_span_is_condensed_and_not_trimmed(tmp_path: Path) -> None:
    source = long_cue()
    policy = CuePolicy(**load_pair("ko", "en").target.cue.model_dump())
    assert not text_fits(LONG_TEXT, source.end_ms - source.start_ms, policy), (
        "fixture error: the translated line already fits its span, so nothing must condense"
    )
    translator = EndpointFakeTranslator(
        {1: LONG_TEXT},
        condense_of=LONG_TEXT,
        condensed=CONDENSED_TEXT,
    )

    result = run(tmp_path, segments=(source,), translator=translator)

    assert len(translator.condense_requests) == 1
    request = translator.condense_requests[0]
    assert len(request.units) == 1
    assert request.units[0].text == LONG_TEXT

    kinds = [adjustment.kind for adjustment in result.fit.adjustments]
    assert "condense" in kinds
    assert "trim" not in kinds
    assert " ".join(result.fit.cues[0].lines) == CONDENSED_TEXT
    qa = json.loads(result.qa_path.read_text(encoding="utf-8"))
    assert qa["condenses"] == 1
    assert qa["trims"] == 0


def test_a_condense_that_drops_a_number_is_rejected_and_the_trim_is_recorded(
    tmp_path: Path,
) -> None:
    source = long_cue()
    policy = CuePolicy(**load_pair("ko", "en").target.cue.model_dump())
    assert not text_fits(DIGIT_TEXT, source.end_ms - source.start_ms, policy), (
        "fixture error: the translated line already fits its span, so nothing must condense"
    )
    translator = EndpointFakeTranslator(
        {1: DIGIT_TEXT},
        condense_of=DIGIT_TEXT,
        condensed=DROPS_THE_NUMBER,
    )

    result = run(tmp_path, segments=(source,), translator=translator)

    assert len(translator.condense_requests) == 1
    assert translator.condense_requests[0].units[0].text == DIGIT_TEXT

    cue = result.fit.cues[0]
    assert "42" in " ".join(cue.lines)
    kinds = [adjustment.kind for adjustment in result.fit.adjustments]
    assert "condense" not in kinds
    trims = [adjustment for adjustment in result.fit.adjustments if adjustment.kind == "trim"]
    assert len(trims) == 1
    assert trims[0].cue_id == cue.id
    assert "->" in trims[0].detail
    qa = json.loads(result.qa_path.read_text(encoding="utf-8"))
    assert qa["trims"] == 1
    assert qa["condenses"] == 0
