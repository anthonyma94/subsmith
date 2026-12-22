"""Deliverable names: the source stem and tag code each naming style puts in the filename.

`plain` keeps the whole BCP 47 tag as written, the two-letter code is the tag's primary
subtag, and the three-letter ISO code comes from the language profiles.
"""

from dataclasses import replace
from pathlib import Path

import pytest

from subsmith.languages import load_pair
from subsmith.languages.tags import Tag
from subsmith.pipeline.naming import (
    NameStyle,
    NamingError,
    code_for,
    deliverable_stem,
)
from subsmith.pipeline.run import run_targets
from subsmith.pipeline.types import JobConfig
from tests.fakes import FakeMediaRunner, FakeTranscriber, FakeTranslator


def make_job(source: Path, tmp_path: Path) -> JobConfig:
    return JobConfig(
        input_path=source,
        job_dir=tmp_path / "job",
        source_lang="ko",
        target_lang="en",
        model="tiny",
        device="cpu",
    )


def test_plain_naming_uses_the_source_stem_and_the_lowercased_tag(tmp_path: Path) -> None:
    video = tmp_path / "Show (2020).mkv"

    assert deliverable_stem(video, Tag("KO"), NameStyle.PLAIN) == "Show (2020).ko"
    assert deliverable_stem(video, Tag("PT-BR"), NameStyle.PLAIN) == "Show (2020).pt-br"


@pytest.mark.parametrize(
    ("style", "tag", "expected"),
    [
        (NameStyle.PLEX, "ko", "input.ko"),
        (NameStyle.JELLYFIN, "ko", "input.ko"),
        (NameStyle.ISO, "ko", "input.kor"),
        (NameStyle.ISO, "en", "input.eng"),
        (NameStyle.PLEX, "pt-br", "input.pt"),
    ],
)
def test_each_naming_style_writes_its_own_code_between_the_stem_and_the_extension(
    tmp_path: Path, style: NameStyle, tag: str, expected: str
) -> None:
    video = tmp_path / "input.mkv"

    stem = deliverable_stem(video, Tag(tag), style)

    assert f"{stem}.srt" == f"{expected}.srt"


def test_iso_naming_refuses_a_language_with_no_three_letter_code() -> None:
    with pytest.raises(NamingError, match="pt-br"):
        code_for(Tag("pt-br"), NameStyle.ISO)


def test_the_default_deliverables_are_the_stem_tag_srt_and_ass_with_the_tag_lowercased(
    tmp_path: Path,
) -> None:
    """No Deliverables argument: both formats, named from the whole lowercased tag."""
    video = tmp_path / "input.mkv"
    video.write_bytes(b"not really media")
    job = replace(make_job(video, tmp_path), target_lang="pt-br")
    pair = load_pair("ko", "en")
    regional = pair.target.model_copy(update={"tag": Tag("PT-BR"), "name": "Brazilian Portuguese"})

    result = run_targets(
        job,
        source=pair.source,
        targets=[regional],
        transcriber=FakeTranscriber(),
        translator_for=lambda target: FakeTranslator(),
        runner=FakeMediaRunner(),
    )

    expected = (tmp_path / "input.pt-br.srt", tmp_path / "input.pt-br.ass")
    assert result.deliverables == expected
    for path in expected:
        assert path.is_file(), path
