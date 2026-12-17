"""Deliverable names and placement: the two `[output]` settings that shape a filename.

The writer holds no language table of its own: the two-letter code is the tag's primary
subtag, the three-letter code comes from the languages package, and `plain` keeps the
whole BCP 47 tag as written, hyphens included. Every naming function takes a validated
`Tag`, because a bare string has never been checked to be well formed.
"""

from dataclasses import replace
from pathlib import Path

import pytest

import subsmith.pipeline.naming
from subsmith.languages import load_pair
from subsmith.languages.iso639 import ISO_639_2B, iso_639_2b_map
from subsmith.languages.profile import Codes
from subsmith.languages.profiles import REGISTRY
from subsmith.languages.tags import Tag
from subsmith.pipeline.naming import (
    Location,
    NameStyle,
    NamingError,
    code_for,
    deliverable_directory,
    deliverable_stem,
)
from subsmith.pipeline.run import Deliverables, run_targets
from subsmith.pipeline.types import FieldError, JobConfig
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
        (NameStyle.PLAIN, "ko", "input.ko"),
        (NameStyle.PLEX, "en", "input.en"),
        (NameStyle.JELLYFIN, "en", "input.en"),
        (NameStyle.ISO, "en", "input.eng"),
        (NameStyle.PLAIN, "en", "input.en"),
        (NameStyle.PLEX, "pt-br", "input.pt"),
        (NameStyle.PLAIN, "pt-br", "input.pt-br"),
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


def test_the_iso_639_2b_map_is_generated_from_the_language_profiles() -> None:
    """Each profile declares its own code, so a new language adds no row beside the map."""
    declared = {
        str(profile.tag.language): profile.codes.iso_639_2b
        for profile in REGISTRY.profiles.values()
        if profile.codes.iso_639_2b is not None
    }
    assert declared == ISO_639_2B

    korean = REGISTRY.profile("ko")
    renamed = korean.model_copy(update={"tag": Tag("de"), "codes": Codes(iso_639_2b="ger")})
    assert iso_639_2b_map([renamed]) == {"de": "ger"}
    uncoded = korean.model_copy(update={"tag": Tag("pt"), "codes": Codes()})
    assert iso_639_2b_map([uncoded]) == {}


def test_the_writer_refuses_a_bare_string_for_the_tag(tmp_path: Path) -> None:
    video = tmp_path / "input.mkv"

    with pytest.raises(NamingError, match="Tag"):
        deliverable_stem(video, "ko", NameStyle.PLAIN)  # type: ignore[arg-type]
    with pytest.raises(NamingError, match="Tag"):
        code_for(str(Tag("ko")), NameStyle.ISO)  # type: ignore[arg-type]


def test_the_writer_asks_the_languages_package_for_the_code_rather_than_holding_a_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A table inside the writer would keep answering `kor` here."""
    monkeypatch.setattr(subsmith.pipeline.naming, "iso_639_2b", lambda tag: "zzz")

    assert code_for(Tag("ko"), NameStyle.ISO) == "zzz"


def test_placement_selects_beside_the_video_or_its_subs_folder(tmp_path: Path) -> None:
    video = tmp_path / "video.mkv"

    assert deliverable_directory(video, Location.SAME_DIR) == tmp_path
    assert deliverable_directory(video, Location.SUBS_FOLDER) == tmp_path / "Subs"


def test_a_subs_folder_deliverable_creates_the_folder_and_lands_in_it(tmp_path: Path) -> None:
    video = tmp_path / "video.mkv"
    video.write_bytes(b"not really media")
    job = make_job(video, tmp_path)
    pair = load_pair("ko", "en")
    directory = deliverable_directory(video, Location.SUBS_FOLDER)

    result = run_targets(
        job,
        source=pair.source,
        targets=[pair.target],
        transcriber=FakeTranscriber(),
        translator_for=lambda target: FakeTranslator(),
        runner=FakeMediaRunner(),
        deliverables=Deliverables(directory, ("srt",), NameStyle.PLAIN),
    )

    expected = tmp_path / "Subs" / "video.en.srt"
    assert result.deliverables == (expected,)
    assert expected.is_file()


def test_same_dir_writes_beside_the_video_without_creating_a_subs_folder(
    tmp_path: Path,
) -> None:
    video = tmp_path / "video.mkv"
    video.write_bytes(b"not really media")
    job = make_job(video, tmp_path)
    pair = load_pair("ko", "en")
    directory = deliverable_directory(video, Location.SAME_DIR)

    result = run_targets(
        job,
        source=pair.source,
        targets=[pair.target],
        transcriber=FakeTranscriber(),
        translator_for=lambda target: FakeTranslator(),
        runner=FakeMediaRunner(),
        deliverables=Deliverables(directory, ("srt",), NameStyle.PLAIN),
    )

    assert result.deliverables == (tmp_path / "video.en.srt",)
    assert (tmp_path / "video.en.srt").is_file()
    assert not (tmp_path / "Subs").exists()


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


def test_a_run_writes_the_iso_code_when_the_naming_setting_asks_for_it(tmp_path: Path) -> None:
    video = tmp_path / "input.mkv"
    video.write_bytes(b"not really media")
    job = make_job(video, tmp_path)
    pair = load_pair("ko", "en")

    result = run_targets(
        job,
        source=pair.source,
        targets=[pair.target],
        transcriber=FakeTranscriber(),
        translator_for=lambda target: FakeTranslator(),
        runner=FakeMediaRunner(),
        deliverables=Deliverables(tmp_path, ("srt",), NameStyle.ISO),
    )

    assert result.deliverables == (tmp_path / "input.eng.srt",)
    assert (tmp_path / "input.eng.srt").is_file()


def test_deliverables_refuse_a_bare_string_for_the_naming_style(tmp_path: Path) -> None:
    with pytest.raises(FieldError, match="NameStyle"):
        Deliverables(tmp_path, ("srt",), "plex")  # type: ignore[arg-type]
