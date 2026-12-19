"""The skip rule: a target that already exists beside the video or inside the container.

Each accepted sidecar style is recognised beside the video and inside `Subs/` or
`Subtitles/`. An embedded track counts when its IETF tag, `language` element or title
resolves to the target, text or bitmap; an untagged or unresolved stream does not. A
`forced` or `commentary` track does not count, while `sdh` and `cc` do. Every skip logs the
raw value and its interpretation, and `force` processes a file the rule would skip.

The shipped `en` profile is the target throughout, with one inline regional profile for
the near-miss case: the rule reads its vocabulary from the profile it is handed.
"""

import os
from pathlib import Path

import pytest

from subsmith.languages.profile import Codes, LanguageProfile, OnscreenOcr, PromptRules
from subsmith.languages.profiles import REGISTRY
from subsmith.languages.profiles._defaults import CUE_DEFAULTS
from subsmith.languages.script import LATIN
from subsmith.languages.tags import Tag
from subsmith.pipeline.types import Probe, Stream
from subsmith.watch.skip import Decision, decide

EN = REGISTRY.profile("en")
KO = REGISTRY.profile("ko")
PT_BR = LanguageProfile(
    tag=Tag("pt-br"),
    name="Portuguese (Brazil)",
    prompt=PromptRules(),
    cue=CUE_DEFAULTS,
    codes=Codes(aliases=("pob", "por", "por-pt")),
    script=LATIN,
    attribution=None,
    onscreen=OnscreenOcr(recognisers=()),
)


def make_video(tmp_path: Path) -> Path:
    path = tmp_path / "Movie.mkv"
    path.write_bytes(b"")
    return path


def make_stream(
    *,
    language: str | None = None,
    language_ietf: str | None = None,
    title: str | None = None,
    usable: bool = True,
    forced: bool = False,
    commentary: bool = False,
) -> Stream:
    return Stream(
        index=3,
        codec_type="subtitle",
        codec_name="subrip",
        language=language,
        language_ietf=language_ietf,
        title=title,
        usable=usable,
        forced=forced,
        commentary=commentary,
    )


def make_probe(*streams: Stream) -> Probe:
    return Probe(container="matroska,webm", duration_ms=120_000, streams=streams)


def test_a_japanese_target_skips_a_video_whose_sidecar_or_track_names_the_language(
    tmp_path: Path,
) -> None:
    video = make_video(tmp_path)
    japanese = REGISTRY.profile("ja")
    (tmp_path / "Movie.jpn.srt").write_bytes(b"")

    assert decide(video, [japanese]).skip
    assert decide(video, [japanese], probe=make_probe(make_stream(language="jpn"))).skip


@pytest.mark.parametrize(
    "name",
    [
        "Movie.en.srt",  # the two-letter code, .srt
        "Movie.eng.srt",  # the three-letter alias
        "Movie.en-US.srt",  # a region on a target without one
        "Movie.eng.forced.srt",  # a qualifier before the extension
        "Movie.en.sdh.srt",
        "Movie.en.default.srt",
        "Movie.en.cc.srt",
        "Movie.en.ass",  # .ass is a sidecar too
        "Movie.English.srt",  # the profile's name
    ],
)
def test_each_accepted_sidecar_style_satisfies_the_target(tmp_path: Path, name: str) -> None:
    """the marker between the video stem and the extension is read."""
    video = make_video(tmp_path)
    (tmp_path / name).write_bytes(b"")

    decision = decide(video, [EN])

    assert decision.skip
    assert decision.missing == ()
    assert isinstance(decision, Decision)


@pytest.mark.parametrize(
    "name",
    [
        "Movie.ko.srt",  # another language
        "Movie.srt",  # no marker at all
        "Movie.en.vtt",  # not a subtitle sidecar extension
        "Movie.2020.en.srt",  # only the first token is the marker, and 2020 names no language
        "Movie.en.Extended.srt",  # a trailing token that is not a qualifier
        "Other.en.srt",  # another video's sidecar
        "Movie.en.srt.bak",  # an editor's backup
    ],
)
def test_a_sidecar_that_does_not_name_the_target_leaves_it_missing(
    tmp_path: Path, name: str
) -> None:
    """recognition is bounded to the accepted names, not a substring search."""
    video = make_video(tmp_path)
    (tmp_path / name).write_bytes(b"")

    decision = decide(video, [EN])

    assert not decision.skip
    assert decision.missing == (EN,)


@pytest.mark.parametrize("folder", ["Subs", "Subtitles"])
def test_a_sidecar_in_a_subtitle_folder_satisfies_the_target(tmp_path: Path, folder: str) -> None:
    """the same names inside Subs/ or Subtitles/ count."""
    video = make_video(tmp_path)
    (tmp_path / folder).mkdir()
    sidecar = tmp_path / folder / "Movie.eng.srt"
    sidecar.write_bytes(b"")

    decision = decide(video, [EN])

    assert decision.skip
    assert str(sidecar) in decision.lines()[0]


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_an_unreadable_subtitle_folder_is_a_miss_and_the_track_still_decides(
    tmp_path: Path,
) -> None:
    """A folder the process cannot list is a miss, so the embedded track still decides."""
    video = make_video(tmp_path)
    folder = tmp_path / "Subs"
    folder.mkdir()
    folder.chmod(0o000)
    try:
        decision = decide(video, [EN], probe=make_probe(make_stream(language="eng")))
    finally:
        folder.chmod(0o700)

    assert decision.skip
    assert decision.lines() == (f'skip {video} en: embedded stream 3: language="eng" -> en',)


@pytest.mark.parametrize(
    ("field", "stream"),
    [
        ("language_ietf", make_stream(language_ietf="en")),
        ("language", make_stream(language="eng")),
        ("title", make_stream(title="English")),
    ],
)
def test_an_embedded_track_satisfies_from_each_field_in_turn(
    tmp_path: Path, field: str, stream: Stream
) -> None:
    """the IETF tag, the language element and the title all resolve."""
    video = make_video(tmp_path)
    value = getattr(stream, field)

    decision = decide(video, [EN], probe=make_probe(stream))

    assert decision.skip
    assert decision.lines() == (f'skip {video} en: embedded stream 3: {field}="{value}" -> en',)


def test_a_bitmap_track_still_satisfies_the_target(tmp_path: Path) -> None:
    """PGS and VobSub count, because the viewer still has subtitles."""
    video = make_video(tmp_path)
    stream = Stream(
        index=3,
        codec_type="subtitle",
        codec_name="hdmv_pgs_subtitle",
        usable=False,
        language="eng",
    )

    decision = decide(video, [EN], probe=make_probe(stream))

    assert decision.skip
    assert decision.missing == ()


@pytest.mark.parametrize(
    "stream",
    [
        make_stream(),  # untagged: no field at all
        make_stream(language="und"),  # undecided
        make_stream(title="Klingon"),  # a name no profile claims
    ],
    ids=["untagged", "und", "unresolved-title"],
)
def test_an_untagged_or_unresolved_track_does_not_satisfy(tmp_path: Path, stream: Stream) -> None:
    """guessing is a silent skip, so unknown never counts."""
    video = make_video(tmp_path)

    decision = decide(video, [EN], probe=make_probe(stream))

    assert not decision.skip
    assert decision.missing == (EN,)


def test_a_bare_language_against_a_regional_target_is_a_near_miss(tmp_path: Path) -> None:
    """pt is not evidence of pt-BR; the raw value is kept for the log."""
    video = make_video(tmp_path)
    stream = make_stream(language="por")

    decision = decide(video, [PT_BR], probe=make_probe(stream))

    assert not decision.skip
    assert decision.missing == (PT_BR,)
    assert decision.lines() == ()
    assert len(decision.near_misses) == 1
    near = decision.near_misses[0]
    assert near.target == PT_BR
    assert near.evidence.field == "language"
    assert near.evidence.raw == "por"


@pytest.mark.parametrize(
    "stream",
    [
        make_stream(language="eng", forced=True),
        make_stream(language="eng", commentary=True),
    ],
    ids=["forced", "commentary"],
)
def test_a_flagged_track_does_not_satisfy(tmp_path: Path, stream: Stream) -> None:
    """a flag on the stream refuses it whatever its language says."""
    video = make_video(tmp_path)

    decision = decide(video, [EN], probe=make_probe(stream))

    assert not decision.skip
    assert decision.missing == (EN,)


@pytest.mark.parametrize(
    "title",
    [
        "English (Forced)",
        "English Commentary",
        "English (Commentary)",
    ],
)
def test_a_title_that_names_part_of_the_dialogue_refuses_the_whole_track(
    tmp_path: Path, title: str
) -> None:
    """the language element still matches, but the title says it is not the dialogue."""
    video = make_video(tmp_path)
    stream = make_stream(language="eng", title=title)

    decision = decide(video, [EN], probe=make_probe(stream))

    assert not decision.skip
    assert decision.missing == (EN,)


@pytest.mark.parametrize(
    "title",
    [
        "English SDH",
        "English (SDH)",
        "English (CC)",
    ],
)
def test_an_sdh_or_cc_title_satisfies_the_target(tmp_path: Path, title: str) -> None:
    """SDH and CC are the whole dialogue and do count."""
    video = make_video(tmp_path)
    stream = make_stream(title=title)

    decision = decide(video, [EN], probe=make_probe(stream))

    assert decision.skip
    assert decision.missing == ()


def test_every_skip_line_names_the_raw_value_and_its_interpretation(tmp_path: Path) -> None:
    """a sidecar skip line carries the file, the marker read and the tag it resolved to."""
    video = make_video(tmp_path)
    sidecar = tmp_path / "Movie.eng.srt"
    sidecar.write_bytes(b"")

    decision = decide(video, [EN])

    assert decision.lines() == (f'skip {video} en: sidecar {sidecar}: name="eng" -> en',)


def test_a_skip_line_names_the_target_and_leaves_the_other_target_missing(tmp_path: Path) -> None:
    """the log line names the target that was skipped, not the video as a whole."""
    video = make_video(tmp_path)
    (tmp_path / "Movie.eng.srt").write_bytes(b"")

    decision = decide(video, [EN, KO])

    assert decision.missing == (KO,)
    assert len(decision.lines()) == 1
    assert " en:" in decision.lines()[0]


def test_force_processes_a_file_the_rule_would_skip(tmp_path: Path) -> None:
    """`--force` runs the job anyway and still records what the rule saw."""
    video = make_video(tmp_path)
    sidecar = tmp_path / "Movie.eng.srt"
    sidecar.write_bytes(b"")

    skipped = decide(video, [EN])
    forced = decide(video, [EN], force=True)

    assert skipped.skip
    assert skipped.missing == ()
    assert not forced.skip
    assert forced.missing == (EN,)
    assert forced.lines() == ()
    assert len(forced.existing) == 1
    assert forced.existing[0].evidence.raw == "eng"
    assert forced.existing[0].evidence.field == "name"
