"""The composed scene context: the user's words beside the video's own names.

A run tells every model call what video it is working on without the user typing anything:
the input file's name without its directory or extension, the container's stored title when
it differs from the name, and the user's own scene context verbatim. The guard wording that
says those names are only hints travels with the rendered prompt block.
"""

from pathlib import Path

from subsmith.pipeline.context import (
    SCENE_CONTEXT_GUIDANCE,
    compose_scene_context,
    scene_context_block,
)


def test_compose_scene_context_puts_the_file_name_title_and_user_text_in_order() -> None:
    context = compose_scene_context(
        Path("/home/someone/Videos/Interview.mkv"),
        video_title="TWICE MISAMO Interview",
        user_context="a variety show interview with the group",
    )

    assert context == (
        "Video file name: Interview\n"
        "Stored video title: TWICE MISAMO Interview\n"
        "User scene context: a variety show interview with the group"
    )


def test_an_absent_or_equal_title_leaves_the_file_name_once() -> None:
    path = Path("/videos/Clark.mkv")

    without_title = compose_scene_context(path, video_title=None, user_context="")
    equal_title = compose_scene_context(path, video_title="clark", user_context="")

    assert without_title == "Video file name: Clark"
    assert equal_title == "Video file name: Clark"


def test_a_generic_name_passes_through_unchanged_with_no_directory_path() -> None:
    context = compose_scene_context(
        Path("/home/anthony/Downloads/clip.mkv"), video_title="", user_context=""
    )

    assert context == "Video file name: clip"
    assert "anthony" not in context
    assert "Downloads" not in context
    assert ".mkv" not in context


def test_the_user_context_arrives_verbatim_even_when_it_looks_like_metadata() -> None:
    note = "Video file name: wrong, it is a parody of a show; keep it as typed"

    context = compose_scene_context(Path("/videos/clip.mkv"), video_title=None, user_context=note)

    assert context == f"Video file name: clip\nUser scene context: {note}"


def test_the_scene_context_block_carries_the_metadata_guard_beside_the_context() -> None:
    block = scene_context_block("Video file name: clip")

    assert block.startswith("## Scene context\nVideo file name: clip\n")
    assert "metadata hints" in block
    assert "generic or uninformative" in block
    assert "ignore it when it says nothing" in block
    assert "outranks" in block
    assert SCENE_CONTEXT_GUIDANCE in block


def test_the_scene_context_block_is_empty_without_context() -> None:
    assert scene_context_block("") == ""
    assert scene_context_block("   \n ") == ""
