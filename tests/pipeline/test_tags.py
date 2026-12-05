"""The tag type: a value is validated once, and every receiver sees it canonical.

These tests cover the guarantee themselves. Nothing downstream of `Tag` may raise a
`TagError`, so the invalid inputs belong here, not in every caller's tests.
"""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ValidationError

from subsmith.languages.tags import DEPRECATED, Tag, TagError


@pytest.mark.parametrize(
    ("raw", "canonical"),
    [("en", "en"), ("KO", "ko"), (" zh-Hant ", "zh-hant")],
)
def test_a_tag_is_trimmed_and_lowercased(raw: str, canonical: str) -> None:
    tag = Tag(raw)

    assert tag == canonical
    assert isinstance(tag, Tag)


@pytest.mark.parametrize("raw", ["", "   ", "!!", "english", "zh-hans-cn-x-private", 5])
def test_a_non_tag_is_refused(raw: object) -> None:
    with pytest.raises(TagError):
        Tag(raw)  # type: ignore[arg-type]


@pytest.mark.parametrize(("raw", "replacement"), sorted(DEPRECATED.items()))
def test_a_deprecated_tag_names_its_replacement(raw: str, replacement: str) -> None:
    with pytest.raises(TagError, match=replacement):
        Tag(raw)


def test_language_subtag_and_display_case_are_derived() -> None:
    tag = Tag("zh-hant")

    assert tag.language == "zh"
    assert tag.display == "zh-Hant"


def test_a_pydantic_field_of_type_tag_is_validated_and_canonical() -> None:
    class Example(BaseModel):
        tag: Tag

    assert Example.model_validate({"tag": "KO"}).tag == "ko"
    with pytest.raises(ValidationError):
        Example.model_validate({"tag": "!!"})
