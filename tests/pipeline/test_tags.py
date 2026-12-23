"""The tag type: a value is validated once, and every receiver sees it canonical.

These tests cover the guarantee themselves. Nothing downstream of `Tag` may raise a
`TagError`, so the invalid inputs belong here, not in every caller's tests.
"""

import pytest
from pydantic import BaseModel, ValidationError

from subsmith.languages.tags import DEPRECATED, Tag, TagError


def test_a_tag_is_trimmed_and_lowercased() -> None:
    for raw, canonical in [("en", "en"), ("KO", "ko"), (" zh-Hant ", "zh-hant")]:
        tag = Tag(raw)

        assert tag == canonical
        assert isinstance(tag, Tag)


def test_a_non_tag_is_refused() -> None:
    cases: list[object] = ["", "   ", "!!", "english", "zh-hans-cn-x-private", 5]
    for raw in cases:
        with pytest.raises(TagError):
            Tag(raw)  # type: ignore[arg-type]


def test_a_deprecated_tag_names_its_replacement() -> None:
    for raw, replacement in sorted(DEPRECATED.items()):
        with pytest.raises(TagError, match=replacement):
            Tag(raw)


def test_language_subtag_and_display_case_are_derived() -> None:
    tag = Tag("zh-hant")

    assert tag.language == "zh"
    assert tag.display == "zh-Hant"


def test_script_and_region_are_derived_from_the_subtags() -> None:
    """The resolver asks a tag whether it carries a variety, so the parts are read once here."""
    cases = [
        ("en", None, None, ()),
        ("zh-hant", "hant", None, ("hant",)),
        ("pt-br", None, "br", ("br",)),
        ("zh-hant-tw", "hant", "tw", ("hant", "tw")),
        ("es-419", None, "419", ("419",)),
    ]
    for raw, script, region, subtags in cases:
        tag = Tag(raw)

        assert tag.subtags == subtags
        assert tag.script == script
        assert tag.region == region


def test_a_pydantic_field_of_type_tag_is_validated_and_canonical() -> None:
    class Example(BaseModel):
        tag: Tag

    assert Example.model_validate({"tag": "KO"}).tag == "ko"
    with pytest.raises(ValidationError):
        Example.model_validate({"tag": "!!"})
