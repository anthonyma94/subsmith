"""The credit rule: a vocabulary and the ways a label hooks onto the credited party.

The table below is the behaviour the review settled: a label only counts when the
party follows it, a Korean label needs no colon, and a caption that merely contains a
credit word stays a graphic. The cases run against the shipped Korean rule, because that is
the language whose cards forced every branch.
"""

import pytest
from pydantic import ValidationError

from subsmith.languages.attribution import Attribution, WordAttribution
from subsmith.languages.profiles.en import PROFILE as ENGLISH
from subsmith.languages.profiles.ja import PROFILE as JAPANESE
from subsmith.languages.profiles.ko import PROFILE as KOREAN

CREDITS = (
    "Photo Credit: Jane Doe",
    "Photos: MBC",
    "Photo Credit:Jane",
    "Image Source: Unsplash",
    "Credit Photo: Kim",
    "Photo by Jane Doe",
    "Photo - Jane Doe",
    "photo credit: lowercase",
    "자료 출처: MBC",
    "자료출처: MBC",
    "사진제공: MBC",
    "• 출처: MBC",
    "사진 제공 MBC",
    "영상 제공 JTBC",
    "출처 MBC 뉴스",
    "Photo",
    "출처",
    "제공",
)

GRAPHICS = (
    "Resource Center",
    "Photo Zone",
    "Photography Class",
    "Credit card accepted",
    "Video Zone",
    "Source of the Nile",
    "사진 잘 찍었네",
    "영상 통화 중",
    "Notice",
    "",
    "   ",
    "1",
    "12",
)


def rules() -> Attribution:
    assert KOREAN.attribution is not None
    return KOREAN.attribution


@pytest.mark.parametrize("card", CREDITS)
def test_a_credit_label_with_a_party_is_an_attribution(card: str) -> None:
    assert rules().check_attribution(card) is True


@pytest.mark.parametrize("card", GRAPHICS)
def test_a_caption_that_only_contains_a_credit_word_is_a_graphic(card: str) -> None:
    assert rules().check_attribution(card) is False


def test_a_korean_label_takes_a_space_where_english_takes_a_colon() -> None:
    assert rules().check_attribution("출처 MBC 뉴스") is True
    assert rules().check_attribution("출처: MBC") is True
    assert rules().check_attribution("출처표기") is False


def test_the_accepted_false_positive_is_stated() -> None:
    """A caption opening with `출처` and continuing after a space reads as a credit.

    Requiring a colon would drop real Korean credits, which is the failure the rule exists
    to prevent, so this case is accepted rather than fixed.
    """
    assert rules().check_attribution("출처 표기 방법") is True


def test_a_latin_label_takes_a_plural_and_another_script_does_not() -> None:
    assert rules().check_attribution("Photos: MBC") is True
    assert rules().check_attribution("출처s MBC") is False


def test_connectors_are_per_language() -> None:
    without_connectors = WordAttribution(words=("Photo",), connectors=())

    assert without_connectors.check_attribution("Photo by Jane") is False
    assert rules().check_attribution("Photo by Jane") is True


def test_a_rule_covers_only_the_language_it_belongs_to() -> None:
    assert ENGLISH.attribution is not None
    assert ENGLISH.attribution.check_attribution("Photo Credit: Jane") is True
    assert ENGLISH.attribution.check_attribution("출처 MBC 뉴스") is False


def test_the_japanese_credit_rule_classifies_credit_cards_and_leaves_captions_content() -> None:
    rules = JAPANESE.attribution
    assert rules is not None
    for card in ("提供：NHK", "写真提供：共同通信", "映像提供 NHK"):  # noqa: RUF001 - card text
        assert rules.check_attribution(card) is True, card
    assert rules.check_attribution("今日はいい天気ですね。") is False


def test_an_empty_vocabulary_is_refused() -> None:
    with pytest.raises(ValidationError, match="words"):
        WordAttribution(words=())


def test_a_space_separated_tail_must_be_one_of_the_words() -> None:
    with pytest.raises(ValidationError, match="space_separated"):
        WordAttribution(words=("Photo",), space_separated=("출처",))


def test_an_unknown_field_is_refused() -> None:
    with pytest.raises(ValidationError, match="colours"):
        WordAttribution(words=("Photo",), colours=("red",))  # type: ignore[call-arg]
