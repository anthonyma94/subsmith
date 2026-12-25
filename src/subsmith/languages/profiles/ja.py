"""Japanese: a shipped profile for either role: speech in Japanese into another language,
or another language's speech into Japanese."""

from subsmith.languages.attribution import WordAttribution
from subsmith.languages.profile import (
    Codes,
    CueSettings,
    LanguageProfile,
    OnscreenOcr,
    PromptRules,
)
from subsmith.languages.profiles._defaults import CUE_DEFAULTS, LATIN_CREDIT_WORDS
from subsmith.languages.script import JAPANESE
from subsmith.languages.tags import Tag

SOURCE_RULES = """\
Keep -san, -chan, -kun, -sama, -sensei and -senpai romanized and attached to the name.
Speech level and sentence-final particles are content: translate what they say about the
speaker and the addressee. Never add "Mr.", "Ms." or "sir" to convey politeness."""

# Japanese credit labels. Broadcast cards write some of them without a colon, and the
# Latin words ride along when the footage comes from an international agency.
JAPANESE_CREDIT_WORDS: tuple[str, ...] = (
    "提供",
    "協力",
    "制作",
    "製作",
    "映像",
    "写真",
    "資料",
    "出典",
    "撮影",
    "画像",
)

# `映像提供 NHK` writes the label tail with a space and the credited party after it, so
# this tail takes a space instead of a separator. A caption that opens with a qualifier
# (`提供なし`) is still a caption: the tail is the label's last word, not any word.
JAPANESE_SPACE_SEPARATED: tuple[str, ...] = ("提供",)

TARGET_RULES = """\
Write natural spoken Japanese in the register of the scene, not a word-for-word gloss.
Keep names and sentence-final particles as Japanese writes them and choose the speech
level the speaker and addressee call for. Never use em-dashes or en-dashes in the
subtitle text. Rewrite the line with a comma, a colon, parentheses or a full stop instead."""

# The marks that end a clause in Japanese text: the ideographic comma and full stop and
# the full-width exclamation and question marks. Japanese writes no spaces between words,
# so a long cue splits at these marks.
JAPANESE_CLAUSE_MARKS: tuple[str, ...] = (
    "、",
    "。",
    "！",  # noqa: RUF001 - the full-width mark is the data
    "？",  # noqa: RUF001 - the full-width mark is the data
)

PROFILE = LanguageProfile(
    tag=Tag("ja"),
    name="Japanese",
    prompt=PromptRules(source_rules=SOURCE_RULES, target_rules=TARGET_RULES),
    cue=CueSettings.model_validate(
        {**CUE_DEFAULTS.model_dump(), "clause_marks": JAPANESE_CLAUSE_MARKS}
    ),
    codes=Codes(aliases=("jpn",), iso_639_2b="jpn"),
    script=JAPANESE,
    attribution=WordAttribution(
        words=LATIN_CREDIT_WORDS + JAPANESE_CREDIT_WORDS,
        space_separated=JAPANESE_SPACE_SEPARATED,
    ),
    # Paddle publishes no Japanese PP-OCRv5 recogniser as ONNX, so the multilingual builds
    # cover it. A machine without an accelerator takes the mobile build; an accelerator
    # takes the server build.
    onscreen=OnscreenOcr(recognisers=("multilingual_mobile", "multilingual_server")),
)

__all__ = [
    "JAPANESE_CLAUSE_MARKS",
    "JAPANESE_CREDIT_WORDS",
    "JAPANESE_SPACE_SEPARATED",
    "PROFILE",
    "SOURCE_RULES",
    "TARGET_RULES",
]
