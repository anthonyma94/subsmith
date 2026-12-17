"""Korean: the source profile for the first shipped pair."""

from subsmith.languages.attribution import WordAttribution
from subsmith.languages.profile import Codes, LanguageProfile, OnscreenOcr, PromptRules
from subsmith.languages.profiles._defaults import CUE_DEFAULTS, LATIN_CREDIT_WORDS
from subsmith.languages.script import HANGUL
from subsmith.languages.tags import Tag

SOURCE_RULES = """\
Keep -ssi, -nim, sunbae, oppa, unnie, noona, hyung, maknae, won romanized and attached.
Speech level is content: banmal and jondaemal change word choice and contractions.
Never add "sir" or "ma'am" to convey politeness."""

# Korean credit labels. Broadcasts also carry Latin ones when the footage comes from an
# international agency, so the Latin words ride along.
KOREAN_CREDIT_WORDS: tuple[str, ...] = ("출처", "제공", "사진", "자료", "영상", "이미지")

# `출처 MBC 뉴스` and `사진제공 MBC` write no colon, so these label tails take a space and
# the credited party instead of a separator. A card that opens with a qualifier
# (`사진 잘 찍었네`) is still a caption: the tail is the label's last word, not any word.
KOREAN_SPACE_SEPARATED: tuple[str, ...] = ("출처", "제공")

PROFILE = LanguageProfile(
    tag=Tag("ko"),
    name="Korean",
    prompt=PromptRules(source_rules=SOURCE_RULES),
    cue=CUE_DEFAULTS,
    codes=Codes(aliases=("kor",), iso_639_2b="kor"),
    script=HANGUL,
    attribution=WordAttribution(
        words=LATIN_CREDIT_WORDS + KOREAN_CREDIT_WORDS,
        space_separated=KOREAN_SPACE_SEPARATED,
    ),
    # Paddle ships no server sized Korean recogniser, so this is the one build, on every
    # machine. The accelerator still buys the server detector and a faster session.
    onscreen=OnscreenOcr(recognisers=("korean_mobile",)),
)

__all__ = ["KOREAN_CREDIT_WORDS", "KOREAN_SPACE_SEPARATED", "PROFILE", "SOURCE_RULES"]
