"""English: a shipped profile for either role: speech in English into another language,
or another language's speech into English."""

from subsmith.languages.attribution import WordAttribution
from subsmith.languages.profile import Codes, LanguageProfile, OnscreenOcr, PromptRules
from subsmith.languages.profiles._defaults import CUE_DEFAULTS, LATIN_CREDIT_WORDS
from subsmith.languages.script import LATIN
from subsmith.languages.tags import Tag

SOURCE_RULES = """\
Keep proper nouns, brands and places as English spells them, and carry the speaker's
contractions and sentence fragments into the translation instead of expanding them.
Never add a title or honorific the English line did not say."""

TARGET_RULES = """\
Write natural spoken English in the register of the scene, not a word-for-word gloss.
Use standard punctuation and capitalisation, and keep each subtitle line a unit of speech.
Never use em-dashes or en-dashes in the subtitle text. Rewrite the line with a comma, a
colon, parentheses or a full stop instead."""

PROFILE = LanguageProfile(
    tag=Tag("en"),
    name="English",
    prompt=PromptRules(source_rules=SOURCE_RULES, target_rules=TARGET_RULES),
    cue=CUE_DEFAULTS,
    codes=Codes(aliases=("eng",), iso_639_2b="eng"),
    script=LATIN,
    attribution=WordAttribution(words=LATIN_CREDIT_WORDS),
    # A CPU only machine takes the dedicated mobile recogniser; an accelerator takes the
    # multilingual server recogniser, which is the larger ch/en/ja build.
    onscreen=OnscreenOcr(recognisers=("english_mobile", "multilingual_server")),
)

__all__ = ["PROFILE", "SOURCE_RULES", "TARGET_RULES"]
