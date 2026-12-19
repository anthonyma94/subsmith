"""The script slots a language profile declares: code point ranges and membership.

`covers` looks at letters only, so punctuation and digits are neither evidence for nor
against a script, and a line with no letter at all is in no script. The Japanese script
covers kana and kanji; a Latin or mixed line is not covered.
"""

from subsmith.languages.script import JAPANESE


def test_the_japanese_script_covers_kana_and_kanji_and_rejects_latin() -> None:
    assert JAPANESE.covers("こんにちは世界")
    assert JAPANESE.covers("カタカナー々〆")
    assert JAPANESE.covers("ｶﾀｶﾅ")
    assert not JAPANESE.covers("Hello world")
    assert not JAPANESE.covers("こんにちは world")
    assert not JAPANESE.covers("123")
