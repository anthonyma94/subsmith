# Lane 11: languages

Identity, codes, defaults and per-language rules for the language profiles.

## Inputs

One Python module per language under `src/subsmith/languages/profiles/`, the shared defaults
module beside them, and the user's settings file.

## Outputs

A registry of profiles built from that package, the map from container language strings to
tags, and the resolved source-target pair a job runs with.

## Design notes

**The module name is the identity.** A profile lives in `profiles/ko.py`, `profiles/en.py`,
`profiles/zh_hant.py`, named by its canonical BCP 47 tag with `-` written as `_` because a
dash is not an identifier. Tags are case-insensitive (RFC 5646 section 2.1.1), so lookups
fold case and the module name is lowercase for the same reason a filename was. The registry
refuses a module whose declared tag disagrees with its name. A tag the registry has
deprecated is refused with the replacement in the message (`jw` is `jv`, `zh-yue` is `yue`),
so the fix is in the error rather than in a comment.

**A profile is a validated object, not a file.** Each module exposes a `PROFILE` built
through the same frozen model, so a hand-written profile is checked by the same rules a
loaded one was: cue numbers ordered, a prompt fragment that cannot be blank in the role the
pair needs it for, unknown fields refused. A language whose rules are like English's needs
no code beyond its data.

**Three vocabularies, one of them stored.** The tag names the language and everything the
app writes. The ISO code is the tag's language subtag, derived and never stored: two
letters is ISO 639-1, three is ISO 639-2 or 639-3, and the IANA registry says which. The
Whisper token is the only code a profile may carry, because faster-whisper accepts a fixed
set of 100 tokens and is not a BCP 47 consumer: `jv.py` carries `whisper="jw"`, and every
other language inherits its subtag.

**Container strings are aliases.** Matroska's `Language` element and MP4's `mdhd` field are
ISO 639-2, and BCP 47 mostly does not contain those strings at all: the registry has `ko`,
`zh`, `jv`, and not `kor`, `zho`, `chi`, `jav`. Each profile therefore lists the spellings
other software uses in `codes.aliases` (`ko.py` carries `kor`), and the registry builds the
map once at startup. Aliases are inbound only. A string claimed by two languages is
ambiguous by construction, which is honest, because `chi` can be Mandarin or Cantonese; a
test pins the intended set so an accidental duplicate fails the gate. Matching a track to a
profile prefers the requested tag and reports the ambiguity in `qa.json`; a string with no
claim matches nothing, and recognition runs.

**Behaviour is a slot on the profile, and the lanes stay language-agnostic.** A stage whose
rules differ per language reads them from the profile rather than holding a vocabulary of
its own. The slot is a frozen model carrying data and one typed method: for attribution,
the words a credit label is built from, the connectors between label and party, and the
label tails that take a space where the language writes no separator. The default
implementation evaluates that data the same way for every language; a language whose shape
genuinely differs subclasses it and overrides the method. The slot is required: a language
states its rule, or states that it has none, because a default would let a new language
forget it and silently translate its credit lines. A stage that needs the rule takes the
profile, and a language with no rule means every card is content. `pipeline/` and
`onscreen/` name no language and hold no per-language vocabulary.

**Cue numbers are settings with shipped seeds.** The defaults module carries characters per
line, characters per second, minimum duration and maximum duration. A profile overrides any
of them, and usually overrides none. At load the target profile's four numbers enter the
same in-memory settings object every other setting comes from, and the fit stage reads them
there, never from a module constant or directly from the profile. v1 ships no screen for
them, and that is the whole of the limitation: the value already lives where a screen would
write it. Line counts are not here: how many lines a subtitle may occupy is a screen rule
(FT5.9), so a line count in a cue table is refused. The policy is the target's, because it
describes how the output language reads; a source profile's numbers are ignored until that
language is a target.

**Prompt fragments are the one language setting with a screen in v1.** A user may replace a
language's prompt fragments under `[language."ko".prompt]`, keyed by tag and resolved the
same way as a module. A `cue` key under `prompt` is refused because that table holds prompt
fragments only, not because cue numbers are fixed; the numbers belong at the language level
and reach the pipeline through settings. Pair-keyed settings do not exist: adding a target
language must not multiply configuration.

**Deliverables carry the tag.** The output is `<stem>.<tag>.srt` and `<stem>.<tag>.ass`,
lowercase, so `zh-hant` and `zh-hans` cannot collide. The cost is stated: VLC and mpv select
subtitle tracks by two or three letter codes, so a hyphenated suffix displays but is not
guaranteed to match a language preference. The prompt names each language as `Name [tag]`,
because the model reads the name and the tag disambiguates the script.

## Acceptance assertions

- LG11.1 Every shipped profile is named by a canonical lowercase BCP 47 tag, loading one by
  any casing resolves to the same profile, and a module whose declared tag disagrees with
  its module name is refused.
- LG11.2 A tag the registry deprecates is refused with its preferred replacement in the
  message.
- LG11.3 No profile stores an ISO code; the language subtag is the only ISO code the
  registry derives.
- LG11.4 `codes.whisper` is refused unless it is one of the tokens faster-whisper accepts,
  and it defaults to the language subtag when absent.
- LG11.5 Every alias claimed by a profile resolves through the registry to that profile, and
  a string claimed by two languages is reported as ambiguous rather than resolved.
- LG11.6 A profile is refused when its cue numbers are unordered, its prompt fragment is
  blank in the role the pair needs it for, it carries an unknown field, or it omits its
  attribution slot.
- LG11.7 Cue numbers reach the fit stage from the in-memory settings object, seeded by the
  defaults module and the target profile, and a line count inside a cue table is refused.
- LG11.8 The cue policy a job uses is the target language's.
- LG11.9 The deliverable is `<stem>.<tag>.srt` and `<stem>.<tag>.ass` with the tag
  lowercased.
- LG11.10 The prompt names each language as `Name [tag]`.
- LG11.11 Settings overrides are keyed by tag and accept either prompt fragment in v1; no
  pair-keyed setting exists, and cue numbers are resolved in the same in-memory settings
  object rather than held as constants.
- LG11.12 A stage that needs per-language behaviour reads it from the profile, and no module
  under `pipeline/` or `onscreen/` holds a vocabulary of its own.
- LG11.13 An attribution card is identified by the source profile's attribution rule, and a
  source profile with no rule classifies every card as content.
