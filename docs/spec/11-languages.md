# Lane 11: languages

Identity, codes and defaults for the language profiles.

## Inputs

One TOML file per language under `src/subsmith/languages/`, the shared `_defaults.toml`
beside them, and the user's settings file.

## Outputs

A registry of loaded profiles, the map from container language strings to tags, and the
resolved source-target pair a job runs with.

## Design notes

**The file name is the identity.** A profile is named by its canonical BCP 47 tag, in
lowercase: `en.toml`, `ko.toml`, `zh-hant.toml`. Tags are case-insensitive (RFC 5646
section 2.1.1), so lookups fold case and the on-disk name is lowercase because Windows
and macOS cannot hold two files that differ only in case. A tag the registry has
deprecated is refused with the replacement in the message (`jw` is `jv`, `zh-yue` is
`yue`), so the fix is in the error rather than in a comment. The file does not repeat its
tag: a `tag` key is refused.

**Three vocabularies, one of them stored.** The tag names the language and everything the
app writes. The ISO code is the tag's language subtag, derived and never stored: two
letters is ISO 639-1, three is ISO 639-2 or 639-3, and the IANA registry says which. The
Whisper token is the only code a profile may carry, because faster-whisper accepts a
fixed set of 100 tokens and is not a BCP 47 consumer: `jv.toml` carries
`[codes] whisper = "jw"`, and every other language inherits its subtag.

**Container strings are aliases.** Matroska's `Language` element and MP4's `mdhd` field
are ISO 639-2, and BCP 47 mostly does not contain those strings at all: the registry has
`ko`, `zh`, `jv`, and not `kor`, `zho`, `chi`, `jav`. Each profile therefore lists the
spellings other software uses in `[codes] aliases` (`ko.toml` carries `kor`), and the
registry builds the map once at startup. Aliases are inbound only. A string claimed by
two languages is ambiguous by construction, which is honest, because `chi` can be
Mandarin or Cantonese; a test pins the intended set so an accidental duplicate fails the
gate. Matching a track to a profile prefers the requested tag and reports the ambiguity
in `qa.json`; a string with no claim matches nothing, and recognition runs.

**Cue numbers are settings with shipped seeds.** `_defaults.toml` carries characters per
line, characters per second, minimum duration and maximum duration. A profile overrides
any of them in its own `[cue]` table, and usually overrides none. At load the target
profile's four numbers enter the same in-memory settings object every other setting comes
from, and the fit stage reads them there, never from a module constant or directly from
the profile. v1 ships no screen for them, and that is the whole of the limitation: the
value already lives where a screen would write it. Line counts are not here: how many
lines a subtitle may occupy is a screen rule (FT5.9), so `max_lines` in a cue table is
refused. The policy is the target's, because it describes how the output language reads;
a source profile's numbers are ignored until that language is a target.

**Prompt fragments are the one language setting with a screen in v1.** A user may
replace a language's prompt fragments under `[language."ko".prompt]`, keyed by tag and
resolved the same way as a filename. A `cue` key under `prompt` is refused because that
table holds prompt fragments only, not because cue numbers are fixed; the numbers belong
at the language level and reach the pipeline through settings. Pair-keyed settings do not
exist: adding a target language must not multiply configuration.

**Deliverables carry the tag.** The output is `<stem>.<tag>.srt` and `<stem>.<tag>.ass`,
lowercase, so `zh-hant` and `zh-hans` cannot collide. The cost is stated: VLC and mpv
select subtitle tracks by two or three letter codes, so a hyphenated suffix displays but
is not guaranteed to match a language preference. The prompt names each language as
`Name [tag]`, because the model reads the name and the tag disambiguates the script.

## Acceptance assertions

- LG11.1 Every shipped profile is named by a canonical lowercase BCP 47 tag, and loading
  one by any casing resolves to the same profile.
- LG11.2 A profile file that carries a `tag` key is refused, and the message names the
  filename as the identity.
- LG11.3 A deprecated tag is refused with its preferred replacement in the message.
- LG11.4 No profile stores an ISO code; the language subtag is the only ISO code the
  loader derives.
- LG11.5 `codes.whisper` is refused unless it is one of the tokens faster-whisper
  accepts, and it defaults to the language subtag when absent.
- LG11.6 Every alias claimed by a profile resolves through the registry to that profile,
  and a string claimed by two languages is reported as ambiguous rather than resolved.
- LG11.7 Cue numbers reach the fit stage from the in-memory settings object, seeded by
  `_defaults.toml` and the target profile, and a line count inside a cue table is
  refused.
- LG11.8 The cue policy a job uses is the target language's.
- LG11.9 The deliverable is `<stem>.<tag>.srt` and `<stem>.<tag>.ass` with the tag
  lowercased.
- LG11.10 The prompt names each language as `Name [tag]`.
- LG11.11 Settings overrides are keyed by tag and accept either prompt fragment in v1;
  no pair-keyed setting exists, and cue numbers are resolved in the same in-memory
  settings object rather than held as constants.
