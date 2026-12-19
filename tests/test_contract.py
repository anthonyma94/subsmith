"""Contract tests: the repo's own rules, enforced before any product code exists."""

import contextlib
import io
import os
import re
import tomllib
from pathlib import Path

import pytest

from subsmith import __version__
from subsmith.cli import main as cli_main
from subsmith.languages import REGISTRY

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
RELEASE_NOTES_DIR = ROOT / ".github" / "release-notes"
RELEASE_HEADER = RELEASE_NOTES_DIR / "v0.1.0.md"

REQUIRED = (
    "AGENTS.md",
    "README.md",
    "Makefile",
    "pyproject.toml",
    "LICENSE",
)

README_SECTIONS = ("What it is", "Installation", "Usage")
SHIPPED_VERBS = ("run", "watch", "settings", "models", "languages", "probe", "inspect", "status")
SUBCOMMAND_VERBS = ("settings", "models")
CLI_COMMAND = re.compile(r"subsmith-cli\s+([a-z][a-z-]*)(?:\s+([a-z][a-z-]*))?")
CLI_FLAG = re.compile(r"--[a-z][a-z0-9-]*")
DOCUMENTED_COMMANDS = (
    (("settings", "init"), ()),
    (("settings", "check"), ()),
    (("settings", "show"), ("--reveal",)),
    (
        ("run",),
        ("--source", "--target", "--context", "--job-dir", "--overwrite", "--regenerate", "--json"),
    ),
    (("watch",), ("--source", "--force", "--once")),
    (("models", "install"), ("--lang", "--whisper")),
    (("languages",), ("--json",)),
    (("probe",), ("--target", "--json")),
    (("inspect",), ("--json",)),
    (("status",), ("--json",)),
)
WORKING_RECORD_WORDS = ("lane", "spec", "card", "board", "assertion")
OUT_OF_SCOPE_PHRASES = (
    "macos",
    "diarization",
    "speaker label",
    "url input",
    "streaming input",
    "downloader",
    "waveform",
    "keyframe",
    "object detection",
    "scene description",
    "playback",
    "subtitle editing",
    "timeline",
    "llm ocr",
    "glossary edit",
    "graphical window",
    "settings screen",
    "cue table",
    "language identification",
    "interpretation handling",
    "daemon api",
    "database",
    "webhook",
)


# ISO 639-1 two-letter codes, ISO 639-2/B three-letter codes and English names, from the
# iso-codes 4.20.1 data set as published in the Nix store. A README language claim is
# checked against these tables and the shipped registry, not against a hand-picked list.
def _language_tokens(packed: str, separator: str | None = None) -> frozenset[str]:
    """Unpack the packed ISO 639 code and name tables into a set."""
    return frozenset(packed.split(separator))


ISO_639_1_CODES = _language_tokens(
    "aa ab ae af ak am an ar as av ay az ba be bg bi bm bn bo br bs ca ce ch co cr cs cu "
    "cv cy da de dv dz ee el en eo es et eu fa ff fi fj fo fr fy ga gd gl gn gu gv ha he "
    "hi ho hr ht hu hy hz ia id ie ig ii ik io is it iu ja jv ka kg ki kj kk kl km kn ko "
    "kr ks ku kv kw ky la lb lg li ln lo lt lu lv mg mh mi mk ml mn mr ms mt my na nb nd "
    "ne ng nl nn no nr nv ny oc oj om or os pa pi pl ps pt qu rm rn ro ru rw sa sc sd se "
    "sg si sk sl sm sn so sq sr ss st su sv sw ta te tg th ti tk tl tn to tr ts tt tw ty "
    "ug uk ur uz ve vi vo wa wo xh yi yo za zh zu"
)

ISO_639_2_CODES = _language_tokens(
    "aar abk ace ach ada ady afa afh afr ain aka akk ale alg alt amh ang anp apa ara arc "
    "arg arn arp art arw asm ast ath aus ava ave awa aym aze bad bai bak bal bam ban bas "
    "bat bej bel bem ben ber bho bih bik bin bis bla bnt bod bos bra bre btk bua bug bul "
    "byn cad cai car cat cau ceb cel ces cha chb che chg chk chm chn cho chp chr chu chv "
    "chy cmc cnr cop cor cos cpe cpf cpp cre crh crp csb cus cym dak dan dar day del den "
    "deu dgr din div doi dra dsb dua dum dyu dzo efi egy eka ell elx eng enm epo est eus "
    "ewe ewo fan fao fas fat fij fil fin fiu fon fra frm fro frr frs fry ful fur gaa gay "
    "gba gem gez gil gla gle glg glv gmh goh gon gor got grb grc grn gsw guj gwi hai hat "
    "hau haw heb her hil him hin hit hmn hmo hrv hsb hun hup hye iba ibo ido iii ijo iku "
    "ile ilo ina inc ind ine inh ipk ira iro isl ita jav jbo jpn jpr jrb kaa kab kac kal "
    "kam kan kar kas kat kau kaw kaz kbd kha khi khm kho kik kin kir kmb kok kom kon kor "
    "kos kpe krc krl kro kru kua kum kur kut lad lah lam lao lat lav lez lim lin lit lol "
    "loz ltz lua lub lug lui lun luo lus mad mag mah mai mak mal man map mar mas mdf mdr "
    "men mga mic min mis mkd mkh mlg mlt mnc mni mno moh mon mos mri msa mul mun mus mwl "
    "mwr mya myn myv nah nai nap nau nav nbl nde ndo nds nep new nia nic niu nld nno nob "
    "nog non nor nqo nso nub nwc nya nym nyn nyo nzi oci oji ori orm osa oss ota oto paa "
    "pag pal pam pan pap pau peo phi phn pli pol pon por pra pro pus qaa-qtz que raj rap "
    "rar roa roh rom ron run rup rus sad sag sah sai sal sam san sas sat scn sco sel sem "
    "sga sgn shn sid sin sio sit sla slk slv sma sme smi smj smn smo sms sna snd snk sog "
    "som son sot spa sqi srd srn srp srr ssa ssw suk sun sus sux swa swe syc syr tah tai "
    "tam tat tel tem ter tet tgk tgl tha tig tir tiv tkl tlh tli tmh tog ton tpi tsi tsn "
    "tso tuk tum tup tur tut tvl twi tyv udm uga uig ukr umb und urd uzb vai ven vie vol "
    "vot wak wal war was wen wln wol xal xho yao yap yid yor ypk zap zbl zen zgh zha zho "
    "znd zul zun zxx zza"
)

ISO_639_NAMES = _language_tokens(
    "abkhazian|achinese|acoli|adangme|adygei|adyghe|afar|afrihili|afrikaans|"
    "afro-asiatic languages|ainu|akan|akkadian|albanian|alemannic|aleut|"
    "algonquian languages|alsatian|altaic languages|amharic|angika|apache languages|arabic|"
    "aragonese|arapaho|arawak|armenian|aromanian|artificial languages|arumanian|assamese|"
    "asturian|asturleonese|athapascan languages|australian languages|austronesian languages|"
    "avaric|avestan|awadhi|aymara|azerbaijani|bable|balinese|baltic languages|baluchi|"
    "bambara|bamileke languages|banda languages|bantu languages|basa|bashkir|basque|"
    "batak languages|bedawiyet|beja|belarusian|bemba|bengali|berber languages|bhojpuri|"
    "bihari languages|bikol|bilin|bini|bislama|blin|bliss|blissymbolics|blissymbols|bosnian|"
    "braj|breton|buginese|bulgarian|buriat|burmese|caddo|castilian|catalan|"
    "caucasian languages|cebuano|celtic languages|central american indian languages|"
    "central khmer|chagatai|chamic languages|chamorro|chechen|cherokee|chewa|cheyenne|"
    "chibcha|chichewa|chinese|chinook jargon|chipewyan|choctaw|chuang|church slavic|"
    "church slavonic|chuukese|chuvash|classical nepal bhasa|classical newari|"
    "classical syriac|cook islands maori|coptic|cornish|corsican|cree|creek|"
    "creoles and pidgins|crimean tatar|crimean turkish|croatian|cushitic languages|czech|"
    "dakota|danish|dargwa|delaware|dene suline|dhivehi|dimili|dimli|dinka|divehi|dogri|"
    "dogrib|dravidian languages|duala|dutch|dyula|dzongkha|eastern frisian|edo|efik|"
    "egyptian|ekajuk|elamite|english|erzya|esperanto|estonian|ewe|ewondo|fang|fanti|faroese|"
    "fijian|filipino|finnish|finno-ugrian languages|flemish|fon|french|friulian|fulah|ga|"
    "gaelic|galibi carib|galician|ganda|gayo|gbaya|geez|georgian|german|germanic languages|"
    "gikuyu|gilbertese|gondi|gorontalo|gothic|grebo|greek|greenlandic|guarani|gujarati|"
    "gwich'in|haida|haitian|haitian creole|hausa|hawaiian|hebrew|herero|hiligaynon|"
    "himachali languages|hindi|hiri motu|hittite|hmong|hungarian|hupa|iban|icelandic|ido|"
    "igbo|ijo languages|iloko|imperial aramaic|inari sami|indic languages|"
    "indo-european languages|indonesian|ingush|interlingua|interlingue|inuktitut|inupiaq|"
    "iranian languages|irish|iroquoian languages|italian|japanese|javanese|jingpho|"
    "judeo-arabic|judeo-persian|kabardian|kabyle|kachin|kalaallisut|kalmyk|kamba|kannada|"
    "kanuri|kapampangan|kara-kalpak|karachay-balkar|karelian|karen languages|kashmiri|"
    "kashubian|kawi|kazakh|khasi|khoisan languages|khotanese|kikuyu|kimbundu|kinyarwanda|"
    "kirdki|kirghiz|kirmanjki|klingon|komi|kongo|konkani|korean|kosraean|kpelle|"
    "kru languages|kuanyama|kumyk|kurdish|kurukh|kutenai|kwanyama|kyrgyz|ladino|lahnda|"
    "lamba|land dayak languages|lao|latin|latvian|leonese|letzeburgesch|lezghian|limburgan|"
    "limburger|limburgish|lingala|lithuanian|lojban|low german|low saxon|lower sorbian|lozi|"
    "luba-katanga|luba-lulua|luiseno|lule sami|lunda|luo|lushai|luxembourgish|"
    "macedo-romanian|macedonian|madurese|magahi|maithili|makasar|malagasy|malay|malayalam|"
    "maldivian|maltese|manchu|mandar|mandingo|manipuri|manobo languages|manx|maori|mapuche|"
    "mapudungun|marathi|mari|marshallese|marwari|masai|mayan languages|mende|mi'kmaq|micmac|"
    "minangkabau|mirandese|mohawk|moksha|moldavian|moldovan|mon-khmer languages|mong|mongo|"
    "mongolian|montenegrin|mossi|multiple languages|munda languages|n'ko|nahuatl languages|"
    "nauru|navaho|navajo|ndonga|neapolitan|nepal bhasa|nepali|newar|newari|nias|"
    "niger-kordofanian languages|nilo-saharan languages|niuean|no linguistic content|nogai|"
    "norse|north american indian languages|north ndebele|northern frisian|northern sami|"
    "northern sotho|norwegian|norwegian bokmål|norwegian nynorsk|not applicable|"
    "nubian languages|nuosu|nyamwezi|nyanja|nyankole|nyoro|nzima|occidental|occitan|"
    "official aramaic|oirat|ojibwa|old bulgarian|old church slavonic|old newari|"
    "old slavonic|oriya|oromo|osage|ossetian|ossetic|otomian languages|pahlavi|palauan|pali|"
    "pampanga|pangasinan|panjabi|papiamento|papuan languages|pashto|pedi|persian|"
    "philippine languages|phoenician|pilipino|pohnpeian|polish|portuguese|prakrit languages|"
    "provençal|punjabi|pushto|quechua|rajasthani|rapanui|rarotongan|reserved for local use|"
    "romance languages|romanian|romansh|romany|rundi|russian|sakan|salishan languages|"
    "samaritan aramaic|sami languages|samoan|sandawe|sango|sanskrit|santali|sardinian|sasak|"
    "saxon|scots|scottish gaelic|selkup|semitic languages|sepedi|serbian|serer|shan|shona|"
    "sichuan yi|sicilian|sidamo|sign languages|siksika|sindhi|sinhala|sinhalese|"
    "sino-tibetan languages|siouan languages|skolt sami|slave|slavic languages|slovak|"
    "slovenian|sogdian|somali|songhai languages|soninke|sorbian languages|sotho|"
    "south american indian languages|south ndebele|southern altai|southern sami|spanish|"
    "sranan tongo|standard moroccan tamazight|sukuma|sumerian|sundanese|susu|swahili|swati|"
    "swedish|swiss german|syriac|tagalog|tahitian|tai languages|tajik|tamashek|tamil|tatar|"
    "telugu|tereno|tetum|thai|tibetan|tigre|tigrinya|timne|tiv|tlhingan-hol|tlicho|tlingit|"
    "tok pisin|tokelau|tonga|tsimshian|tsonga|tswana|tumbuka|tupi languages|turkish|turkmen|"
    "tuvalu|tuvinian|twi|udmurt|ugaritic|uighur|ukrainian|umbundu|uncoded languages|"
    "undetermined|upper sorbian|urdu|uyghur|uzbek|vai|valencian|venda|vietnamese|volapük|"
    "votic|wakashan languages|walloon|waray|washo|welsh|western frisian|"
    "western pahari languages|wolaitta|wolaytta|wolof|xhosa|yakut|yao|yapese|yiddish|yoruba|"
    "yupik languages|zande languages|zapotec|zaza|zazaki|zenaga|zhuang|zulu|zuni",
    "|",
)

LANGUAGE_NAME_EXTRAS = ("cantonese", "mandarin")

STALE_README_PATTERNS = (
    r"\bdesktop\s+app(?:lication)?\b",
    r"\bgui\b",
    r"pyside6",
    r"\bqt\b",
    r"\bpre-alpha\b",
    r"status:",
    r"outside\s+this\s+repository",
)


def _readme() -> str:
    return README.read_text(encoding="utf-8")


def _level_two_sections(text: str) -> dict[str, str]:
    """The body under each second-level heading, keyed by the heading text."""
    parts = re.split(r"(?m)^## (.+)$", text)
    return {parts[index].strip(): parts[index + 1] for index in range(1, len(parts) - 1, 2)}


def _no_working_record_words(text: str) -> list[str]:
    lowered = text.lower()
    return [word for word in WORKING_RECORD_WORDS if re.search(rf"\b{word}\b", lowered)]


LANGUAGE_CODE = re.compile(r"^[a-z]{2,3}(?:-[a-z0-9]+)*$")
FLAG_LANGUAGE = re.compile(r"--(?:source|target)(?:=|\s+)([a-z][a-z0-9-]*)")


def _shipped_language_tokens() -> set[str]:
    """Every tag, name, alias and ISO code the shipped profiles answer to."""
    shipped: set[str] = set()
    for profile in REGISTRY.profiles.values():
        shipped.add(str(profile.tag).lower())
        shipped.add(profile.name.lower())
        shipped.update(alias.lower() for alias in profile.codes.aliases)
        if profile.codes.iso_639_2b is not None:
            shipped.add(profile.codes.iso_639_2b.lower())
    return shipped


def _unshipped_language_claims(text: str) -> list[str]:
    """Language tags, flag values and names in text that no shipped profile answers to.

    Tags are read from backticked code spans and `--source`/`--target` values, the positions
    where the README states a language tag; names are read across the prose. A token is
    judged against the ISO 639 tables so `iso`, a CLI verb or an output naming value is not
    mistaken for a language claim.
    """
    lowered = text.lower()
    shipped = _shipped_language_tokens()
    candidates: set[str] = set()
    for span in re.findall(r"`([^`\n]+)`", lowered):
        token = span.strip()
        if token in SHIPPED_VERBS or not LANGUAGE_CODE.match(token):
            continue
        primary = token.split("-", 1)[0]
        if primary in ISO_639_1_CODES or primary in ISO_639_2_CODES or primary in shipped:
            candidates.add(token)
    candidates.update(FLAG_LANGUAGE.findall(lowered))
    claims = [f"tag:{token}" for token in sorted(candidates) if token not in shipped]
    names = ISO_639_NAMES | frozenset(LANGUAGE_NAME_EXTRAS)
    claims.extend(
        f"name:{name}"
        for name in sorted(names)
        if name not in shipped and re.search(rf"\b{re.escape(name)}\b", lowered)
    )
    return claims


VERB_QUANTIFIER = re.compile(
    r"\b(?:every|all|each|any)\s+(?:[a-z-]+\s+)*(?:verb|verbs|operation|operations|command|commands)\b"
)


def _claim_sentences(text: str) -> list[str]:
    """Sentences in text that advertise a machine-readable mode or `--json`."""
    return [
        sentence
        for sentence in re.split(r"(?<=[.!?])\s+", text)
        if "machine-readable" in sentence.lower() or "--json" in sentence.lower()
    ]


def _claim_verbs(sentence: str) -> tuple[str, ...]:
    """Shipped verbs named by a machine-readable claim sentence.

    A verb counts whether it is backticked or written in plain prose, so a sentence such
    as "watch accepts a machine-readable mode" cannot slip past the guard. A sentence
    that puts a quantifier over verbs next to the claim ("every verb has a
    machine-readable mode") claims all shipped verbs, whether or not it names them.
    """
    lowered = sentence.lower()
    if VERB_QUANTIFIER.search(lowered):
        return SHIPPED_VERBS
    return tuple(
        verb
        for verb in SHIPPED_VERBS
        if re.search(rf"(?<![\w-]){re.escape(verb)}(?![\w-])", lowered)
    )


def _machine_readable_verbs(text: str) -> tuple[str, ...]:
    """Shipped verbs named in every machine-readable or `--json` claim sentence in text."""
    verbs: list[str] = []
    for sentence in _claim_sentences(text):
        for verb in _claim_verbs(sentence):
            if verb not in verbs:
                verbs.append(verb)
    return tuple(verbs)


def _unmapped_claims(text: str) -> list[str]:
    """Machine-readable claim sentences in text that name no shipped verb.

    Only a sentence advertising a "machine-readable" mode must name a verb; a sentence
    that documents `--json` alone sits in a verb's subsection or command table row and is
    flag documentation, not an advertisement.
    """
    return [
        sentence
        for sentence in _claim_sentences(text)
        if "machine-readable" in sentence.lower() and not _claim_verbs(sentence)
    ]


def _help_text(*arguments: str) -> tuple[str, int]:
    """Run `subsmith-cli <arguments> --help` in process and return its text and exit code."""
    output = io.StringIO()
    code = 0
    try:
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            parsed = cli_main([*arguments, "--help"])
        code = 0 if parsed == 0 else parsed
    except SystemExit as exit_request:
        code = int(exit_request.code or 0)
    return output.getvalue(), code


def _usage_subsections(body: str) -> list[tuple[str | None, str]]:
    """The Usage section's preamble and its third-level subsections."""
    parts = re.split(r"(?m)^### (.+)$", body)
    sections: list[tuple[str | None, str]] = [(None, parts[0])]
    for index in range(1, len(parts) - 1, 2):
        sections.append((parts[index].strip(), parts[index + 1]))
    return sections


def _usage_units(body: str) -> list[str]:
    """The body split into unwrapped sentences, code lines and table rows."""
    units: list[str] = []
    block: list[str] = []
    in_fence = False

    def flush() -> None:
        if not block:
            return
        paragraph = " ".join(line.strip() for line in block)
        block.clear()
        units.extend(part.strip() for part in re.split(r"(?<=[.!?])\s+", paragraph) if part.strip())

    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            flush()
            in_fence = not in_fence
            continue
        if in_fence:
            if stripped:
                units.append(stripped)
            continue
        if not stripped:
            flush()
            continue
        if stripped.startswith("|"):
            flush()
            units.append(stripped)
            continue
        block.append(line)
    flush()
    return units


def _commands_in(text: str) -> list[tuple[str, ...]]:
    """Every `subsmith-cli` command a README unit shows, verb plus subcommand when present.

    Unknown verbs are kept so the usage guard can reject a README command the CLI would
    exit 2 on instead of silently dropping it.
    """
    found: list[tuple[str, ...]] = []
    for verb, second in CLI_COMMAND.findall(text):
        command: tuple[str, ...] = (
            (verb, second) if verb in SUBCOMMAND_VERBS and second else (verb,)
        )
        if command not in found:
            found.append(command)
    return found


def _documented_usage(text: str) -> tuple[dict[tuple[str, ...], frozenset[str]], frozenset[str]]:
    """Commands and flags the README Usage section shows, and the global flags before the verb.

    Every Usage subsection contributes its heading alongside its body, so a command or flag
    shown in a heading reaches the same help-text guard as one shown in the text below it.
    """
    sections = _usage_subsections(_level_two_sections(text)["Usage"])
    global_flags: set[str] = set()
    for title, body in sections:
        if title is None:
            for unit in _usage_units(body):
                global_flags.update(CLI_FLAG.findall(unit))
    commands: dict[tuple[str, ...], set[str]] = {}
    for title, body in sections:
        units = [*(_usage_units(title) if title is not None else ()), *_usage_units(body)]
        context: list[tuple[str, ...]] = []
        for unit in units:
            for command in _commands_in(unit):
                if command not in context:
                    context.append(command)
        for unit in units:
            found = _commands_in(unit)
            flags = set(CLI_FLAG.findall(unit)) - global_flags
            if not flags and not found:
                continue
            for command in found or context:
                commands.setdefault(command, set()).update(flags)
    return (
        {command: frozenset(flags) for command, flags in commands.items()},
        frozenset(global_flags),
    )


def test_required_files_exist() -> None:
    for name in REQUIRED:
        assert (ROOT / name).is_file(), f"missing {name}"


def test_pyproject_declares_python_314() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["name"] == "subsmith"
    assert data["project"]["requires-python"] == ">=3.14"


def test_agents_md_names_the_check_command() -> None:
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert "make check" in text


SEMVER = re.compile(r"^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$")


def test_version_is_semver() -> None:
    assert SEMVER.match(__version__), f"version {__version__!r} is not SemVer"


def test_commit_hook_is_versioned_and_installable() -> None:
    hook = ROOT / ".githooks" / "commit-msg"
    assert hook.is_file(), "the commit-msg hook must be in the repo"
    if os.name != "nt":
        assert hook.stat().st_mode & 0o111, "the commit-msg hook must be executable"
    installer = (ROOT / "scripts" / "install-hooks.sh").read_text(encoding="utf-8")
    assert "core.hooksPath" in installer


BANNED = ("hermes", "kanban", "discord", "notify-subscribe", "agents.local")


def test_versioned_docs_hold_no_agent_or_operator_specifics() -> None:
    """The docs describe the code. Anything about a runtime, a board or a person is out."""
    docs = [
        ROOT / "README.md",
        ROOT / "AGENTS.md",
        ROOT / "CONTRIBUTING.md",
    ]
    docs.extend(sorted((ROOT / "docs").rglob("*.md")))
    docs.extend(sorted(RELEASE_NOTES_DIR.glob("*.md")))
    offenders = [
        f"{path.relative_to(ROOT)}: {token}"
        for path in docs
        for token in BANNED
        if token in path.read_text(encoding="utf-8").lower()
    ]
    assert not offenders, offenders


def test_readme_has_the_three_required_sections() -> None:
    headings = list(_level_two_sections(_readme()))
    assert tuple(headings) == README_SECTIONS, headings


def test_readme_opens_with_what_subsmith_is() -> None:
    sections = _level_two_sections(_readme())
    assert list(sections)[:1] == ["What it is"], list(sections)
    opening = sections["What it is"].split("###", 1)[0].lower()
    for phrase in (
        "command line tool",
        "video",
        "subtitle",
        "openai-compatible",
        "on your machine",
    ):
        assert phrase in opening, f"README opening is missing {phrase!r}"


def test_readme_features_list_the_shipped_capabilities() -> None:
    sections = _level_two_sections(_readme())
    assert "What it is" in sections
    body = sections["What it is"]
    assert "### Features" in body, "the features list belongs under What it is"
    features = body.split("### Features", 1)[1].lower()
    for capability in (
        "run",
        "watch",
        "settings",
        "models",
        "languages",
        "probe",
        "inspect",
        "status",
        "plex",
        "jellyfin",
        "iso",
        "plain",
        "sidecar",
        "embedded subtitle track",
        "burned-in",
        "on-screen text",
        "subsmith-windows-x64.zip",
        "subsmith-linux-x64.tar.gz",
        "dockerfile.cpu",
        "dockerfile.cuda",
        "nix flake",
    ):
        assert capability in features, f"features list is missing {capability!r}"


@pytest.mark.parametrize("phrase", OUT_OF_SCOPE_PHRASES)
def test_readme_does_not_present_out_of_scope_capability(phrase: str) -> None:
    lowered = _readme().lower()
    assert phrase not in lowered, f"out-of-scope item appears in README: {phrase!r}"


def test_readme_names_no_language_beyond_the_shipped_profiles() -> None:
    claims = _unshipped_language_claims(_readme())
    assert claims == [], f"README names language tokens beyond the shipped profiles: {claims}"


@pytest.mark.parametrize(
    "sentence",
    (
        "`es` and `fr` target tags work too.",
        "`es-MX` and `pt-BR` target tags work too.",
        "`spa` and `jpn` target tags work too.",
        "Spanish and French target tags work too.",
        "Pass `--target es` or `--source fr`.",
        "Pass --target es or --source fr.",
        "Mandarin and Cantonese target tags work too.",
    ),
)
def test_language_guard_reports_tokens_outside_the_shipped_profiles(sentence: str) -> None:
    assert _unshipped_language_claims(sentence)


@pytest.mark.parametrize(
    "sentence",
    (
        "`ko` and `en` target tags work too.",
        "Korean and English target tags work too.",
        "`eng` and `kor` are the ISO codes.",
        "Pass `--target ko` or `--source en`.",
        "Output naming is `iso`; `run`, `watch` and `settings` are verbs.",
    ),
)
def test_language_guard_accepts_shipped_profile_tokens(sentence: str) -> None:
    assert _unshipped_language_claims(sentence) == []


def test_machine_readable_claims_name_only_verbs_that_document_json() -> None:
    readme = _readme()
    unmapped = _unmapped_claims(readme)
    assert not unmapped, f"README claims a machine-readable mode without naming a verb: {unmapped}"
    advertised = _machine_readable_verbs(readme)
    assert advertised, "README advertises no machine-readable mode"
    for verb in advertised:
        help_text, code = _help_text(verb)
        assert code == 0, f"subsmith-cli {verb} --help exited {code}"
        assert "--json" in help_text, (
            f"README advertises {verb!r} as machine-readable but --help does not document --json"
        )


@pytest.mark.parametrize(
    ("sentence", "expected"),
    (
        ("Every verb has a machine-readable mode.", SHIPPED_VERBS),
        ("All verbs accept `--json`.", SHIPPED_VERBS),
        ("Each verb supports machine-readable output.", SHIPPED_VERBS),
        ("Every operation offers `--json`.", SHIPPED_VERBS),
        ("All five verbs accept `--json`.", SHIPPED_VERBS),
        ("Any verb accepts `--json`.", SHIPPED_VERBS),
        ("Each of the verbs has a machine-readable mode.", SHIPPED_VERBS),
        ("`run` and `status` accept `--json` for machine-readable output.", ("run", "status")),
        ("watch accepts a machine-readable mode.", ("watch",)),
        ("Every operation has a verb.", ()),
    ),
)
def test_machine_readable_guard_maps_claims_to_verbs(
    sentence: str, expected: tuple[str, ...]
) -> None:
    assert _machine_readable_verbs(sentence) == expected


def test_machine_readable_guard_reads_claims_from_every_readme_section() -> None:
    sample = (
        "## What it is\n\n### Features\n\n- Fast.\n\n"
        "## Usage\n\nEvery verb has a machine-readable mode.\n"
    )
    assert _machine_readable_verbs(sample) == SHIPPED_VERBS
    assert _unmapped_claims(sample) == []


@pytest.mark.parametrize(
    ("sentence", "unmapped"),
    (
        ("Machine-readable output is available.", True),
        ("Every verb has a machine-readable mode.", False),
        ("watch accepts a machine-readable mode.", False),
        ("`run` and `status` accept `--json` for machine-readable output.", False),
        ("Every operation has a verb.", False),
    ),
)
def test_machine_readable_guard_flags_claims_that_name_no_verb(
    sentence: str, unmapped: bool
) -> None:
    assert bool(_unmapped_claims(sentence)) is unmapped


def test_readme_installation_matches_the_shipped_packaging() -> None:
    sections = _level_two_sections(_readme())
    assert "Installation" in sections
    installation = sections["Installation"]
    build = (ROOT / "packaging" / "build.py").read_text(encoding="utf-8")
    windows = re.search(r'WINDOWS_ARCHIVE = "([^"]+)"', build)
    linux = re.search(r'LINUX_ARCHIVE = "([^"]+)"', build)
    assert windows is not None and linux is not None
    for token in (
        windows.group(1),
        linux.group(1),
        "Dockerfile.cpu",
        "Dockerfile.cuda",
        "--home /app",
        "github:anthonyma94/subsmith",
        "nixosModules.default",
        "programs.subsmith.enable",
        "Python 3.14",
        "uv venv --python 3.14",
    ):
        assert token in installation, f"installation section is missing {token!r}"
    for dockerfile in ("Dockerfile.cpu", "Dockerfile.cuda"):
        assert (ROOT / dockerfile).is_file(), dockerfile


def test_readme_usage_shows_every_verb_and_the_files_a_job_writes() -> None:
    sections = _level_two_sections(_readme())
    assert "Usage" in sections
    usage = sections["Usage"]
    for command in (
        "subsmith-cli settings init",
        "subsmith-cli settings check",
        "subsmith-cli run --source ko --target en",
        "subsmith-cli watch",
    ):
        assert command in usage, f"usage section does not show {command!r}"
    for verb in SHIPPED_VERBS:
        assert re.search(rf"subsmith-cli [^\n]*\b{verb}\b", usage), f"usage omits {verb}"
    for artifact in (
        "holiday.mkv",
        "holiday.en.srt",
        "holiday.en.ass",
        "probe.json",
        "audio.wav",
        "segments.json",
        "glossary.tsv",
        "translated.json",
        "cues.json",
        "qa.json",
    ):
        assert artifact in usage, f"worked example omits {artifact!r}"


def test_every_usage_command_and_flag_exists() -> None:
    commands, _ = _documented_usage(_readme())
    failures: list[str] = []
    for command, flags in sorted(commands.items()):
        label = " ".join(command)
        help_text, code = _help_text(*command)
        if code != 0:
            failures.append(f"{label}: --help exited {code}")
            continue
        failures.extend(
            f"{label}: --help does not document {flag}"
            for flag in sorted(flags)
            if flag not in help_text
        )
    assert not failures, f"README Usage shows commands or flags the CLI rejects: {failures}"


@pytest.mark.parametrize(
    ("preamble", "expected"),
    (
        ("Run `subsmith-cli transcribe /media/drama` to transcribe.", ("transcribe",)),
        ("Point `subsmith-cli status` at the watched roots.", ("status",)),
    ),
)
def test_usage_guard_reads_commands_shown_in_the_usage_preamble(
    preamble: str, expected: tuple[str, ...]
) -> None:
    sample = (
        "## Usage\n\n"
        "Every command is a verb after `subsmith-cli`. `--version` prints the version.\n"
        f"{preamble}\n"
    )
    commands, _ = _documented_usage(sample)
    assert expected in commands


@pytest.mark.parametrize(
    ("heading", "body", "command", "flags"),
    (
        (
            "Watch a directory with `subsmith-cli transcribe`",
            "`subsmith-cli watch` reconciles once.",
            ("transcribe",),
            frozenset(),
        ),
        (
            "Watch a directory",
            "`subsmith-cli watch` reconciles once.",
            ("watch",),
            frozenset(),
        ),
        (
            "Watch a directory with `--frobnicate`",
            "`subsmith-cli watch` reconciles once.",
            ("watch",),
            frozenset({"--frobnicate"}),
        ),
        (
            "Watch a directory with `subsmith-cli status --frobnicate`",
            "`subsmith-cli watch` reconciles once.",
            ("status",),
            frozenset({"--frobnicate"}),
        ),
    ),
)
def test_usage_guard_reads_commands_and_flags_shown_in_a_subsection_heading(
    heading: str, body: str, command: tuple[str, ...], flags: frozenset[str]
) -> None:
    sample = (
        f"## Usage\n\nEvery command is a verb after `subsmith-cli`.\n\n### {heading}\n\n{body}\n"
    )
    commands, _ = _documented_usage(sample)
    assert command in commands
    assert commands[command] == flags


@pytest.mark.parametrize(
    ("unit", "expected"),
    (
        (
            "Or subsmith-cli transcribe --source ko --target en /media/drama/holiday.mkv.",
            (("transcribe",),),
        ),
        ("Run `subsmith-cli settings init` to write the file.", (("settings", "init"),)),
        ("`subsmith-cli watch /media/drama` reconciles once.", (("watch",),)),
    ),
)
def test_usage_guard_records_every_verb_shown_including_unshipped_ones(
    unit: str, expected: tuple[tuple[str, ...], ...]
) -> None:
    assert tuple(_commands_in(unit)) == expected


def test_usage_guard_covers_the_minimum_documented_commands() -> None:
    commands, _ = _documented_usage(_readme())
    for command, flags in DOCUMENTED_COMMANDS:
        label = " ".join(command)
        assert command in commands, f"README Usage no longer shows {label}"
        help_text, code = _help_text(*command)
        assert code == 0, f"{label}: --help exited {code}"
        for flag in flags:
            assert flag in help_text, f"{label}: --help no longer documents {flag}"


def test_documented_global_flags_work_before_the_verb(tmp_path: Path) -> None:
    _, global_flags = _documented_usage(_readme())
    assert global_flags == frozenset({"--home", "--version"}), global_flags
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        assert cli_main(["--version"]) == 0
    assert __version__ in output.getvalue()
    with contextlib.redirect_stdout(io.StringIO()):
        assert cli_main(["--home", str(tmp_path), "languages"]) == 0


@pytest.mark.parametrize("stale", STALE_README_PATTERNS)
def test_readme_drops_desktop_app_and_pre_alpha_wording(stale: str) -> None:
    text = _readme().lower()
    assert re.search(stale, text) is None, f"README still carries stale wording: {stale}"


def test_readme_has_no_working_record_vocabulary() -> None:
    assert _no_working_record_words(_readme().lower()) == []


def test_v010_release_header_exists_and_reads_in_the_readme_voice() -> None:
    assert RELEASE_HEADER.is_file(), "missing .github/release-notes/v0.1.0.md"
    text = RELEASE_HEADER.read_text(encoding="utf-8").lower()
    for phrase in (
        "v0.1.0",
        "readme",
        "installation",
        "no macos build",
        "korean and english",
        "japanese as a source",
        "no diarization",
        "no window",
    ):
        assert phrase in text, f"release header is missing {phrase!r}"
    for token in BANNED:
        assert token not in text, f"release header carries banned token {token!r}"
    assert _no_working_record_words(text) == []
