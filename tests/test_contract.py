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
NON_SHIPPED_LANGUAGE_NAMES = (
    "japanese",
    "chinese",
    "mandarin",
    "cantonese",
    "spanish",
    "french",
    "german",
    "portuguese",
    "italian",
    "russian",
    "arabic",
    "hindi",
    "thai",
    "vietnamese",
    "turkish",
    "polish",
    "dutch",
    "swedish",
    "indonesian",
    "malay",
    "tamil",
    "tagalog",
)
NON_SHIPPED_LANGUAGE_CODES = (
    "ja",
    "zh",
    "jpn",
    "zho",
    "spa",
    "fra",
    "deu",
    "por",
    "ita",
    "rus",
    "ara",
    "hin",
    "tha",
    "vie",
)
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


def _machine_readable_verbs() -> tuple[str, ...]:
    """Shipped verbs named in README features sentences that advertise machine-readable output."""
    body = _level_two_sections(_readme())["What it is"]
    features = body.split("### Features", 1)[1]
    verbs: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", features):
        lowered = sentence.lower()
        if "machine-readable" not in lowered and "--json" not in lowered:
            continue
        for verb in re.findall(r"`([a-z-]+)`", sentence):
            if verb in SHIPPED_VERBS and verb not in verbs:
                verbs.append(verb)
    return tuple(verbs)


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
    shipped = {
        token.lower()
        for profile in REGISTRY.profiles.values()
        for token in (str(profile.tag), profile.name, *profile.codes.aliases)
    }
    text = _readme().lower()
    for language in (*NON_SHIPPED_LANGUAGE_NAMES, *NON_SHIPPED_LANGUAGE_CODES):
        if language in shipped:
            continue
        assert re.search(rf"\b{language}\b", text) is None, (
            f"README names language {language!r} beyond the shipped profiles"
        )


def test_machine_readable_claims_name_only_verbs_that_document_json() -> None:
    advertised = _machine_readable_verbs()
    assert advertised, "README advertises no machine-readable mode"
    for verb in advertised:
        help_text, code = _help_text(verb)
        assert code == 0, f"subsmith-cli {verb} --help exited {code}"
        assert "--json" in help_text, (
            f"README advertises {verb!r} as machine-readable but --help does not document --json"
        )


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


@pytest.mark.parametrize(("command", "flags"), DOCUMENTED_COMMANDS)
def test_every_usage_command_and_flag_exists(
    command: tuple[str, ...], flags: tuple[str, ...]
) -> None:
    help_text, code = _help_text(*command)
    assert code == 0, f"subsmith-cli {' '.join(command)} --help exited {code}"
    for flag in flags:
        assert flag in help_text, f"{' '.join(command)} does not document {flag}"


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
        "no diarization",
        "no window",
    ):
        assert phrase in text, f"release header is missing {phrase!r}"
    for token in BANNED:
        assert token not in text, f"release header carries banned token {token!r}"
    assert _no_working_record_words(text) == []
