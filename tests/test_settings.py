"""The settings file, its three CLI verbs, and the --home resolver.

`settings.toml` is read once into one validated object. References in the six connection
strings are expanded at load, secrets stay masked until `--reveal`, and a bad value names
its key and its line so a hand edit is fixable without a window. The `--home` flag moves
config, data and state under one directory, which is the container layout.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Callable
from pathlib import Path

import pytest

from subsmith.cli import main
from subsmith.languages.profile import LanguageProfile
from subsmith.languages.profiles import REGISTRY
from subsmith.paths import PathError, app_paths
from subsmith.settings import load_settings, resolve_references


def run_cli(args: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(args)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def write_settings(home: Path, text: str) -> Path:
    path = home / "config" / "settings.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# --- init writes what check accepts, and check names key and line ----------------------


def test_settings_init_writes_a_file_settings_check_accepts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    code, _, err = run_cli(["--home", str(home), "settings", "init"], capsys)
    assert code == 0, err
    path = home / "config" / "settings.toml"
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    assert "[translate]" in text
    assert "base_url" in text
    code, _, err = run_cli(["--home", str(home), "settings", "check"], capsys)
    assert code == 0, err


def test_settings_init_does_not_overwrite_an_existing_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    assert run_cli(["--home", str(home), "settings", "init"], capsys)[0] == 0
    path = home / "config" / "settings.toml"
    path.write_text('# my edit\n[translate]\nbase_url = "https://x.test/v1"\nmodel = "m"\n')
    original = path.read_text(encoding="utf-8")
    code, _, err = run_cli(["--home", str(home), "settings", "init"], capsys)
    assert code == 2
    assert "already exists" in err
    assert path.read_text(encoding="utf-8") == original


def test_settings_check_names_the_key_and_line_of_a_bad_value(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    assert run_cli(["--home", str(home), "settings", "init"], capsys)[0] == 0
    path = home / "config" / "settings.toml"
    lines = path.read_text(encoding="utf-8").splitlines()
    bad_line = 0
    for index, line in enumerate(lines, start=1):
        if line.strip().startswith("device ="):
            lines[index - 1] = 'device = "tpu"'
            bad_line = index
            break
    assert bad_line > 0
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    code, _, err = run_cli(["--home", str(home), "settings", "check"], capsys)
    assert code == 2
    assert "transcribe.device" in err
    assert f":{bad_line}:" in err


def test_settings_check_names_an_unknown_key_and_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    write_settings(
        home,
        '[translate]\nbase_url = "https://x.test/v1"\nmodel = "m"\nbase_ur = "oops"\n',
    )
    code, _, err = run_cli(["--home", str(home), "settings", "check"], capsys)
    assert code == 2
    assert "translate.base_ur" in err
    assert ":4:" in err


def test_settings_check_refuses_a_missing_file_naming_the_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    code, _, err = run_cli(["--home", str(home), "settings", "check"], capsys)
    assert code == 2
    assert "settings.toml" in err
    assert "not found" in err


def test_settings_check_names_the_line_of_a_toml_syntax_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    write_settings(home, "[translate\nbase_url = 1\n")
    code, _, err = run_cli(["--home", str(home), "settings", "check"], capsys)
    assert code == 2
    assert "settings.toml" in err
    assert "line 1" in err


def test_settings_check_refuses_bytes_that_are_not_utf8_naming_the_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    path = home / "config" / "settings.toml"
    path.parent.mkdir(parents=True)
    path.write_bytes(b'[translate]\nbase_url = "https://x.test/v1"\nmodel = "m"\n# caf\xe9\n')
    code, _, err = run_cli(["--home", str(home), "settings", "check"], capsys)
    assert code == 2
    assert "Traceback" not in err
    assert "settings.toml" in err
    assert "not valid UTF-8" in err


@pytest.mark.parametrize(
    ("text", "line", "fragment"),
    [
        pytest.param(
            '[translate]\nbase_url = "https://x.test/v1"\nmodel = "m"\n'
            '[transcribe]\ndevice = "tpu"\n',
            5,
            "transcribe.device",
            id="plain-key",
        ),
        pytest.param(
            'translate.base_url = "https://x.test/v1"\ntranslate.model = ""\n',
            2,
            "translate.model",
            id="dotted-key",
        ),
        pytest.param(
            '[translate]\nbase_url = "https://x.test/v1"\nmodel = "m"\n'
            '[translte]\nbase_url = "https://x.test/v1"\n',
            4,
            "translte",
            id="unknown-table",
        ),
        pytest.param(
            '[translate]\nbase_url = "https://x.test/v1"\nmodel = "m"\n'
            "[watch]\nburned_in = { band = 5 }\n",
            5,
            "watch.burned_in.band",
            id="inline-table",
        ),
        pytest.param(
            '[translate]\nbase_url = "https://x.test/v1"\nmodel = "m"\n'
            '[output]\ntarget_languages = ["en", "nope"]\n',
            5,
            "output.target_languages",
            id="list-element",
        ),
        pytest.param(
            '[translate]\nbase_url = "https://x.test/v1"\nmodel = "m"\n'
            '[onscreen]\nengine = "llm"\n',
            5,
            "onscreen.engine",
            id="onscreen-engine",
        ),
        pytest.param(
            '[translate]\n\'base_url\' = ""\nmodel = "m"\n',
            2,
            "translate.base_url",
            id="literal-quoted-key",
        ),
        pytest.param(
            '[\'translate\']\nbase_url = ""\nmodel = "m"\n',
            2,
            "translate.base_url",
            id="literal-quoted-header",
        ),
        pytest.param(
            '[translate]\nbase_url = "https://x.test/v1"\nmodel = "m"\n'
            '[language.english.prompt]\nsource_rules = "x"\n',
            4,
            "language",
            id="prefix-location",
        ),
        pytest.param(
            '[translate]\nbase_url = "https://x.test/v1"\nmodel = "m"\n'
            '[language."bad tag".prompt]\nsource_rules = "x"\n',
            4,
            "language",
            id="quoted-prefix-location",
        ),
        pytest.param(
            '[translate]\nbase_url = "https://x.test/v1"\nmodel = "m"\ntranscribe.device = "tpu"\n',
            4,
            "translate.transcribe",
            id="prefix-of-key",
        ),
    ],
)
def test_settings_check_names_the_line_of_every_legal_toml_shape(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    text: str,
    line: int,
    fragment: str,
) -> None:
    home = tmp_path / "home"
    write_settings(home, text)
    code, _, err = run_cli(["--home", str(home), "settings", "check"], capsys)
    assert code == 2
    assert f":{line}:" in err
    assert fragment in err


def test_onscreen_engine_llm_is_refused_at_load(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    write_settings(
        home,
        '[translate]\nbase_url = "https://x.test/v1"\nmodel = "m"\n\n[onscreen]\nengine = "llm"\n',
    )
    code, _, err = run_cli(["--home", str(home), "settings", "check"], capsys)
    assert code == 2
    assert "onscreen.engine" in err
    assert "not in this build" in err


# --- show masks every secret, --reveal prints the value -------------------------------


def test_settings_show_masks_every_secret_and_reveal_prints_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    write_settings(
        home,
        "[translate]\n"
        'base_url = "https://gateway.test/v1"\n'
        'model = "m"\n'
        'api_key = "sk-translate-secret"\n'
        "\n"
        "[onscreen]\n"
        'engine = "local"\n'
        "\n"
        "[onscreen.llm]\n"
        'base_url = "https://vision.test/v1"\n'
        'model = "vision"\n'
        'api_key = "sk-vision-secret"\n',
    )
    code, out, err = run_cli(["--home", str(home), "settings", "show"], capsys)
    assert code == 0, err
    masked = tomllib.loads(out)
    assert masked["translate"]["base_url"] == "https://gateway.test/v1"
    assert masked["translate"]["api_key"] == "**********"
    assert masked["onscreen"]["llm"]["api_key"] == "**********"
    assert out.count("**********") == 2
    assert "sk-translate-secret" not in out
    assert "sk-vision-secret" not in out
    assert "https://gateway.test/v1" in out

    code, out, err = run_cli(["--home", str(home), "settings", "show", "--reveal"], capsys)
    assert code == 0, err
    revealed = tomllib.loads(out)
    assert revealed["translate"]["api_key"] == "sk-translate-secret"
    assert revealed["onscreen"]["llm"]["api_key"] == "sk-vision-secret"
    assert "sk-translate-secret" in out
    assert "sk-vision-secret" in out
    assert "**********" not in out


def test_a_reference_is_resolved_at_load_and_show_masks_the_resolved_secret(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SUBSMITH_TEST_GATEWAY", "https://gateway.test/v1")
    monkeypatch.setenv("SUBSMITH_TEST_KEY", "sk-from-environment")
    home = tmp_path / "home"
    write_settings(
        home,
        "[translate]\n"
        'base_url = "{env:SUBSMITH_TEST_GATEWAY}"\n'
        'model = "m"\n'
        'api_key = "{env:SUBSMITH_TEST_KEY}"\n',
    )
    code, out, err = run_cli(["--home", str(home), "settings", "show"], capsys)
    assert code == 0, err
    assert "https://gateway.test/v1" in out
    assert "**********" in out
    assert "sk-from-environment" not in out


def test_an_environment_variable_named_for_a_field_does_not_override_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "settings.toml"
    path.write_text(
        '[translate]\nbase_url = "https://from-file.test/v1"\nmodel = "m"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("TRANSLATE__BASE_URL", "https://from-env.test/v1")
    monkeypatch.setenv("BASE_URL", "https://from-env.test/v1")
    settings = load_settings(path)
    assert settings.translate.base_url == "https://from-file.test/v1"


# --- --home resolves the three roots, refuses a relative path --------------------------


def test_home_resolves_config_data_and_state_under_it(tmp_path: Path) -> None:
    paths = app_paths(home=tmp_path)
    assert paths.config == tmp_path / "config"
    assert paths.data == tmp_path / "data"
    assert paths.state == tmp_path / "state"
    assert paths.settings == tmp_path / "config" / "settings.toml"


def test_settings_init_creates_the_three_roots_under_home(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    code, _, err = run_cli(["--home", str(home), "settings", "init"], capsys)
    assert code == 0, err
    assert (home / "config" / "settings.toml").is_file()
    assert (home / "data").is_dir()
    assert (home / "state").is_dir()


def test_a_relative_home_is_refused_by_the_resolver(tmp_path: Path) -> None:
    with pytest.raises(PathError, match="absolute"):
        app_paths(home="relative/home")


def test_a_relative_home_exits_two_naming_the_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    code, _, err = run_cli(["--home", "relative", "settings", "init"], capsys)
    assert code == 2
    assert "--home" in err
    assert "relative" in err
    assert not (tmp_path / "relative").exists()


# --- a missing base_url and an unset reference each exit 2 ----------------------------


def test_a_missing_translate_base_url_exits_two_naming_the_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    write_settings(home, '[translate]\nmodel = "m"\napi_key = ""\n')
    code, _, err = run_cli(["--home", str(home), "settings", "check"], capsys)
    assert code == 2
    assert "translate.base_url" in err


@pytest.mark.parametrize("value", ["", "   "])
def test_an_empty_translate_base_url_names_its_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], value: str
) -> None:
    home = tmp_path / "home"
    write_settings(home, f'[translate]\nbase_url = "{value}"\nmodel = "m"\n')
    code, _, err = run_cli(["--home", str(home), "settings", "check"], capsys)
    assert code == 2
    assert "translate.base_url" in err
    assert ":2:" in err


def test_an_unset_env_reference_exits_two_naming_the_variable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    variable = "SUBSMITH_TEST_MISSING_GATEWAY"
    monkeypatch.delenv(variable, raising=False)
    home = tmp_path / "home"
    write_settings(
        home,
        f'[translate]\nbase_url = "{{env:{variable}}}"\nmodel = "m"\n',
    )
    code, _, err = run_cli(["--home", str(home), "settings", "check"], capsys)
    assert code == 2
    assert variable in err


def test_an_unset_reference_names_its_key_and_line_and_keeps_other_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    variable = "SUBSMITH_TEST_MISSING_API_KEY"
    monkeypatch.delenv(variable, raising=False)
    home = tmp_path / "home"
    write_settings(
        home,
        "[translate]\n"
        'base_url = "https://gateway.test/v1"\n'
        'model = "m"\n'
        f'api_key = "{{env:{variable}}}"\n'
        "[transcribe]\n"
        'device = "tpu"\n',
    )
    code, _, err = run_cli(["--home", str(home), "settings", "check"], capsys)
    assert code == 2
    assert "translate.api_key" in err
    assert ":4:" in err
    assert variable in err
    assert "transcribe.device" in err
    assert ":6:" in err


# --- References: whole values, file form, and what is refused --------------------------


def test_a_file_reference_is_read_with_one_trailing_newline_removed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = tmp_path / "openai_key"
    secret.write_text("sk-from-file\n", encoding="utf-8")
    home = tmp_path / "home"
    write_settings(
        home,
        "[translate]\n"
        'base_url = "https://gateway.test/v1"\n'
        'model = "m"\n'
        f'api_key = "{{file:{secret.as_posix()}}}"\n',
    )
    code, out, err = run_cli(["--home", str(home), "settings", "show", "--reveal"], capsys)
    assert code == 0, err
    assert 'api_key = "sk-from-file"' in out


@pytest.mark.parametrize("mode", ["missing", "empty", "not-utf8"])
def test_an_unreadable_or_empty_file_reference_names_the_path(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    secret = tmp_path / "openai_key"
    if mode == "empty":
        secret.write_text("\n", encoding="utf-8")
    elif mode == "not-utf8":
        secret.write_bytes(b"sk-caf\xe9\n")
    home = tmp_path / "home"
    write_settings(
        home,
        "[translate]\n"
        'base_url = "https://gateway.test/v1"\n'
        'model = "m"\n'
        f'api_key = "{{file:{secret.as_posix()}}}"\n',
    )
    code, _, err = run_cli(["--home", str(home), "settings", "check"], capsys)
    assert code == 2
    assert secret.as_posix() in err
    assert "translate.api_key" in err
    assert ":4:" in err


def test_a_reference_that_is_not_the_whole_value_is_left_as_text() -> None:
    def read_text(path: Path) -> str:
        raise AssertionError(f"unexpected read of {path}")

    payload = {
        "translate": {
            "base_url": "https://gateway.test/{env:SUBSMITH_TEST_KEY}",
            "model": "m",
            "api_key": "prefix-{file:/run/secrets/key}",
        },
        "language": {"ko": {"prompt": {"source_rules": "{env:SUBSMITH_TEST_KEY}"}}},
    }
    environ = {"SUBSMITH_TEST_KEY": "resolved"}
    reader: Callable[[Path], str] = read_text
    resolved = resolve_references(payload, environ, reader)
    assert resolved["translate"]["base_url"] == "https://gateway.test/{env:SUBSMITH_TEST_KEY}"
    assert resolved["translate"]["api_key"] == "prefix-{file:/run/secrets/key}"
    assert resolved["language"]["ko"]["prompt"]["source_rules"] == "{env:SUBSMITH_TEST_KEY}"
    assert resolve_references(payload, environ, Path.read_text) == payload


def test_inline_settings_do_not_read_the_process_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    variable = "SUBSMITH_TEST_INLINE_KEY"
    monkeypatch.delenv(variable, raising=False)
    path = tmp_path / "settings.toml"
    path.write_text(
        "[translate]\n"
        'base_url = "https://gateway.test/v1"\n'
        'model = "m"\n'
        'api_key = "{env:SUBSMITH_TEST_INLINE_KEY}"\n',
        encoding="utf-8",
    )
    environ = {variable: "sk-supplied"}
    settings = load_settings(path, environ=environ)
    assert settings.translate.api_key.get_secret_value() == "sk-supplied"


def test_os_environ_is_the_default_environment_for_a_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    variable = "SUBSMITH_TEST_PROCESS_KEY"
    monkeypatch.setenv(variable, "sk-from-process")
    path = tmp_path / "settings.toml"
    path.write_text(
        "[translate]\n"
        'base_url = "https://gateway.test/v1"\n'
        'model = "m"\n'
        f'api_key = "{{env:{variable}}}"\n',
        encoding="utf-8",
    )
    assert load_settings(path).translate.api_key.get_secret_value() == "sk-from-process"
    assert os.environ[variable] == "sk-from-process"


# --- a duplicate table or key is refused, with both lines named ------------------------


def test_settings_check_refuses_a_table_spelled_twice_in_different_case(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    write_settings(
        home,
        '[translate]\nbase_url = "https://x.test/v1"\nmodel = "m"\n\n'
        "[watch]\nsettle_s = 60\n\n[Watch]\nsettle_s = 1\n",
    )
    code, _, err = run_cli(["--home", str(home), "settings", "check"], capsys)
    assert code == 2
    assert "duplicate table" in err
    assert ":8:" in err
    assert "line 5" in err
    assert "Extra inputs are not permitted" not in err


def test_settings_check_refuses_a_key_spelled_twice_in_different_case(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    write_settings(
        home,
        '[translate]\nbase_url = "https://x.test/v1"\nmodel = "m"\nModel = "other"\n',
    )
    code, _, err = run_cli(["--home", str(home), "settings", "check"], capsys)
    assert code == 2
    assert "duplicate key" in err
    assert ":4:" in err
    assert "translate.Model" in err
    assert "line 3" in err
    assert "Extra inputs are not permitted" not in err


def test_settings_check_refuses_two_language_tables_that_differ_only_in_case(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    write_settings(
        home,
        '[translate]\nbase_url = "https://x.test/v1"\nmodel = "m"\n\n'
        "[language.en]\n\n[language.EN]\n",
    )
    code, _, err = run_cli(["--home", str(home), "settings", "check"], capsys)
    assert code == 2
    assert "duplicate key" in err
    assert ":7:" in err
    assert "line 5" in err


@pytest.mark.parametrize(
    ("text", "reported"),
    [
        pytest.param(
            '[translate]\nbase_url = "https://x.test/v1"\nmodel = "m"\n\n'
            "[watch]\nsettle_s = 60\n\n[Watch.burned_in]\nenabled = true\n",
            ":8: Watch: duplicate table: watch is also defined at line 5",
            id="nested-header-names-the-later-line",
        ),
        pytest.param(
            '[translate]\nbase_url = "https://x.test/v1"\nmodel = "m"\n\n'
            '[language.en.prompt]\nsource_rules = "x"\n\n'
            '[language.EN.prompt]\nsource_rules = "y"\n',
            ":8: language.EN: duplicate key: language.en is also set at line 5",
            id="language-subtable-names-the-later-line",
        ),
        pytest.param(
            'watch.settle_s = 60\n\n[translate]\nbase_url = "https://x.test/v1"\nmodel = "m"\n\n'
            "[Watch]\nburned_in = true\n",
            ":7: Watch: duplicate table: watch is also defined at line 1",
            id="dotted-key-and-header-name-both-lines",
        ),
    ],
)
def test_settings_check_names_two_distinct_lines_for_an_implicit_case_variant(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], text: str, reported: str
) -> None:
    home = tmp_path / "home"
    write_settings(home, text)
    code, _, err = run_cli(["--home", str(home), "settings", "check"], capsys)
    assert code == 2
    assert reported in err, err


def test_settings_check_refuses_a_table_that_matches_a_real_one_only_in_case(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    write_settings(
        home,
        '[translate]\nbase_url = "https://x.test/v1"\nmodel = "m"\n\n[WATCH]\nsettle_s = 1\n',
    )
    code, _, err = run_cli(["--home", str(home), "settings", "check"], capsys)
    assert code == 2
    assert "WATCH" in err
    assert ":5:" in err


@pytest.mark.parametrize(
    ("text", "reported"),
    [
        pytest.param(
            '[translate]\nbase_url = "https://x.test/v1"\nModel = "m"\n',
            ":3: translate.model: Field required",
            id="wrong-case-key-names-its-own-line",
        ),
        pytest.param(
            '[translate]\nBase_URL = "https://x.test/v1"\nmodel = "m"\n',
            ":2: translate.base_url: Field required",
            id="wrong-case-first-key-names-its-own-line",
        ),
    ],
)
def test_settings_check_names_a_required_key_spelled_in_the_wrong_case(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    text: str,
    reported: str,
) -> None:
    home = tmp_path / "home"
    write_settings(home, text)
    code, _, err = run_cli(["--home", str(home), "settings", "check"], capsys)
    assert code == 2
    assert reported in err, err
    assert ":1: translate." not in err, err


# --- the printed key is one a TOML file can contain -----------------------------------


@pytest.mark.parametrize(
    ("text", "key"),
    [
        pytest.param(
            '[translate]\nbase_url = "https://x.test/v1"\nmodel = "m"\n'
            '[language.english.prompt]\nsource_rules = "x"\n',
            "language.english",
            id="dropped-dict-marker",
        ),
        pytest.param(
            '[translate]\nbase_url = "https://x.test/v1"\nmodel = "m"\n"base.url" = ""\n',
            'translate."base.url"',
            id="quoted-dotted-key",
        ),
        pytest.param(
            '[translate]\nbase_url = "https://x.test/v1"\nmodel = "m"\n\'base url\' = 1\n',
            'translate."base url"',
            id="quoted-key-with-space",
        ),
    ],
)
def test_settings_check_prints_a_key_the_file_can_contain(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    text: str,
    key: str,
) -> None:
    home = tmp_path / "home"
    write_settings(home, text)
    code, _, err = run_cli(["--home", str(home), "settings", "check"], capsys)
    assert code == 2
    assert key in err
    assert "[key]" not in err


# --- the cue numbers and the target tags ----------------------------------------------

BASE = '[translate]\nbase_url = "https://x.test/v1"\nmodel = "m"\n'


def test_cue_numbers_are_seeded_from_the_shipped_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A language gets its profile's four numbers, named in the file or not.

    Both shipped profiles currently carry the default numbers, so an English profile is
    given a line width the default does not have: seeding from a constant then disagrees
    with the profile instead of passing by coincidence.
    """
    path = write_settings(
        tmp_path / "home",
        BASE + '\n[language.en.prompt]\ntarget_rules = "Keep it spoken."\n',
    )
    shipped_cue = REGISTRY.profile("en").cue
    divergent = REGISTRY.profile("en").model_copy(
        update={"cue": shipped_cue.model_copy(update={"max_chars_per_line": 38})}
    )
    lookup = REGISTRY.profile

    def profile(tag: str) -> LanguageProfile:
        return divergent if tag == "en" else lookup(tag)

    monkeypatch.setattr(REGISTRY, "profile", profile)

    settings = load_settings(path)

    assert settings.cue_for("en") == divergent.cue
    assert settings.cue_for("en") != shipped_cue
    for tag in REGISTRY.supported():
        assert settings.cue_for(tag) == REGISTRY.profile(tag).cue, tag


def test_a_cue_table_overrides_only_the_numbers_it_names(tmp_path: Path) -> None:
    path = write_settings(
        tmp_path / "home",
        BASE + "\n[language.en.cue]\nmax_chars_per_line = 30\n",
    )

    settings = load_settings(path)

    profile_cue = REGISTRY.profile("en").cue
    cue = settings.cue_for("en")
    assert cue.max_chars_per_line == 30
    assert (cue.max_cps, cue.min_duration_ms, cue.max_duration_ms) == (
        profile_cue.max_cps,
        profile_cue.min_duration_ms,
        profile_cue.max_duration_ms,
    )
    assert settings.cue_for("ko") == REGISTRY.profile("ko").cue


def test_a_line_count_in_a_settings_cue_table_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    write_settings(home, BASE + "\n[language.en.cue]\nmax_lines = 2\n")
    code, _, err = run_cli(["--home", str(home), "settings", "check"], capsys)
    assert code == 2
    assert "language.en.cue.max_lines" in err, err


def test_a_target_tag_with_no_shipped_profile_is_refused_when_settings_load(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    write_settings(home, BASE + '\n[output]\ntarget_languages = ["zz"]\n')
    code, _, err = run_cli(["--home", str(home), "settings", "check"], capsys)
    assert code == 2
    assert "output.target_languages" in err, err
    assert "'zz'" in err, err


def test_an_empty_target_language_list_is_refused_when_settings_load(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    write_settings(home, BASE + "\n[output]\ntarget_languages = []\n")
    code, _, err = run_cli(["--home", str(home), "settings", "check"], capsys)
    assert code == 2
    assert "output.target_languages" in err, err
    assert "at least one target language" in err, err


def test_a_language_table_for_an_unshipped_tag_is_refused_naming_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    write_settings(home, BASE + "\n[language.zz.cue]\nmax_cps = 14.0\n")
    code, _, err = run_cli(["--home", str(home), "settings", "check"], capsys)
    assert code == 2
    assert "language.zz" in err, err
    assert "'zz'" in err, err


def test_a_setting_keyed_by_a_source_target_pair_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    write_settings(home, BASE + '\n[language."ko-en".cue]\nmax_cps = 14.0\n')
    code, _, err = run_cli(["--home", str(home), "settings", "check"], capsys)
    assert code == 2
    assert "'ko-en'" in err, err
    assert "source-target pair" in err, err


def test_an_unshipped_watch_source_language_is_refused_without_the_language_table_hint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "home"
    write_settings(home, BASE + '\n[watch]\nsource_lang = "jp"\n')
    code, _, err = run_cli(["--home", str(home), "settings", "check"], capsys)
    assert code == 2
    assert "watch.source_lang" in err, err
    assert "'jp'" in err, err
    assert "language table" not in err, err


# --- the output table: the format default and the vendor warning -----------------------


def test_the_output_format_defaults_to_both_when_no_value_is_set(tmp_path: Path) -> None:
    path = write_settings(tmp_path / "home", BASE)

    assert load_settings(path).output.format == "both"


@pytest.mark.parametrize(
    ("name", "location", "warnings"),
    [
        ("jellyfin", "subs_folder", 1),
        ("jellyfin", "same_dir", 0),
        ("iso", "subs_folder", 0),
    ],
)
def test_settings_check_warns_once_for_jellyfin_in_a_subs_folder_and_exits_zero(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    location: str,
    warnings: int,
) -> None:
    home = tmp_path / "home"
    write_settings(home, BASE + f'\n[output]\nname = "{name}"\nlocation = "{location}"\n')

    code, out, err = run_cli(["--home", str(home), "settings", "check"], capsys)

    assert code == 0, err
    assert out.strip() == f"{home / 'config' / 'settings.toml'}: ok"
    warning_lines = [line for line in err.splitlines() if "warning" in line]
    assert len(warning_lines) == warnings
    if warnings:
        assert "Jellyfin" in warning_lines[0]
        assert "Subs" in warning_lines[0]
        assert "written as asked" in warning_lines[0]
