"""Where the app keeps its files: one `subsmith` directory, fixed leaves, real locks.

The Windows behaviour cannot run here, so the constructor argument is pinned directly:
`appauthor=False` is what prevents `%LOCALAPPDATA%\\subsmith\\subsmith`. The leaf names are
checked case-insensitively because NTFS and APFS fold case, and the reserved names are the
ones Windows refuses even with an extension.
"""

import os
from pathlib import Path

import pytest

from subsmith import paths as paths_module
from subsmith.paths import (
    JOB_ID,
    RESERVED_NAMES,
    AppPaths,
    JobLock,
    JobLockedError,
    PathError,
    app_paths,
    configure_model_cache,
    ensure_layout,
    job_dir,
    new_job_id,
    resolve_user_path,
    safe_stem,
)


def temp_paths(tmp_path: Path) -> AppPaths:
    return AppPaths(
        data=tmp_path / "data",
        config=tmp_path / "config",
        state=tmp_path / "state",
    )


# --- The roots ------------------------------------------------------------------------


def test_app_paths_end_with_one_subsmith_directory() -> None:
    paths = app_paths()
    assert paths.data.name == "subsmith"
    assert paths.config.name == "subsmith"
    assert paths.state.name == "subsmith"


def test_app_paths_disable_appauthor(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, object] = {}

    class FakeDirs:
        def __init__(self, **kwargs: object) -> None:
            calls.update(kwargs)
            self.user_data_dir = "/data/subsmith"
            self.user_config_dir = "/config/subsmith"
            self.user_state_dir = "/state/subsmith"

    monkeypatch.setattr(paths_module, "PlatformDirs", FakeDirs)
    app_paths()
    assert calls == {"appname": "subsmith", "appauthor": False}


def test_leaves_are_case_insensitively_unique() -> None:
    paths = app_paths()
    names = [paths.settings.name, paths.jobs.name, paths.models.name, paths.logs.name]
    names.append(paths.model_cache.name)
    folded = [name.casefold() for name in names]
    assert len(folded) == len(set(folded))


def test_no_leaf_is_a_windows_reserved_name() -> None:
    paths = app_paths()
    for name in (paths.settings.name, paths.jobs.name, paths.models.name, paths.logs.name):
        assert name.split(".", 1)[0].casefold() not in RESERVED_NAMES


def test_ensure_layout_creates_every_directory(tmp_path: Path) -> None:
    paths = temp_paths(tmp_path)
    ensure_layout(paths)
    for directory in (paths.config, paths.jobs, paths.models, paths.model_cache, paths.logs):
        assert directory.is_dir()


# --- Job directories ------------------------------------------------------------------


def test_a_job_id_is_32_lowercase_hex_characters() -> None:
    assert JOB_ID.fullmatch(new_job_id())


def test_job_dir_builds_under_the_jobs_root(tmp_path: Path) -> None:
    paths = temp_paths(tmp_path)
    identifier = "0" * 32
    assert job_dir(paths, identifier) == paths.jobs / identifier


def test_job_dir_refuses_anything_but_an_id(tmp_path: Path) -> None:
    for identifier in ("../escape", "0" * 31, "A" * 32, "0" * 33, ""):
        with pytest.raises(PathError, match="job id"):
            job_dir(temp_paths(tmp_path), identifier)


# --- Output stems ---------------------------------------------------------------------


def test_safe_stem_keeps_ordinary_names_and_cleans_them() -> None:
    cases = [
        ("Minjun interview", "Minjun interview"),
        ("민준 인터뷰", "민준 인터뷰"),
        ("show. ", "show"),
        ("a:b", "a_b"),
        ("..", "video"),
        ("", "video"),
    ]
    for stem, expected in cases:
        assert safe_stem(stem) == expected


def test_safe_stem_escapes_windows_reserved_device_names() -> None:
    for stem, expected in [
        ("CON", "_CON"),
        ("con.ko", "_con.ko"),
        ("NUL", "_NUL"),
        ("LPT9", "_LPT9"),
    ]:
        assert safe_stem(stem) == expected


# --- Paths from a job description -----------------------------------------------------


def test_resolve_user_path_uses_the_base_directory(tmp_path: Path) -> None:
    assert resolve_user_path("clips/show.mkv", tmp_path) == (tmp_path / "clips/show.mkv").resolve()


def test_resolve_user_path_expands_a_platform_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SUBSMITH_TEST_ROOT", str(tmp_path))
    variable = "%SUBSMITH_TEST_ROOT%" if os.name == "nt" else "$SUBSMITH_TEST_ROOT"
    assert resolve_user_path(f"{variable}/show.mkv") == (tmp_path / "show.mkv").resolve()


def test_resolve_user_path_expands_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    assert resolve_user_path("~/show.mkv") == (tmp_path / "show.mkv").resolve()


# --- The model cache ------------------------------------------------------------------


def test_configure_model_cache_points_hf_home_under_models(tmp_path: Path) -> None:
    paths = temp_paths(tmp_path)
    environ: dict[str, str] = {}
    target = configure_model_cache(paths, environ)
    assert target == paths.models / "hf"
    assert target.is_dir()
    assert environ == {"HF_HOME": str(target)}


def test_configure_model_cache_keeps_an_explicit_hf_home(tmp_path: Path) -> None:
    environ = {"HF_HOME": "/elsewhere"}
    configure_model_cache(temp_paths(tmp_path), environ)
    assert environ["HF_HOME"] == "/elsewhere"


# --- The lock -------------------------------------------------------------------------


def test_a_lock_refuses_a_second_holder_and_releases(tmp_path: Path) -> None:
    first = JobLock(tmp_path / "job")
    first.acquire()
    try:
        with pytest.raises(JobLockedError, match="another run holds"):
            JobLock(tmp_path / "job").acquire()
    finally:
        first.release()
    with JobLock(tmp_path / "job"):
        assert (tmp_path / "job" / ".lock").is_file()
