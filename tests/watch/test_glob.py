"""Watch globs: `*` stops at a separator, `**` crosses it, and selection is depth-bounded.

`/media/tv` selects one level and `/media/tv/**` selects the root and the tree; a pattern
with no `**` never matches a grandchild. Only `*` and `**` are special, matching is
case-sensitive, and `*` does not reach a leading dot.
"""

from collections.abc import Sequence
from pathlib import Path

from subsmith.settings import DEFAULT_EXCLUDES
from subsmith.watch.glob import compile_pattern, select


def tree(tmp_path: Path) -> Path:
    tv = tmp_path / "tv"
    (tv / "season" / "deep").mkdir(parents=True)
    (tv / "show1.mkv").write_bytes(b"")
    (tv / "show1.en.srt").write_bytes(b"")
    (tv / "season" / "ep1.mkv").write_bytes(b"")
    (tv / "season" / "deep" / "ep2.mkv").write_bytes(b"")
    return tv


def test_star_patterns_stay_within_a_segment_and_skip_leading_dots(tmp_path: Path) -> None:
    tv = tree(tmp_path)
    pattern = compile_pattern(f"{tv}/*.mkv")
    assert pattern.matches(tv / "show1.mkv")
    assert not pattern.matches(tv / "show1.en.srt")
    assert not pattern.matches(tv / "season" / "ep1.mkv")
    recursive = compile_pattern(f"{tv}/**/*.mkv")
    assert recursive.matches(tv / "show1.mkv")
    assert recursive.matches(tv / "season" / "ep1.mkv")
    assert recursive.matches(tv / "season" / "deep" / "ep2.mkv")

    (tv / ".hidden.mkv").write_bytes(b"")
    (tv / ".cache").mkdir()
    (tv / ".cache" / "ep3.mkv").write_bytes(b"")
    assert not compile_pattern(f"{tv}/*.mkv").matches(tv / ".hidden.mkv")
    globstar = compile_pattern(f"{tv}/**")
    assert not globstar.matches(tv / ".cache")
    assert not globstar.matches(tv / ".cache" / "ep3.mkv")
    bare = compile_pattern(str(tv))
    assert not bare.matches(tv / ".hidden.mkv")
    assert not bare.matches(tv / ".cache")


# --- selection is depth-bounded and a directory selects its entries ---------------------


def test_include_star_selects_one_level_and_globstar_selects_the_root_and_tree(
    tmp_path: Path,
) -> None:
    tv = tree(tmp_path)
    one = select([compile_pattern(str(tv))])
    assert set(one.paths) == {tv / "show1.mkv", tv / "show1.en.srt", tv / "season"}
    whole = select([compile_pattern(f"{tv}/**")])
    assert set(whole.paths) == {
        tv,
        tv / "show1.mkv",
        tv / "show1.en.srt",
        tv / "season",
        tv / "season" / "ep1.mkv",
        tv / "season" / "deep",
        tv / "season" / "deep" / "ep2.mkv",
    }


def test_a_missing_globstar_root_selects_nothing_like_the_bare_spelling(tmp_path: Path) -> None:
    missing = tmp_path / "no-such-library"
    assert select([compile_pattern(f"{missing}/**")]).paths == ()
    assert select([compile_pattern(str(missing))]).paths == ()


# --- exclude wins over include, and an excluded directory is pruned and logged ----------


def test_an_exclude_wins_over_an_include_and_prunes_the_directory(tmp_path: Path) -> None:
    tv = tree(tmp_path)
    private = tv / "private"
    (private / "nested").mkdir(parents=True)
    (private / "secret.mkv").write_bytes(b"")
    (private / "nested" / "more.mkv").write_bytes(b"")
    pruned: list[Path] = []
    selection = select(
        [compile_pattern(f"{tv}/**"), compile_pattern(str(private / "secret.mkv"))],
        [f"{tv}/private/**"],
        on_prune=pruned.append,
    )
    assert not any(path == private or private in path.parents for path in selection.paths)
    assert tv / "show1.mkv" in selection.paths
    assert selection.prunes == (private,)
    assert pruned == [private]


def test_an_exclude_wins_over_an_include_for_a_file(tmp_path: Path) -> None:
    tv = tree(tmp_path)
    selection = select([compile_pattern(f"{tv}/**")], [f"{tv}/**/*.srt"])
    assert tv / "show1.mkv" in selection.paths
    assert tv / "show1.en.srt" not in selection.paths


def test_a_relative_exclude_is_anchored_at_the_watched_root(tmp_path: Path) -> None:
    tv = tree(tmp_path)
    (tv / "Subs").mkdir()
    (tv / "Subs" / "keep.mkv").write_bytes(b"")
    (tv / "clip.sample.mkv").write_bytes(b"")
    (tv / ".cache").mkdir()
    (tv / ".cache" / "hidden.mkv").write_bytes(b"")
    pruned: list[Path] = []
    selection = select(
        [compile_pattern(f"{tv}/**")],
        ["**/.*", "**/*.sample*", "**/Subs/**"],
        on_prune=pruned.append,
    )
    assert set(selection.paths) == {
        tv,
        tv / "show1.mkv",
        tv / "show1.en.srt",
        tv / "season",
        tv / "season" / "ep1.mkv",
        tv / "season" / "deep",
        tv / "season" / "deep" / "ep2.mkv",
    }
    assert set(selection.prunes) == {tv / "Subs", tv / ".cache"}
    assert set(pruned) == {tv / "Subs", tv / ".cache"}


def test_select_prunes_an_absolute_exclude_through_a_symlinked_include_root(
    tmp_path: Path,
) -> None:
    real = tree(tmp_path / "mnt")
    subs = real / "Subs"
    subs.mkdir()
    keep = subs / "keep.mkv"
    keep.write_bytes(b"")
    link = tmp_path / "media-tv"
    link.symlink_to(real, target_is_directory=True)
    pruned: list[Path] = []
    selection = select(
        [compile_pattern(f"{real}/**")],
        [f"{link}/Subs/**"],
        on_prune=pruned.append,
    )
    assert subs not in selection.paths
    assert keep not in selection.paths
    assert real / "show1.mkv" in selection.paths
    assert selection.prunes == (subs,)
    assert pruned == [subs]


# --- an include root inside an excluded tree is refused, not silently watched ----------


def test_an_include_root_inside_an_excluded_tree_selects_nothing(tmp_path: Path) -> None:
    tv = tree(tmp_path)
    subs = tv / "Subs"
    subs.mkdir()
    named = subs / "keep.mkv"
    named.write_bytes(b"")
    cache = tv / ".cache"
    cache.mkdir()
    (cache / "ep3.mkv").write_bytes(b"")
    private = tv / "private"
    private.mkdir()
    (private / "secret.mkv").write_bytes(b"")

    scenarios: list[tuple[Path, Sequence[str]]] = [
        (subs, DEFAULT_EXCLUDES),
        (cache, DEFAULT_EXCLUDES),
        (private, [f"{private}/**"]),
    ]
    for root, excludes in scenarios:
        pruned: list[Path] = []
        selection = select([compile_pattern(str(root))], excludes, on_prune=pruned.append)
        assert selection.paths == ()
        assert selection.prunes == (root,)
        assert pruned == [root]

    selection = select([compile_pattern(str(named))], DEFAULT_EXCLUDES)
    assert selection.paths == ()
    assert selection.prunes == ()


def test_a_one_level_include_does_not_prune_below_its_depth(tmp_path: Path) -> None:
    tv = tree(tmp_path)
    deeper = tv / "season" / "Subs"
    deeper.mkdir()
    (deeper / "ep4.mkv").write_bytes(b"")
    pruned: list[Path] = []
    selection = select([compile_pattern(str(tv))], ["**/Subs/**"], on_prune=pruned.append)
    assert set(selection.paths) == {tv / "show1.mkv", tv / "show1.en.srt", tv / "season"}
    assert selection.prunes == ()
    assert pruned == []


# --- a root inside a watched tree is refused with the directory the walk prunes --------


def test_a_root_inside_a_watched_tree_is_refused_with_the_directory_the_walk_prunes(
    tmp_path: Path,
) -> None:
    tv = tree(tmp_path)
    show = tv / ".cache" / "show"
    deep = show / "s1"
    deep.mkdir(parents=True)
    (show / "ep.mkv").write_bytes(b"")
    (deep / "ep.mkv").write_bytes(b"")
    cd1 = tv / "rel.sample" / "cd1"
    cd1.mkdir(parents=True)
    (cd1 / "ep.mkv").write_bytes(b"")
    cache = tv / ".cache"
    named = cache / "named.mkv"
    named.write_bytes(b"")

    for root, ancestor in (
        (show, cache),
        (deep, cache),
        (cd1, tv / "rel.sample"),
        (named, cache),
    ):
        pruned: list[Path] = []
        selection = select(
            [compile_pattern(f"{tv}/**"), compile_pattern(str(root))],
            DEFAULT_EXCLUDES,
            on_prune=pruned.append,
        )
        assert not any(ancestor == path or ancestor in path.parents for path in selection.paths)
        assert set(selection.prunes) == {cache, tv / "rel.sample"}
        assert set(pruned) == set(selection.prunes)


def test_a_root_below_another_excluded_include_root_is_refused_with_it(tmp_path: Path) -> None:
    tv = tree(tmp_path)
    for outer, leaf in ((".cache", "show/ep.mkv"), ("rel.sample", "cd1/ep.mkv")):
        leaf_path = tv / outer / leaf
        leaf_path.parent.mkdir(parents=True)
        leaf_path.write_bytes(b"")
        pruned: list[Path] = []
        selection = select(
            [compile_pattern(str(tv / outer)), compile_pattern(str(leaf_path))],
            DEFAULT_EXCLUDES,
            on_prune=pruned.append,
        )
        assert selection.paths == ()
        assert selection.prunes == (tv / outer,)
        assert pruned == [tv / outer]


def test_a_sole_root_below_a_hidden_directory_is_the_whole_of_its_run(tmp_path: Path) -> None:
    """Only the root itself is tested when no other include's tree holds its ancestors.

    A root named on its own has no ancestor inside another include's tree, so a library under
    `~/.local` or `~/.cache` stays watchable; the hidden-directory rule applies to the entries
    inside it.
    """
    tv = tree(tmp_path)
    show = tv / ".cache" / "show"
    show.mkdir(parents=True)
    (show / "ep.mkv").write_bytes(b"")
    selection = select([compile_pattern(str(show))], DEFAULT_EXCLUDES)
    assert set(selection.paths) == {show / "ep.mkv"}
    assert selection.prunes == ()
