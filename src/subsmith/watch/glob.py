"""Watch include and exclude globs: `*` stops at a separator, `**` crosses it.

A pattern is absolute (or is anchored to a watched root, for an exclude) and is reduced
to its static root, the longest leading path with no wildcard, and a tail of segments.
`/media/tv` has an empty tail and selects the entries one level inside it; `/media/tv/**`
selects the root itself and non-hidden entries below it at any depth. Only `*` and `**` are
special: `*` matches inside one segment, and `**` as a whole segment crosses separators and
matches zero or more segments, so a trailing `**` also matches its own root; neither reaches
or crosses a segment starting with a dot.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

WILDCARD = "*"
GLOBSTAR = "**"


class GlobError(ValueError):
    """A watch pattern that is not absolute or has no static root to start from."""


@dataclass(frozen=True, slots=True)
class _Segment:
    """One path segment of a pattern: a literal name or one `*` wildcard pattern."""

    pattern: str
    regex: re.Pattern[str]

    def matches(self, name: str) -> bool:
        return self.regex.fullmatch(name) is not None


# `None` in a tail is `**`; a bare directory pattern has a one-entry tail that matches any
# name a star would, so a leading dot is refused the same way `*` refuses it.
Tail = tuple[_Segment | None, ...]
_ANY = _Segment(pattern="*", regex=re.compile(r"(?!\.).*", re.DOTALL))


@dataclass(frozen=True, slots=True)
class Glob:
    """One validated pattern, its static root and the segments below that root."""

    pattern: str
    root: Path
    tail: Tail
    recursive: bool
    max_depth: int | None
    dot_segments: bool

    def matches(self, path: Path) -> bool:
        """True when the pattern selects ``path``; a trailing `**` selects its own root."""
        relative = self._relative(path)
        if relative is None:
            return False
        return _match_tail(self.tail, relative)

    def _relative(self, path: Path) -> tuple[str, ...] | None:
        try:
            relative = path.relative_to(self.root)
        except ValueError:
            return None
        return tuple(relative.parts)


def compile_pattern(pattern: str, *, root: Path | None = None) -> Glob:
    """Validate one pattern and reduce it to a static root and a segment tail.

    An absolute pattern roots itself. A relative pattern is anchored at ``root`` when one
    is given (how `watch.exclude` defaults apply to each watched root); without one it has
    no static root and is refused, naming the pattern.
    """
    if not pattern:
        raise GlobError("watch pattern is empty; name an absolute directory")
    path = Path(pattern)
    if not path.is_absolute():
        if root is None:
            if path.parts and WILDCARD in path.parts[0]:
                raise GlobError(
                    f"watch pattern {pattern!r} has no static root; "
                    "include an absolute directory before the first wildcard"
                )
            raise GlobError(
                f"watch pattern {pattern!r} is relative; watch.include patterns must be absolute"
            )
        path = root / path
    parts = path.parts
    static: list[str] = []
    split = len(parts)
    for position, part in enumerate(parts):
        if WILDCARD in part:
            split = position
            break
        static.append(part)
    if not static:
        raise GlobError(
            f"watch pattern {pattern!r} has no static root; "
            "include an absolute directory before the first wildcard"
        )
    tail_parts = parts[split:]
    tail = tuple(_compile_segment(part) for part in tail_parts) or (_ANY,)
    recursive = any(segment is None for segment in tail)
    return Glob(
        pattern=pattern,
        root=Path(*static),
        tail=tail,
        recursive=recursive,
        max_depth=None if recursive else len(tail),
        dot_segments=any(
            segment is not None and segment.pattern.startswith(".") for segment in tail
        ),
    )


def compile_exclude(pattern: str, *, root: Path) -> Glob:
    """Compile an exclude at ``root``, resolving an absolute pattern's static root.

    An absolute exclude written through a symlink points where the link points, as an
    include root does, so it matches the paths the resolved include walk emits. Relative
    patterns stay anchored at ``root`` as given.
    """
    glob = compile_pattern(pattern, root=root)
    if Path(pattern).is_absolute():
        return replace(glob, root=glob.root.resolve())
    return glob


def _compile_segment(part: str) -> _Segment | None:
    if part == GLOBSTAR:
        return None
    pieces = part.split(WILDCARD)
    expression = ".*".join(re.escape(piece) for piece in pieces)
    if WILDCARD in part and not part.startswith("."):
        expression = f"(?!\\.){expression}"
    return _Segment(pattern=part, regex=re.compile(expression, re.DOTALL))


def _match_tail(tail: Sequence[_Segment | None], relative: Sequence[str]) -> bool:
    """Match ``relative`` against ``tail`` from the beginning, with `**` crossing segments."""
    if not tail:
        return not relative
    head = tail[0]
    if head is None:
        if len(tail) == 1:
            return not any(part.startswith(".") for part in relative)
        for skip in range(len(relative) + 1):
            if skip and relative[skip - 1].startswith("."):
                break
            if _match_tail(tail[1:], relative[skip:]):
                return True
        return False
    if not relative or not head.matches(relative[0]):
        return False
    return _match_tail(tail[1:], relative[1:])


@dataclass(frozen=True, slots=True)
class Selection:
    """What a scan selected, plus every excluded directory whose subtree was skipped."""

    paths: tuple[Path, ...]
    prunes: tuple[Path, ...]


def select(
    includes: Sequence[Glob],
    excludes: Sequence[str] = (),
    *,
    on_prune: Callable[[Path], None] | None = None,
) -> Selection:
    """Everything the includes select, minus anything an exclude refuses.

    Relative exclude patterns are anchored at each include's static root, which is how the
    shipped defaults (`**/.*`, `**/*.sample*`, `**/Subs/**`) apply to every watched tree; an
    absolute exclude has its static root resolved, so one written through a symlinked include
    root prunes the resolved subtree. An include root is always tested against the excludes
    anchored at the root and at every ancestor directory, so a root whose own name an exclude
    matches is refused, and a directory root is pruned and reported. Each ancestor of a root
    that is another include's static root or lies below one is tested too, whatever that
    include's depth bound, so a path named inside an excluded tree the run already watches is
    refused and the outermost excluded directory is pruned like any other; ancestors outside
    every other include's tree are not tested. An excluded directory is reported once through
    ``on_prune`` and its subtree is never read.
    """
    selected: dict[Path, None] = {}
    pruned: dict[Path, None] = {}
    anchored = _anchor_excludes(includes, excludes)
    covering = _anchor_excludes(includes, excludes, ancestors=True)
    for include in includes:
        refused = _refused_root(include, includes, covering)
        if refused is not None:
            if refused.is_dir() and not refused.is_symlink():
                _prune(refused, pruned, on_prune)
            continue
        if include.root.is_dir() and include.matches(include.root):
            selected.setdefault(include.root)
        if include.root.is_file():
            selected.setdefault(include.root)
            continue
        _walk(include, include.root, 1, includes, anchored, selected, pruned, on_prune)
    return Selection(tuple(sorted(selected)), tuple(sorted(pruned)))


def _refused_root(include: Glob, includes: Sequence[Glob], covering: Sequence[Glob]) -> Path | None:
    """The directory that refuses this include root, or None when the root is read.

    The root is always tested against the excludes anchored at the root and at every ancestor
    directory. Each ancestor of the root is tested too while it is another include's static
    root or lies below one, whatever that include's depth bound, so a root nested at or below
    a directory another include excludes is refused and the outermost excluded directory is
    the one pruned and reported. Ancestors outside every other include's tree are not tested.
    """
    for candidate in _guarded_directories(include, includes):
        if _excluded(candidate, covering):
            return candidate
    return None


def _guarded_directories(include: Glob, includes: Sequence[Glob]) -> tuple[Path, ...]:
    """The include root, preceded by the ancestors at or below another include's static root."""
    others = [other.root for other in includes if other.root != include.root]
    inside = [
        ancestor
        for ancestor in include.root.parents
        if any(other == ancestor or other in ancestor.parents for other in others)
    ]
    return (*reversed(inside), include.root)


def _anchor_excludes(
    includes: Sequence[Glob], excludes: Sequence[str], *, ancestors: bool = False
) -> tuple[Glob, ...]:
    """Compile every exclude for every distinct include root, so no include bypasses one.

    With ``ancestors`` the exclude is compiled at the include root's parent directories as
    well, which is what catches an include root that already sits inside an excluded tree.
    """
    anchored: list[Glob] = []
    roots: set[Path] = set()
    for include in includes:
        directories = (include.root, *include.root.parents) if ancestors else (include.root,)
        for directory in directories:
            if directory in roots:
                continue
            roots.add(directory)
            anchored.extend(compile_exclude(pattern, root=directory) for pattern in excludes)
    return tuple(anchored)


def _walk(
    include: Glob,
    directory: Path,
    depth: int,
    includes: Sequence[Glob],
    excludes: Sequence[Glob],
    selected: dict[Path, None],
    pruned: dict[Path, None],
    on_prune: Callable[[Path], None] | None,
) -> None:
    try:
        entries = sorted(directory.iterdir(), key=lambda path: path.name)
    except OSError:
        return
    for entry in entries:
        is_directory = entry.is_dir() and not entry.is_symlink()
        if _excluded(entry, excludes):
            if is_directory:
                _prune(entry, pruned, on_prune)
            continue
        if any(pattern.matches(entry) for pattern in includes):
            selected.setdefault(entry)
        if is_directory and _descends(include, depth, entry):
            _walk(include, entry, depth + 1, includes, excludes, selected, pruned, on_prune)


def _excluded(path: Path, excludes: Sequence[Glob]) -> bool:
    return any(exclude.matches(path) for exclude in excludes)


def _descends(include: Glob, depth: int, directory: Path) -> bool:
    """Whether a directory at ``depth`` can hold anything this include may select."""
    if depth >= 1 and directory.name.startswith(".") and not include.dot_segments:
        return False
    if include.recursive:
        return True
    return include.max_depth is not None and depth < include.max_depth


def _prune(
    directory: Path,
    pruned: dict[Path, None],
    on_prune: Callable[[Path], None] | None,
) -> None:
    if directory in pruned:
        return
    pruned[directory] = None
    if on_prune is not None:
        on_prune(directory)
