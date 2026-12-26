#!/usr/bin/env python3
"""Report test-suite inventory and catch duplicated or unmarked heavy tests.

The report is advisory for repository-config assertions and duplicate test names, and
fails only on rules every change can keep green:

- two test functions with the same normalized body
- an unmarked fast test that directly launches a subprocess, sleeps or reads a wall clock

Run it directly (`python scripts/test_hygiene.py`) or through `make check`.
"""

import ast
import hashlib
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
MARKERS = ("slow", "integration", "gpu")
# A wall-clock read makes a fast test's result depend on how fast the runner is; a test
# that needs elapsed time injects a fake clock instead.
HEAVY_CALLS = {
    ("subprocess", "run"),
    ("subprocess", "Popen"),
    ("subprocess", "call"),
    ("subprocess", "check_call"),
    ("subprocess", "check_output"),
    ("time", "sleep"),
    ("time", "monotonic"),
    ("time", "monotonic_ns"),
    ("time", "perf_counter"),
    ("time", "perf_counter_ns"),
    ("time", "time"),
    ("time", "time_ns"),
    ("datetime", "now"),
    ("datetime", "utcnow"),
    ("datetime", "today"),
}
CONFIG_PATHS = (
    ".github/workflows",
    "Dockerfile.",
    "flake.nix",
    "pyproject.toml",
    "Makefile",
    "README.md",
)


def marker_names_from(expression: ast.AST) -> set[str]:
    """The marker names in a `pytest.mark.*` expression."""
    found: set[str] = set()
    for node in ast.walk(expression):
        if isinstance(node, ast.Attribute) and node.attr in MARKERS:
            found.add(node.attr)
    return found


def test_markers(tree: ast.Module, function: ast.FunctionDef) -> set[str]:
    """Markers from the function decorators and a module-level pytestmark."""
    found: set[str] = set()
    for decorator in function.decorator_list:
        found |= marker_names_from(decorator)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "pytestmark" for target in node.targets
        ):
            found |= marker_names_from(node.value)
    return found


def normalized_body(function: ast.FunctionDef) -> str:
    """The function body without its docstring, dumped for exact-body comparison."""
    body = list(function.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    module = ast.Module(body=body, type_ignores=[])
    return hashlib.sha256(ast.dump(module, include_attributes=False).encode()).hexdigest()


def imported_names(tree: ast.Module) -> dict[str, str]:
    """The dotted path each name a test module imports or from-imports stands for."""
    names: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    names[alias.asname] = alias.name
                else:
                    root = alias.name.split(".", 1)[0]
                    names[root] = root
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            for alias in node.names:
                if alias.name != "*":
                    names[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return names


def qualified_call(node: ast.Call, aliases: dict[str, str]) -> str | None:
    """The dotted callable a test invokes, resolving imports and their aliases."""
    parts: list[str] = []
    func: ast.expr = node.func
    while isinstance(func, ast.Attribute):
        parts.append(func.attr)
        func = func.value
    if not isinstance(func, ast.Name):
        return None
    base = aliases.get(func.id, func.id)
    return ".".join([base, *reversed(parts)])


def heavy_calls(function: ast.FunctionDef, aliases: dict[str, str]) -> list[str]:
    """Direct subprocess, sleep or wall-clock calls in a test body."""
    calls: set[str] = set()
    for node in ast.walk(function):
        if not isinstance(node, ast.Call):
            continue
        name = qualified_call(node, aliases)
        if name is None:
            continue
        for module, attribute in HEAVY_CALLS:
            if name == f"{module}.{attribute}" or name.endswith(f".{module}.{attribute}"):
                calls.add(f"{module}.{attribute}")
    return sorted(calls)


def reads_config_reference(function: ast.FunctionDef) -> bool:
    """Whether a test mentions a repository configuration path or file."""
    for node in ast.walk(function):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and any(marker in node.value for marker in CONFIG_PATHS)
        ):
            return True
    return False


def locate() -> tuple[
    int, dict[str, int], dict[str, list[str]], list[list[str]], list[str], list[str]
]:
    """Collect test counts, duplicate names/bodies, heavy fast tests and config tests."""
    counts = {"fast": 0, "slow": 0, "integration": 0, "gpu": 0}
    names: dict[str, list[str]] = defaultdict(list)
    bodies: dict[str, list[str]] = defaultdict(list)
    heavy_fast: list[str] = []
    config_tests: list[str] = []
    total = 0

    for path in sorted(TESTS.rglob("test_*.py")):
        relative = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        aliases = imported_names(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef) or not node.name.startswith("test_"):
                continue
            total += 1
            location = f"{relative}:{node.lineno}:{node.name}"
            markers = test_markers(tree, node)
            names[node.name].append(location)
            bodies[normalized_body(node)].append(location)
            if "slow" in markers:
                counts["slow"] += 1
            elif "integration" in markers:
                counts["integration"] += 1
            else:
                counts["fast"] += 1
            if "gpu" in markers:
                counts["gpu"] += 1
            calls = heavy_calls(node, aliases)
            if calls and "slow" not in markers and "integration" not in markers:
                heavy_fast.append(f"{location} ({', '.join(calls)})")
            if reads_config_reference(node):
                config_tests.append(location)

    duplicate_names = [locations for locations in names.values() if len(locations) > 1]
    duplicate_bodies = [locations for locations in bodies.values() if len(locations) > 1]
    return (
        total,
        counts,
        {
            "names": [item for group in duplicate_names for item in group],
            "bodies": [item for group in duplicate_bodies for item in group],
        },
        duplicate_bodies,
        heavy_fast,
        config_tests,
    )


def report(*, quiet: bool) -> int:
    total, counts, duplicates, duplicate_bodies, heavy_fast, config_tests = locate()
    lines = [
        "## Test hygiene report",
        "",
        f"- total test functions: {total}",
        f"- fast default: {counts['fast']}",
        f"- integration: {counts['integration']}",
        f"- slow: {counts['slow']}",
        f"- gpu: {counts['gpu']}",
        f"- duplicate names: {len(duplicates['names'])}",
        f"- identical test bodies: {len(duplicate_bodies)}",
        f"- unmarked fast tests with subprocess/sleep/wall-clock reads: {len(heavy_fast)}",
        f"- tests referencing repository config text: {len(config_tests)}",
    ]
    if duplicates["names"]:
        lines += ["", "Duplicate names (advisory):"] + [
            f"- `{item}`" for item in duplicates["names"]
        ]
    if duplicate_bodies:
        lines += ["", "Identical test bodies:"] + [
            f"- `{item}`" for group in duplicate_bodies for item in group
        ]
    if heavy_fast:
        lines += ["", "Unmarked fast tests calling subprocess, sleep or the wall clock:"] + [
            f"- `{item}`" for item in heavy_fast
        ]
    if config_tests:
        shown = config_tests[:20]
        lines += ["", "Tests referencing repository config text (advisory):"] + [
            f"- `{item}`" for item in shown
        ]
        if len(config_tests) > len(shown):
            lines.append(f"- ... and {len(config_tests) - len(shown)} more")

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as summary:
            summary.write("\n".join(lines) + "\n")
    if not quiet or duplicate_bodies or heavy_fast:
        print("\n".join(lines))
    return 1 if duplicate_bodies or heavy_fast else 0


def main(arguments: list[str]) -> int:
    quiet = "--quiet" in arguments
    unknown = [argument for argument in arguments if argument != "--quiet"]
    if unknown:
        print(f"test_hygiene: unknown argument: {unknown[0]}", file=sys.stderr)
        return 2
    return report(quiet=quiet)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
