"""`subsmith-cli status`: whether every watch root reconciled recently enough to trust.

The check is a file read, because a container health probe has one cheap command and no
way to reach the loop. Each watched root keeps one JSON state file under
`<home>/state/watch`; it carries `root`, `last_reconcile` (an ISO 8601 timestamp) and
`files`, a map from a relative video path to a record whose `verdict` is `queued`, `skip`,
`done` or `failed`. `status` prints each root's age, its queue depth (records still
`queued`) and its count per verdict, and exits 0 only while every root's last reconcile is
within two `watch.reconcile_interval_s` intervals. A stale root exits 1 with its age, and
no state file at all exits 1 because the loop has never reconciled.
"""

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from subsmith.paths import AppPaths
from subsmith.settings import SettingsError, load_settings

WATCH_STATE_DIR = "watch"


class StatusError(Exception):
    """One watch state file cannot be read as the shape the loop writes."""


@dataclass(frozen=True, slots=True)
class RootStatus:
    """One watched root's freshness and file counts, read from its state file."""

    path: Path
    root: str
    last_reconcile: datetime
    age_s: float
    queue_depth: int
    counts: dict[str, int]
    fresh: bool

    def document(self) -> dict[str, Any]:
        return {
            "root": self.root,
            "last_reconcile": self.last_reconcile.isoformat(),
            "age_s": round(self.age_s, 3),
            "queue_depth": self.queue_depth,
            "counts": dict(sorted(self.counts.items())),
            "fresh": self.fresh,
        }


def _parse_time(value: object, path: Path) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise StatusError(f"{path}: last_reconcile must be an ISO 8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise StatusError(f"{path}: last_reconcile is not ISO 8601: {value!r}") from error
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


def read_state(path: Path, *, now: datetime, interval_s: int) -> RootStatus:
    """Read one root's state file and measure its age against two reconcile intervals."""
    try:
        payload: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise StatusError(f"cannot read watch state {path}: {error}") from error
    if not isinstance(payload, Mapping):
        raise StatusError(f"{path}: watch state must be a JSON object")
    root = payload.get("root")
    if not isinstance(root, str) or not root:
        raise StatusError(f"{path}: watch state has no root")
    last = _parse_time(payload.get("last_reconcile"), path)
    files = payload.get("files", {})
    if not isinstance(files, Mapping):
        raise StatusError(f'{path}: "files" must be an object')
    counts: dict[str, int] = {}
    for relative, record in files.items():
        if not isinstance(record, Mapping):
            raise StatusError(f"{path}: record for {relative!r} must be an object")
        verdict = record.get("verdict")
        if not isinstance(verdict, str) or not verdict:
            raise StatusError(f"{path}: record for {relative!r} has no verdict")
        counts[verdict] = counts.get(verdict, 0) + 1
    age_s = max(0.0, (now - last).total_seconds())
    return RootStatus(
        path=path,
        root=root,
        last_reconcile=last,
        age_s=age_s,
        queue_depth=counts.get("queued", 0),
        counts=counts,
        fresh=age_s <= 2 * interval_s,
    )


def render(status: RootStatus, *, interval_s: int) -> str:
    """The human form: root, age, queue depth, per-verdict counts and the verdict."""
    limit = 2 * interval_s
    age = round(status.age_s)
    counts = ", ".join(f"{name}={count}" for name, count in sorted(status.counts.items()))
    verdict = "fresh" if status.fresh else f"stale (age {age}s exceeds {limit}s)"
    return "\n".join(
        [
            f"watch root: {status.root}",
            f"last reconcile: {status.last_reconcile.isoformat()} ({age}s ago)",
            f"queue depth: {status.queue_depth}",
            f"files: {counts or 'none'}",
            f"status: {verdict}",
        ]
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="subsmith-cli status",
        description="Report whether every watch root reconciled within two intervals.",
    )
    parser.add_argument("--json", action="store_true", help="print one JSON object per root")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    paths: AppPaths,
    environ: Mapping[str, str] | None = None,
    now: datetime | None = None,
) -> int:
    """Report every watch root's freshness; exit 0 only when all are fresh."""
    try:
        options = _parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    except SystemExit as exit_request:  # argparse already printed the usage problem
        return int(exit_request.code or 0)
    try:
        settings = load_settings(paths.settings, environ=environ)
    except SettingsError as error:
        print(f"subsmith-cli: {error}", file=sys.stderr)
        return 2
    interval_s = settings.watch.reconcile_interval_s
    current = datetime.now(UTC) if now is None else now
    state_dir = paths.state / WATCH_STATE_DIR
    try:
        files = sorted(path for path in state_dir.iterdir() if path.name.endswith(".json"))
    except FileNotFoundError:
        files = []
    except OSError as error:
        print(f"subsmith-cli: cannot list watch state {state_dir}: {error}", file=sys.stderr)
        if options.json:
            print(json.dumps({"state_dir": str(state_dir), "roots": [], "fresh": False}))
        return 1
    if not files:
        message = f"no watch state under {state_dir}: the loop has never reconciled"
        print(f"subsmith-cli: {message}", file=sys.stderr)
        if options.json:
            print(json.dumps({"state_dir": str(state_dir), "roots": [], "fresh": False}))
        return 1
    reports: list[RootStatus] = []
    failed = False
    for path in files:
        try:
            report = read_state(path, now=current, interval_s=interval_s)
        except StatusError as error:
            print(f"subsmith-cli: {error}", file=sys.stderr)
            failed = True
            continue
        reports.append(report)
        if not report.fresh:
            failed = True
            age = round(report.age_s)
            print(
                f"subsmith-cli: watch root {report.root} is stale: last reconcile"
                f" {age}s ago (limit {2 * interval_s}s)",
                file=sys.stderr,
            )
    if options.json:
        for report in reports:
            print(json.dumps(report.document(), ensure_ascii=False))
        if not reports:
            print(json.dumps({"state_dir": str(state_dir), "roots": [], "fresh": False}))
    else:
        for index, report in enumerate(reports):
            if index:
                print()
            print(render(report, interval_s=interval_s))
    return 1 if failed else 0


__all__ = ["WATCH_STATE_DIR", "RootStatus", "StatusError", "main", "read_state", "render"]
