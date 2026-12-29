"""Localization check: the pure half of the line-flagging seam.

One gateway call per job asks which lines are clearly wrong against the job's scene
context: a name that contradicts the context, a mis-hearing, or text that is not a
sentence in its language. A flag may carry the term the correction needs: `term` (the
correct spelling in the line's language) and `rendering` (the target-language word). The
check flags only; a failed or unavailable gateway leaves the run unflagged rather than
failing it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass


class LocalizationError(Exception):
    """The localization check could not return a usable answer."""


class LocalizationRejected(LocalizationError):
    """The reply did not name a valid subset of the asked ids with reasons."""


class LocalizationUnavailable(LocalizationError):
    """The gateway endpoint could not be reached or returned nothing usable."""


@dataclass(frozen=True, slots=True)
class LineFlag:
    """One line the check flagged, with the correction term when the check named one.

    `term` is the correct spelling in the line's spoken language; `rendering` is the
    target-language word the context supports (Jihyo, ONCE). Either may be empty.
    `kind` is the check's own label for the defect ("term", "glossary", "meaning",
    "dropped", "blank") when the check names one; the output review uses it and the
    localization check leaves it empty.
    """

    line_id: int
    reason: str
    term: str = ""
    rendering: str = ""
    kind: str = ""

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {"id": self.line_id, "reason": self.reason}
        if self.term:
            payload["term"] = self.term
        if self.rendering:
            payload["rendering"] = self.rendering
        return payload


def _canonical_id(key: object) -> int | None:
    """The int a flagged id stands for, or None when it is not a plain id."""
    if isinstance(key, bool):
        return None
    if isinstance(key, int):
        return key if key >= 0 else None
    if not isinstance(key, str) or not key.isascii() or not key.isdigit():
        return None
    number = int(key)
    return number if str(number) == key else None


def validate_flags(payload: object, ids: Sequence[int]) -> tuple[LineFlag, ...]:
    """Validate one reply against the asked ids and return the flags, in reply order.

    Raises `LocalizationRejected` naming what was wrong, so the adapter can retry with
    the complaint. An id that was not asked about is a rejection, not an extra flag.
    """
    expected = frozenset(ids)
    if not isinstance(payload, Mapping):
        raise LocalizationRejected(f"the answer is not a JSON object, got {type(payload).__name__}")
    extra_keys = sorted(set(payload) - {"flagged"})
    if extra_keys:
        raise LocalizationRejected(f"unknown key(s): {', '.join(extra_keys)}")
    raw = payload.get("flagged")
    if not isinstance(raw, list):
        raise LocalizationRejected(
            f"flagged must be a list, got {type(raw).__name__ if raw is not None else 'nothing'}"
        )
    problems: list[str] = []
    flags: list[LineFlag] = []
    seen: set[int] = set()
    for index, item in enumerate(raw):
        if not isinstance(item, Mapping):
            problems.append(f"flagged[{index}] is not an object")
            continue
        unknown = sorted(set(item) - {"id", "reason", "term", "rendering", "kind"})
        if unknown:
            problems.append(f"flagged[{index}] has unknown field(s): {', '.join(unknown)}")
            continue
        if "id" not in item or "reason" not in item:
            problems.append(f"flagged[{index}] needs an id and a reason")
            continue
        key = _canonical_id(item["id"])
        if key is None:
            problems.append(f"flagged[{index}] id {item['id']!r} is not a canonical id")
            continue
        if key in seen:
            problems.append(f"id {key} is flagged twice")
            continue
        if key not in expected:
            problems.append(f"id {key} was not asked about")
            continue
        reason = item["reason"]
        if not isinstance(reason, str) or not reason.strip():
            problems.append(f"id {key} has no reason ({type(reason).__name__})")
            continue
        term = item.get("term", "")
        rendering = item.get("rendering", "")
        kind = item.get("kind", "")
        if term is None:
            term = ""
        if rendering is None:
            rendering = ""
        if kind is None:
            kind = ""
        if not isinstance(term, str) or not isinstance(rendering, str):
            problems.append(f"id {key} term and rendering must be strings")
            continue
        if not isinstance(kind, str):
            problems.append(f"id {key} kind must be a string")
            continue
        seen.add(key)
        flags.append(
            LineFlag(
                line_id=key,
                reason=reason.strip(),
                term=term.strip(),
                rendering=rendering.strip(),
                kind=kind.strip(),
            )
        )
    if problems:
        raise LocalizationRejected("; ".join(problems))
    return tuple(flags)


__all__ = [
    "LineFlag",
    "LocalizationError",
    "LocalizationRejected",
    "LocalizationUnavailable",
    "validate_flags",
]
