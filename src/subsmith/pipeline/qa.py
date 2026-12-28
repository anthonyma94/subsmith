"""The `qa.json` schema: every field a finished run must report, checked on the way out.

A report that loses a field or invents one is refused where it is written, so a reader
can trust the shape of the file before trusting its numbers. The schema mirrors the
report's concerns one for one: the cue measurements, the stage records, the resolved
language tags and the on-screen block when that stage ran.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from subsmith.pipeline.audit import AUDIT_KINDS, AuditFlag
from subsmith.pipeline.interpretation import DroppedSpan
from subsmith.pipeline.output import write_json
from subsmith.pipeline.types import FieldError

ONSCREEN_FIELDS: tuple[str, ...] = (
    "engine",
    "provider",
    "frames_sampled",
    "fragments_read",
    "dialogue_discarded",
    "cards",
    "attribution",
    "untranslated_attribution",
    "notes",
)


def _take(data: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in data:
        raise FieldError(f"{where} is missing required field {key!r}")
    return data[key]


def _reject_unknown(data: Mapping[str, Any], allowed: tuple[str, ...], where: str) -> None:
    unknown = sorted(set(data) - set(allowed))
    if unknown:
        raise FieldError(f"{where} has unknown field(s): {', '.join(unknown)}")


def _int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FieldError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _count(value: object, name: str) -> int:
    number = _int(value, name)
    if number < 0:
        raise FieldError(f"{name} must not be negative, got {number}")
    return number


def _text(value: object, name: str, *, blank: bool = False) -> str:
    if not isinstance(value, str):
        raise FieldError(f"{name} must be a str, got {type(value).__name__}")
    if not blank and not value.strip():
        raise FieldError(f"{name} must not be blank")
    return value


def _rate(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise FieldError(f"{name} must be a number, got {type(value).__name__}")
    if value < 0:
        raise FieldError(f"{name} must not be negative, got {value}")
    return float(value)


def _strings(value: object, name: str) -> tuple[str, ...]:
    if not isinstance(value, list | tuple):
        raise FieldError(f"{name} must be a list of strings, got {type(value).__name__}")
    return tuple(_text(item, f"{name}[{index}]", blank=True) for index, item in enumerate(value))


def _ints(value: object, name: str) -> tuple[int, ...]:
    if not isinstance(value, list | tuple):
        raise FieldError(f"{name} must be a list of ints, got {type(value).__name__}")
    return tuple(_int(item, f"{name}[{index}]") for index, item in enumerate(value))


@dataclass(frozen=True, slots=True)
class OnscreenReport:
    """The on-screen stage's contribution to `qa.json`, validated as one block."""

    engine: str
    provider: str
    frames_sampled: int
    fragments_read: int
    dialogue_discarded: int
    cards: int
    attribution: tuple[str, ...]
    untranslated_attribution: int
    notes: tuple[str, ...]

    def __post_init__(self) -> None:
        _text(self.engine, "onscreen.engine")
        _text(self.provider, "onscreen.provider")
        for name in (
            "frames_sampled",
            "fragments_read",
            "dialogue_discarded",
            "cards",
            "untranslated_attribution",
        ):
            _count(getattr(self, name), f"onscreen.{name}")
        if len(self.attribution) != self.untranslated_attribution:
            raise FieldError(
                "onscreen.untranslated_attribution must equal the number of attribution"
                f" cards, got {self.untranslated_attribution} for {len(self.attribution)}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "provider": self.provider,
            "frames_sampled": self.frames_sampled,
            "fragments_read": self.fragments_read,
            "dialogue_discarded": self.dialogue_discarded,
            "cards": self.cards,
            "attribution": list(self.attribution),
            "untranslated_attribution": self.untranslated_attribution,
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], where: str = "onscreen") -> OnscreenReport:
        if not isinstance(data, Mapping):
            raise FieldError(f"{where} must be an object, got {type(data).__name__}")
        _reject_unknown(data, ONSCREEN_FIELDS, where)
        for name in ONSCREEN_FIELDS:
            _take(data, name, where)
        return cls(
            engine=data["engine"],
            provider=data["provider"],
            frames_sampled=data["frames_sampled"],
            fragments_read=data["fragments_read"],
            dialogue_discarded=data["dialogue_discarded"],
            cards=data["cards"],
            attribution=_strings(data["attribution"], f"{where}.attribution"),
            untranslated_attribution=data["untranslated_attribution"],
            notes=_strings(data["notes"], f"{where}.notes"),
        )


QA_FIELDS: tuple[str, ...] = (
    "cue_count",
    "covered_duration_ms",
    "average_cps",
    "longest_line",
    "overlap_count",
    "max_cue_to_word_delta_ms",
    "trims",
    "condenses",
    "glossary_warnings",
    "glossary_warning",
    "first_speech_onset_ms",
    "first_cue_start_ms",
    "untranslated_count",
    "pass_disagreements",
    "offset_ms",
    "device",
    "model",
    "source_tag",
    "target_tag",
    "dropped",
)

OPTIONAL_QA_FIELDS: tuple[str, ...] = ("onscreen", "flagged", "audit")


@dataclass(frozen=True, slots=True)
class QaReport:
    """One finished target's report, with every field the contract promises."""

    cue_count: int
    covered_duration_ms: int
    average_cps: float
    longest_line: int
    overlap_count: int
    max_cue_to_word_delta_ms: int
    trims: int
    condenses: int
    glossary_warnings: tuple[str, ...]
    glossary_warning: str
    first_speech_onset_ms: int | None
    first_cue_start_ms: int | None
    untranslated_count: int
    pass_disagreements: tuple[int, ...]
    offset_ms: int
    device: str
    model: str
    source_tag: str
    target_tag: str
    dropped: tuple[DroppedSpan, ...] = ()
    onscreen: OnscreenReport | None = None
    flagged: tuple[tuple[int, str, str, str, str], ...] = ()
    audit: tuple[AuditFlag, ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "cue_count",
            "covered_duration_ms",
            "longest_line",
            "overlap_count",
            "max_cue_to_word_delta_ms",
            "trims",
            "condenses",
            "untranslated_count",
        ):
            _count(getattr(self, name), f"qa.{name}")
        _rate(self.average_cps, "qa.average_cps")
        for name in ("first_speech_onset_ms", "first_cue_start_ms"):
            value = getattr(self, name)
            if value is not None:
                _count(value, f"qa.{name}")
        _int(self.offset_ms, "qa.offset_ms")
        _text(self.glossary_warning, "qa.glossary_warning", blank=True)
        for name in ("device", "model", "source_tag", "target_tag"):
            _text(getattr(self, name), f"qa.{name}")
        dropped = tuple(self.dropped)
        for index, span in enumerate(dropped):
            if not isinstance(span, DroppedSpan):
                raise FieldError(
                    f"qa.dropped[{index}] must be a DroppedSpan, got {type(span).__name__}"
                )
        object.__setattr__(self, "dropped", dropped)
        flagged = tuple(self.flagged)
        for index, item in enumerate(flagged):
            if (
                not isinstance(item, tuple)
                or len(item) != 5
                or isinstance(item[0], bool)
                or not isinstance(item[0], int)
                or not all(isinstance(part, str) for part in item[1:])
            ):
                raise FieldError(
                    f"qa.flagged[{index}] must be (int, reason, term, rendering, chosen),"
                    f" got {item!r}"
                )
        object.__setattr__(self, "flagged", flagged)
        audit = tuple(self.audit)
        for audit_index, entry in enumerate(audit):
            if not isinstance(entry, AuditFlag):
                raise FieldError(
                    f"qa.audit[{audit_index}] must be an AuditFlag, got {type(entry).__name__}"
                )
        object.__setattr__(self, "audit", audit)
        if self.onscreen is not None and not isinstance(self.onscreen, OnscreenReport):
            raise FieldError(
                f"qa.onscreen must be an OnscreenReport, got {type(self.onscreen).__name__}"
            )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "cue_count": self.cue_count,
            "covered_duration_ms": self.covered_duration_ms,
            "average_cps": self.average_cps,
            "longest_line": self.longest_line,
            "overlap_count": self.overlap_count,
            "max_cue_to_word_delta_ms": self.max_cue_to_word_delta_ms,
            "trims": self.trims,
            "condenses": self.condenses,
            "glossary_warnings": list(self.glossary_warnings),
            "glossary_warning": self.glossary_warning,
            "first_speech_onset_ms": self.first_speech_onset_ms,
            "first_cue_start_ms": self.first_cue_start_ms,
            "untranslated_count": self.untranslated_count,
            "pass_disagreements": list(self.pass_disagreements),
            "offset_ms": self.offset_ms,
            "device": self.device,
            "model": self.model,
            "source_tag": self.source_tag,
            "target_tag": self.target_tag,
            "dropped": [span.to_dict() for span in self.dropped],
        }
        if self.onscreen is not None:
            payload["onscreen"] = self.onscreen.to_dict()
        if self.flagged:
            payload["flagged"] = [
                {
                    "id": segment_id,
                    "reason": reason,
                    "term": term,
                    "rendering": rendering,
                    "repair": chosen,
                }
                for segment_id, reason, term, rendering, chosen in self.flagged
            ]
        if self.audit:
            payload["audit"] = [flag.to_dict() for flag in self.audit]
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], where: str = "qa") -> QaReport:
        _reject_unknown(data, QA_FIELDS + OPTIONAL_QA_FIELDS, where)
        for name in QA_FIELDS:
            _take(data, name, where)
        raw_onscreen = data.get("onscreen")
        onscreen: OnscreenReport | None = None
        raw_dropped = data["dropped"]
        if not isinstance(raw_dropped, list):
            raise FieldError(f"{where}.dropped must be a list, got {type(raw_dropped).__name__}")
        dropped_spans: list[DroppedSpan] = []
        for index, item in enumerate(raw_dropped):
            if not isinstance(item, Mapping):
                raise FieldError(
                    f"{where}.dropped[{index}] must be an object, got {type(item).__name__}"
                )
            dropped_spans.append(DroppedSpan.from_dict(item, f"{where}.dropped[{index}]"))
        if "onscreen" in data:
            if not isinstance(raw_onscreen, Mapping):
                raise FieldError(
                    f"{where}.onscreen must be an object, got {type(raw_onscreen).__name__}"
                )
            onscreen = OnscreenReport.from_dict(raw_onscreen, f"{where}.onscreen")
        raw_flagged = data.get("flagged", [])
        if not isinstance(raw_flagged, list):
            raise FieldError(f"{where}.flagged must be a list, got {type(raw_flagged).__name__}")
        flagged: list[tuple[int, str, str, str, str]] = []
        for index, item in enumerate(raw_flagged):
            allowed = {"id", "reason", "term", "rendering", "repair"}
            if not isinstance(item, Mapping) or "id" not in item or "reason" not in item:
                raise FieldError(f"{where}.flagged[{index}] must be an object with id and reason")
            unknown = sorted(set(item) - allowed)
            if unknown:
                raise FieldError(
                    f"{where}.flagged[{index}] has unknown field(s): {', '.join(unknown)}"
                )
            flagged.append(
                (
                    _int(item["id"], f"{where}.flagged[{index}].id"),
                    _text(item["reason"], f"{where}.flagged[{index}].reason"),
                    _text(item.get("term", ""), f"{where}.flagged[{index}].term", blank=True),
                    _text(
                        item.get("rendering", ""),
                        f"{where}.flagged[{index}].rendering",
                        blank=True,
                    ),
                    _text(item.get("repair", ""), f"{where}.flagged[{index}].repair", blank=True),
                )
            )
        raw_audit = data.get("audit", [])
        if not isinstance(raw_audit, list):
            raise FieldError(f"{where}.audit must be a list, got {type(raw_audit).__name__}")
        audit_items: list[AuditFlag] = []
        for index, item in enumerate(raw_audit):
            where_item = f"{where}.audit[{index}]"
            allowed_audit = {"id", "kind", "reason", "fix"}
            if not isinstance(item, Mapping):
                raise FieldError(f"{where_item} must be an object")
            unknown = sorted(set(item) - allowed_audit)
            if unknown:
                raise FieldError(f"{where_item} has unknown field(s): {', '.join(unknown)}")
            kind = _text(_take(item, "kind", where_item), f"{where_item}.kind")
            if kind not in AUDIT_KINDS:
                raise FieldError(
                    f"{where_item}.kind must be one of {', '.join(AUDIT_KINDS)}, got {kind!r}"
                )
            audit_items.append(
                AuditFlag(
                    line_id=_int(_take(item, "id", where_item), f"{where_item}.id"),
                    kind=kind,
                    reason=_text(_take(item, "reason", where_item), f"{where_item}.reason"),
                    fix=_text(item.get("fix", ""), f"{where_item}.fix", blank=True),
                )
            )
        return cls(
            cue_count=data["cue_count"],
            covered_duration_ms=data["covered_duration_ms"],
            average_cps=data["average_cps"],
            longest_line=data["longest_line"],
            overlap_count=data["overlap_count"],
            max_cue_to_word_delta_ms=data["max_cue_to_word_delta_ms"],
            trims=data["trims"],
            condenses=data["condenses"],
            glossary_warnings=_strings(data["glossary_warnings"], f"{where}.glossary_warnings"),
            glossary_warning=data["glossary_warning"],
            first_speech_onset_ms=data["first_speech_onset_ms"],
            first_cue_start_ms=data["first_cue_start_ms"],
            untranslated_count=data["untranslated_count"],
            pass_disagreements=_ints(data["pass_disagreements"], f"{where}.pass_disagreements"),
            offset_ms=data["offset_ms"],
            device=data["device"],
            model=data["model"],
            source_tag=data["source_tag"],
            target_tag=data["target_tag"],
            dropped=tuple(dropped_spans),
            onscreen=onscreen,
            flagged=tuple(flagged),
            audit=tuple(audit_items),
        )


def write_qa(path: Path, payload: Mapping[str, Any]) -> Path:
    """Validate a report against the schema, then write it in a single replace."""
    return write_json(path, QaReport.from_dict(payload).to_dict())


__all__ = [
    "ONSCREEN_FIELDS",
    "QA_FIELDS",
    "OnscreenReport",
    "QaReport",
    "write_qa",
]
