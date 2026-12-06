"""Values on-screen text passes around: a box, a fragment, a frame, a card.

Pure data, checked on construction. A box that is negative, or a card whose end is before
its start, would reach `onscreen.json` and then the cue table before anyone noticed, so
both are refused here (OS10.2, OS10.4).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

from subsmith.pipeline.types import FieldError

ONSCREEN_FILENAME = "onscreen.json"

# OS10.9: a card either says something (`graphic`) or credits someone (`attribution`).
CardKind = Literal["graphic", "attribution"]
CARD_KINDS: tuple[CardKind, ...] = ("graphic", "attribution")

# The words a credit label is built from. A label is one or more of them in sequence:
# `Photo`, `Photo Credit`, `Image Source`, `자료 출처`, `사진제공`. A label only marks the
# card as a credit when the credited party follows it, so `Resource Center` and
# `Photo Zone` stay graphics.
ATTRIBUTION_WORDS: tuple[str, ...] = (
    "Photo",
    "Video",
    "Credit",
    "Source",
    "Image",
    "출처",
    "제공",
    "사진",
    "자료",
    "영상",
    "이미지",
)


def _reject_unknown(data: Mapping[str, Any], allowed: tuple[str, ...], where: str) -> None:
    unknown = sorted(set(data) - set(allowed))
    if unknown:
        raise FieldError(f"{where} has unknown field(s): {', '.join(unknown)}")


def _take(data: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in data:
        raise FieldError(f"{where} is missing required field {key!r}")
    return data[key]


def _int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise FieldError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _ms(value: object, name: str) -> int:
    ms = _int(value, name)
    if ms < 0:
        raise FieldError(f"{name} must not be negative, got {ms}")
    return ms


def _text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise FieldError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise FieldError(f"{name} must not be blank")
    return value


def _confidence(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise FieldError(f"{name} must be a number, got {type(value).__name__}")
    number = float(value)
    if not 0.0 <= number <= 1.0:
        raise FieldError(f"{name} must be between 0 and 1, got {number}")
    return number


@dataclass(frozen=True, slots=True)
class Box:
    """A text region in source pixels: x, y, width, height (on-screen output)."""

    x: int
    y: int
    width: int
    height: int

    def __post_init__(self) -> None:
        _ms(self.x, "box.x")
        _ms(self.y, "box.y")
        _int(self.width, "box.width")
        _int(self.height, "box.height")
        if self.width <= 0 or self.height <= 0:
            raise FieldError(
                f"box must have a positive width and height, got {self.width}x{self.height}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], where: str = "box") -> Box:
        _reject_unknown(data, ("x", "y", "width", "height"), where)
        return cls(
            x=_take(data, "x", where),
            y=_take(data, "y", where),
            width=_take(data, "width", where),
            height=_take(data, "height", where),
        )


@dataclass(frozen=True, slots=True)
class Fragment:
    """One piece of text an engine read from one frame, with its confidence and box."""

    text: str
    confidence: float
    box: Box

    def __post_init__(self) -> None:
        _text(self.text, "fragment.text")
        _confidence(self.confidence, "fragment.confidence")
        if not isinstance(self.box, Box):
            raise FieldError(f"fragment.box must be a Box, got {type(self.box).__name__}")
        # The public field is a float even when the engine reported an int.
        object.__setattr__(self, "confidence", float(self.confidence))

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "confidence": self.confidence,
            "box": self.box.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], where: str = "fragment") -> Fragment:
        _reject_unknown(data, ("text", "confidence", "box"), where)
        raw_box = data.get("box")
        if not isinstance(raw_box, Mapping):
            raise FieldError(f"{where}.box must be an object")
        return cls(
            text=_take(data, "text", where),
            confidence=_take(data, "confidence", where),
            box=Box.from_dict(raw_box, f"{where}.box"),
        )


@dataclass(frozen=True, slots=True)
class Frame:
    """One sampled picture: when it was taken, its size, and its packed RGB pixels.

    The pixels stay opaque to this package. It exists so the fake frame source and a real
    extractor behind the same protocol return the same value (OS10.8).
    """

    time_ms: int
    width: int
    height: int
    pixels: bytes = b""

    def __post_init__(self) -> None:
        _ms(self.time_ms, "frame.time_ms")
        _int(self.width, "frame.width")
        _int(self.height, "frame.height")
        if self.width <= 0 or self.height <= 0:
            raise FieldError(
                f"frame must have a positive width and height, got {self.width}x{self.height}"
            )
        if not isinstance(self.pixels, bytes):
            raise FieldError(f"frame.pixels must be bytes, got {type(self.pixels).__name__}")
        expected = self.width * self.height * 3
        if self.pixels and len(self.pixels) != expected:
            raise FieldError(
                f"frame.pixels is {len(self.pixels)} bytes;"
                f" a {self.width}x{self.height} RGB frame is {expected}"
            )


@dataclass(frozen=True, slots=True)
class Card:
    """One on-screen text card: what it said, how long it was held, and where it was.

    This is one record of `onscreen.json`, in the field order this package writes it.
    """

    start_ms: int
    end_ms: int
    text: str
    confidence: float
    box: Box
    first_frame: int
    last_frame: int
    kind: CardKind = "graphic"

    FIELDS: ClassVar[tuple[str, ...]] = (
        "start_ms",
        "end_ms",
        "text",
        "confidence",
        "box",
        "first_frame",
        "last_frame",
        "kind",
    )

    def __post_init__(self) -> None:
        _ms(self.start_ms, "card.start_ms")
        _ms(self.end_ms, "card.end_ms")
        if self.end_ms <= self.start_ms:
            raise FieldError(f"card ends at {self.end_ms}, not after its start {self.start_ms}")
        _text(self.text, "card.text")
        object.__setattr__(self, "confidence", _confidence(self.confidence, "card.confidence"))
        if not isinstance(self.box, Box):
            raise FieldError(f"card.box must be a Box, got {type(self.box).__name__}")
        _ms(self.first_frame, "card.first_frame")
        _ms(self.last_frame, "card.last_frame")
        if self.last_frame < self.first_frame:
            raise FieldError(
                f"card.last_frame {self.last_frame} is before card.first_frame {self.first_frame}"
            )
        if self.kind not in CARD_KINDS:
            raise FieldError(f"card.kind must be one of {CARD_KINDS}, got {self.kind!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "text": self.text,
            "confidence": self.confidence,
            "box": self.box.to_dict(),
            "first_frame": self.first_frame,
            "last_frame": self.last_frame,
            "kind": self.kind,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], where: str = "card") -> Card:
        _reject_unknown(data, cls.FIELDS, where)
        raw_box = data.get("box")
        if not isinstance(raw_box, Mapping):
            raise FieldError(f"{where}.box must be an object")
        return cls(
            start_ms=_take(data, "start_ms", where),
            end_ms=_take(data, "end_ms", where),
            text=_take(data, "text", where),
            confidence=_take(data, "confidence", where),
            box=Box.from_dict(raw_box, f"{where}.box"),
            first_frame=_take(data, "first_frame", where),
            last_frame=_take(data, "last_frame", where),
            kind=_take(data, "kind", where),
        )
