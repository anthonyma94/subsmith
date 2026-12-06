"""The pixels between a sampled frame and PP-OCRv5, with numpy as the only dependency.

Every function here is pure and can be fed a synthetic array, so the detection and
recognition maths is tested without a model: the detector's resize and normalisation, the
probability map turned into boxes, one line's boxes merged, the recognition crop resized to
48 pixels and the CTC output decoded against the model's own character order.

The constants are the model's own requirements, read from the pinned `inference.yml` files
(OS10.6): detection resizes the long side to 960 and normalises BGR with the PP-OCR mean
and standard deviation; the DB post-process thresholds at 0.3 and 0.6 and unclips by 1.5;
recognition resizes to height 48 with the width capped at 320.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from subsmith.onscreen.models import ModelError
from subsmith.onscreen.types import Box

DET_LIMIT_SIDE = 960
DET_MIN_SIDE = 32
DET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # BGR, as Paddle loads it
DET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DB_THRESH = 0.3
DB_BOX_THRESH = 0.6
DB_UNCLIP_RATIO = 1.5
DB_MAX_CANDIDATES = 1000
DB_MIN_BOX_SIDE = 3
LINE_GAP_RATIO = 0.7
LINE_OVERLAP_RATIO = 0.5

REC_HEIGHT = 48
# The mobile recognisers are trained on 48x320 crops. The server recogniser is dynamic up
# to 48x3200 and reads a long caption line far better at its natural ratio, so the engine
# chooses the cap from the model it loaded rather than squeezing every line to 320.
REC_MAX_WIDTH = 320
SERVER_REC_MAX_WIDTH = 960
REC_DROP_SCORE = 0.5


@dataclass(frozen=True, slots=True)
class DetGeometry:
    """What the detector resize did: source size and model input size, both (width, height)."""

    source: tuple[int, int]
    resized: tuple[int, int]

    @property
    def scale_x(self) -> float:
        return self.source[0] / self.resized[0]

    @property
    def scale_y(self) -> float:
        return self.source[1] / self.resized[1]


@dataclass(frozen=True, slots=True)
class DetBox:
    """A text region in detector coordinates, with the mean probability that found it."""

    x0: float
    y0: float
    x1: float
    y1: float
    score: float

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0


def bilinear_resize(image: NDArray[np.uint8], new_h: int, new_w: int) -> NDArray[np.float32]:
    """Resize HWC pixels with the half-pixel mapping OpenCV uses for INTER_LINEAR."""
    source = image.astype(np.float32)
    source_h, source_w = source.shape[:2]
    if (source_h, source_w) == (new_h, new_w):
        return source

    ys = (np.arange(new_h, dtype=np.float32) + 0.5) * (source_h / new_h) - 0.5
    xs = (np.arange(new_w, dtype=np.float32) + 0.5) * (source_w / new_w) - 0.5
    ys = np.clip(ys, 0.0, source_h - 1.0)
    xs = np.clip(xs, 0.0, source_w - 1.0)

    y0 = np.floor(ys).astype(np.intp)
    x0 = np.floor(xs).astype(np.intp)
    y1 = np.minimum(y0 + 1, source_h - 1)
    x1 = np.minimum(x0 + 1, source_w - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]

    top = source[y0][:, x0] * (1.0 - wx) + source[y0][:, x1] * wx
    bottom = source[y1][:, x0] * (1.0 - wx) + source[y1][:, x1] * wx
    return (top * (1.0 - wy) + bottom * wy).astype(np.float32)


def det_input(image_bgr: NDArray[np.uint8]) -> tuple[NDArray[np.float32], DetGeometry]:
    """The detector's input tensor for one BGR picture, plus the geometry to map back."""
    source_h, source_w = image_bgr.shape[:2]
    longest = max(source_h, source_w)
    ratio = DET_LIMIT_SIDE / longest if longest > DET_LIMIT_SIDE else 1.0
    new_w = max(DET_MIN_SIDE, round(source_w * ratio / DET_MIN_SIDE) * DET_MIN_SIDE)
    new_h = max(DET_MIN_SIDE, round(source_h * ratio / DET_MIN_SIDE) * DET_MIN_SIDE)

    resized = bilinear_resize(image_bgr, new_h, new_w)
    normalised = (resized / 255.0 - DET_MEAN) / DET_STD
    batch = np.transpose(normalised, (2, 0, 1))[None, ...].astype(np.float32)
    return batch, DetGeometry(source=(source_w, source_h), resized=(new_w, new_h))


def detect_boxes(
    probability: NDArray[np.float32],
    *,
    thresh: float = DB_THRESH,
    box_thresh: float = DB_BOX_THRESH,
    max_candidates: int = DB_MAX_CANDIDATES,
) -> list[DetBox]:
    """Text boxes from a DB probability map, merged per line, in reading order.

    Paddle finds polygons with OpenCV and scores them inside the contour. This package reads
    horizontal picture text, so a connected region's rectangle is the box and its mean
    probability is the score; regions on one line are merged before they reach recognition.
    """
    prob = np.asarray(probability, dtype=np.float32)
    if prob.ndim != 2:
        raise ModelError(f"a detection map must be 2-D, got shape {prob.shape}")
    mask = prob >= thresh

    found: list[DetBox] = []
    for x0, y0, x1, y1 in connected_boxes(mask):
        width, height = x1 - x0, y1 - y0
        if min(width, height) < DB_MIN_BOX_SIDE:
            continue
        score = float(prob[y0:y1, x0:x1].mean())
        if score < box_thresh:
            continue
        found.append(DetBox(float(x0), float(y0), float(x1), float(y1), score))

    found.sort(key=lambda box: box.score, reverse=True)
    merged = merge_line_boxes(found[:max_candidates])
    return sorted(merged, key=lambda box: (box.y0, box.x0))


def connected_boxes(mask: NDArray[np.bool_]) -> list[tuple[int, int, int, int]]:
    """Bounding boxes of 8-connected runs of True, via one union-find over horizontal runs."""
    height = mask.shape[0]
    parent: list[int] = []

    def root(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: int, right: int) -> None:
        left_root, right_root = root(left), root(right)
        if left_root != right_root:
            parent[right_root] = left_root

    rows: list[list[tuple[int, int, int]]] = []
    previous_row: list[tuple[int, int, int]] = []
    for y in range(height):
        runs: list[tuple[int, int, int]] = []
        for x0, x1 in _row_runs(mask[y]):
            node = len(parent)
            parent.append(node)
            for previous_x0, previous_x1, previous_node in previous_row:
                if x0 < previous_x1 and previous_x0 < x1:
                    union(node, previous_node)
            runs.append((x0, x1, node))
        rows.append(runs)
        previous_row = runs

    bounds: dict[int, list[int]] = {}
    for y, runs in enumerate(rows):
        for x0, x1, node in runs:
            key = root(node)
            box = bounds.setdefault(key, [x0, y, x1, y + 1])
            box[0] = min(box[0], x0)
            box[1] = min(box[1], y)
            box[2] = max(box[2], x1)
            box[3] = max(box[3], y + 1)
    return [(box[0], box[1], box[2], box[3]) for box in bounds.values()]


def _row_runs(row: NDArray[np.bool_]) -> list[tuple[int, int]]:
    padded = np.concatenate(([False], row.astype(bool), [False]))
    edges = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [(int(start), int(end)) for start, end in zip(starts, ends, strict=True)]


def merge_line_boxes(
    boxes: list[DetBox],
    *,
    gap_ratio: float = LINE_GAP_RATIO,
    overlap_ratio: float = LINE_OVERLAP_RATIO,
) -> list[DetBox]:
    """Merge boxes whose vertical overlap says one line and whose gap is a word space."""
    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        current: list[DetBox] = []
        for box in merged:
            for index, existing in enumerate(current):
                if _same_line(existing, box, gap_ratio, overlap_ratio):
                    current[index] = _merge(existing, box)
                    changed = True
                    break
            else:
                current.append(box)
        merged = current
    return merged


def _same_line(left: DetBox, right: DetBox, gap_ratio: float, overlap_ratio: float) -> bool:
    overlap = min(left.y1, right.y1) - max(left.y0, right.y0)
    shorter = min(left.height, right.height)
    if overlap <= 0 or shorter <= 0 or overlap < overlap_ratio * shorter:
        return False
    gap = max(0.0, max(left.x0, right.x0) - min(left.x1, right.x1))
    return gap <= gap_ratio * max(left.height, right.height)


def _merge(left: DetBox, right: DetBox) -> DetBox:
    left_area, right_area = left.width * left.height, right.width * right.height
    total = left_area + right_area
    score = (
        (left.score * left_area + right.score * right_area) / total
        if total > 0
        else max(left.score, right.score)
    )
    return DetBox(
        x0=min(left.x0, right.x0),
        y0=min(left.y0, right.y0),
        x1=max(left.x1, right.x1),
        y1=max(left.y1, right.y1),
        score=score,
    )


def unclip_box(box: DetBox, *, ratio: float = DB_UNCLIP_RATIO, width: int, height: int) -> DetBox:
    """Grow a DB box by its kernel shrink, the rectangle equivalent of Paddle's unclip."""
    box_width, box_height = box.width, box.height
    perimeter = 2.0 * (box_width + box_height)
    if perimeter <= 0:
        return box
    distance = box_width * box_height * ratio / perimeter
    return DetBox(
        x0=max(0.0, box.x0 - distance),
        y0=max(0.0, box.y0 - distance),
        x1=min(float(width - 1), box.x1 + distance),
        y1=min(float(height - 1), box.y1 + distance),
        score=box.score,
    )


def frame_boxes(boxes: list[DetBox], geometry: DetGeometry) -> tuple[FrameBox, ...]:
    """Detector boxes in source pixels, ordered top to bottom then left to right."""
    scale_x, scale_y = geometry.scale_x, geometry.scale_y
    converted: list[FrameBox] = []
    source_w, source_h = geometry.source
    for box in boxes:
        x0 = min(max(0, round(box.x0 * scale_x)), source_w - 1)
        y0 = min(max(0, round(box.y0 * scale_y)), source_h - 1)
        x1 = min(max(x0 + 1, round(box.x1 * scale_x)), source_w)
        y1 = min(max(y0 + 1, round(box.y1 * scale_y)), source_h)
        converted.append(FrameBox(x=x0, y=y0, width=x1 - x0, height=y1 - y0, score=box.score))
    return tuple(sorted(converted, key=lambda item: (item.y, item.x)))


@dataclass(frozen=True, slots=True)
class FrameBox:
    """A box in source pixels. `to_box` converts it to the persisted `Box`."""

    x: int
    y: int
    width: int
    height: int
    score: float = 0.0

    def to_box(self) -> Box:
        return Box(x=self.x, y=self.y, width=self.width, height=self.height)


def crop_box(image: NDArray[np.uint8], box: DetBox) -> NDArray[np.uint8] | None:
    """The pixels inside `box`, clamped to the picture; None when nothing is left."""
    height, width = image.shape[:2]
    x0 = min(max(0, round(box.x0)), width)
    y0 = min(max(0, round(box.y0)), height)
    x1 = min(max(0, round(box.x1)), width)
    y1 = min(max(0, round(box.y1)), height)
    if x1 <= x0 or y1 <= y0:
        return None
    return image[y0:y1, x0:x1]


def rec_input(
    crop_bgr: NDArray[np.uint8], *, max_width: int = REC_MAX_WIDTH
) -> NDArray[np.float32]:
    """The recogniser's input tensor: height 48, width from the aspect ratio, capped."""
    crop_h, crop_w = crop_bgr.shape[:2]
    target_w = min(max_width, max(1, math.ceil(REC_HEIGHT * crop_w / crop_h)))
    resized = bilinear_resize(crop_bgr, REC_HEIGHT, target_w)
    normalised = (resized / 255.0 - 0.5) / 0.5
    return np.transpose(normalised, (2, 0, 1))[None, ...].astype(np.float32)


def ctc_decode(
    probabilities: NDArray[np.float32], dictionary: tuple[str, ...]
) -> tuple[str, float]:
    """Greedy CTC decode: collapse repeats, drop the blank class, keep the mean confidence.

    The class order is Paddle's: index 0 is blank, indices 1..len(dict) are the config's
    characters in order, and the last class is a space.
    """
    probs = np.asarray(probabilities, dtype=np.float32)
    if probs.ndim == 3:
        probs = probs[0]
    if probs.ndim != 2:
        raise ModelError(f"recognition output must be 2-D (time, classes), got {probs.shape}")

    classes = probs.shape[1]
    if classes != len(dictionary) + 2:
        raise ModelError(
            f"the recognition model outputs {classes} classes but the pinned config supplies "
            f"{len(dictionary)} characters (+blank, +space); the model and config do not pair"
        )

    indices = probs.argmax(axis=1)
    scores = probs[np.arange(probs.shape[0]), indices]

    characters: list[str] = []
    kept: list[float] = []
    previous = 0
    for index, score in zip(indices.tolist(), scores.tolist(), strict=True):
        if index != 0 and index != previous:
            characters.append(dictionary[index - 1] if index <= len(dictionary) else " ")
            kept.append(float(score))
        previous = index

    text = "".join(characters).strip()
    if not kept:
        return "", 0.0
    return text, float(sum(kept) / len(kept))
