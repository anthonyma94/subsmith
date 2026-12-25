"""Burned-in captions: is the picture already carrying subtitles in the target's script?

The check is the one expensive step of the skip rule, so it runs only after the sidecar and
embedded-track checks have missed, and it samples sparsely: every
`watch.burned_in.sample_interval_s`, capped at `max_samples`, with the capped count spread
from the start of the video to its end. Only the lower band of each frame reaches the OCR
engine, and each recognised line is classified by script against the target profile, so a
Korean video with Korean captions burned in is not mistaken for an English target.

A target is skipped only when the share of sampled frames carrying a target-script line
reaches `min_coverage`. A source and target that share a script cannot be told apart by
script at all, so that pair reports `burned_in_ambiguous` and generates. `detect = false`
decodes nothing and reports that the check was off. Five consecutive OCR failures on one
file abort that file's check as `burned_in_unavailable`, because a spare subtitle is better
than a missing one; a provider refusal still stops the run.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from subsmith.languages.profile import LanguageProfile
from subsmith.onscreen.engine import OcrEngine
from subsmith.onscreen.sampling import FrameSource
from subsmith.onscreen.types import Frame
from subsmith.pipeline.translate import ProviderRefusal
from subsmith.pipeline.types import Probe
from subsmith.settings import BurnedInSettings

BURNED_IN = "burned_in"
BURNED_IN_AMBIGUOUS = "burned_in_ambiguous"
BURNED_IN_UNAVAILABLE = "burned_in_unavailable"
BURNED_IN_OFF = "burned_in_off"
# Five consecutive failed reads on one file are enough to stop trusting the check on it.
OCR_FAILURE_LIMIT = 5
BYTES_PER_CHANNEL = 3


def sample_times(duration_ms: int, *, interval_s: float, max_samples: int) -> tuple[int, ...]:
    """Sampled times in ms: one per interval, capped and spread across the video.

    Without the cap the times step from zero by `interval_s`. When that would exceed
    `max_samples`, the whole video is divided into `max_samples` equal steps instead, so a
    long recording is still sampled from its start to its end rather than only its opening.
    A zero duration samples nothing.
    """
    if duration_ms <= 0:
        return ()
    interval_ms = max(1, round(interval_s * 1000))
    times = tuple(range(0, duration_ms, interval_ms))
    if len(times) <= max_samples:
        return times
    step = duration_ms / max_samples
    return tuple(int(index * step) for index in range(max_samples))


def lower_band(frame: Frame, band: float) -> Frame:
    """The bottom `band` share of the frame's height, cropped for the detector.

    Captions live in the lower band and signage in the middle of the picture should not
    vote, so rows above the band never reach the OCR engine. A frame with no pixel buffer
    is returned as it is: there is nothing to crop and the engine answers no text.
    """
    if not frame.pixels or band >= 1:
        return frame
    height = max(1, round(frame.height * band))
    if height >= frame.height:
        return frame
    row_bytes = frame.width * BYTES_PER_CHANNEL
    start = (frame.height - height) * row_bytes
    return Frame(
        time_ms=frame.time_ms,
        width=frame.width,
        height=height,
        pixels=frame.pixels[start:],
    )


@dataclass(frozen=True, slots=True)
class BurnedInVerdict:
    """One target's burned-in verdict, with the coverage that produced it."""

    video: Path
    target: LanguageProfile
    verdict: str
    skip: bool
    coverage: float = 0.0
    samples: int = 0
    covered: int = 0
    evidence: str = ""

    def lines(self) -> tuple[str, ...]:
        """The log line for this verdict, or none when the verdict carries no evidence."""
        if not self.evidence:
            return ()
        if self.skip:
            return (f"skip {self.video} {self.target.tag}: {self.verdict} {self.evidence}",)
        if self.verdict == BURNED_IN_OFF:
            return (f"burned_in off {self.video} {self.target.tag}: {self.evidence}",)
        return (f"{self.verdict} {self.video} {self.target.tag}: {self.evidence}",)


class BurnedInChecker:
    """Runs the burned-in check for one watch configuration, building OCR lazily.

    The frame source and OCR engine are callables so a test needs neither ffmpeg nor a
    model. Neither is built when `detect = false` or when source and target share a script,
    because those verdicts decode no frame at all.
    """

    def __init__(
        self,
        *,
        source: LanguageProfile | None,
        settings: BurnedInSettings,
        frames_for: Callable[[Path], FrameSource],
        ocr_for: Callable[[LanguageProfile], OcrEngine],
    ) -> None:
        self._source = source
        self._settings = settings
        self._frames_for = frames_for
        self._ocr_for = ocr_for

    def check(
        self,
        video: str | Path,
        probe: Probe | None,
        target: LanguageProfile,
    ) -> BurnedInVerdict:
        """The burned-in verdict for `target`: skip, generate, ambiguous, unavailable or off."""
        path = Path(video)
        if not self._settings.detect:
            return BurnedInVerdict(
                video=path,
                target=target,
                verdict=BURNED_IN_OFF,
                skip=False,
                evidence="watch.burned_in.detect = false, so the burned-in check was off",
            )
        if self._source is None:
            return BurnedInVerdict(
                video=path,
                target=target,
                verdict=BURNED_IN_AMBIGUOUS,
                skip=False,
                evidence=(
                    "no source language is configured, so burned-in captions cannot be"
                    " attributed to a script"
                ),
            )
        if self._source.script == target.script:
            return BurnedInVerdict(
                video=path,
                target=target,
                verdict=BURNED_IN_AMBIGUOUS,
                skip=False,
                evidence=(
                    f"source {self._source.tag} and target {target.tag} share the"
                    f" {target.script.name} script, so burned-in captions cannot be attributed"
                ),
            )
        if probe is None or probe.duration_ms <= 0:
            return BurnedInVerdict(
                video=path,
                target=target,
                verdict=BURNED_IN,
                skip=False,
                evidence="no duration to sample, so the burned-in check found nothing",
            )
        times = sample_times(
            probe.duration_ms,
            interval_s=self._settings.sample_interval_s,
            max_samples=self._settings.max_samples,
        )
        frames = self._frames_for(path)
        ocr = self._ocr_for(target)
        covered = 0
        consecutive_failures = 0
        for time_ms in times:
            try:
                frame = frames.frame_at(time_ms)
                fragments = ocr.read(lower_band(frame, self._settings.band))
            except ProviderRefusal:
                raise
            except Exception as error:  # an OCR or frame failure is per-file, not fatal
                consecutive_failures += 1
                if consecutive_failures >= OCR_FAILURE_LIMIT:
                    return BurnedInVerdict(
                        video=path,
                        target=target,
                        verdict=BURNED_IN_UNAVAILABLE,
                        skip=False,
                        samples=len(times),
                        covered=covered,
                        evidence=(
                            f"{consecutive_failures} consecutive OCR or frame failures on"
                            f" {path.name}, last: {error}; generating anyway"
                        ),
                    )
                continue
            consecutive_failures = 0
            if any(target.script.covers(fragment.text) for fragment in fragments):
                covered += 1
        coverage = covered / len(times) if times else 0.0
        skip = coverage >= self._settings.min_coverage
        return BurnedInVerdict(
            video=path,
            target=target,
            verdict=BURNED_IN,
            skip=skip,
            coverage=coverage,
            samples=len(times),
            covered=covered,
            evidence=(
                f"coverage={coverage:.2f} ({covered}/{len(times)} sampled frames carried"
                f" {target.script.name} text, threshold {self._settings.min_coverage})"
            ),
        )


__all__ = [
    "BURNED_IN",
    "BURNED_IN_AMBIGUOUS",
    "BURNED_IN_OFF",
    "BURNED_IN_UNAVAILABLE",
    "OCR_FAILURE_LIMIT",
    "BurnedInChecker",
    "BurnedInVerdict",
    "lower_band",
    "sample_times",
]
