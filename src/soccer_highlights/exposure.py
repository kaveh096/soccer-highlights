"""Which picks are too dark to post as they are (2026-11-30).

The camera meters for the whole frame, so under a bright sky -- or on a far
crop under cloud -- the pitch comes out underexposed. The fix is the opt-in
`bright` pick token (see render._brighten_filter).

The measure is a mid-high percentile (60th by default) of the luma over the whole
export crop, pooled over several frames. It replaced the median of the crop's
lower half (2026-12-11): on a sunny day with a big tree, hard shadow covers a
third of the field, drags a median down and flagged six fine clips as dark
(exposure was identical all game). A percentile above the median reads the lit
part of the picture, where the action is, so a shadow band cannot hide it; but if
shadow covers over ~40% of the crop the percentile falls into it, which is why
the shadow fraction is reported next to the level. Calibrated on two labelled
games only (Nov-29: 11 dim picks, p60 <= 62; fine picks >= 76).
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from soccer_highlights import render
from soccer_highlights.config import Config
from soccer_highlights.discovery import Chunk
from soccer_highlights.picks import ResolvedPick, rect_for_region
from soccer_highlights.timeline import Interval, map_interval_to_chunks

_WIDTH, _HEIGHT = 320, 180
_SAMPLE_AT = (0.1, 0.3, 0.5, 0.7, 0.9)  # fractions of the exported window
_SHADOW_BELOW = 40  # luma under which a pixel counts as shadow (the reported fraction)
_FRAME_TIMEOUT_SECONDS = 120


@dataclass(frozen=True)
class ExposureReport:
    pick: ResolvedPick
    luma: float  # percentile of 8-bit video-range luma: 16 is black, 235 is white
    dark: bool
    shadow: float = 0.0  # fraction of the crop's pixels under _SHADOW_BELOW


def frame_luma(path: Path, seconds: float, crop: render.Rect | None) -> np.ndarray:
    """The luma plane of one frame, cropped like the export, at 320x180."""
    filters = [render._crop_filter(crop)] if crop is not None else []
    filters += [f"scale={_WIDTH}:{_HEIGHT}", "format=yuv420p", "extractplanes=y"]
    raw = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-ss", f"{seconds:.3f}", "-i", str(path), "-frames:v", "1",
            "-vf", ",".join(filters), "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ],
        capture_output=True, check=True, timeout=_FRAME_TIMEOUT_SECONDS,
    ).stdout
    if len(raw) != _WIDTH * _HEIGHT:
        raise ValueError(f"no frame at {seconds:.1f}s in {path}")
    return np.frombuffer(raw, np.uint8).reshape(_HEIGHT, _WIDTH)


def crop_level(frames: list[np.ndarray], percentile: float) -> float:
    """The given percentile of luma over every pixel of every frame."""
    return float(np.percentile(np.concatenate([frame.ravel() for frame in frames]), percentile))


def shadow_fraction(frames: list[np.ndarray]) -> float:
    """Share of pixels dark enough to be shadow rather than a dim scene."""
    return float(np.mean(np.concatenate([frame.ravel() for frame in frames]) < _SHADOW_BELOW))


def check_picks(resolved: list[ResolvedPick], chunks: list[Chunk], cfg: Config) -> list[ExposureReport]:
    """One report per pick: the luma percentile over five frames of its live
    window, pooled, read from the .LRF proxy where there is one (same exposure,
    far cheaper)."""
    reports: list[ExposureReport] = []
    for pick in resolved:
        start, end = pick.export_seconds()
        crop = rect_for_region(pick.region, cfg.crop)
        frames: list[np.ndarray] = []
        for fraction in _SAMPLE_AT:
            at = start + (end - start) * fraction
            slices = map_interval_to_chunks(Interval(start_seconds=at, end_seconds=at + 0.2), chunks)
            if not slices:
                continue  # inside a recording gap
            piece = slices[0]
            source = piece.chunk.lrf_path or piece.chunk.mp4_path
            frames.append(frame_luma(source, piece.local_start_seconds, crop))
        if not frames:
            raise ValueError(f"{pick.clip_file}: no source footage to measure")
        luma = crop_level(frames, cfg.export.brighten.luma_percentile)
        reports.append(ExposureReport(pick, luma, luma < cfg.export.brighten.dark_below_luma, shadow_fraction(frames)))
    return reports
