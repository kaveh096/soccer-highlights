"""Which picks are too dark to post as they are (2026-11-30).

The camera meters for the whole frame, so under a bright sky -- or on a far
crop under cloud -- the pitch comes out underexposed. The measure is the median
luma of the LOWER HALF of the export's crop, which is mostly grass; a bright sky
in the upper half would hide the problem in a whole-frame average. The fix is
the opt-in `bright` pick token (see render._brighten_filter).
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
_SAMPLE_AT = (0.25, 0.5, 0.75)  # fractions of the exported window
_FRAME_TIMEOUT_SECONDS = 120


@dataclass(frozen=True)
class ExposureReport:
    pick: ResolvedPick
    luma: float  # 8-bit video-range luma: 16 is black, 235 is white
    dark: bool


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


def pitch_luma(frame: np.ndarray) -> float:
    return float(np.median(frame[frame.shape[0] // 2 :]))


def check_picks(resolved: list[ResolvedPick], chunks: list[Chunk], cfg: Config) -> list[ExposureReport]:
    """One report per pick: the median over three frames of its live window, read
    from the .LRF proxy where there is one (same exposure, far cheaper)."""
    reports: list[ExposureReport] = []
    for pick in resolved:
        start, end = pick.export_seconds()
        crop = rect_for_region(pick.region, cfg.crop)
        levels: list[float] = []
        for fraction in _SAMPLE_AT:
            at = start + (end - start) * fraction
            slices = map_interval_to_chunks(Interval(start_seconds=at, end_seconds=at + 0.2), chunks)
            if not slices:
                continue  # inside a recording gap
            piece = slices[0]
            source = piece.chunk.lrf_path or piece.chunk.mp4_path
            levels.append(pitch_luma(frame_luma(source, piece.local_start_seconds, crop)))
        if not levels:
            raise ValueError(f"{pick.clip_file}: no source footage to measure")
        luma = float(np.median(levels))
        reports.append(ExposureReport(pick, luma, luma < cfg.export.brighten.dark_below_luma))
    return reports
