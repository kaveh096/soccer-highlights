"""The broadcast caption ticker: where everything sits, and the cached PNGs
ffmpeg composites (spec: docs/superpowers/specs/2026-11-29-caption-ticker-design.md).

Geometry is expressed for a 2560px-wide frame and scaled by the output width,
like the scoreboard. `brand` draws the pixels."""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Callable
from dataclasses import astuple, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image, ImageDraw

from soccer_highlights import brand, scoreboard
from soccer_highlights.config import ExportConfig

if TYPE_CHECKING:  # render imports this module
    from soccer_highlights.render import ScoreOverlay

_REF_WIDTH = 2560
# Part of every cache key: bump when drawing code changes what a PNG looks like.
_ART_VERSION = "ticker-v1"
_PANEL_TOP, _PANEL_BOTTOM = (34, 40, 56, 238), (7, 9, 14, 238)
_HIGHLIGHT = (255, 255, 255, 70)
# The scoreboard's panel colour, for the corner logo's plate.
_BUG_PANEL = (11, 13, 17, 224)


@dataclass(frozen=True)
class TickerLayout:
    """Pixel geometry for one frame width. `window_*` is where the caption is
    visible; vertical positions are measured up from the frame's bottom."""

    frame_width: int
    margin: int
    bar_width: int
    bar_height: int
    plate_height: int  # bar plus the headline tag above it
    block_width: int
    window_x: int
    window_width: int
    caption_height: int
    caption_y_from_bottom: int  # frame bottom to the caption window's top
    speed: float  # px per second
    gap: int  # pause between repeats, in px of travel
    bug_inset: int
    bug_height: int


@dataclass(frozen=True)
class CaptionStrip:
    path: Path
    text_width: int


@dataclass(frozen=True)
class PlateWindow:
    """Which plate to show, and when. `team` "" is the headline tag; `enable`
    is an expression on footage time (None = the whole piece)."""

    team: str
    enable: str | None


def scroll_x_expr(text_width: int, window_width: int, speed: float, gap: int, offset: float) -> str:
    """ffmpeg expression for the crop `x` into a padded caption strip.

    A falling `x` moves the text left to right, so a Persian sentence enters
    start first. At `t + offset == 0` the text sits just left of the window;
    after it has left on the right, `gap` px of travel pass before it repeats.
    `offset` is the output time already played before this piece, which keeps
    the scroll continuous across pieces."""
    travel = window_width + text_width
    period = (travel + gap) / speed
    return f"max(0,{travel}-{speed:g}*mod(t+{offset:.3f},{period:.6f}))"


def plate_windows(score: ScoreOverlay | None, piece_start: float, piece_duration: float) -> list[PlateWindow]:
    """The plates one encoded piece needs, switching exactly when the
    scoreboard does (same boundaries as render._score_filters)."""
    # Any other team value leaves the scoreboard's digits unchanged, so no goal here either.
    if score is None or score.flip_seconds is None or score.flip_team not in ("white", "black"):
        return [PlateWindow("", None)]
    local_flip = score.flip_seconds - piece_start
    if local_flip <= 0:
        return [PlateWindow(score.flip_team, None)]
    if local_flip >= piece_duration:
        return [PlateWindow("", None)]
    return [
        PlateWindow("", f"lt(t,{local_flip:.3f})"),
        PlateWindow(score.flip_team, f"gte(t,{local_flip:.3f})"),
    ]


def _scaler(frame_width: int) -> Callable[[float], int]:
    k = frame_width / _REF_WIDTH
    return lambda value: max(1, round(value * k))


def compute_layout(cfg: ExportConfig, frame_width: int) -> TickerLayout:
    s = _scaler(frame_width)
    margin, bar_height = s(28), s(98)
    block_width = brand.logo_block(cfg.ticker, s(142), on_gold=True).width
    window_x = margin + s(30)
    window_width = frame_width - margin - block_width - s(30) - window_x
    if window_width <= 0:
        raise ValueError(f"No room for the ticker caption at {frame_width}px: shorten export.ticker's wordmark")
    board = scoreboard.compute_layout(cfg, frame_width)
    return TickerLayout(
        frame_width=frame_width,
        margin=margin,
        bar_width=frame_width - 2 * margin,
        bar_height=bar_height,
        plate_height=bar_height + s(54),
        block_width=block_width,
        window_x=window_x,
        window_width=window_width,
        caption_height=bar_height - s(10),
        caption_y_from_bottom=margin + bar_height - s(2),
        speed=cfg.ticker.speed_px_per_second * frame_width / _REF_WIDTH,
        gap=s(cfg.ticker.repeat_gap_px),
        bug_inset=board.inset,
        bug_height=board.height,
    )


def _cache_dir() -> Path:
    return Path(tempfile.gettempdir())


def settings_digest(cfg: ExportConfig, frame_width: int) -> str:
    """Changes whenever anything but the caption would change the ticker."""
    key = repr((_ART_VERSION, frame_width, cfg.scoreboard_scale, astuple(cfg.ticker)))
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _cached_png(cfg: ExportConfig, frame_width: int, name: str, variant: str, draw: Callable[[], Image.Image]) -> Path:
    digest = hashlib.sha256(f"{settings_digest(cfg, frame_width)}|{variant}".encode()).hexdigest()[:16]
    path = _cache_dir() / f"soccer_hl_{name}_{digest}.png"
    if not path.exists():
        partial = path.with_name(f"{path.stem}.{os.getpid()}.tmp.png")
        draw().save(partial)
        partial.replace(path)  # never leave a half-written PNG under the real name
    return path


def _gradient_panel(width: int, height: int, radius: int, top: tuple, bottom: tuple) -> Image.Image:
    column = Image.new("RGBA", (1, height))
    for y in range(height):
        f = y / max(1, height - 1)
        column.putpixel((0, y), tuple(round(a + (b - a) * f) for a, b in zip(top, bottom)))
    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, width - 1, height - 1], radius=radius, fill=255)
    panel = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    panel.paste(column.resize((width, height)), (0, 0), mask)
    return panel


def _draw_plate(cfg: ExportConfig, lay: TickerLayout, team: str) -> Image.Image:
    s = _scaler(lay.frame_width)
    tag_height = lay.plate_height - lay.bar_height
    bar = _gradient_panel(lay.bar_width, lay.bar_height, s(6), _PANEL_TOP, _PANEL_BOTTOM)
    draw = ImageDraw.Draw(bar)
    draw.rectangle([0, 0, lay.bar_width, s(3) - 1], fill=_HIGHLIGHT)
    draw.rectangle([0, lay.bar_height - s(7), lay.bar_width, lay.bar_height], fill=brand.GOLD)
    plate = Image.new("RGBA", (lay.bar_width, lay.plate_height), (0, 0, 0, 0))
    plate.alpha_composite(bar, (0, tag_height))
    text = {"": cfg.ticker.headline, "white": cfg.ticker.goal_white, "black": cfg.ticker.goal_black}[team]
    tag = brand.tag(cfg.ticker, text, tag_height, goal=bool(team))
    block_x = lay.bar_width - lay.block_width
    plate.alpha_composite(tag, (block_x + s(30) - tag.width, 0))
    block = brand.logo_block(cfg.ticker, s(142), on_gold=True)
    plate.alpha_composite(block, (block_x, lay.plate_height - block.height))
    return plate


def plate_png(cfg: ExportConfig, frame_width: int, team: str) -> Path:
    """Bar, logo block and tag as one image. `team` "" shows the headline tag;
    "white"/"black" that team's goal tag."""
    lay = compute_layout(cfg, frame_width)
    return _cached_png(cfg, frame_width, "plate", team, lambda: _draw_plate(cfg, lay, team))


def bug_png(cfg: ExportConfig, frame_width: int) -> Path:
    """The corner logo, on a panel the same height as the scoreboard."""
    lay = compute_layout(cfg, frame_width)

    def draw() -> Image.Image:
        content = brand.logo_block(cfg.ticker, lay.bug_height, on_gold=False)
        radius = max(1, round(16 * lay.bug_height / 108))
        panel = _gradient_panel(content.width + radius // 2, lay.bug_height, radius, _BUG_PANEL, _BUG_PANEL)
        panel.alpha_composite(content, (radius // 4, 0))
        return panel

    return _cached_png(cfg, frame_width, "bug", str(lay.bug_height), draw)


def prepare(cfg: ExportConfig, captions: list[str]) -> None:
    """Build every PNG the encodes will ask for, so a missing font or a failed
    text shaping stops an export before its first (very slow) frame."""
    brand.font_path(cfg.ticker.font_caption)
    brand.font_path(cfg.ticker.font_bold)
    for team in ("", "white", "black"):
        plate_png(cfg, cfg.max_width, team)
    bug_png(cfg, cfg.max_width)
    for caption in captions:
        caption_png(cfg, cfg.max_width, caption)


def caption_png(cfg: ExportConfig, frame_width: int, caption: str) -> CaptionStrip | None:
    """The caption on a transparent strip with one window's width of padding on
    each side, so scrolling it is only a moving crop. None when nothing visible
    is left of the caption."""
    font = brand.font_path(cfg.ticker.font_caption)
    text = brand.clean_caption(caption, font)
    if not text:
        return None
    lay = compute_layout(cfg, frame_width)

    def draw() -> Image.Image:
        mask = brand.shape_text(text, font, _scaler(frame_width)(66))
        height = max(lay.caption_height, mask.height)
        words = Image.new("RGBA", mask.size, brand.INK)
        words.putalpha(mask)
        strip = Image.new("RGBA", (mask.width + 2 * lay.window_width, height), (0, 0, 0, 0))
        strip.alpha_composite(words, (lay.window_width, (height - mask.height) // 2))
        return strip

    path = _cached_png(cfg, frame_width, "caption", text, draw)
    with Image.open(path) as image:
        return CaptionStrip(path, image.width - 2 * lay.window_width)
