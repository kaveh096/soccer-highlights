"""Pixels for the broadcast ticker: Persian text and original artwork.

Pillow on this machine has no complex-script shaper, so Persian text is shaped
by ffmpeg's drawtext (white on black) and used as an alpha mask. The artwork is
drawn here from scratch (supersampled for clean edges); the look was approved
from samples on 2026-11-29."""

from __future__ import annotations

import math
import subprocess
import tempfile
import unicodedata
from functools import lru_cache
from pathlib import Path

from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw

from soccer_highlights.config import TickerConfig
from soccer_highlights.filters import escape_filter_value

_REPO_ROOT = Path(__file__).resolve().parents[2]
# Right-to-left embedding and its terminator. drawtext assumes a left-to-right
# paragraph, which puts end punctuation and leading Latin words on the wrong end.
_RLE, _PDF = "\u202b", "\u202c"
Color = tuple[int, int, int, int]
GOLD: Color = (233, 186, 48, 255)
INK: Color = (247, 249, 252, 255)
DARK: Color = (14, 16, 22, 255)
WHITE: Color = (255, 255, 255, 255)
RED: Color = (206, 38, 48, 255)
# The sparkle's gradient, bottom-left to top-right.
_SPARKLE_STOPS = ((71, 150, 227), (145, 119, 199), (217, 101, 112))
_SUPERSAMPLE = 4
# Heights the logo block's and the tag's inner sizes are expressed for.
_BLOCK_REFERENCE, _TAG_REFERENCE = 98, 54

# Zero-width (non-)joiner: format characters that Persian spelling depends on.
_KEEP = {"\u200c", "\u200d"}


def font_path(path: str) -> Path:
    """A configured font as an existing file; relative paths are repo-relative."""
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = _REPO_ROOT / resolved
    if not resolved.is_file():
        raise FileNotFoundError(f"Ticker font not found: {resolved}")
    return resolved


@lru_cache(maxsize=None)
def _code_points(font: Path) -> frozenset[int]:
    with TTFont(font) as ttf:
        return frozenset(ttf.getBestCmap())


def clean_caption(text: str, font: Path) -> str:
    """Model-written text made safe to draw: one line, no control or bidi
    characters, nothing `font` has no glyph for (emoji draw as empty boxes).
    Returns "" when nothing visible is left."""
    supported = _code_points(font)
    kept = "".join(
        ch
        for ch in " ".join(text.split())
        if ch in _KEEP or ch == " " or (not unicodedata.category(ch).startswith("C") and ord(ch) in supported)
    )
    cleaned = " ".join(kept.split())
    return cleaned if cleaned.strip("\u200c\u200d ") else ""


def rtl(text: str) -> str:
    return f"{_RLE}{text}{_PDF}"


def shape_text(text: str, font: Path, size: int) -> Image.Image:
    """`text` laid out right-to-left as an "L" coverage mask cropped to its ink.

    The text travels in a file with expansion off, so nothing in it (%, quotes,
    colons) can be read as filter syntax."""
    width, height = size * (len(text) + 4), size * 4
    with tempfile.TemporaryDirectory(prefix="soccer_hl_text_") as tmp:
        text_file = Path(tmp) / "text.txt"
        text_file.write_text(rtl(text), encoding="utf-8")
        png = Path(tmp) / "mask.png"
        graph = (
            f"drawtext=fontfile={escape_filter_value(str(font))}"
            f":textfile={escape_filter_value(str(text_file))}:expansion=none"
            f":x={size}:y=(h-th)/2:fontsize={size}:fontcolor=white"
        )
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=black:s={width}x{height}",
             "-vf", graph, "-frames:v", "1", str(png)],
            check=True,
            timeout=120,
        )
        with Image.open(png) as image:
            mask = image.convert("L")
    box = mask.getbbox()
    if box is None:
        raise RuntimeError(f"ffmpeg drew nothing for {text!r}")
    return mask.crop(box)


@lru_cache(maxsize=64)
def _cached_mask(text: str, font: Path, size: int) -> Image.Image:
    return shape_text(text, font, size)


def _words(text: str, font: Path, size: int, color: Color) -> Image.Image:
    mask = _cached_mask(text, font, size)
    image = Image.new("RGBA", mask.size, color)
    image.putalpha(mask)
    return image


def _regular_polygon(cx: float, cy: float, r: float, sides: int, rotation: float) -> list[tuple[float, float]]:
    return [
        (cx + r * math.cos(rotation + 2 * math.pi * i / sides), cy + r * math.sin(rotation + 2 * math.pi * i / sides))
        for i in range(sides)
    ]


def ball(diameter: int) -> Image.Image:
    """A classic black-and-white football."""
    size = diameter * _SUPERSAMPLE
    centre, r = size / 2, size / 2 - _SUPERSAMPLE
    disc = [centre - r, centre - r, centre + r, centre + r]
    patches = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(patches)
    draw.ellipse(disc, fill=WHITE)
    top = -math.pi / 2
    core = _regular_polygon(centre, centre, r * 0.38, 5, top)
    draw.polygon(core, fill=DARK)
    for i, vertex in enumerate(core):
        angle = top + 2 * math.pi * i / 5
        outer = (centre + r * 0.98 * math.cos(angle), centre + r * 0.98 * math.sin(angle))
        draw.line([vertex, outer], fill=DARK, width=max(1, size // 34))
        draw.polygon(_regular_polygon(*outer, r * 0.30, 5, angle + math.pi), fill=DARK)
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).ellipse(disc, fill=255)
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    image.paste(patches, (0, 0), mask)
    ImageDraw.Draw(image).ellipse(disc, outline=DARK, width=max(1, size // 40))
    return image.resize((diameter, diameter), Image.LANCZOS)


def speed_mark(diameter: int, color: Color) -> Image.Image:
    """The channel mark: a ball in flight with three slanted speed stripes."""
    size = diameter * _SUPERSAMPLE
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    thickness = size * 0.09
    for x0, y, x1 in ((0.06, 0.28, 0.52), (0.00, 0.48, 0.44), (0.12, 0.68, 0.52)):
        draw.polygon(
            [(size * x0, size * y + thickness / 2), (size * x1, size * y - thickness / 2),
             (size * x1, size * y + thickness), (size * x0, size * y + thickness * 0.8)],
            fill=color,
        )
    image = image.resize((diameter, diameter), Image.LANCZOS)
    football = ball(round(diameter * 0.64))
    image.alpha_composite(football, (diameter - football.width, round(diameter * 0.5 - football.height / 2)))
    return image


def sparkle(diameter: int, color: Color | None = None) -> Image.Image:
    """The Gemini-style four-point star: gradient, or flat `color`."""
    size = diameter * _SUPERSAMPLE
    points = []
    for degree in range(360):
        c, s = math.cos(math.radians(degree)), math.sin(math.radians(degree))
        points.append((
            size / 2 + math.copysign(abs(c) ** 3.2, c) * size / 2,
            size / 2 + math.copysign(abs(s) ** 3.2, s) * size / 2,
        ))
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).polygon(points, fill=255)
    if color is None:
        gradient = Image.new("RGB", (64, 64))
        for y in range(64):
            for x in range(64):
                f = (x + (63 - y)) / 126 * 2
                i = min(int(f), 1)
                gradient.putpixel((x, y), tuple(
                    round(a + (b - a) * (f - i)) for a, b in zip(_SPARKLE_STOPS[i], _SPARKLE_STOPS[i + 1])
                ))
        image = gradient.resize((size, size)).convert("RGBA")
    else:
        image = Image.new("RGBA", (size, size), color)
    image.putalpha(mask)
    return image.resize((diameter, diameter), Image.LANCZOS)


def slanted(width: int, height: int, color: Color, slant: int) -> Image.Image:
    """A block with a slanted left edge and a square right edge."""
    scaled = Image.new("RGBA", (width * _SUPERSAMPLE, height * _SUPERSAMPLE), (0, 0, 0, 0))
    ImageDraw.Draw(scaled).polygon(
        [(slant * _SUPERSAMPLE, 0), (width * _SUPERSAMPLE, 0),
         (width * _SUPERSAMPLE, height * _SUPERSAMPLE), (0, height * _SUPERSAMPLE)],
        fill=color,
    )
    return scaled.resize((width, height), Image.LANCZOS)


def logo_block(cfg: TickerConfig, height: int, *, on_gold: bool) -> Image.Image:
    """Two-line wordmark with the mark to its right. `on_gold` draws the
    ticker's gold slanted block (dark ink); otherwise the content alone on a
    transparent background, for the corner logo."""
    k = height / _BLOCK_REFERENCE
    font = font_path(cfg.font_bold)
    ink = DARK if on_gold else INK
    top = _words(cfg.wordmark_top, font, round(34 * k), ink)
    main = _words(cfg.wordmark_main, font, round(46 * k), ink)
    diameter = round(height * 0.82)
    lead = round(34 * k) if on_gold else 0
    pad, gap = round(18 * k), round(10 * k)
    words_width = max(top.width, main.width)
    width = lead + pad + words_width + pad + diameter + pad
    block = slanted(width, height, GOLD, lead) if on_gold else Image.new("RGBA", (width, height), (0, 0, 0, 0))
    right = lead + pad + words_width
    y = (height - (top.height + gap + main.height)) // 2
    block.alpha_composite(top, (right - top.width, y))
    block.alpha_composite(main, (right - main.width, y + top.height + gap))
    block.alpha_composite(speed_mark(diameter, DARK if on_gold else GOLD), (right + pad, (height - diameter) // 2))
    return block


def tag(cfg: TickerConfig, text: str, height: int, *, goal: bool) -> Image.Image:
    """The headline tab above the bar: white with the gradient sparkle, or red
    with a white one for a goal. The sparkle sits right of the text, where a
    Persian line starts."""
    k = height / _TAG_REFERENCE
    words = _words(text, font_path(cfg.font_bold), round(36 * k), WHITE if goal else DARK)
    star = sparkle(round(40 * k), WHITE if goal else None)
    slant, gap = round(26 * k), round(14 * k)
    content = words.width + gap + star.width
    image = slanted(content + round(96 * k), height, RED if goal else WHITE, slant)
    x = slant + (image.width - slant - content) // 2 - round(8 * k)
    image.alpha_composite(words, (x, (height - words.height) // 2))
    image.alpha_composite(star, (x + words.width + gap, (height - star.height) // 2))
    return image
