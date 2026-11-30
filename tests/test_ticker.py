"""The broadcast caption ticker: text handling, artwork, layout and motion.

Tests marked `needs_ffmpeg` shape real Persian text through ffmpeg drawtext."""

import shutil
from pathlib import Path

import pytest
from PIL import Image

from soccer_highlights import brand, scoreboard, ticker
from soccer_highlights.config import ExportConfig, load_config
from soccer_highlights.render import ScoreOverlay

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")

FONT = brand.font_path(ExportConfig().ticker.font_caption)


# --- fonts and config ---------------------------------------------------------


def test_vendored_fonts_resolve_from_the_repo_root_and_carry_their_license():
    assert FONT.is_file()
    assert brand.font_path(ExportConfig().ticker.font_bold).is_file()
    assert "SIL Open Font License" in (FONT.parent / "OFL.txt").read_text(encoding="utf-8")


def test_missing_font_raises_and_names_the_file():
    with pytest.raises(FileNotFoundError, match="nope.ttf"):
        brand.font_path("assets/fonts/nope.ttf")


def test_ticker_defaults_are_the_approved_values():
    ticker = ExportConfig().ticker

    assert (ticker.enabled, ticker.speed_px_per_second, ticker.repeat_gap_px) == (True, 325.0, 150)
    assert (ticker.wordmark_top, ticker.wordmark_main, ticker.headline) == ("فوتبال", "یکشنبه", "گزارش هوشمند")
    assert (ticker.goal_white, ticker.goal_black) == ("گل برای تیم سفید!", "گل برای تیم مشکی!")


def test_config_file_can_override_one_ticker_field(tmp_path: Path):
    path = tmp_path / "cfg.yaml"
    path.write_text("export:\n  ticker:\n    enabled: false\n", encoding="utf-8")

    cfg = load_config(path)

    assert cfg.export.ticker.enabled is False
    assert cfg.export.ticker.speed_px_per_second == 325.0


# --- caption text -------------------------------------------------------------


def test_clean_caption_keeps_zwnj_and_drops_emoji_controls_and_newlines():
    raw = "  می\u200cرود\u202e \U0001F600\nگل\u200f!  "

    assert brand.clean_caption(raw, FONT) == "می\u200cرود گل!"


def test_clean_caption_of_only_unsupported_characters_is_empty():
    assert brand.clean_caption("\U0001F600 \n\t\u202b\u200c", FONT) == ""


def test_rtl_wraps_in_embedding_marks():
    assert brand.rtl("گل!") == "\u202bگل!\u202c"


@needs_ffmpeg
def test_shape_text_renders_filter_metacharacters_literally():
    mask = brand.shape_text("100% %{pts} 'a': b\\c, d; [e]", FONT, 40)

    assert mask.mode == "L"
    # Expanding %{pts} or splitting on ':' would fail the render or lose text.
    assert mask.width > 300


@needs_ffmpeg
def test_end_punctuation_is_drawn_on_the_left():
    size = 100
    mask = brand.shape_text("گل !", FONT, size)
    columns = [mask.crop((x, 0, x + 1, mask.height)).getbbox() is not None for x in range(mask.width)]
    first_gap = columns.index(False)

    # The leftmost ink run is the thin "!" stroke, not the word.
    assert first_gap < 0.3 * size


# --- layout and cached artwork ------------------------------------------------

GOLD, RED = (233, 186, 48, 255), (206, 38, 48, 255)


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A private PNG cache, so no test reads artwork left by an earlier run."""
    monkeypatch.setattr(ticker, "_cache_dir", lambda: tmp_path)
    return tmp_path


def _colors(path: Path) -> set[tuple[int, int, int, int]]:
    with Image.open(path) as image:
        rgba = image.convert("RGBA")
        return {color for _, color in rgba.getcolors(rgba.width * rgba.height)}


@needs_ffmpeg
def test_layout_at_reference_width():
    lay = ticker.compute_layout(ExportConfig(), 2560)

    assert (lay.margin, lay.bar_width, lay.bar_height, lay.plate_height) == (28, 2504, 98, 152)
    assert (lay.speed, lay.gap) == (325.0, 150)
    assert lay.window_x == 58
    assert lay.window_width > 1800
    # The caption window stops 30px short of the logo block.
    assert lay.window_x + lay.window_width == 2560 - 28 - lay.block_width - 30
    board = scoreboard.compute_layout(ExportConfig(), 2560)
    assert (lay.bug_inset, lay.bug_height) == (board.inset, board.height)


@needs_ffmpeg
def test_layout_scales_to_half_width():
    lay = ticker.compute_layout(ExportConfig(), 1280)

    assert (lay.margin, lay.bar_height, lay.speed) == (14, 49, 162.5)
    assert lay.window_width > 800


@needs_ffmpeg
def test_plates_have_layout_size_gold_edge_and_a_tag_per_state(cache):
    cfg = ExportConfig()
    lay = ticker.compute_layout(cfg, 2560)
    normal = ticker.plate_png(cfg, 2560, "")
    goal = ticker.plate_png(cfg, 2560, "white")

    with Image.open(normal) as image:
        assert image.size == (lay.bar_width, lay.plate_height)
        assert image.getpixel((lay.bar_width // 2, lay.plate_height - 3)) == GOLD
        # Nothing but the tag and logo block rises above the bar.
        assert image.getpixel((100, 10))[3] == 0
    assert RED not in _colors(normal)
    assert RED in _colors(goal)


@needs_ffmpeg
def test_plates_are_cached_by_content(cache):
    cfg = ExportConfig()
    first = ticker.plate_png(cfg, 2560, "")

    assert ticker.plate_png(cfg, 2560, "") == first
    assert ticker.plate_png(cfg, 2560, "black") != ticker.plate_png(cfg, 2560, "white")
    cfg.ticker.headline = "گزارش"
    assert ticker.plate_png(cfg, 2560, "") != first


@needs_ffmpeg
def test_corner_logo_matches_the_scoreboard_height(cache):
    cfg = ExportConfig()

    with Image.open(ticker.bug_png(cfg, 2560)) as image:
        assert image.height == scoreboard.compute_layout(cfg, 2560).height
        assert image.width > image.height


@needs_ffmpeg
def test_caption_png_is_padded_by_one_window_each_side(cache):
    cfg = ExportConfig()
    lay = ticker.compute_layout(cfg, 2560)
    strip = ticker.caption_png(cfg, 2560, "شوت محکم و گل!")

    with Image.open(strip.path) as image:
        assert image.width == 2 * lay.window_width + strip.text_width
        left, _, right, _ = image.getchannel("A").getbbox()
    assert (left, right) == (lay.window_width, lay.window_width + strip.text_width)


@needs_ffmpeg
def test_long_caption_at_a_small_width_is_not_truncated(cache):
    cfg = ExportConfig()
    lay = ticker.compute_layout(cfg, 1280)

    strip = ticker.caption_png(cfg, 1280, "شوت محکم بازیکن تیم سفید " * 16)

    assert strip.text_width > 2 * lay.window_width


@needs_ffmpeg
def test_caption_empty_after_cleaning_returns_none(cache):
    assert ticker.caption_png(ExportConfig(), 2560, "\U0001F600\n") is None
    assert ticker.caption_png(ExportConfig(), 2560, "") is None


# --- motion and goal-tag timing -----------------------------------------------


def _crop_x(t: float, offset: float = 0.0) -> float:
    """Evaluate the ffmpeg expression for text 1000px, window 2000px."""
    expr = ticker.scroll_x_expr(1000, 2000, 325.0, 150, offset)
    return eval(expr, {"max": max, "mod": lambda a, b: a % b, "t": t})


def test_caption_starts_off_the_left_edge_and_moves_right():
    assert _crop_x(0) == pytest.approx(3000)
    assert _crop_x(1) == pytest.approx(2675)  # a falling crop x moves the text rightwards


def test_caption_leaves_on_the_right_pauses_then_repeats():
    gone = (2000 + 1000) / 325

    assert _crop_x(gone) == pytest.approx(0, abs=0.01)
    assert _crop_x(gone + 0.2) == 0  # inside the gap: blank window
    assert _crop_x((3000 + 150) / 325 + 0.001) == pytest.approx(3000, abs=1)


def test_offset_continues_the_scroll_across_pieces():
    assert _crop_x(1, offset=2) == pytest.approx(_crop_x(3))


def test_plate_follows_the_scoreboard_flip():
    plain, board = ScoreOverlay(1, 0), ScoreOverlay(1, 0, flip_seconds=3.0, flip_team="black")

    assert ticker.plate_windows(None, 0, 5) == [ticker.PlateWindow("", None)]
    assert ticker.plate_windows(plain, 0, 5) == [ticker.PlateWindow("", None)]
    assert ticker.plate_windows(board, 0, 5) == [
        ticker.PlateWindow("", "lt(t,3.000)"),
        ticker.PlateWindow("black", "gte(t,3.000)"),
    ]
    assert ticker.plate_windows(board, 3, 5) == [ticker.PlateWindow("black", None)]
    assert ticker.plate_windows(board, 4, 5) == [ticker.PlateWindow("black", None)]
    assert ticker.plate_windows(board, 0, 2) == [ticker.PlateWindow("", None)]


@pytest.mark.parametrize("team", ["Black", "black_goal", "someone"])
@pytest.mark.parametrize("piece_start", [0.0, 4.0])
def test_unrecognised_flip_team_shows_no_goal_plate(team, piece_start):
    """A hand-edited sheet value the scoreboard ignores must not crash the export."""
    board = ScoreOverlay(1, 0, flip_seconds=3.0, flip_team=team)

    assert ticker.plate_windows(board, piece_start, 5) == [ticker.PlateWindow("", None)]
