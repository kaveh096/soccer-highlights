"""The ticker inside the export encode and its command-line plumbing.

ffmpeg is never run here: `_run_ffmpeg` is replaced by a recorder and the PNG
builders by fakes, so assertions are on argument lists and filter strings."""

import csv
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest
from PIL import Image

from soccer_highlights import cli, render, ticker
from soccer_highlights.config import Config, ExportConfig
from soccer_highlights.discovery import Chunk
from soccer_highlights.picks import SlowMo
from soccer_highlights.render import AudioParams, ScoreOverlay, TickerPiece
from soccer_highlights.timeline import ChunkSlice, Interval

EPOCH = 1700000000.0
LAYOUT = ticker.TickerLayout(2560, 28, 2504, 98, 152, 431, 58, 2013, 88, 124, 325.0, 150, 28, 125)
BOARD = ScoreOverlay(2, 1, flip_seconds=3.0, flip_team="white")
PLATE_AT = "overlay=x=28:y=H-h-28"
BUG_AT = "overlay=x=W-w-28:y=28"
CAPTION_AT = "overlay=x=58:y=H-124"


@pytest.fixture
def fake_art(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ticker, "compute_layout", lambda cfg, width: LAYOUT)
    monkeypatch.setattr(ticker, "plate_png", lambda cfg, width, team: Path(f"plate_{team or 'headline'}.png"))
    monkeypatch.setattr(ticker, "bug_png", lambda cfg, width: Path("bug.png"))
    monkeypatch.setattr(
        ticker, "caption_png",
        lambda cfg, width, text: ticker.CaptionStrip(Path("caption.png"), 1000) if text else None,
    )


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch, fake_art) -> list[list[str]]:
    recorded: list[list[str]] = []
    monkeypatch.setattr(render, "_run_ffmpeg", lambda args, timeout=None: recorded.append(list(args)))
    monkeypatch.setattr(render, "probe_audio", lambda path: AudioParams(48000, "stereo"))
    return recorded


def _encode(calls, cfg: ExportConfig | None = None, score: ScoreOverlay | None = None, **kw) -> list[str]:
    render._encode_piece(Path("src.mp4"), 12.5, 5.0, Path("o.mp4"), cfg or ExportConfig(), EPOCH, score, **kw)
    return calls[-1]


def _arg(args: list[str], flag: str) -> str:
    return args[args.index(flag) + 1]


def _inputs(args: list[str]) -> list[str]:
    return [Path(args[i + 1]).name if "anullsrc" not in args[i + 1] else "anullsrc" for i, a in enumerate(args) if a == "-i"]


def _input_of(args: list[str], step_suffix: str) -> list[str]:
    """Names of the inputs feeding every filter step that contains `step_suffix`."""
    found = []
    for step in _arg(args, "-filter_complex").split(";"):
        if step_suffix in step:
            found += [_inputs(args)[int(i)] for i in re.findall(r"\[(\d+):v\]", step)]
    return found


def _normalised(args: list[str]) -> list[str]:
    return [re.sub(r"[^\s']*soccer_hl_scoreboard_[0-9a-f]+\.png", "<CHROME>", a) for a in args]


@pytest.mark.parametrize("score", [None, BOARD])
@pytest.mark.parametrize("speed", [None, 0.25])
def test_disabled_or_absent_ticker_leaves_args_identical(calls, score, speed):
    plain = _encode(calls, score=score, slomo_speed=speed)
    off = ExportConfig()
    off.ticker.enabled = False
    disabled = _encode(calls, off, score=score, slomo_speed=speed, ticker=TickerPiece("گل"))
    absent = _encode(calls, score=score, slomo_speed=speed, ticker=None)

    assert _normalised(plain) == _normalised(disabled) == _normalised(absent)


def test_live_piece_draws_plates_then_corner_logo_then_caption(calls):
    args = _encode(calls, score=ScoreOverlay(0, 0), ticker=TickerPiece("گل"))
    graph = _arg(args, "-filter_complex")

    assert graph.index("drawtext=") < graph.index(PLATE_AT) < graph.index(BUG_AT) < graph.index(CAPTION_AT)
    assert "crop=w=2013:h=ih:x='max(0,3013-325*mod(t+0.000," in graph
    assert graph.endswith("[vout]")
    assert _input_of(args, PLATE_AT) == ["plate_headline.png"]
    assert _input_of(args, BUG_AT) == ["bug.png"]
    assert _input_of(args, "crop=w=2013") == ["caption.png"]
    # -t stays an OUTPUT option, after the last input and the maps.
    assert args.index("-t") > args.index("-map") > max(i for i, a in enumerate(args) if a == "-i")
    assert _arg(args, "-t") == "5.000"


def test_every_ticker_input_loops_and_the_caption_runs_at_the_output_rate(calls):
    args = _encode(calls, ticker=TickerPiece("گل", output_offset=7.5))

    for name in ("plate_headline.png", "bug.png", "caption.png"):
        at = args.index(name)
        assert args[at - 1] == "-i" and "-loop" in args[at - 6 : at]
    at = args.index("caption.png")
    assert args[at - 5 : at - 1] == ["-loop", "1", "-framerate", "30.0"]
    assert "mod(t+7.500," in _arg(args, "-filter_complex")


def test_goal_plate_switches_on_the_same_expression_as_the_scoreboard(calls):
    args = _encode(calls, score=BOARD, ticker=TickerPiece("گل"))
    graph = _arg(args, "-filter_complex")

    assert _input_of(args, PLATE_AT) == ["plate_headline.png", "plate_white.png"]
    assert f"{PLATE_AT}:enable='lt(t,3.000)'" in graph
    assert f"{PLATE_AT}:enable='gte(t,3.000)'" in graph
    assert graph.count("enable='gte(t,3.000)'") == 2  # scoreboard digits and the goal plate


def test_replay_draws_plates_on_footage_time_and_the_caption_on_output_time(calls):
    args = _encode(calls, score=BOARD, slomo_speed=0.25, ticker=TickerPiece("گل", output_offset=14.0))
    graph = _arg(args, "-filter_complex")

    assert graph.index(PLATE_AT) < graph.index(BUG_AT) < graph.index("setpts=") < graph.index("fps=30.0")
    assert graph.index("fps=30.0") < graph.index(CAPTION_AT)
    assert _arg(args, "-t") == "20.000"


def test_input_numbers_are_right_with_the_replay_badge_and_silent_audio(calls):
    args = _encode(calls, score=BOARD, slomo_speed=0.25, ticker=TickerPiece("گل"))
    names = _inputs(args)

    assert names[0] == "src.mp4"
    assert names[int(args[args.index("[vout]") + 2].split(":")[0])] == "anullsrc"
    badge_steps = [s for s in _arg(args, "-filter_complex").split(";") if "overlay=x=28:y=" in s and "H-h" not in s]
    badge_inputs = [names[int(i)] for step in badge_steps for i in re.findall(r"\[(\d+):v\]", step)]
    assert [n.split("_")[2] for n in badge_inputs] == ["scoreboard", "badge", "badge"]
    assert _input_of(args, "crop=w=2013") == ["caption.png"]


def test_blank_caption_adds_only_the_corner_logo(calls):
    args = _encode(calls, score=BOARD, ticker=TickerPiece(""))
    names = _inputs(args)

    assert "bug.png" in names
    assert not any(n.startswith(("plate_", "caption")) for n in names)
    assert _arg(args, "-filter_complex").endswith("[vout]")


def test_game_without_a_score_keeps_its_clock_and_audio_and_is_branded(calls):
    args = _encode(calls, ticker=TickerPiece("گل"))
    graph = _arg(args, "-filter_complex")

    assert graph.index("drawtext=") < graph.index(PLATE_AT)
    assert _input_of(args, PLATE_AT) == ["plate_headline.png"]
    assert "0:a?" in args and "-vf" not in args
    assert not any("scoreboard" in n for n in _inputs(args))


def test_slowed_replay_without_a_score_maps_the_silent_track(calls):
    args = _encode(calls, slomo_speed=0.25, ticker=TickerPiece("گل"))
    maps = [args[i + 1] for i, a in enumerate(args) if a == "-map"]

    assert maps[0] == "[vout]"
    assert _inputs(args)[int(maps[1].split(":")[0])] == "anullsrc"


def _chunk(seq: int, global_start: float, duration: float) -> Chunk:
    return Chunk(
        sequence=seq, start_time=datetime(2026, 11, 29, 9, 0, 0), mp4_path=Path(f"DJI_{seq}.MP4"), lrf_path=None,
        duration_seconds=duration, global_start_seconds=global_start,
    )


@pytest.fixture
def pieces(monkeypatch: pytest.MonkeyPatch) -> list[TickerPiece | None]:
    seen: list[TickerPiece | None] = []
    monkeypatch.setattr(
        render, "_encode_piece",
        lambda source, start, duration, out, *a, ticker=None, **k: (seen.append(ticker), out.write_bytes(b"x")),
    )
    monkeypatch.setattr(render, "concat_clips", lambda *a, **k: None)
    return seen


def test_export_clip_offsets_run_through_chunks_and_replay(pieces, tmp_path):
    chunks = [_chunk(1, 0.0, 505.0), _chunk(2, 505.0, 500.0)]
    clip = Interval(500.0, 508.0)  # 5s in chunk 1, 3s in chunk 2
    replay = render.build_replay(clip, SlowMo(4.0, 6.0, 0.25), chunks)  # 1s + 1s of source
    slices = [ChunkSlice(chunks[0], 500.0, 505.0), ChunkSlice(chunks[1], 0.0, 3.0)]

    render.render_export_clip(slices, tmp_path / "c.mp4", tmp_path, ExportConfig(), replay=replay, caption="گل")

    assert [p.output_offset for p in pieces] == pytest.approx([0.0, 5.0, 8.0, 12.0])
    assert {p.caption for p in pieces} == {"گل"}


def test_single_piece_export_passes_the_caption_and_none_stays_unbranded(pieces, tmp_path):
    slices = [ChunkSlice(_chunk(1, 0.0, 100.0), 10.0, 20.0)]

    render.render_export_clip(slices, tmp_path / "c.mp4", tmp_path, ExportConfig(), caption="")
    render.render_export_clip(slices, tmp_path / "c.mp4", tmp_path, ExportConfig())

    assert pieces == [TickerPiece("", 0.0), None]


# --- one real encode: ffmpeg must accept the graph and draw what it says ------

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")


def _frame(video: Path, t: float, out: Path) -> Image.Image:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t}", "-i", str(video), "-frames:v", "1", str(out)], check=True)
    with Image.open(out) as image:
        return image.convert("RGB")


def _count(image: Image.Image, box: tuple[int, int, int, int], wanted) -> int:
    region = image.crop(box)
    colors = region.getcolors(region.width * region.height)
    return sum(count for count, color in colors if wanted(*color))


def _rightmost_white(image: Image.Image, box: tuple[int, int, int, int]) -> int:
    region = image.crop(box).point(lambda v: 255 if v > 190 else 0).convert("L").point(lambda v: 255 if v > 240 else 0)
    return region.getbbox()[2]


@needs_ffmpeg
@pytest.mark.parametrize("speed, duration, flip", [(None, 3.0, 1.5), (0.5, 2.0, 1.0)])
def test_real_encode_switches_the_tag_and_scrolls_the_caption(tmp_path, monkeypatch, speed, duration, flip):
    monkeypatch.setattr(ticker, "_cache_dir", lambda: tmp_path)
    source = tmp_path / "source.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0x1e5a28:s=1280x720:r=30:d=4",
         "-f", "lavfi", "-i", "sine=d=4", "-shortest", "-pix_fmt", "yuv420p", str(source)],
        check=True,
    )
    cfg = ExportConfig(max_width=1280, preset="ultrafast", crf=20)
    out = tmp_path / "out.mp4"

    render._encode_piece(
        source, 0.0, duration, out, cfg, EPOCH, ScoreOverlay(0, 0, flip_seconds=flip, flip_team="white"),
        slomo_speed=speed, ticker=TickerPiece("شوت محکم و گل!", output_offset=2.0),
    )

    lay = ticker.compute_layout(cfg, 1280)
    top = 720 - lay.margin - lay.plate_height
    tag = (1280 - lay.margin - lay.block_width - 90, top, 1280 - lay.margin - lay.block_width, top + 27)
    red = lambda r, g, b: r > 170 and g < 80 and b < 90
    output_seconds = duration / (speed or 1.0)
    switch = flip / (speed or 1.0)
    before = _frame(out, switch - 0.4, tmp_path / "before.png")
    after = _frame(out, switch + 0.4, tmp_path / "after.png")
    assert _count(before, tag, red) == 0
    assert _count(after, tag, red) > 200

    window = (lay.window_x, 720 - lay.caption_y_from_bottom, lay.window_x + lay.window_width, 720 - lay.margin)
    early = _rightmost_white(_frame(out, 0.5, tmp_path / "early.png"), window)
    later = _rightmost_white(_frame(out, 1.0, tmp_path / "later.png"), window)
    # Left to right at 162.5 px/s in OUTPUT time, slowed footage or not.
    assert later - early == pytest.approx(0.5 * lay.speed, abs=8)
    assert early == pytest.approx(2.5 * lay.speed, abs=10)

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out)],
        capture_output=True, text=True, check=True,
    )
    assert float(probe.stdout) == pytest.approx(output_seconds, abs=0.1)


# --- command line and segmented export ----------------------------------------


def _write_sheet(path: Path, caption: str | None = "گل!") -> None:
    row = {
        "clip_file": "r01_s5_900a_c001.mp4", "start_seconds": "100", "end_seconds": "130", "action_region": "",
        "mark_category": "", "score_white": "", "score_black": "", "score_flip_seconds": "", "score_flip_team": "",
        "slomo_center_s": "",
    }
    if caption is not None:
        row["gemini_caption"] = caption
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


@pytest.fixture
def prepared(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    asked: list[list[str]] = []
    monkeypatch.setattr(ticker, "prepare", lambda cfg, captions: asked.append(list(captions)))
    return asked


@pytest.fixture
def exported(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    calls: list[dict] = []
    monkeypatch.setattr(cli, "discover_chunks", lambda source_dir: [_chunk(1, 0.0, 5000.0)])
    monkeypatch.setattr(render, "render_export_clip", lambda *a, **k: calls.append(k))
    return calls


@pytest.mark.parametrize("enabled, caption, expected", [
    (True, "گل!", {"caption": "گل!"}),
    (True, "", {"caption": ""}),
    (True, None, {}),  # a sheet with no caption column is not branded
    (False, "گل!", {}),
])
def test_export_picks_passes_the_row_caption_only_when_branding(exported, prepared, tmp_path, enabled, caption, expected):
    sheet = tmp_path / "sheet.csv"
    _write_sheet(sheet, caption)

    cli.cmd_export_picks(Config(), str(sheet), "r01", str(tmp_path / "out"), None, ticker=enabled)

    assert exported == [expected]
    assert prepared == ([[expected["caption"]]] if expected else [])


def test_export_picks_asset_failure_renders_nothing(exported, monkeypatch, tmp_path):
    sheet = tmp_path / "sheet.csv"
    _write_sheet(sheet)

    def broken(cfg, captions):
        raise FileNotFoundError("Ticker font not found: x.ttf")

    monkeypatch.setattr(ticker, "prepare", broken)

    with pytest.raises(SystemExit, match="nothing rendered.*x.ttf"):
        cli.cmd_export_picks(Config(), str(sheet), "r01", str(tmp_path / "out"), None)
    assert exported == []


@pytest.mark.parametrize("flags, expected", [([], True), (["--no-ticker"], False)])
def test_no_ticker_flag_reaches_export_picks(monkeypatch, flags, expected):
    seen: dict = {}
    monkeypatch.setattr(cli, "cmd_export_picks", lambda *a, **k: seen.update(k))
    monkeypatch.setattr(sys, "argv", ["soccer-highlights", "export-picks", "--review-sheet", "s.csv", "--picks", "r01", *flags])

    cli.main()

    assert seen["ticker"] is expected


@pytest.fixture
def seg_render():
    path = Path(__file__).resolve().parents[1] / ".claude" / "skills" / "kaveh_soccer_highlights" / "scripts" / "seg_render.py"
    spec = importlib.util.spec_from_file_location("seg_render_ticker_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


@pytest.fixture
def run_seg(seg_render, prepared, monkeypatch, tmp_path):
    encoded: list[dict] = []

    def fake_encode(source, start, duration, out, *args, ticker=None, **kwargs):
        encoded.append({"start": start, "duration": duration, "ticker": ticker})
        Path(out).write_bytes(b"x")

    monkeypatch.setattr(seg_render, "load_config", Config)
    monkeypatch.setattr(seg_render, "discover_chunks", lambda source_dir: [_chunk(1, 0.0, 5000.0)])
    monkeypatch.setattr(render, "_encode_piece", fake_encode)
    monkeypatch.setattr(render, "is_playable", lambda p: Path(p).exists() and Path(p).stat().st_size > 0)
    monkeypatch.setattr(render, "concat_clips", lambda parts, out, force_reencode=False: Path(out).write_bytes(b"x"))

    def run(*extra: str, max_segments: int = 99) -> list[dict]:
        monkeypatch.setattr(sys, "argv", [
            "seg_render.py", "--source-dir", "unused", "--review-sheet", str(tmp_path / "sheet.csv"),
            "--pick", "r01 slomo=20-26@0.5", "--crf", "24", "--out-dir", str(tmp_path / "out"),
            "--seg-seconds", "11", "--max-segments", str(max_segments), *extra,
        ])
        seg_render.main()
        return encoded

    return run


def _plan(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "out" / ".segs_r01_s5_900a_c001" / "plan.json").read_text(encoding="utf-8"))


def test_seg_render_scrolls_on_through_live_and_replay_segments(run_seg, prepared, tmp_path):
    _write_sheet(tmp_path / "sheet.csv")

    encoded = run_seg()

    assert [round(e["duration"], 2) for e in encoded] == [11.0, 11.0, 8.0, 6.0]
    assert [e["ticker"].output_offset for e in encoded] == pytest.approx([0.0, 11.0, 22.0, 30.0])
    assert {e["ticker"].caption for e in encoded} == {"گل!"}
    assert prepared == [["گل!"]]


def test_seg_render_changed_caption_discards_segments(run_seg, tmp_path):
    _write_sheet(tmp_path / "sheet.csv")
    run_seg(max_segments=1)
    assert _plan(tmp_path)["ticker"]["caption"] == "گل!"
    _write_sheet(tmp_path / "sheet.csv", "شوت!")

    encoded = run_seg(max_segments=1)

    assert [e["start"] for e in encoded] == [100.0, 100.0]  # first segment rendered again
    assert _plan(tmp_path)["ticker"]["caption"] == "شوت!"


def test_seg_render_disabled_plan_has_no_ticker_key(run_seg, prepared, tmp_path):
    _write_sheet(tmp_path / "sheet.csv")

    encoded = run_seg("--no-ticker", max_segments=1)

    assert "ticker" not in _plan(tmp_path)
    assert encoded[0]["ticker"] is None and prepared == []


@needs_ffmpeg
def test_prepare_builds_every_png_the_encode_will_ask_for(tmp_path, monkeypatch):
    monkeypatch.setattr(ticker, "_cache_dir", lambda: tmp_path)

    ticker.prepare(ExportConfig(), ["گل!", ""])

    kinds = sorted(p.name.split("_")[2] for p in tmp_path.glob("*.png"))
    assert kinds == ["bug", "caption", "plate", "plate", "plate"]


# --- timelapse corner logo ----------------------------------------------------


@pytest.fixture
def timelapse():
    path = Path(__file__).resolve().parents[1] / ".claude" / "skills" / "kaveh_soccer_highlights" / "scripts" / "timelapse_render.py"
    spec = importlib.util.spec_from_file_location("timelapse_under_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


def test_timelapse_final_mux_without_a_logo_is_unchanged(timelapse):
    args = timelapse.final_mux_args(Path("m.mp4"), Path("a.m4a"), Path("f.mp4"), 23, None, 14)

    assert args == [
        "-i", "m.mp4", "-i", "a.m4a", "-map", "0:v", "-map", "1:a",
        "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-c:a", "copy", "-shortest", "f.mp4",
    ]


def test_timelapse_final_mux_overlays_the_corner_logo_top_right(timelapse):
    args = timelapse.final_mux_args(Path("m.mp4"), Path("a.m4a"), Path("f.mp4"), 23, Path("bug.png"), 14)

    assert args[:10] == ["-i", "m.mp4", "-i", "a.m4a", "-loop", "1", "-i", "bug.png", "-filter_complex",
                         "[0:v][2:v]overlay=x=W-w-14:y=14:shortest=1[vout]"]
    assert args[10:14] == ["-map", "[vout]", "-map", "1:a"]


@needs_ffmpeg
def test_timelapse_logo_mux_ends_with_the_video_and_shows_the_logo(timelapse, tmp_path, monkeypatch):
    monkeypatch.setattr(ticker, "_cache_dir", lambda: tmp_path)
    master, audio, final = tmp_path / "master.mp4", tmp_path / "a.m4a", tmp_path / "final.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0x1e5a28:s=1280x720:r=30:d=2",
                    "-pix_fmt", "yuv420p", str(master)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=d=3", str(audio)], check=True)
    cfg = ExportConfig()
    inset = ticker.compute_layout(cfg, 1280).bug_inset

    args = timelapse.final_mux_args(master, audio, final, 23, ticker.bug_png(cfg, 1280), inset)
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True, timeout=120)

    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(final)],
                           capture_output=True, text=True, check=True)
    assert float(probe.stdout) == pytest.approx(2.0, abs=0.15)
    corner = (1280 - 220, 0, 1280, 90)
    gold = lambda r, g, b: r > 190 and 140 < g < 220 and b < 100
    assert _count(_frame(final, 1.0, tmp_path / "f.png"), corner, gold) > 20
