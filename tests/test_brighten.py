"""The opt-in `bright` pick option: lifts the dark pitch of cloudy-day footage
in the export encode, plus the darkness check that says which picks need it."""

import csv
import importlib.util
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from soccer_highlights import cli, exposure, picks, render, ticker
from soccer_highlights.config import Config, ExportConfig
from soccer_highlights.discovery import Chunk
from soccer_highlights.picks import SlowMo
from soccer_highlights.render import AudioParams, ScoreOverlay, TickerPiece
from soccer_highlights.timeline import ChunkSlice, Interval

LIFT = "curves=all="
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")


def _chunk(path: Path = Path("DJI_1.MP4"), duration: float = 5000.0, lrf: Path | None = None) -> Chunk:
    return Chunk(
        sequence=1, start_time=datetime(2026, 11, 29, 9, 0, 0), mp4_path=path, lrf_path=lrf,
        duration_seconds=duration, global_start_seconds=0.0,
    )


def _row(name: str = "r01_s5_900a_c001.mp4", start: str = "100", end: str = "130") -> dict[str, str]:
    return {
        "clip_file": name, "start_seconds": start, "end_seconds": end, "action_region": "", "mark_category": "",
        "score_white": "", "score_black": "", "score_flip_seconds": "", "score_flip_team": "", "slomo_center_s": "",
    }


def _write_sheet(path: Path, rows: list[dict[str, str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# --- pick grammar -------------------------------------------------------------


def test_bright_token_is_off_by_default_and_on_when_asked():
    plain, bright = picks.load_picks("r01\nr02 slomo=1-3, BRIGHT", [_row(), _row("r02_s5_901a_c002.mp4")])

    assert (plain.bright, bright.bright) == (False, True)
    assert "bright" not in plain.describe()
    assert bright.describe().endswith(" bright")


@pytest.mark.parametrize("line, message", [("r01 bright bright", "bright given twice"), ("bright", "start with a rank")])
def test_bad_bright_lines_are_rejected(line, message):
    with pytest.raises(picks.PickError, match=message):
        picks.parse_picks(line)


# --- the encode ---------------------------------------------------------------


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    recorded: list[list[str]] = []
    monkeypatch.setattr(render, "_run_ffmpeg", lambda args, timeout=None: recorded.append(list(args)))
    monkeypatch.setattr(render, "probe_audio", lambda path: AudioParams(48000, "stereo"))
    monkeypatch.setattr(ticker, "compute_layout", lambda cfg, width: ticker.TickerLayout(
        2560, 28, 2504, 98, 152, 431, 58, 2013, 88, 124, 325.0, 150, 28, 125))
    monkeypatch.setattr(ticker, "plate_png", lambda cfg, width, team: Path("plate.png"))
    monkeypatch.setattr(ticker, "bug_png", lambda cfg, width: Path("bug.png"))
    monkeypatch.setattr(ticker, "caption_png", lambda cfg, width, text: ticker.CaptionStrip(Path("c.png"), 900))
    return recorded


def _graph(args: list[str]) -> str:
    return args[args.index("-filter_complex" if "-filter_complex" in args else "-vf") + 1]


def _encode(calls, **kw) -> str:
    render._encode_piece(Path("src.mp4"), 12.5, 5.0, Path("o.mp4"), ExportConfig(), 1700000000.0, **kw)
    return _graph(calls[-1])


@pytest.mark.parametrize("speed", [None, 0.25])
@pytest.mark.parametrize("extra", [
    {}, {"score": ScoreOverlay(0, 0)}, {"ticker": TickerPiece("گل")},
    {"score": ScoreOverlay(0, 0), "ticker": TickerPiece("گل")},
])
def test_bright_lifts_the_footage_before_any_overlay(calls, extra, speed):
    plain = _encode(calls, slomo_speed=speed, **extra)
    graph = _encode(calls, slomo_speed=speed, brighten=True, **extra)

    assert LIFT not in plain
    assert graph.count(LIFT) == 1
    assert graph.index("scale=") < graph.index("format=gbrp10le") < graph.index(LIFT) < graph.index("format=yuv420p")
    for later in ("overlay=", "drawtext=", "setpts="):
        if later in graph:
            assert graph.index("format=yuv420p") < graph.index(later)


def test_live_bright_runs_after_the_frame_rate_drop(calls):
    graph = _encode(calls, brighten=True)

    assert graph.index("fps=30.0") < graph.index("format=gbrp10le")  # no work on dropped frames


def test_bright_uses_the_configured_curve_and_saturation(calls):
    cfg = ExportConfig()
    cfg.brighten.curve = "0/0 0.5/0.7 1/1"
    cfg.brighten.vibrance = 0.4

    render._encode_piece(Path("src.mp4"), 0.0, 1.0, Path("o.mp4"), cfg, brighten=True)

    assert "curves=all='0/0 0.5/0.7 1/1',vibrance=intensity=0.4" in _graph(calls[-1])


@pytest.fixture
def pieces(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    seen: list[bool] = []
    monkeypatch.setattr(
        render, "_encode_piece",
        lambda source, start, duration, out, *a, brighten=False, **k: (seen.append(brighten), out.write_bytes(b"x")),
    )
    monkeypatch.setattr(render, "concat_clips", lambda *a, **k: None)
    return seen


def test_export_clip_brightens_live_and_replay_pieces(pieces, tmp_path):
    chunks = [_chunk()]
    replay = render.build_replay(Interval(100.0, 110.0), SlowMo(4.0, 6.0, 0.25), chunks)
    slices = [ChunkSlice(chunks[0], 100.0, 110.0)]

    render.render_export_clip(slices, tmp_path / "c.mp4", tmp_path, ExportConfig(), replay=replay, brighten=True)
    render.render_export_clip(slices, tmp_path / "c.mp4", tmp_path, ExportConfig(), brighten=True)
    render.render_export_clip(slices, tmp_path / "c.mp4", tmp_path, ExportConfig())

    assert pieces == [True, True, True, False]


@needs_ffmpeg
@pytest.mark.parametrize("speed", [None, 0.5])
def test_real_encode_brightens_a_dark_10_bit_pitch(tmp_path, monkeypatch, speed):
    monkeypatch.setattr(ticker, "_cache_dir", lambda: tmp_path)
    source = tmp_path / "source.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=0x14301a:s=1280x720:r=30:d=2",
         "-f", "lavfi", "-i", "sine=d=2", "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p10le", str(source)],
        check=True,
    )
    cfg = ExportConfig(max_width=1280, preset="ultrafast", crf=18)
    levels = []
    for brighten in (False, True):
        out = tmp_path / f"out_{brighten}.mp4"
        render._encode_piece(
            source, 0.0, 1.0, out, cfg, 1700000000.0, ScoreOverlay(0, 0), slomo_speed=speed,
            ticker=TickerPiece("گل"), brighten=brighten,
        )
        # The middle of the frame: footage only, no overlay.
        levels.append(exposure.frame_luma(out, 0.3, None).mean())

    assert levels[1] > levels[0] * 1.25


# --- command line and segmented export ----------------------------------------


@pytest.mark.parametrize("pick, expected", [("r01", {}), ("r01 bright", {"brighten": True})])
def test_export_picks_passes_brighten_only_for_bright_picks(monkeypatch, tmp_path, pick, expected):
    seen: list[dict] = []
    monkeypatch.setattr(cli, "discover_chunks", lambda source_dir: [_chunk()])
    monkeypatch.setattr(render, "render_export_clip", lambda *a, **k: seen.append(k))
    _write_sheet(tmp_path / "sheet.csv", [_row()])

    cli.cmd_export_picks(Config(), str(tmp_path / "sheet.csv"), pick, str(tmp_path / "out"), None)

    assert seen == [expected]


@pytest.fixture
def run_seg(monkeypatch, tmp_path):
    path = Path(__file__).resolve().parents[1] / ".claude" / "skills" / "kaveh_soccer_highlights" / "scripts" / "seg_render.py"
    spec = importlib.util.spec_from_file_location("seg_render_brighten_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    encoded: list[bool] = []

    def fake_encode(source, start, duration, out, *args, brighten=False, **kwargs):
        encoded.append(brighten)
        Path(out).write_bytes(b"x")

    monkeypatch.setattr(module, "load_config", Config)
    monkeypatch.setattr(module, "discover_chunks", lambda source_dir: [_chunk()])
    monkeypatch.setattr(render, "_encode_piece", fake_encode)
    monkeypatch.setattr(render, "is_playable", lambda p: Path(p).exists() and Path(p).stat().st_size > 0)
    monkeypatch.setattr(render, "concat_clips", lambda parts, out, force_reencode=False: Path(out).write_bytes(b"x"))
    _write_sheet(tmp_path / "sheet.csv", [_row()])

    def run(pick: str, max_segments: int = 99) -> list[bool]:
        monkeypatch.setattr(sys, "argv", [
            "seg_render.py", "--source-dir", "unused", "--review-sheet", str(tmp_path / "sheet.csv"),
            "--pick", pick, "--crf", "24", "--out-dir", str(tmp_path / "out"), "--max-segments", str(max_segments),
        ])
        module.main()
        return encoded

    yield run
    sys.modules.pop(spec.name, None)


def _plan(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "out" / ".segs_r01_s5_900a_c001" / "plan.json").read_text(encoding="utf-8"))


def test_seg_render_brightens_every_segment_of_a_bright_pick(run_seg):
    assert run_seg("r01 slomo=20-26@0.5 bright") == [True, True, True, True]


def test_seg_render_adding_bright_discards_the_dim_segments(run_seg, tmp_path):
    run_seg("r01", max_segments=1)
    assert "brighten" not in _plan(tmp_path)

    encoded = run_seg("r01 bright", max_segments=1)

    assert encoded == [False, True]
    assert _plan(tmp_path)["brighten"] == [Config().export.brighten.curve, Config().export.brighten.vibrance]


# --- the darkness check -------------------------------------------------------


def _split_frame(lit_share: float, lit: int, shadow: int) -> np.ndarray:
    """A 180x320 frame whose bottom rows are `shadow` and the rest `lit`."""
    frame = np.full((180, 320), lit, np.uint8)
    frame[int(180 * lit_share) :] = shadow
    return frame


def test_a_sunlit_scene_with_a_big_shadow_is_not_dark():
    frame = _split_frame(0.6, lit=130, shadow=20)  # 40% of the crop in tree shadow

    assert exposure.crop_level([frame], 60.0) > 100
    assert exposure.shadow_fraction([frame]) == pytest.approx(0.4)


def test_a_uniformly_dim_scene_is_dark():
    frame = np.full((180, 320), 45, np.uint8)

    assert exposure.crop_level([frame], 60.0) == 45.0
    assert exposure.crop_level([frame], 60.0) < Config().export.brighten.dark_below_luma


def test_bright_sky_over_a_dim_pitch_is_still_dark():
    frame = _split_frame(0.3, lit=200, shadow=40)  # 30% sky, 70% dim ground

    assert exposure.crop_level([frame], 60.0) < Config().export.brighten.dark_below_luma


def test_crop_level_pools_every_frame():
    dim, lit = np.full((180, 320), 30, np.uint8), np.full((180, 320), 130, np.uint8)

    assert exposure.crop_level([dim, lit, lit], 60.0) == 130.0
    assert exposure.shadow_fraction([dim, lit]) == 0.5


@pytest.fixture
def levels(monkeypatch):
    """Fake footage: pitch brightness by session second."""
    asked: list[tuple[Path, float, object]] = []

    def fake(path, seconds, crop):
        asked.append((path, seconds, crop))
        return np.full((180, 320), 40 if seconds < 200 else 70, np.uint8)

    monkeypatch.setattr(exposure, "frame_luma", fake)
    return asked


def test_check_flags_dark_picks_using_the_proxy_and_the_export_crop(levels):
    rows = [_row(), _row("r02_s5_903a_c002.mp4", "300", "320")]
    resolved = picks.load_picks("r01 crop=far\nr02", rows)
    cfg = Config()
    cfg.crop.boxes = {"far": [0.10, 0.40, 0.26, 0.26]}

    reports = exposure.check_picks(resolved, [_chunk(lrf=Path("DJI_1.LRF"))], cfg)

    assert [(r.pick.clip_file[:3], r.luma, r.dark) for r in reports] == [("r01", 40.0, True), ("r02", 70.0, False)]
    path, seconds, crop = levels[0]
    assert path == Path("DJI_1.LRF")
    assert 100.0 < seconds < 130.0
    assert crop == picks.rect_for_region("far", cfg.crop)
    assert len(levels) == 10  # five frames per pick


def test_check_samples_the_trimmed_window(levels):
    resolved = picks.load_picks("r01 trim=20-28", [_row()])

    exposure.check_picks(resolved, [_chunk()], Config())

    assert [round(seconds) for _, seconds, _ in levels] == [121, 122, 124, 126, 127]


def test_exposure_check_command_lists_levels_and_the_picks_to_use(levels, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "discover_chunks", lambda source_dir: [_chunk()])
    _write_sheet(tmp_path / "sheet.csv", [_row(), _row("r02_s5_903a_c002.mp4", "300", "320")])
    monkeypatch.setattr(sys, "argv", [
        "soccer-highlights", "exposure-check", "--review-sheet", str(tmp_path / "sheet.csv"),
        "--picks", "r01 slomo=1-3; r02 crop=wide",
    ])

    cli.main()

    out = capsys.readouterr().out
    assert "DARK" in out.split("r01_s5_900a_c001.mp4")[1].splitlines()[0]
    assert "DARK" not in out.split("r02_s5_903a_c002.mp4")[1].splitlines()[0]
    assert "r01 slomo=1-3 bright\nr02 crop=wide\n" in out
    assert "1 of 2" in out


def test_exposure_check_keeps_an_existing_bright_token_single(levels, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "discover_chunks", lambda source_dir: [_chunk()])
    _write_sheet(tmp_path / "sheet.csv", [_row()])

    cli.cmd_exposure_check(Config(), str(tmp_path / "sheet.csv"), "r01 bright  # goal")

    assert "r01 bright\n" in capsys.readouterr().out


def test_exposure_check_reports_an_unreadable_source_without_a_traceback(monkeypatch, tmp_path):
    def unreadable(path, seconds, crop):
        raise subprocess.CalledProcessError(1, "ffmpeg")

    monkeypatch.setattr(exposure, "frame_luma", unreadable)
    monkeypatch.setattr(cli, "discover_chunks", lambda source_dir: [_chunk()])
    _write_sheet(tmp_path / "sheet.csv", [_row()])

    with pytest.raises(SystemExit, match="Exposure check failed.*\n.*ffmpeg"):
        cli.cmd_exposure_check(Config(), str(tmp_path / "sheet.csv"), "r01")


@needs_ffmpeg
def test_frame_luma_reads_a_cropped_frame_from_a_video(tmp_path):
    video = tmp_path / "v.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=640x360:r=30:d=1",
         "-vf", "drawbox=x=320:y=0:w=320:h=360:color=white:t=fill", "-pix_fmt", "yuv420p", str(video)],
        check=True,
    )

    left = exposure.frame_luma(video, 0.5, (0.0, 0.0, 0.5, 1.0))
    right = exposure.frame_luma(video, 0.5, (0.5, 0.0, 0.5, 1.0))

    assert left.shape == right.shape == (180, 320)
    assert left.mean() < 30 and right.mean() > 200
