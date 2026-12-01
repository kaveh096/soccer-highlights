"""A failed read from the memory card must fail the export, not shorten it
(2026-11-30: one demux error left a clip "DONE" with its last 3.7s frozen and
silent), and a long render must keep the laptop awake."""

import contextlib
import csv
import ctypes
import importlib.util
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pytest

from soccer_highlights import cli, power, render
from soccer_highlights.config import Config, ExportConfig, ReviewConfig
from soccer_highlights.discovery import Chunk
from soccer_highlights.picks import SlowMo
from soccer_highlights.render import ScoreOverlay
from soccer_highlights.timeline import ChunkSlice, Interval

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
SCRIPTS = Path(__file__).resolve().parents[1] / ".claude" / "skills" / "kaveh_soccer_highlights" / "scripts"


def _chunk(duration: float = 5000.0) -> Chunk:
    return Chunk(
        sequence=1, start_time=datetime(2026, 11, 29, 9, 0, 0), mp4_path=Path("DJI_1.MP4"), lrf_path=None,
        duration_seconds=duration, global_start_seconds=0.0,
    )


def _write_sheet(path: Path) -> None:
    row = {
        "clip_file": "r01_s5_900a_c001.mp4", "start_seconds": "100", "end_seconds": "130", "action_region": "",
        "mark_category": "", "score_white": "", "score_black": "", "score_flip_seconds": "", "score_flip_team": "",
        "slomo_center_s": "",
    }
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def _read_error() -> subprocess.CalledProcessError:
    return subprocess.CalledProcessError(183, ["ffmpeg"])


@pytest.fixture(autouse=True)
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """No test waits for a real card reader."""
    seen: list[float] = []
    monkeypatch.setattr(render.time, "sleep", seen.append)
    return seen


@pytest.fixture
def awake(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Records when the keep-awake request is held, instead of making it."""
    log: list[str] = []

    @contextlib.contextmanager
    def fake_keep_awake():
        log.append("awake")
        try:
            yield
        finally:
            log.append("released")

    monkeypatch.setattr(power, "keep_awake", fake_keep_awake)
    return log


# --- ffmpeg must treat a read error as an error ---------------------------------


@pytest.fixture(scope="module")
def sources(tmp_path_factory) -> dict[str, Path]:
    """A 10s clip, and the same file cut off partway: reading past the cut is a
    demux error, as a card read failure is."""
    folder = tmp_path_factory.mktemp("sources")
    whole, damaged = folder / "whole.mp4", folder / "damaged.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30",
         "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-t", "10", "-c:v", "libx264", "-g", "30",
         "-c:a", "aac", "-movflags", "+faststart", str(whole)],
        check=True,
    )
    data = whole.read_bytes()
    damaged.write_bytes(data[: len(data) * 6 // 10])
    return {"whole": whole, "damaged": damaged}


def _export_cfg(**kw) -> ExportConfig:
    return ExportConfig(max_width=320, preset="ultrafast", crf=30, burn_in_time=False, **kw)


@needs_ffmpeg
@pytest.mark.parametrize("extra", [{}, {"score": ScoreOverlay(0, 0)}, {"slomo_speed": 0.5}])
def test_export_encode_fails_on_a_damaged_source(sources, tmp_path, extra):
    with pytest.raises(subprocess.CalledProcessError):
        render._encode_piece(sources["damaged"], 1.0, 8.0, tmp_path / "o.mp4", _export_cfg(), **extra)


@needs_ffmpeg
@pytest.mark.parametrize("extra", [{}, {"score": ScoreOverlay(0, 0)}, {"slomo_speed": 0.5}])
def test_export_encode_still_succeeds_on_a_healthy_source(sources, tmp_path, extra):
    render._encode_piece(sources["whole"], 1.0, 8.0, tmp_path / "o.mp4", _export_cfg(), **extra)

    assert render.is_playable(tmp_path / "o.mp4")


@needs_ffmpeg
def test_read_errors_can_be_tolerated_by_config(sources, tmp_path):
    """The way out if a frame on the card is permanently damaged."""
    cfg = _export_cfg(fail_on_read_error=False)

    render._encode_piece(sources["damaged"], 1.0, 8.0, tmp_path / "o.mp4", cfg)

    assert render.is_playable(tmp_path / "o.mp4")


def test_review_clips_stay_lenient(monkeypatch):
    calls: list[list[str]] = []
    monkeypatch.setattr(render, "_run_ffmpeg", lambda args, timeout=None: calls.append(list(args)))

    render._encode_piece(Path("src.mp4"), 0.0, 1.0, Path("o.mp4"), ReviewConfig())
    render._encode_piece(Path("src.mp4"), 0.0, 1.0, Path("o.mp4"), ExportConfig(burn_in_time=False))

    assert ["-xerror" in args for args in calls] == [False, True]


# --- retries ---------------------------------------------------------------------


def _flaky(failures: int, error=_read_error):
    """An encode that writes a partial file and raises `failures` times, then
    writes a good one."""
    targets: list[Path] = []

    def encode(target: Path) -> None:
        targets.append(target)
        if len(targets) <= failures:
            target.write_bytes(b"cut short")
            raise error()
        target.write_bytes(b"good")

    return encode, targets


@pytest.mark.parametrize("error", [_read_error, lambda: subprocess.TimeoutExpired(["ffmpeg"], 900.0)])
def test_retry_publishes_only_the_successful_attempt(tmp_path, waits, error):
    out = tmp_path / "clip.mp4"
    encode, targets = _flaky(2, error)

    render.encode_with_retries(out, encode)

    assert out.read_bytes() == b"good"
    assert len(targets) == 3 and out not in targets
    assert all(target.suffix == ".mp4" and target.parent == tmp_path for target in targets)
    assert list(tmp_path.iterdir()) == [out]
    assert len(waits) == 2 and min(waits) >= 10


def test_retry_gives_up_after_three_attempts_and_leaves_nothing(tmp_path, capsys):
    encode, targets = _flaky(99)

    with pytest.raises(render.EncodeError, match="clip.mp4"):
        render.encode_with_retries(tmp_path / "clip.mp4", encode)

    assert len(targets) == 3
    assert list(tmp_path.iterdir()) == []
    assert "3/3" in capsys.readouterr().out


def test_a_programming_error_is_not_retried(tmp_path):
    attempts: list[Path] = []

    def encode(target: Path) -> None:
        attempts.append(target)
        raise KeyError("bug")

    with pytest.raises(KeyError):
        render.encode_with_retries(tmp_path / "clip.mp4", encode)

    assert len(attempts) == 1


def test_export_clip_retries_whichever_piece_failed(monkeypatch, tmp_path):
    attempts: list[str] = []

    def fake_encode(source, start, duration, out, *args, **kwargs):
        attempts.append(Path(out).name)
        if len(attempts) in (1, 3):  # first try of the live piece, and of the replay
            raise _read_error()
        Path(out).write_bytes(b"good")

    joined: list[list[str]] = []
    monkeypatch.setattr(render, "_encode_piece", fake_encode)
    monkeypatch.setattr(render, "concat_clips", lambda parts, out, force_reencode=False: joined.append([p.name for p in parts]))
    chunks = [_chunk()]
    replay = render.build_replay(Interval(100.0, 110.0), SlowMo(4.0, 6.0, 0.5), chunks)

    render.render_export_clip([ChunkSlice(chunks[0], 100.0, 110.0)], tmp_path / "c.mp4", tmp_path, ExportConfig(), replay=replay)

    assert len(attempts) == 4
    assert joined == [["c_part0.mp4", "c_replay0.mp4"]]


def test_export_picks_stops_with_a_message_and_no_clip(monkeypatch, tmp_path, awake):
    def failing(source, start, duration, out, *args, **kwargs):
        raise _read_error()

    monkeypatch.setattr(cli, "discover_chunks", lambda source_dir: [_chunk()])
    monkeypatch.setattr(render, "_encode_piece", failing)
    _write_sheet(tmp_path / "sheet.csv")

    with pytest.raises(SystemExit, match="rerun"):
        cli.cmd_export_picks(Config(), str(tmp_path / "sheet.csv"), "r01", str(tmp_path / "out"), None)

    assert list((tmp_path / "out").iterdir()) == []
    assert awake == ["awake", "released"]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_read_error_test", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def run_seg(monkeypatch, tmp_path, awake):
    module = _load_script("seg_render")
    failures = {"left": 0}

    def fake_encode(source, start, duration, out, *args, **kwargs):
        awake.append("encode")
        Path(out).write_bytes(b"x")
        if failures["left"]:
            failures["left"] -= 1
            raise _read_error()

    monkeypatch.setattr(module, "load_config", Config)
    monkeypatch.setattr(module, "discover_chunks", lambda source_dir: [_chunk()])
    monkeypatch.setattr(render, "_encode_piece", fake_encode)
    monkeypatch.setattr(render, "is_playable", lambda p: Path(p).exists() and Path(p).stat().st_size > 0)
    monkeypatch.setattr(render, "concat_clips", lambda parts, out, force_reencode=False: Path(out).write_bytes(b"x"))
    _write_sheet(tmp_path / "sheet.csv")
    monkeypatch.setattr(sys, "argv", [
        "seg_render.py", "--source-dir", "unused", "--review-sheet", str(tmp_path / "sheet.csv"),
        "--pick", "r01", "--crf", "24", "--out-dir", str(tmp_path / "out"), "--max-segments", "99",
    ])

    def run(fail_first: int) -> None:
        failures["left"] = fail_first
        module.main()

    yield run
    sys.modules.pop(module.__name__, None)


def test_seg_render_retries_a_failed_segment_while_awake(run_seg, tmp_path, awake, capsys):
    run_seg(fail_first=1)

    assert awake == ["awake", "encode", "encode", "encode", "encode", "released"]  # 3 segments, 1 retry
    assert "DONE r01" in capsys.readouterr().out


def test_seg_render_never_reports_done_for_a_segment_that_keeps_failing(run_seg, tmp_path, awake, capsys):
    with pytest.raises(SystemExit, match="rerun"):
        run_seg(fail_first=99)

    assert "DONE" not in capsys.readouterr().out
    assert list((tmp_path / "out").rglob("*.mp4")) == []  # nothing a rerun would trust
    assert awake[-1] == "released"


def test_timelapse_retries_a_failed_chunk_and_reads_strictly(monkeypatch, tmp_path, awake):
    module = _load_script("timelapse_render")
    calls: list[list[str]] = []

    def fake_ffmpeg(args: list[str]) -> None:
        calls.append(list(args))
        Path(args[-1]).write_bytes(b"x")
        if len(calls) == 1:
            raise _read_error()

    monkeypatch.setattr(module, "load_config", Config)
    monkeypatch.setattr(module, "discover_chunks", lambda source_dir: [_chunk(600.0)])
    monkeypatch.setattr(module, "_load_score_events", lambda *a: [])
    monkeypatch.setattr(module, "_run_ffmpeg", fake_ffmpeg)
    monkeypatch.setattr(render, "is_playable", lambda p: Path(p).exists() and Path(p).stat().st_size > 0)
    monkeypatch.setattr("soccer_highlights.clipping.concat_clips", lambda parts, out, force_reencode=False: Path(out).write_bytes(b"x"))
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, "40.0", ""))
    monkeypatch.setattr(sys, "argv", [
        "timelapse_render.py", "--source-dir", "unused", "--tally-csv", "white_goal=unused.csv",
        "--out-dir", str(tmp_path), "--no-ticker",
    ])

    module.main()
    sys.modules.pop(module.__name__, None)

    chunk_try, chunk_retry, audio, mux = calls
    assert Path(chunk_retry[-1]).name == "piece_001.partial.mp4"
    assert "-xerror" in chunk_retry and "-xerror" in audio  # both read the camera's files
    assert "-xerror" not in mux  # local files only
    assert (tmp_path / "piece_001.mp4").exists() and (tmp_path / "audio_snippet.m4a").exists()
    assert awake == ["awake", "released"]


# --- staying awake ----------------------------------------------------------------


def test_keep_awake_holds_the_request_and_releases_it_even_on_failure():
    states: list[int] = []

    with pytest.raises(RuntimeError):
        with power.keep_awake(states.append):
            assert states == [0x80000003]  # continuous + system + display
            raise RuntimeError("render failed")

    assert states == [0x80000003, 0x80000000]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows power API")
def test_keep_awake_really_sets_and_clears_the_windows_request():
    set_state = ctypes.windll.kernel32.SetThreadExecutionState
    set_state.restype = ctypes.c_uint32

    with power.keep_awake():
        held = set_state(0x80000003)  # returns the state before this call
    after = set_state(0x80000000)

    assert held & 0x3 == 0x3
    assert after & 0x3 == 0


def test_export_commands_stay_awake_while_rendering(monkeypatch, tmp_path, awake):
    monkeypatch.setattr(cli, "discover_chunks", lambda source_dir: [_chunk()])
    monkeypatch.setattr(cli, "_run_detection", lambda cfg, chunks: ([Interval(100.0, 110.0)], []))
    monkeypatch.setattr(render, "render_export_clip", lambda *a, **k: awake.append("render"))
    _write_sheet(tmp_path / "sheet.csv")

    cli.cmd_export_picks(Config(), str(tmp_path / "sheet.csv"), "r01", str(tmp_path / "picks"), None)
    cli.cmd_export(Config(), str(tmp_path / "all"))

    assert awake == ["awake", "render", "released"] * 2
