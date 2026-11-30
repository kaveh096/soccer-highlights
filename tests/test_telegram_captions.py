"""telegram-post sends no message text by default: the caption is burned into
the video by the ticker. --captions restores it, e.g. after --no-ticker."""
from __future__ import annotations

import csv
from pathlib import Path

import pytest

from soccer_highlights import cli, telegram
from soccer_highlights.config import Config, TelegramConfig

_CAPTION = "گل زیبا"


def _posted_captions(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, rows: dict[str, str], **kwargs: bool) -> list[str]:
    sheet = tmp_path / "review_sheet.csv"
    with open(sheet, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["clip_file", "start_seconds", "gemini_caption"])
        for start, (clip_file, caption) in enumerate(rows.items()):
            writer.writerow([clip_file, start, caption])
            (tmp_path / clip_file).write_bytes(b"x")

    sent: list[str] = []

    def fake_send_video(video_path: Path, caption: str, cfg: TelegramConfig, silent: bool = False) -> dict:
        sent.append(caption)
        return {"result": {"message_id": len(sent)}}

    monkeypatch.setattr(telegram, "get_me", lambda cfg: {"username": "bot"})
    monkeypatch.setattr(telegram, "send_video", fake_send_video)
    cli.cmd_telegram_post(Config(), str(sheet), str(tmp_path), list(rows), dry_run=False, **kwargs)
    return sent


def test_post_sends_no_caption_by_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert _posted_captions(monkeypatch, tmp_path, {"a.mp4": _CAPTION, "b.mp4": ""}) == ["", ""]


def test_post_captions_flag_sends_sheet_caption_or_clip_name(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sent = _posted_captions(monkeypatch, tmp_path, {"a.mp4": _CAPTION, "b.mp4": ""}, captions=True)
    assert sent == [_CAPTION, "b.mp4"]


def test_send_video_omits_empty_caption(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = TelegramConfig()
    monkeypatch.setenv(cfg.chat_id_env, "-100123")
    sent: list[dict[str, str]] = []
    monkeypatch.setattr(telegram, "_post", lambda method, cfg, fields, ff, fp: sent.append(fields) or {})
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"x")
    telegram.send_video(clip, "", cfg)
    assert "caption" not in sent[0]


@pytest.mark.parametrize(("flags", "expected"), [([], False), (["--captions"], True)])
def test_main_passes_captions_flag(monkeypatch: pytest.MonkeyPatch, flags: list[str], expected: bool) -> None:
    seen: list[bool] = []
    monkeypatch.setattr(cli, "cmd_telegram_post", lambda *args, captions=False: seen.append(captions))
    argv = ["cli", "telegram-post", "--review-sheet", "s.csv", "--clips-dir", "d", "--clips", "a.mp4", *flags]
    monkeypatch.setattr("sys.argv", argv)
    cli.main()
    assert seen == [expected]
