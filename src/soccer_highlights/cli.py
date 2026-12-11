"""CLI entry point.

Subcommands:
  detect        - run audio peak detection only; writes events.json + a
                  debug plot for visually tuning thresholds.
  render        - run detection, then slice (or concat) the actual
                  highlight clips from the full-resolution source files.
  batch-review  - run every named strategy from config/strategies.yaml,
                  rendering small resized/downsampled review clips (from
                  the .LRF proxy) per strategy, plus a whole-game skim and
                  negative-space clips, for fast true/false-positive review.
  review-sheet  - (re)generate a fillable review_sheet.csv per strategy
                  (+ negatives) from an existing batch-review output.
                  With --prior-root, also fills a guess/guess_basis column
                  per clip from time-overlap with a previous round's labels.
  score         - read back filled-in review_sheet.csv files and print
                  precision/recall/F1 per strategy.
  export        - detect, then re-encode (not stream-copy) each highlight
                  from the full-res source at export.* settings -- a
                  compressed, widely-compatible copy for sharing (unlike
                  render's lossless-but-huge stream-copy clips).
  export-picks  - re-encode a user-specified subset of an existing
                  review_sheet.csv's rows (by clip_file) at export.*
                  settings -- for exporting just the final hand-picked
                  top clips, not every detected candidate (see export
                  above for that). Reads start/end seconds straight from
                  the sheet, no re-detection.
  exposure-check - before export: measure how bright the pitch is in each
                  pick and print the pick lines with `bright` added to the
                  dark ones (advisory; changes nothing).
  telegram-post - post a user-specified subset of already-exported clips
                  (by clip_file) to a Telegram group via sendVideo, with
                  no message text (the ticker burns the caption into the
                  video; --captions attaches gemini_caption). --dry-run
                  validates without posting. Tracks sent clips in a state
                  file next to the clips so a rerun doesn't double-post.
  telegram-message - post a one-off plain-text announcement to the same
                  group (no video), via sendMessage. Prefer --text-file
                  over --text for non-ASCII/Farsi text.
  golden-score  - score the current strategy/config against a pre-built
                  golden event set (golden.py), audio-only, no rendering
                  or human review needed. For re-checking tuning changes
                  once a golden set exists (see testdata/README.md).
                  With --vision, also runs the Phase 2 vision refinement
                  pass (vision.py) and prints its score alongside the
                  audio-only one.
  vision-highlights - detect, classify+caption each candidate with
                  peak-anchored frames, and render only the survivors as
                  clips named "{seconds} - caption.mp4". Fast
                  review-quality renders by default; --full-quality for
                  the real export.* (4K) delivery encode once you trust
                  the surviving timestamps. Pruned candidates get a clip
                  in a pruned/ subfolder for audit, not deleted outright.
                  NOTE (2026-07-25 real-footage test): this only
                  marginally beats audio alone on this recording (F1
                  0.377->0.409, one more missed event) -- see README's
                  Vision AI section before assuming it's a clear win.
                  Gemini video scored better in the same test (F1 0.432,
                  see vision-compare below) but isn't wired into this
                  command yet -- still Claude-only.
  vision-compare - classify every candidate interval via --provider
                  {claude,gemini}'s classify_confirm, caching verdicts
                  incrementally (resumable), then sweep
                  drop_confidence_threshold offline against the golden
                  set. Pure measurement, no rendering -- for comparing
                  providers/prompts/frame-density settings on the exact
                  same candidate set. See README's Vision AI section.
  label-audit   - audits the existing human-labeled Round 2 dataset
                  (output/review/*) instead of tuning detection further:
                  Gemini scores/describes every already-labeled clip (no
                  verdict shown to it, reading the same clip file the
                  human labeled -- no separate render), Claude judges
                  whether that agrees with the original human verdict/
                  notes. Copies flagged (disagreeing) rows' clips to
                  flagged_clips/ for human review, and writes a CSV with
                  every row -- original label, Gemini description, judge
                  verdict, and two blank columns for you to fill in a
                  revised label/notes. See label_audit.py and README's
                  Vision AI section.
  pre-label     - for a BRAND-NEW, not-yet-labeled recording: detect
                  candidates, render clips at the shared review spec
                  (cfg.review), generate a Gemini description for each
                  from that same file (no judge step -- there's no prior
                  human label yet), and write a fillable review_sheet.csv
                  (+events.json) in the same batch-review-compatible
                  shape, plus a bonus gemini_description column, for a
                  first labeling pass. Since 2026-10-18: Gemini scores CLEAN
                  clips (rendered in a local work dir), then each review clip
                  is re-encoded with its action_region crop-box outline and
                  slow-mo dot burned in; --camera-position center and
                  --no-sync-clap cover a midfield camera / no kickoff clap.
  ingest-marks  - report-only v1 (2026-08-31) of the live-tagging ingest
                  (see marks.py): parse a wall-clock marks CSV
                  (timestamp/category/sequence -- white_goal/black_goal/
                  moment, undo resolved by dropping the row it cancels),
                  map each mark onto the global recording timeline via
                  discovery.wallclock_to_global, and classify it as
                  snapped-to-an-existing-audio-peak, fixed-window fallback
                  (no nearby peak -- the actual recall gain), or landed in
                  an unrecorded gap between chunks. Runs audio detection to
                  get peaks to snap against, but does NOT render any clips
                  or write events.json yet -- this only proves the mapping
                  is correct against real data before it feeds pre-label's
                  candidate set. Also prints the watch's white/black tally
                  for the free score-checksum sanity check.
  infer-camera  - report-only: sample frames from each chunk's .LRF, vote on
                  the shirt colour (white vs not-white) of whoever stands
                  nearest the goal the camera sits behind, and print which
                  team that is per chunk/half plus the suggested
                  --near-cam-team-first-half value. Writes a contact sheet
                  to eyeball before trusting it (see camera_position.py).
"""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from soccer_highlights import (
    camera_position,
    clipping,
    exposure,
    label_audit,
    marks,
    power,
    render,
    review_overlay,
    telegram,
    ticker as ticker_art,
    vision,
    vision_eval,
    vision_gemini,
)
from soccer_highlights.audio import extract_audio_samples
from soccer_highlights.config import Config, load_config, load_strategy_configs
from soccer_highlights.crop import candidate_region
from soccer_highlights.detection import analyze
from soccer_highlights.discovery import Chunk, detect_halftime_seconds, discover_chunks
from soccer_highlights.golden import GoldenScore, load_golden_events, score_intervals_against_golden
from soccer_highlights.metadata import ChunkTrace, plot_debug, write_events_json
from soccer_highlights.scoring import format_score_report, generate_all_review_sheets, generate_review_sheet, score_all
from soccer_highlights.timeline import (
    GlobalPeak,
    Interval,
    invert_intervals,
    map_interval_to_chunks,
    merge_intervals,
    peaks_to_raw_intervals,
)
from soccer_highlights.tuning import detect_intervals


def _audio_source_path(chunk: Chunk, cfg: Config) -> Path:
    if cfg.input.use_lrf_for_detection and chunk.lrf_path is not None:
        return chunk.lrf_path
    return chunk.mp4_path


def _run_detection(cfg: Config, chunks: list[Chunk]) -> tuple[list[Interval], list[ChunkTrace]]:
    all_peaks: list[GlobalPeak] = []
    traces: list[ChunkTrace] = []

    for chunk in chunks:
        source_path = _audio_source_path(chunk, cfg)
        print(f"Analyzing chunk #{chunk.sequence}: {source_path.name}")
        samples = extract_audio_samples(source_path, cfg.audio.sample_rate, cfg.audio.mono)
        trace = analyze(samples, cfg.audio.sample_rate, cfg.detection.strategy, cfg.detection)
        print(f"  -> {len(trace.events)} raw peak(s) detected")

        for event in trace.events:
            all_peaks.append(GlobalPeak(time_seconds=chunk.global_start_seconds + event.time_seconds, score=event.score))
        traces.append(
            ChunkTrace(
                chunk=chunk,
                times_local=trace.times,
                values=trace.values,
                threshold=trace.threshold,
                value_label=trace.value_label,
            )
        )

    warmed_up_peaks = [p for p in all_peaks if p.time_seconds >= cfg.timeline.warmup_seconds]
    dropped = len(all_peaks) - len(warmed_up_peaks)
    if dropped:
        print(f"  (dropped {dropped} peak(s) within the {cfg.timeline.warmup_seconds}s warm-up period)")

    raw_intervals = peaks_to_raw_intervals(warmed_up_peaks, cfg.timeline.lookback_seconds, cfg.timeline.post_peak_seconds)
    merged = merge_intervals(raw_intervals, cfg.timeline.min_gap_seconds, cfg.timeline.min_interval_seconds)
    print(f"Merged into {len(merged)} highlight interval(s) from {len(warmed_up_peaks)} raw peak(s)")
    return merged, traces


def cmd_detect(cfg: Config) -> None:
    chunks = discover_chunks(cfg.input.source_dir)
    merged, traces = _run_detection(cfg, chunks)

    events_path = Path(cfg.metadata.events_path)
    write_events_json(merged, events_path)
    print(f"Wrote {len(merged)} event(s) to {events_path}")

    plot_path = Path(cfg.metadata.debug_plot_path)
    plot_debug(traces, merged, plot_path)
    print(f"Wrote debug plot to {plot_path}")


def cmd_render(cfg: Config) -> None:
    chunks = discover_chunks(cfg.input.source_dir)
    merged, _traces = _run_detection(cfg, chunks)

    events_path = Path(cfg.metadata.events_path)
    write_events_json(merged, events_path)

    out_dir = Path(cfg.output.dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="soccer_hl_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        clip_paths: list[Path] = []
        for i, interval in enumerate(merged):
            slices = map_interval_to_chunks(interval, chunks)
            clip_path = out_dir / f"highlight_{i + 1:03d}.mp4"
            print(f"Rendering highlight {i + 1}/{len(merged)}: {clip_path.name}")
            clipping.build_highlight_clip(slices, clip_path, tmp_dir)
            clip_paths.append(clip_path)

        if cfg.output.mode == "concat" and clip_paths:
            reel_path = out_dir / "highlight_reel.mp4"
            print(f"Concatenating {len(clip_paths)} clip(s) into {reel_path.name}")
            clipping.concat_clips(clip_paths, reel_path, force_reencode=cfg.output.force_reencode_on_concat)
            for clip_path in clip_paths:
                if clip_path.exists():
                    clip_path.unlink()

    print("Done.")


def cmd_batch_review(base_cfg: Config) -> None:
    chunks = discover_chunks(base_cfg.input.source_dir)
    strategy_configs = load_strategy_configs(base_cfg)
    review_cfg = base_cfg.review

    output_root = Path(review_cfg.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    all_strategy_intervals: list[Interval] = []
    with tempfile.TemporaryDirectory(prefix="soccer_hl_review_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)

        for name, cfg in strategy_configs.items():
            print(f"\n=== Strategy: {name} ===")
            merged, traces = _run_detection(cfg, chunks)
            all_strategy_intervals.extend(merged)

            strategy_dir = output_root / name
            strategy_dir.mkdir(parents=True, exist_ok=True)
            write_events_json(merged, strategy_dir / "events.json")
            plot_debug(traces, merged, strategy_dir / "debug_audio.png")

            for i, interval in enumerate(merged):
                slices = map_interval_to_chunks(interval, chunks)
                clip_path = strategy_dir / f"clip_{i + 1:03d}.mp4"
                print(f"  Rendering {clip_path.name} ({interval.end_seconds - interval.start_seconds:.1f}s)")
                render.render_review_clip(slices, clip_path, tmp_dir, review_cfg)

        print("\n=== Negative-space clips (no strategy fired) ===")
        union = merge_intervals(all_strategy_intervals, min_gap_seconds=0.0, min_interval_seconds=0.0)
        total_duration = sum(c.duration_seconds for c in chunks)
        negatives = invert_intervals(
            union, total_duration, review_cfg.min_negative_clip_seconds, review_cfg.max_negative_clip_seconds
        )
        negatives_dir = output_root / "negatives"
        negatives_dir.mkdir(parents=True, exist_ok=True)
        write_events_json(negatives, negatives_dir / "events.json")
        for i, interval in enumerate(negatives):
            slices = map_interval_to_chunks(interval, chunks)
            clip_path = negatives_dir / f"clip_{i + 1:03d}.mp4"
            print(f"  Rendering {clip_path.name} ({interval.end_seconds - interval.start_seconds:.1f}s)")
            render.render_review_clip(slices, clip_path, tmp_dir, review_cfg)

    print("\n=== Whole-game skim ===")
    skim_path = output_root / "full_game_skim.mp4"
    render.render_whole_game_skim(chunks, skim_path, review_cfg)
    print(f"Wrote {skim_path}")

    print("\nBatch review complete.")


def cmd_review_sheet(cfg: Config, prior_root: str | None) -> None:
    output_root = Path(cfg.review.output_root)
    sheets = generate_all_review_sheets(output_root, Path(prior_root) if prior_root else None)
    for sheet_path in sheets:
        print(f"Wrote {sheet_path}")


def cmd_score(cfg: Config) -> None:
    output_root = Path(cfg.review.output_root)
    scores, ground_truth = score_all(output_root)
    print(format_score_report(scores, ground_truth))


def cmd_export(cfg: Config, out_dir_override: str | None, burn_in_time: bool = True) -> None:
    """Detect, then re-encode (not stream-copy) each highlight interval
    from the full-res source at export.* settings -- a compressed,
    widely-compatible delivery copy for sharing, as opposed to render's
    lossless-but-huge stream-copy clips."""
    chunks = discover_chunks(cfg.input.source_dir)
    merged, _traces = _run_detection(cfg, chunks)

    export_cfg = cfg.export
    if not burn_in_time:
        export_cfg.burn_in_time = False
    out_dir = Path(out_dir_override) if out_dir_override else Path(export_cfg.dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with power.keep_awake(), tempfile.TemporaryDirectory(prefix="soccer_hl_export_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        skipped = 0
        for i, interval in enumerate(merged):
            clip_path = out_dir / f"highlight_{i + 1:03d}.mp4"
            if clip_path.exists() and clip_path.stat().st_size > 0:
                skipped += 1
                continue
            slices = map_interval_to_chunks(interval, chunks)
            print(f"Exporting {i + 1}/{len(merged)}: {clip_path.name} ({interval.end_seconds - interval.start_seconds:.1f}s)")
            try:
                render.render_export_clip(slices, clip_path, tmp_dir, export_cfg)
            except render.EncodeError as exc:
                raise SystemExit(f"Export stopped at {clip_path.name}: {exc}")

    if skipped:
        print(f"Skipped {skipped} already-exported clip(s) in {out_dir}")
    print(f"\nExported {len(merged)} clip(s) to {out_dir}")


def cmd_export_picks(
    cfg: Config,
    review_sheet_path: str,
    pick_text: str,
    out_dir_override: str | None,
    crf_override: int | None,
    burn_in_time: bool = True,
    use_sheet_crop: bool = True,
    ticker: bool = True,
) -> None:
    """Re-encode a user-specified subset of a review_sheet.csv's rows from the
    full-res source at export.* settings -- for exporting just the final
    hand-picked top clips, not every detected candidate (see cmd_export for
    that). Reads start/end seconds straight from the sheet instead of
    re-running detection, so there's no risk of interval-index drift if
    detection config has changed since the sheet was generated.

    `pick_text` is pick-line syntax (see soccer_highlights.picks): one pick per
    line, `<rank> [crop=...] [trim=N|A-B] [extend=N] [slomo...] [stitch=...]`; plain clip_file names work too, which
    is how `--clips` feeds in. Every pick is parsed, matched to its row and
    given its crop region / slow-mo window BEFORE the first frame is rendered
    (2026-10-18) -- a ~37x-realtime batch must not discover a typo in pick 9
    after rendering picks 1-8. Crop defaults to the sheet's `action_region`
    (blank -> full frame) unless `use_sheet_crop` is off or the pick says
    `crop=`.

    `trim=N` (2026-10-19) exports only [start + t0, start + t1] of the row (see
    picks.trim_window): the interval below is the TRIMMED one, so slices and
    the burned-in clock epoch follow it, and the scoreboard is rebased onto it.
    The slow-mo replay is still mapped from the row's full interval (its window
    is on the original review-clip timeline) and keeps the un-rebased score.

    `trim=A-B`, `extend=N` and `stitch=A-B@crop[@speed]` (2026-11-20): an explicit
    trim exports exactly [A, B] (never stretched to the score tap); `extend` adds
    source seconds after the live window, so the interval below (and the clock
    epoch / score rebase) already include them; a stitch is appended like the
    slow-mo replay, cut with its own crop.

    Each clip carries the broadcast ticker with its row's `gemini_caption`
    (2026-11-29) unless `ticker` is off; a sheet without that column is
    exported unbranded. A pick marked `bright` (2026-11-30) is exposure-lifted."""
    from soccer_highlights import picks as picks_mod

    with open(review_sheet_path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    chunks = discover_chunks(cfg.input.source_dir)
    try:
        resolved = picks_mod.load_picks(pick_text, rows, use_sheet_crop=use_sheet_crop, trim_cfg=cfg.trim)
        plans: list[tuple[picks_mod.ResolvedPick, Interval, render.Replay | None]] = []
        for pick in resolved:
            full = Interval(start_seconds=float(pick.row["start_seconds"]), end_seconds=float(pick.row["end_seconds"]))
            picks_mod.check_crops(pick, cfg.crop)
            replay = render.build_pick_replay(pick, full, chunks, cfg.crop)
            start, end = pick.export_seconds()
            plans.append((pick, Interval(start_seconds=start, end_seconds=end), replay))
    except (picks_mod.PickError, ValueError) as exc:
        details = "\n  ".join(exc.errors if isinstance(exc, picks_mod.PickError) else [str(exc)])
        raise SystemExit(f"Bad pick(s) for {review_sheet_path}, nothing rendered:\n  {details}")
    if not plans:
        raise SystemExit("No picks given")
    for pick, interval, _ in plans:
        if pick.trim is not None and pick.trim.warning:
            print(f"!! WARNING {pick.clip_file}: {pick.trim.warning}", flush=True)
        shortfall = render.footage_shortfall(interval, map_interval_to_chunks(interval, chunks)) if pick.extend_seconds else 0.0
        if shortfall > 0.05:
            print(
                f"!! WARNING {pick.clip_file}: extend={pick.extend_seconds:g} runs past the available source footage "
                f"({shortfall:.1f}s missing) -- the clip will be shorter than asked",
                flush=True,
            )

    export_cfg = cfg.export
    if crf_override is not None:
        export_cfg.crf = crf_override
    if not burn_in_time:
        export_cfg.burn_in_time = False
    if not ticker:
        export_cfg.ticker.enabled = False
    out_dir = Path(out_dir_override) if out_dir_override else Path(export_cfg.dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    captions = [pick.row.get("gemini_caption") if export_cfg.ticker.enabled else None for pick, _, _ in plans]
    branded = [caption for caption in captions if caption is not None]
    if branded:
        try:
            ticker_art.prepare(export_cfg, branded)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            raise SystemExit(f"Ticker artwork failed, nothing rendered (--no-ticker exports without it): {exc}")

    with power.keep_awake(), tempfile.TemporaryDirectory(prefix="soccer_hl_export_picks_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        for i, (pick, interval, replay) in enumerate(plans):
            clip_path = out_dir / pick.clip_file
            if render.is_playable(clip_path):
                print(f"Skipping {i + 1}/{len(plans)}: {clip_path.name} (already exported)")
                continue
            if clip_path.exists():
                # Present but unplayable == a killed render's truncated leftover.
                # Drop it rather than skipping it (see render.is_playable).
                print(f"Re-exporting {clip_path.name}: existing file is truncated/unplayable")
                clip_path.unlink()
            slices = map_interval_to_chunks(interval, chunks)
            score = render.ScoreOverlay.from_sheet_row(pick.row)
            window = pick.live_window()
            live_score = score.rebased(*window) if score and window else score
            crop = picks_mod.rect_for_region(pick.region, cfg.crop)
            print(
                f"Exporting {i + 1}/{len(plans)}: {clip_path.name} "
                f"({interval.end_seconds - interval.start_seconds:.1f}s, {pick.describe()})"
            )
            options: dict[str, object] = {} if captions[i] is None else {"caption": captions[i]}
            if pick.bright:
                options["brighten"] = True
            try:
                render.render_export_clip(
                    slices, clip_path, tmp_dir, export_cfg, live_score, crop, replay, score, **options
                )
            except render.EncodeError as exc:
                raise SystemExit(f"Export stopped at {clip_path.name}: {exc}")

    print(f"\nExported {len(plans)} clip(s) to {out_dir}")


def cmd_exposure_check(cfg: Config, review_sheet_path: str, pick_text: str, use_sheet_crop: bool = True) -> None:
    """Report which picks are too dark and print the pick lines with `bright`
    added to those. Advisory only: it changes no file, and whether to brighten
    is the human's call (the lift adds noise and file size)."""
    from soccer_highlights import picks as picks_mod

    with open(review_sheet_path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    # One text line per pick, comments dropped, so line N is resolved pick N.
    lines = [
        item.strip()
        for raw in pick_text.splitlines()
        for item in raw.split("#", 1)[0].split(";")
        if item.strip()
    ]
    chunks = discover_chunks(cfg.input.source_dir)
    try:
        resolved = picks_mod.load_picks("\n".join(lines), rows, use_sheet_crop=use_sheet_crop, trim_cfg=cfg.trim)
        for pick in resolved:
            picks_mod.check_crops(pick, cfg.crop)
        reports = exposure.check_picks(resolved, chunks, cfg)
    except (picks_mod.PickError, ValueError, OSError, subprocess.SubprocessError) as exc:
        details = "\n  ".join(exc.errors if isinstance(exc, picks_mod.PickError) else [str(exc)])
        raise SystemExit(f"Exposure check failed for {review_sheet_path}:\n  {details}")
    if not reports:
        raise SystemExit("No picks given")

    threshold = cfg.export.brighten.dark_below_luma
    percentile = cfg.export.brighten.luma_percentile
    print(f"Brightness (p{percentile:g} luma of the export crop; dark below {threshold:g}, 16 = black; shadow = share of pixels under 40):")
    for report in reports:
        print(f"  {report.pick.clip_file}  {report.luma:5.1f}  shadow {report.shadow:4.0%}" + ("  DARK" if report.dark else ""))
    dark = sum(report.dark for report in reports)
    if not dark:
        print("\nNo pick looks dark.")
        return
    print(f"\n{dark} of {len(reports)} pick(s) look dark. Pick lines with `bright` added to those:\n")
    for line, report in zip(lines, reports):
        print(f"{line} bright" if report.dark and not report.pick.bright else line)


def cmd_telegram_post(
    cfg: Config,
    review_sheet_path: str,
    clips_dir: str,
    clip_files: list[str],
    dry_run: bool,
    silent: bool = False,
    captions: bool = False,
) -> None:
    """Post a user-specified subset of already-exported clips (by clip_file,
    same identifiers export-picks uses) to a Telegram group via sendVideo.
    No message text by default: the export's ticker already burns the Farsi
    caption into the video. `captions` attaches the clip's gemini_caption
    from the review sheet (else the clip_file name), for --no-ticker exports.

    Always sent in CHRONOLOGICAL order (by the sheet's start_seconds),
    regardless of the order `clip_files` is given in (2026-09-08, after
    Sep-06 posted in rank/score order and read confusingly out of game
    order) -- picks naturally arrive in review-rank order, not game order,
    so this is the one place that reordering has to happen for it to be
    right by default rather than by remembering to sort the --clips list.

    Tracks successfully-sent clips in <clips_dir>/.telegram_sent.json so a
    rerun after a partial failure doesn't double-post to the group -- unlike
    a redundant local render, a duplicate post is visible to everyone in the
    group and can't be quietly cleaned up."""
    with open(review_sheet_path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    by_clip_file = {row["clip_file"]: row for row in rows}
    missing = [c for c in clip_files if c not in by_clip_file]
    if missing:
        raise SystemExit(f"clip_file(s) not found in {review_sheet_path}: {', '.join(missing)}")
    clip_files = sorted(clip_files, key=lambda c: float(by_clip_file[c]["start_seconds"]))

    clips_dir_path = Path(clips_dir)
    missing_files = [c for c in clip_files if not (clips_dir_path / c).exists()]
    if missing_files:
        raise SystemExit(f"clip_file(s) not found in {clips_dir}: {', '.join(missing_files)}")

    sent_state_path = clips_dir_path / ".telegram_sent.json"
    sent_state: dict = json.loads(sent_state_path.read_text(encoding="utf-8")) if sent_state_path.exists() else {}

    if not dry_run:
        bot_info = telegram.get_me(cfg.telegram)
        print(f"Connected as @{bot_info.get('username', '?')}")

    for i, clip_file in enumerate(clip_files):
        video_path = clips_dir_path / clip_file
        caption = ""
        if captions:
            caption = by_clip_file[clip_file].get("gemini_caption", "").strip() or clip_file

        if clip_file in sent_state:
            print(f"Skipping {i + 1}/{len(clip_files)}: {clip_file} (already sent {sent_state[clip_file]['sent_at']})")
            continue

        size_mb = video_path.stat().st_size / (1024 * 1024)
        if dry_run:
            print(f"[DRY RUN] {i + 1}/{len(clip_files)}: {clip_file} ({size_mb:.1f}MB) -- caption: {caption or '(none)'}")
            continue

        print(f"Sending {i + 1}/{len(clip_files)}: {clip_file} ({size_mb:.1f}MB)...")
        result = telegram.send_video(video_path, caption, cfg.telegram, silent=silent)
        sent_state[clip_file] = {
            "message_id": result["result"]["message_id"],
            "sent_at": datetime.now(timezone.utc).isoformat(),
        }
        sent_state_path.write_text(json.dumps(sent_state, indent=2, ensure_ascii=False), encoding="utf-8")

    if not dry_run:
        print(f"\nDone. {len(sent_state)} clip(s) recorded as sent in {sent_state_path}")


def cmd_telegram_message(cfg: Config, text: str, text_file: str | None, dry_run: bool, silent: bool = False) -> None:
    """Post a one-off plain-text announcement to the same Telegram group
    telegram-post sends clips to -- e.g. a note about where to find raw
    footage. Prefer --text-file for anything non-ASCII (Farsi): passing RTL
    text as a raw CLI argument risks shell/console encoding mangling it
    before Python ever sees it, the same class of problem as Step 2's Excel
    mojibake warning."""
    if text_file:
        text = Path(text_file).read_text(encoding="utf-8").strip()
    if not text:
        raise SystemExit("telegram-message needs non-empty text via --text or --text-file")

    if dry_run:
        bot_info = telegram.get_me(cfg.telegram)
        print(f"[DRY RUN] would send as @{bot_info.get('username', '?')}: {text}")
        return

    bot_info = telegram.get_me(cfg.telegram)
    print(f"Connected as @{bot_info.get('username', '?')}")
    result = telegram.send_message(text, cfg.telegram, silent=silent)
    print(f"Sent message_id={result['result']['message_id']}")


def _print_golden_score(score: GoldenScore, game_duration: float) -> None:
    pct = 100 * score.total_duration_seconds / game_duration if game_duration else 0.0
    mean_dur = f"{score.mean_clip_duration_seconds:.1f}s" if score.mean_clip_duration_seconds is not None else "n/a"
    print(f"clips={score.total_clips}  TP={score.true_positives}  FP={score.false_positives}  FN={score.false_negatives}")
    print(f"precision={score.precision}  recall={score.recall}  F1={score.f1}")
    print(f"mean_clip_duration={mean_dur}  max_clip_duration={score.max_clip_duration_seconds:.1f}s  "
          f"total_duration={score.total_duration_seconds:.1f}s ({pct:.1f}% of game)")


def cmd_golden_score(cfg: Config, golden_path: str, use_vision: bool) -> None:
    """Score the current config's detection.strategy against a pre-built
    golden event set (see golden.py / testdata/golden_events.json) --
    audio-only, no clip rendering or human review needed. Useful for
    quickly re-checking a tuning change against known ground truth.

    With --vision, also runs the Phase 2 vision refinement pass (see
    vision.py) over the audio-only intervals and prints its score
    alongside the audio-only one, so the delta is directly visible --
    this is the go/no-go check for whether vision actually helps, not
    just a different number to eyeball on its own."""
    chunks = discover_chunks(cfg.input.source_dir)
    samples_by_chunk = []
    for chunk in chunks:
        source_path = _audio_source_path(chunk, cfg)
        print(f"Decoding chunk #{chunk.sequence}: {source_path.name}")
        samples = extract_audio_samples(source_path, cfg.audio.sample_rate, cfg.audio.mono)
        samples_by_chunk.append((chunk, samples))

    golden_events = load_golden_events(Path(golden_path))
    intervals = detect_intervals(samples_by_chunk, cfg.audio.sample_rate, cfg.detection.strategy, cfg.detection, cfg.timeline)
    game_duration = sum(c.duration_seconds for c in chunks)
    audio_score = score_intervals_against_golden(intervals, golden_events)

    print(f"\nstrategy={cfg.detection.strategy}  golden_events={len(golden_events)}")
    print("--- audio-only ---")
    _print_golden_score(audio_score, game_duration)

    if not use_vision:
        return

    if not os.environ.get(cfg.vision.api_key_env):
        raise SystemExit(
            f"--vision requires {cfg.vision.api_key_env} to be set (see README's Vision AI section for setup)."
        )

    print("\nRunning vision refinement pass (calls the Claude API for every candidate window and gap)...")
    refined, vision_log = vision.refine_with_vision(intervals, chunks, game_duration, cfg.timeline, cfg.vision)
    vision_score = score_intervals_against_golden(refined, golden_events)

    print("\n--- vision-refined ---")
    _print_golden_score(vision_score, game_duration)

    vision_log_path = Path(cfg.metadata.events_path).parent / "vision_events.json"
    vision.save_vision_log(vision_log, vision_log_path)
    print(f"\nWrote vision verdict log to {vision_log_path}")


def cmd_vision_highlights(cfg: Config, full_quality: bool) -> None:
    """Detect, then classify+caption every candidate interval with
    peak-anchored vision frames (see vision.classify_confirm), and render
    only the survivors as clips named "{seconds} - caption.mp4". No
    negative-space scan pass here -- Round 3/4 already showed the audio
    net alone gets 1.0 must-catch recall on this recording; the actual
    gap vision needs to close is precision, not more recall, so this
    command spends its whole API budget on the confirm+caption pass over
    a (typically loosened) audio-only candidate set instead. Pruned
    candidates get a clip in a pruned/ subfolder for audit rather than
    being deleted outright.

    Measured against testdata/golden_events.json (2026-07-25, 40
    candidates from a loosened onset_flux pass): this only marginally
    beats not running vision at all (F1 0.377 audio-only -> 0.409 at the
    default drop_confidence_threshold=0.75, at the cost of one more
    missed real event). The model's confidence doesn't cleanly separate
    true from false positives from a handful of still frames -- don't
    assume this is a solved problem; see README's Vision AI section.

    Defaults to cheap review-quality (cfg.review) renders for both kept
    and pruned clips -- fast, low-res, safe to run alongside something
    else on this hardware. Pass --full-quality once you trust the
    surviving timestamps and want the real cfg.export (4K/CRF18)
    delivery encode instead; that's slow and CPU-heavy, so don't run it
    at the same time as another render job.

    The verdict log is written after EVERY interval (not just at the
    end) so an interrupted run -- e.g. killed to free up the CPU for
    something else -- still leaves a usable partial vision_events.json
    and whatever clips finished, instead of losing everything."""
    if not os.environ.get(cfg.vision.api_key_env):
        raise SystemExit(f"vision-highlights requires {cfg.vision.api_key_env} to be set.")

    chunks = discover_chunks(cfg.input.source_dir)
    merged, _traces = _run_detection(cfg, chunks)

    out_dir = Path(cfg.vision.highlights_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pruned_dir = out_dir / "pruned"
    vision_log_path = out_dir / "vision_events.json"

    log = vision.VisionRunLog()
    kept_count = 0
    with tempfile.TemporaryDirectory(prefix="soccer_hl_vision_highlights_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        for i, interval in enumerate(merged):
            print(f"\nClassifying candidate {i + 1}/{len(merged)}: [{interval.start_seconds:.1f}, {interval.end_seconds:.1f}]")
            verdict = vision.classify_confirm(interval, chunks, cfg.vision)
            keep = vision.decide_confirm(interval, verdict, cfg.vision)
            log.entries.append(vision.VisionLogEntry("confirm", interval.start_seconds, interval.end_seconds, verdict, keep))
            vision.save_vision_log(log, vision_log_path)  # incremental -- survives an interrupted run

            caption = verdict.caption if verdict and verdict.caption else "highlight"
            safe_caption = vision.sanitize_caption_for_filename(caption)
            slices = map_interval_to_chunks(interval, chunks)
            clip_name = f"{interval.start_seconds:.0f} - {safe_caption}.mp4"

            if keep:
                clip_path = out_dir / clip_name
                print(f"  KEEP  -> {clip_path.name}  ({verdict.rationale if verdict else 'no verdict, kept by default'})")
                if full_quality:
                    render.render_export_clip(slices, clip_path, tmp_dir, cfg.export)
                else:
                    render.render_review_clip(slices, clip_path, tmp_dir, cfg.review)
                kept_count += 1
            else:
                pruned_dir.mkdir(parents=True, exist_ok=True)
                clip_path = pruned_dir / clip_name
                print(f"  PRUNE -> {clip_path.name}  ({verdict.rationale if verdict else ''})")
                render.render_review_clip(slices, clip_path, tmp_dir, cfg.review)

    print(f"\nKept {kept_count}/{len(merged)} candidate(s) in {out_dir}. Wrote log to {vision_log_path}")


def cmd_vision_compare(cfg: Config, provider: str, tag: str, golden_path: str) -> None:
    """Classify every candidate interval via the chosen provider's
    classify_confirm, caching verdicts incrementally to
    output/vision_compare/<tag>.json (safe to interrupt and rerun -- only
    uncached intervals get re-classified), then sweep
    drop_confidence_threshold offline against the golden set. Pure
    measurement like golden-score -- no clip rendering, so this is the
    cheap way to compare providers/prompts/frame-density settings on the
    exact same candidate set."""
    if provider == "claude":
        if not os.environ.get(cfg.vision.api_key_env):
            raise SystemExit(f"vision-compare --provider claude requires {cfg.vision.api_key_env} to be set.")
        classify_fn = lambda interval, chunks: vision.classify_confirm(interval, chunks, cfg.vision)  # noqa: E731
    elif provider == "gemini":
        if not os.environ.get(cfg.gemini.api_key_env):
            raise SystemExit(f"vision-compare --provider gemini requires {cfg.gemini.api_key_env} to be set.")
        classify_fn = lambda interval, chunks: vision_gemini.classify_confirm(interval, chunks, cfg.gemini)  # noqa: E731
    else:
        raise SystemExit(f"Unknown provider: {provider!r}")

    chunks = discover_chunks(cfg.input.source_dir)
    merged, _traces = _run_detection(cfg, chunks)
    golden_events = load_golden_events(Path(golden_path))

    cache_path = Path("output/vision_compare") / f"{tag}.json"
    print(f"Classifying {len(merged)} candidate(s) via {provider} (cache: {cache_path})...")
    verdicts = vision_eval.collect_verdicts(merged, chunks, classify_fn, cache_path)

    thresholds = [1.01, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50]
    points = vision_eval.sweep_drop_threshold(merged, verdicts, golden_events, thresholds)
    print(f"\n=== {tag} ({provider}) vs golden set ({len(golden_events)} events, {len(merged)} candidates) ===")
    print(vision_eval.format_sweep_table(points))


def cmd_label_audit(cfg: Config, limit: int | None) -> None:
    """Audit the existing human-labeled Round 2 dataset (output/review/*)
    against a fresh AI read of the same clips -- see label_audit.py's
    module docstring for why (three rounds of detection-prompt tuning all
    failed to beat audio alone against a golden set derived from these
    same labels, raising the question of whether the labels themselves
    hold up). Gemini describes each clip fresh (reading the same clip file
    the human labeled -- no separate re-render), Claude judges agreement
    with the original verdict/notes, flagged (disagreeing) rows are copied
    to flagged_clips/ for human review, and every row -- flagged or not --
    lands in the final CSV with blank new_label/new_notes columns to fill
    in."""
    if not os.environ.get(cfg.gemini.api_key_env):
        raise SystemExit(f"label-audit requires {cfg.gemini.api_key_env} to be set (for Gemini descriptions).")
    if not os.environ.get(cfg.vision.api_key_env):
        raise SystemExit(f"label-audit requires {cfg.vision.api_key_env} to be set (for the Claude judge).")

    rows = label_audit.load_review_rows(Path(cfg.label_audit.review_root))
    if limit is not None:
        rows = rows[:limit]
    print(f"Loaded {len(rows)} labeled row(s) from {cfg.label_audit.review_root}")

    out_dir = Path(cfg.label_audit.output_dir)
    cache_path = out_dir / "audit_cache.json"
    results = label_audit.run_audit(rows, cfg.gemini, cfg.vision, cache_path)

    flagged = [ar for ar in results if label_audit.is_flagged(ar.judge, cfg.label_audit.flag_distance_threshold)]
    flagged = label_audit.sort_by_disagreement(flagged)
    print(f"\n{len(flagged)}/{len(results)} row(s) flagged for review (threshold={cfg.label_audit.flag_distance_threshold})")

    clips_dir = out_dir / "flagged_clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    for i, ar in enumerate(flagged):
        row = ar.row
        score = ar.judge.distance_score if ar.judge else 1.0
        agreement = ar.judge.agreement if ar.judge else "no_verdict"
        clip_name = f"{i + 1:03d} - dist{score:.2f} - {agreement} - {row.strategy}_{Path(row.clip_file).stem}.mp4"
        clip_path = clips_dir / clip_name
        print(f"  Copying {clip_path.name}")
        shutil.copy2(row.clip_path, clip_path)

    report_path = out_dir / "label_audit_report.csv"
    label_audit.write_report_csv(results, report_path)
    print(f"\nWrote {len(results)}-row report to {report_path}")
    print(f"Wrote {len(flagged)} flagged clip(s) to {clips_dir}")


def review_dir_for(out_dir: str | Path) -> Path:
    """The folder pre-label writes into: ``out_dir`` itself, created if missing.

    Flat by design (2026-10-12): a game's ``Review\\`` folder holds the
    rank-named clips, review_sheet.csv, events.json, descriptions_cache.json and
    DECREMENTS_PENDING.txt side by side. Before that pre-label nested them under
    ``<out_dir>/candidates``; games from before 2026-10-11 keep that layout and
    stay usable because every later command takes explicit paths."""
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _pre_label_work_dir(out_dir: str | Path, override: str | None) -> Path:
    """Local scratch dir for pre-label's clean clips + resume ledger (2026-10-18).

    Stable per out_dir so a rerun finds the previous run's finished work, and
    deliberately NOT inside out_dir: that is usually a Google Drive folder, which
    is slow and flaky for encoding, and Review\\ must stay flat. Default is
    <system temp>/soccer_hl_pre_label/<parent>_<name>_<hash of the full path>."""
    if override:
        return Path(override)
    resolved = Path(out_dir).resolve()
    digest = hashlib.sha1(str(resolved).lower().encode("utf-8")).hexdigest()[:8]
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{resolved.parent.name}_{resolved.name}")
    return Path(tempfile.gettempdir()) / "soccer_hl_pre_label" / f"{label}_{digest}"


def cmd_pre_label(
    cfg: Config,
    out_dir: str,
    lrf_cache_dir: str | None = None,
    fps: int | None = None,
    marks_csv: str | None = None,
    tally_csvs: list[str] | None = None,
    clock_offset: float = 0.0,
    near_cam_team_first_half: str | None = None,
    camera_mode: str = "end",
    no_sync_clap: bool = False,
    work_dir: str | None = None,
    halftime_seconds_override: float | None = None,
) -> None:
    """Detect candidates in a brand-new (not-yet-labeled) recording,
    render small/fast clips, generate a Gemini description for each (no
    judge step -- there's no prior human label yet to compare against),
    and produce a fillable review_sheet.csv + events.json in the same
    shape batch-review's per-strategy folders use (clip_file/start/end/
    duration/max_peak_score/verdict/notes, verdict+notes left blank),
    plus one bonus gemini_description column. Staying in that shape
    keeps this compatible with score/golden.build_golden_events later if
    a golden set ever gets built from it -- see label_audit.py for the
    describe-only pass this reuses.

    With --lrf-cache-dir: chunk discovery/duration-probing still reads
    source_dir's .MP4 files (a small, fast metadata-only ffprobe read),
    but every chunk's .lrf_path is redirected to a same-named file in
    lrf_cache_dir if one exists there -- so the actual heavy reads
    (audio decode, clip/frame extraction, all of which already prefer
    .LRF over the full-res source) hit a local copy instead of
    source_dir. Built for source_dir on an unreliable network/cloud
    drive (observed in practice: ffmpeg failing with 3221225794 /
    0xC0000006 STATUS_IN_PAGE_ERROR reading a freshly-uploaded Google
    Drive file) -- copy just the much-smaller .LRF proxies locally
    (e.g. via `robocopy source_dir lrf_cache_dir *.LRF /R:5 /W:15`,
    which has its own retry logic) rather than the full-res source.

    With --marks-csv/--tally-csv: live-tagged marks (see marks.py) are
    UNIONED with the audio candidates before rendering, so a moment the
    watch caught but audio missed becomes a real clip in the same sheet,
    scored and captioned by the same Gemini pass as everything else. The
    sheet gains a `source` column (audio / both / mark) -- `mark` rows are
    exactly the events audio detection missed, which is the recall number
    this whole feature exists to produce. Passing no marks leaves the
    behavior identical to audio-only, deliberately: forgetting the watch
    must degrade gracefully, never break the weekly run.

    With --near-cam-team-first-half {white,black}: the per-game camera
    setup (which team's SHOTS the camera captures in the first half, i.e.
    the attacking team -- NOT the team whose own goal the camera sits
    behind; swapping after halftime) drives review order's near-field-goal check
    (marks.is_near_cam_goal) instead of Gemini's goal_this_end for any
    genuine goal tap -- see marks.review_tier. Halftime is auto-detected as
    the single largest inter-chunk recording gap
    (discovery.detect_halftime_seconds). Omitting the flag falls back to
    goal_this_end for goal-tapped clips too, same as before 2026-09-07.

    With --camera-position center (2026-10-18; default `end` = unchanged): the
    camera sits at midfield on the sideline and sees both goals, so the Gemini
    prompt's "this (camera-side) end" wording becomes "either end"
    (label_audit.describe_prompt_for), and EVERY genuine goal tap is review tier
    1 (is_near_cam_goal=True) -- there is no far end to be unseen at.
    --near-cam-team-first-half has no meaning there and is rejected. The describe
    cache records the prompt variant, so an end-cam cache can't be reused.

    With --no-sync-clap (2026-10-18): no mark is treated as the kickoff
    clap-sync tap, so the chronologically-first `moment` keeps its review boost.
    For a game with no clap (Oct-18); without the flag the first `moment` is
    always assumed to be the clap.

    Clip pipeline (2026-10-18), resumable: CLEAN clips are rendered into a local
    work dir (default under the system temp dir, never Google Drive), Gemini
    scores THOSE (it must never see an overlay), then each clip is re-encoded
    with the crop-box outline for its action_region and the slow-mo dot
    (review_overlay.py) and published into out_dir under its final name. The
    sheet gains `action_region` and `slomo_center_s` (seconds from the clip's
    own t=0). A rerun skips every clean render and overlay already done (ledger
    signature + render.is_playable), re-overlaying only clips whose region/dot
    changed, and never feeds a Review clip to Gemini."""
    if camera_mode not in label_audit.CAMERA_POSITIONS:
        raise SystemExit(f"--camera-position must be one of {label_audit.CAMERA_POSITIONS}, got {camera_mode!r}")
    if camera_mode == "center" and near_cam_team_first_half is not None:
        raise SystemExit(
            "--near-cam-team-first-half is meaningless with --camera-position center (the camera sees both "
            "goals, so every genuine goal tap is tier 1). Drop one of the two flags."
        )
    if not os.environ.get(cfg.gemini.api_key_env):
        raise SystemExit(f"pre-label requires {cfg.gemini.api_key_env} to be set (for Gemini descriptions).")

    chunks = discover_chunks(cfg.input.source_dir)
    if lrf_cache_dir:
        cache_dir = Path(lrf_cache_dir)
        for chunk in chunks:
            if chunk.lrf_path is not None:
                local_lrf = cache_dir / chunk.lrf_path.name
                if local_lrf.exists():
                    chunk.lrf_path = local_lrf
                else:
                    print(f"WARNING: no local LRF cache for {chunk.lrf_path.name} in {cache_dir}, using {chunk.lrf_path}")
    merged, _traces = _run_detection(cfg, chunks)

    sources = ["audio"] * len(merged)
    mark_categories = [""] * len(merged)
    is_sync_claps = [False] * len(merged)
    is_near_cam_goals: list[bool | None] = [None] * len(merged)
    owners: list[marks.ResolvedMark | None] = [None] * len(merged)
    score_columns: list[marks.ScoreColumns] | None = None
    pending_decrements: list[tuple[str, int]] = []
    if marks_csv or tally_csvs:
        active_marks, _undone, source_label, pending_decrements = _load_marks(marks_csv, tally_csvs)
        audio_peaks = [p for interval in merged for p in interval.peaks]
        resolved = marks.resolve_marks(active_marks, chunks, audio_peaks, cfg.marks, cfg.timeline, clock_offset)
        n_gap = sum(1 for r in resolved if r.anchor == "unrecorded_gap")
        combined = marks.union_with_audio_detailed(merged, resolved)
        # Stretch peak-anchored clips to cover their own tap BEFORE anything
        # renders or gets written down -- the review clips, the sheet's
        # start/end and the eventual export all read from these intervals.
        n_extended = marks.extend_for_score_flip(combined, cfg.marks)
        merged = [iv for iv, _, _ in combined]
        sources = [src for _, src, _ in combined]
        # Which tally counter (if any) anchored/corroborated this candidate --
        # "audio" rows with no owner get "". Exists so review ordering can tell
        # a moment-tagged non-goal apart from a goal-mark or a plain audio hit
        # (`source` alone can't: a moment mark that found no audio peak looks
        # identical to a goal mark that found no audio peak there).
        mark_categories = [owner.mark.category if owner else "" for _, _, owner in combined]
        owners = [owner for _, _, owner in combined]
        # The clap-sync tap (Step 0c) is the game's chronologically-first
        # `moment` mark -- a timing reference, not a real candidate, so review
        # order must not give it the moment tiers' boost (Kaveh, 2026-09-06,
        # after it ranked highly on a real game). --no-sync-clap (2026-10-18)
        # turns that off for a game with no clap.
        is_sync_claps = marks.sync_clap_flags(owners, enabled=not no_sync_clap)
        # Taps beat Gemini for review ordering (Kaveh, 2026-09-07): a genuine
        # goal tap's near-field status is decided by the per-game camera
        # setup, not goal_this_end. None (not False) when the flag or the
        # halftime boundary isn't available, so review_tier knows to fall
        # back to goal_this_end instead of treating it as a confirmed miss.
        # A continuous recording (camera left running through halftime) has no
        # gap for detect_halftime_seconds to find; the override supplies it.
        if halftime_seconds_override is not None:
            halftime_seconds = halftime_seconds_override
        else:
            halftime_seconds = detect_halftime_seconds(chunks) if near_cam_team_first_half else None
        is_near_cam_goals = [
            marks.near_cam_flag(owner, camera_mode, halftime_seconds, near_cam_team_first_half) for owner in owners
        ]
        events = marks.score_events(resolved)
        score_columns = [marks.score_for_interval(iv, events, owner) for iv, _, owner in combined]
        n_mark = sources.count("mark")
        n_both = sources.count("both")
        print(
            f"Unioned {len(active_marks)} mark(s) from {source_label}: {n_both} corroborated an audio candidate, "
            f"{n_mark} added a NEW candidate audio missed, {n_gap} landed in an unrecorded gap (not renderable)"
        )
        white = sum(1 for _, team in events if team == "white")
        black = sum(1 for _, team in events if team == "black")
        print(
            f"Score from marks: {white} - {black} ({len(events)} goal(s)); extended {n_extended} clip(s) to cover "
            f"their tap. CHECK THIS AGAINST THE REAL FINAL SCORE before exporting -- one missed tap silently "
            f"shifts every later clip's counter."
        )
        outside = marks.marks_outside_their_clip(combined)
        if outside:
            print(
                f"  {len(outside)} tap(s) land OUTSIDE their own clip even after extension -- those clips' "
                f"score flips at a midpoint, not the tap, and never visibly change on screen:"
            )
            for o in outside:
                where = "before it starts" if o.distance_seconds < 0 else "after it ends"
                print(f"    seq={o.mark.mark.sequence:>3} {o.mark.mark.category:<10} {abs(o.distance_seconds):.1f}s {where}")

    strategy_dir = review_dir_for(out_dir)
    write_events_json(merged, strategy_dir / "events.json")

    # A durable, hard-to-miss gate -- a console warning alone wasn't enough
    # (2026-09-08: Sep-06's decrements were printed but the follow-up
    # correction never got applied before export/posting). Self-clearing:
    # a rerun with nothing pending removes a stale marker automatically.
    decrements_marker = strategy_dir / "DECREMENTS_PENDING.txt"
    if pending_decrements:
        lines = [
            "Unresolvable Tallies decrement(s) -- a decrement with NO earlier press in its counter to",
            "cancel. (Decrements that do have one cancel it automatically since 2026-11-08; see the",
            "decrement ... CANCELLED WARNING lines in the pre-label log.) The derived score may be off",
            "by these until they are resolved.",
            "",
            "STOP before Step 3/4 (picking/exporting): ask Kaveh what each decrement was meant to undo,",
            "then either fix the source tally CSV (Raw\\) and re-run pre-label, or hand-correct",
            "score_white/score_black in review_sheet.csv for every affected row. This file clears itself",
            "on a rerun with nothing pending.",
            "",
        ] + [f"  {category}: {count} decrement(s)" for category, count in pending_decrements]
        decrements_marker.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(
            f"\n*** {decrements_marker} written -- "
            f"{sum(c for _, c in pending_decrements)} UNRESOLVABLE decrement(s) (no earlier press to cancel). "
            "STOP and ask Kaveh what they undo before Step 3/4. ***"
        )
    elif decrements_marker.exists():
        decrements_marker.unlink()

    # Shared spec (cfg.review) -- the same clip a human labels here is the
    # exact file Gemini scores and, later, label-audit re-checks against.
    # No bespoke lower-res tier: benchmarked at ~0.33x realtime on this
    # laptop (2026-07-28), so a full candidate batch renders in minutes,
    # not the hours that would justify a cheaper/lossier one-off tier.
    #
    # 2026-10-18: render CLEAN clips into a local work dir first. Gemini scores
    # those (it must never see the crop box / slow-mo dot), and only afterwards
    # does the overlay pass publish the final clip into out_dir. The work dir is
    # stable per out_dir (not a TemporaryDirectory) so an interrupted run keeps
    # its finished renders; the ledger decides what may be skipped.
    work = _pre_label_work_dir(out_dir, work_dir)
    clean_dir = work / "clean"
    clean_dir.mkdir(parents=True, exist_ok=True)
    ledger = review_overlay.OverlayLedger(work / "pre_label_ledger.json")
    print(f"Work dir (clean clips + resume ledger): {work}")
    parts_dir = work / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    for i, interval in enumerate(merged, start=1):
        clip_file = f"clip_{i:03d}.mp4"
        clean_path = clean_dir / clip_file
        signature = review_overlay.clean_signature(interval.start_seconds, interval.end_seconds)
        if review_overlay.step_is_done(ledger, "clean", clip_file, signature, clean_path):
            print(f"Rendering {i}/{len(merged)}: {clip_file} (clean clip already done, skipped)")
            continue
        print(f"Rendering {i}/{len(merged)}: {clip_file} (clean)")
        slices = map_interval_to_chunks(interval, chunks)
        render.render_review_clip(slices, clean_path, parts_dir, cfg.review)
        ledger.record("clean", clip_file, signature)
        ledger.forget("overlaid", clip_file)  # a re-rendered clean clip invalidates its overlay

    slomo_centers = [
        marks.slomo_center_seconds(interval, source, owner) for interval, source, owner in zip(merged, sources, owners)
    ]
    slomo_sources = [
        marks.slomo_center_source(interval, source, owner) for interval, source, owner in zip(merged, sources, owners)
    ]
    rows = [
        label_audit.LabeledRow(
            strategy="candidates",
            clip_file=f"clip_{i:03d}.mp4",
            clip_path=clean_dir / f"clip_{i:03d}.mp4",
            interval=interval,
            verdict="",
            notes="",
            tap_context=marks.tap_claim(mark_category),
        )
        for i, (interval, mark_category) in enumerate(zip(merged, mark_categories), start=1)
    ]
    cache_path = strategy_dir / "descriptions_cache.json"
    describe_kwargs: dict = {"camera_position": camera_mode}
    if fps is not None:
        describe_kwargs["fps"] = fps
    describe_fn = functools.partial(label_audit.generate_description, **describe_kwargs)
    fps_note = f" at fps={fps} (override)" if fps is not None else ""
    print(
        f"\nGenerating {len(rows)} Gemini description(s){fps_note}, {camera_mode}-camera prompt "
        f"(cache: {cache_path})..."
    )
    descriptions = label_audit.run_describe_only(
        rows, cfg.gemini, cache_path, describe_fn=describe_fn, prompt_variant=camera_mode
    )

    sheet_path = generate_review_sheet(strategy_dir)
    with open(sheet_path, encoding="utf-8") as f:
        sheet_rows = list(csv.DictReader(f))
    score_headers = ["score_white", "score_black", "score_flip_seconds", "score_flip_team"]
    fieldnames = (
        list(sheet_rows[0].keys())
        + ["source", "mark_category", "is_sync_clap", "is_near_cam_goal"]
        + score_headers
        + ["gemini_score", "goal_this_end", "gemini_caption", "gemini_description"]
        + ["action_region", "slomo_center_s", "slomo_center_source"]
        if sheet_rows
        else []
    )
    # sheet_rows, descriptions, sources, mark_categories, is_sync_claps,
    # is_near_cam_goals and score_columns are all in `merged` order.
    blank_scores = [None] * len(sheet_rows)
    for sheet_row, description, source, mark_category, is_sync_clap, is_near_cam, score, slomo, slomo_source in zip(
        sheet_rows, descriptions, sources, mark_categories, is_sync_claps, is_near_cam_goals,
        score_columns or blank_scores, slomo_centers, slomo_sources,
    ):
        sheet_row["source"] = source
        sheet_row["mark_category"] = mark_category
        sheet_row["is_sync_clap"] = str(is_sync_clap)
        sheet_row["is_near_cam_goal"] = "" if is_near_cam is None else str(is_near_cam)
        # Left blank without watch marks, which is what makes the counter
        # simply not appear on an audio-only game.
        sheet_row["score_white"] = score.white if score else ""
        sheet_row["score_black"] = score.black if score else ""
        sheet_row["score_flip_seconds"] = f"{score.flip_seconds:.2f}" if score and score.flip_seconds is not None else ""
        sheet_row["score_flip_team"] = score.flip_team if score else ""
        sheet_row["gemini_score"] = description.score if description else ""
        sheet_row["goal_this_end"] = (
            "" if description is None or description.goal_this_end is None else str(description.goal_this_end)
        )
        sheet_row["gemini_caption"] = description.caption if description else ""
        sheet_row["gemini_description"] = description.description if description else ""
        # Blank when unknown: no box is drawn / export falls back to no crop.
        sheet_row["action_region"] = candidate_region(
            camera_mode, is_near_cam, description.action_region if description else None, cfg.crop
        ) or ""
        sheet_row["slomo_center_s"] = "" if slomo is None else f"{slomo:.1f}"
        # What the dot sits on (peak|goal_tap|moment_tap) -> its colour. Blank = no dot.
        sheet_row["slomo_center_source"] = slomo_source
    with open(sheet_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sheet_rows)
    print(f"\nWrote {len(merged)} candidate row(s) + {sheet_path}; now overlaying review clips into {strategy_dir}")

    # Overlay pass AFTER the sheet is safely on disk, so an interrupt here costs
    # only the clips not yet overlaid. One failing clip falls back to the clean
    # clip in out_dir (no ledger entry, so the next run retries it).
    n_done = n_skipped = 0
    failed: list[str] = []
    overlay_tmp = work / "overlay_tmp"
    overlay_tmp.mkdir(parents=True, exist_ok=True)
    for i, (interval, description, slomo, slomo_source, is_near_cam) in enumerate(
        zip(merged, descriptions, slomo_centers, slomo_sources, is_near_cam_goals), start=1
    ):
        clip_file = f"clip_{i:03d}.mp4"
        region = candidate_region(camera_mode, is_near_cam, description.action_region if description else None, cfg.crop)
        signature = review_overlay.overlay_signature(
            interval.start_seconds, interval.end_seconds, region, slomo, cfg.review_overlay, cfg.crop,
            slomo_source,
        )
        final_path = strategy_dir / clip_file
        if review_overlay.step_is_done(ledger, "overlaid", clip_file, signature, final_path):
            n_skipped += 1
            continue
        print(
            f"Overlay {i}/{len(merged)}: {clip_file} region={region or '-'} "
            f"slomo={slomo if slomo is not None else '-'} ({slomo_source or '-'})"
        )
        overlaid_path = overlay_tmp / clip_file
        try:
            review_overlay.overlay_review_clip(
                clean_dir / clip_file, overlaid_path, region, slomo, cfg.crop, cfg.review_overlay, cfg.review, overlay_tmp,
                slomo_source,
            )
            review_overlay.publish_file(overlaid_path, final_path)
            ledger.record("overlaid", clip_file, signature)
            n_done += 1
        except Exception as exc:  # noqa: BLE001 -- one bad clip must not abort the batch
            print(f"WARNING: overlay failed for {clip_file}: {exc} -- publishing the CLEAN clip instead")
            ledger.forget("overlaid", clip_file)
            review_overlay.publish_file(clean_dir / clip_file, final_path)
            failed.append(clip_file)
        finally:
            overlaid_path.unlink(missing_ok=True)

    print(f"Overlay pass: {n_done} encoded, {n_skipped} already done, {len(failed)} failed")
    if failed:
        print(f"*** {len(failed)} clip(s) are in {strategy_dir} WITHOUT overlay ({', '.join(failed[:5])}) -- rerun pre-label to retry ***")
    print(f"\nWrote {len(merged)} candidate clip(s) + {sheet_path} to {strategy_dir}")


_CANONICAL_CLIP_RE = re.compile(r"c(?:lip_)?(\d{3})")


def _canonical_clip_file(name: str) -> str:
    """Recover the canonical ``clip_NNN.mp4`` id from either a canonical name
    or a decorated one (``r01_s4_746a_c002.mp4``). Every decorated name keeps
    a ``c0NN`` token precisely so this is always possible -- that token is
    what makes the rename reversible and keeps the position-keyed describe
    cache, the review sheet, export-picks and telegram-post all resolving to
    one stable identity no matter which naming a given folder is currently in."""
    match = _CANONICAL_CLIP_RE.search(Path(name).stem)
    if match is None:
        raise ValueError(f"Cannot recover a canonical clip id from {name!r}")
    return f"clip_{match.group(1)}.mp4"


def _wall_clock_tag(global_seconds: float, chunks: list[Chunk]) -> str:
    """Time-of-day label (e.g. ``746a``) for a global-timeline offset.

    discover_chunks builds global_start_seconds by accumulating durations
    alone -- an explicit continuous-recording assumption -- so elapsed media
    time drifts from real time by however long the camera was stopped between
    chunks. On the 2026-08-23 game that was 41.5 min of unrecorded time across
    a 110.3 min window (68.8 min of footage), making late clips read ~4.5 min
    early. Re-anchoring through the owning chunk's own filename timestamp
    removes that drift entirely, so the label always matches what a human
    remembers about when something happened."""
    for chunk in chunks:
        if chunk.global_start_seconds <= global_seconds < chunk.global_start_seconds + chunk.duration_seconds:
            stamp = chunk.start_time + timedelta(seconds=global_seconds - chunk.global_start_seconds)
            break
    else:
        last = chunks[-1]
        stamp = last.start_time + timedelta(seconds=last.duration_seconds)
    return stamp.strftime("%I%M%p").lower().replace("am", "a").replace("pm", "p").lstrip("0")


def cmd_name_candidates(cfg: Config, review_dir: str, revert: bool = False) -> None:
    """Rename pre-label candidate clips to ``r01_s4_746a_c002.mp4`` -- review
    rank, Gemini score, wall-clock time, canonical id -- so the folder's
    default A-Z sort *is* the review order (near goals, far goals, moments,
    everything else; within a group Gemini score descending, then game time
    ascending -- see marks.review_sort_key) instead of burying the interesting
    clips among the 2s.

    Renames in place and rewrites ``clip_file`` in both review_sheet.csv and
    descriptions_cache.json in the same pass, so the cache's position-keyed
    consistency check still passes and no Gemini call gets re-paid for. Run
    this only once pre-label has fully finished: rank depends on the score, so
    renaming while describe retries are still filling in nulls would produce a
    ranking that's wrong the moment the next retry lands (hence the
    all-rows-scored guard below).

    ``--revert`` restores canonical ``clip_NNN.mp4`` names, which is what to
    run before re-running pre-label over an already-renamed folder -- pre-label
    re-renders to canonical names and would otherwise leave both namings side
    by side and trip the cache mismatch check."""
    candidates_path = Path(review_dir)
    sheet_path = candidates_path / "review_sheet.csv"
    cache_path = candidates_path / "descriptions_cache.json"
    if not sheet_path.exists():
        raise SystemExit(f"No review_sheet.csv in {candidates_path}")

    with open(sheet_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
        fieldnames = list(rows[0].keys()) if rows else []

    if revert:
        new_names = {row["clip_file"]: _canonical_clip_file(row["clip_file"]) for row in rows}
    else:
        unscored = [row["clip_file"] for row in rows if not row.get("gemini_score")]
        if unscored:
            raise SystemExit(
                f"{len(unscored)} row(s) still have no gemini_score ({', '.join(unscored[:5])}"
                f"{'...' if len(unscored) > 5 else ''}). Rank is derived from the score, so finish "
                "the pre-label describe pass first (re-run it -- the cache only retries failures)."
            )
        chunks = discover_chunks(cfg.input.source_dir)
        # goal_this_end/mark_category only exist on a watch-tagged game's sheet
        # (added 2026-09-06) -- an older or audio-only sheet falls back to the
        # plain score-desc order this always used, unchanged.
        if rows and "goal_this_end" in rows[0] and "mark_category" in rows[0]:
            def _tri_state_bool(value: str) -> bool | None:
                value = value.strip().lower()
                return {"true": True, "false": False}.get(value)

            ranked = sorted(
                rows,
                key=lambda r: marks.review_sort_key(
                    mark_category=r.get("mark_category", ""),
                    gemini_score=int(r["gemini_score"]),
                    goal_this_end=r.get("goal_this_end", "").strip().lower() == "true",
                    start_seconds=float(r["start_seconds"]),
                    is_near_cam_goal=_tri_state_bool(r.get("is_near_cam_goal", "")),
                    is_sync_clap=r.get("is_sync_clap", "").strip().lower() == "true",
                ),
            )
        else:
            ranked = sorted(rows, key=lambda r: (-int(r["gemini_score"]), float(r["start_seconds"])))
        new_names = {}
        for rank, row in enumerate(ranked, start=1):
            clock = _wall_clock_tag(float(row["start_seconds"]), chunks)
            canonical = _canonical_clip_file(row["clip_file"])
            new_names[row["clip_file"]] = (
                f"r{rank:02d}_s{int(row['gemini_score'])}_{clock}_c{canonical[5:8]}.mp4"
            )

    # Two-phase rename: a new name can collide with some *other* clip's current
    # name (re-running after scores changed reshuffles ranks), so park
    # everything under a temp name first rather than clobbering mid-pass.
    staged: list[tuple[Path, Path]] = []
    for old_name, new_name in new_names.items():
        if old_name == new_name:
            continue
        old_path = candidates_path / old_name
        if not old_path.exists():
            print(f"WARNING: {old_name} not found on disk, skipping rename")
            continue
        tmp_path = candidates_path / f".renaming_{new_name}"
        old_path.rename(tmp_path)
        staged.append((tmp_path, candidates_path / new_name))
    for tmp_path, final_path in staged:
        tmp_path.rename(final_path)

    for row in rows:
        row["clip_file"] = new_names.get(row["clip_file"], row["clip_file"])
    with open(sheet_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    if cache_path.exists():
        with open(cache_path, encoding="utf-8") as f:
            entries = json.load(f)
        for entry in entries:
            entry["clip_file"] = new_names.get(entry["clip_file"], entry["clip_file"])
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2)

    action = "Reverted" if revert else "Renamed"
    print(f"{action} {len(staged)} clip(s); updated {sheet_path.name}" + (" + descriptions_cache.json" if cache_path.exists() else ""))
    if not revert:
        for row in sorted(rows, key=lambda r: r["clip_file"])[:10]:
            print(f"  {row['clip_file']}")
        if len(rows) > 10:
            print(f"  ... {len(rows) - 10} more")


def _load_marks(
    marks_csv: str | None, tally_csvs: list[str] | None
) -> tuple[list[marks.Mark], int, str, list[tuple[str, int]]]:
    """Load marks from either the generic marks CSV or one-or-more Tallies
    per-counter exports, returning (active_marks, undone_count, source_label,
    pending_decrements) -- the last is a (category, count) list, empty
    unless a Tallies counter had a decrement with no earlier press to cancel
    (see load_tallies_csv; decrements that do cancel a press are resolved there
    and printed as WARNING lines), for the caller to turn into a hard-to-miss
    gate rather than something only visible in that one run's console output."""
    if tally_csvs:
        per_category: list[marks.Mark] = []
        pending_decrements: list[tuple[str, int]] = []
        for spec in tally_csvs:
            if "=" not in spec:
                raise SystemExit(f"--tally-csv expects CATEGORY=PATH, got {spec!r}")
            category, _, path = spec.partition("=")
            category = category.strip()
            loaded, n_decrements = marks.load_tallies_csv(path, category)
            per_category.extend(loaded)
            if n_decrements:
                pending_decrements.append((category, n_decrements))
        active = marks.merge_tally_marks(per_category)
        # Decrements were already applied per counter inside load_tallies_csv
        # (2026-11-08), so there's nothing for the global undo stack to do;
        # pending_decrements carries only the unresolvable ones.
        return active, 0, ", ".join(s.split("=", 1)[1] for s in tally_csvs), pending_decrements

    raw_marks = marks.load_marks_csv(marks_csv)
    active = marks.resolve_undos(raw_marks)
    return active, len(raw_marks) - len(active), str(marks_csv), []


def cmd_ingest_marks(
    cfg: Config,
    marks_csv: str | None,
    tally_csvs: list[str] | None,
    out: str | None,
    final_score: str | None,
    clock_offset: float,
) -> None:
    chunks = discover_chunks(cfg.input.source_dir)
    active_marks, undone, source_label, pending_decrements = _load_marks(marks_csv, tally_csvs)

    merged, _traces = _run_detection(cfg, chunks)
    audio_peaks = [p for interval in merged for p in interval.peaks]

    resolved = marks.resolve_marks(active_marks, chunks, audio_peaks, cfg.marks, cfg.timeline, clock_offset)
    # Same union+extend pre-label will do, run here too (still no render, no
    # API calls) so a tap that will end up outside its own clip -- and so
    # falls back to a midpoint flip instead of a visible one -- is caught
    # before committing to the render (2026-09-08, after Sep-06 posting
    # surfaced this).
    combined = marks.union_with_audio_detailed(merged, resolved)
    marks.extend_for_score_flip(combined, cfg.marks)
    outside = marks.marks_outside_their_clip(combined)

    # Clap sync: measured against whatever offset is already applied, so a
    # correctly-corrected run should report ~0 residual.
    sync = marks.measure_clock_offset(resolved, audio_peaks, cfg.marks.sync_window_seconds)
    if sync is not None:
        print(
            f"\nClap sync (moment mark seq={sync.mark.mark.sequence}): mark at "
            f"{sync.mark.global_seconds:.1f}s, clap peak at {sync.peak.time_seconds:.1f}s "
            f"-> residual offset {sync.offset_seconds:+.1f}s"
        )
        if abs(sync.offset_seconds) > 2.0:
            print(
                f"  Re-run with --clock-offset-seconds {clock_offset + sync.offset_seconds:+.1f} to correct every "
                "mark. (DJI filename timestamps are 1s-resolution, so anything within ~2s is noise, not skew.)"
            )
    elif any(r.mark.category == "moment" for r in resolved):
        print(
            f"\nClap sync: no audio peak within {cfg.marks.sync_window_seconds:.0f}s of the first moment mark. "
            "Either the clap wasn't detected, or the clock skew exceeds that window (check the camera RTC sync)."
        )
    else:
        print("\nClap sync: no moment mark found -- clock skew unmeasured for this game.")

    n_peak = sum(1 for r in resolved if r.anchor == "audio_peak")
    n_fixed = sum(1 for r in resolved if r.anchor == "fixed_window")
    n_gap = sum(1 for r in resolved if r.anchor == "unrecorded_gap")
    print(f"{source_label} -> {len(active_marks)} active mark(s) ({undone} undone)")
    print(f"  {n_peak} snapped to an existing audio peak (audio would likely have found these anyway)")
    print(f"  {n_fixed} had no nearby audio peak -- fixed-window fallback (this IS the recall gain)")
    if n_gap:
        print(f"  {n_gap} landed in an UNRECORDED GAP between chunks -- marked but not recorded, no clip possible")
    if outside:
        print(
            f"  {len(outside)}/{n_peak} audio-corroborated tap(s) land OUTSIDE their own clip even after "
            f"extension -- these fall back to a midpoint flip (not the tap) and never visibly change the score:"
        )
        for o in outside:
            where = "before it starts" if o.distance_seconds < 0 else "after it ends"
            print(f"    seq={o.mark.mark.sequence:>3} {o.mark.mark.category:<10} {abs(o.distance_seconds):.1f}s {where}")

    for r in resolved:
        local = r.mark.timestamp.astimezone(marks.RECORDING_TZ)
        if r.global_seconds is None:
            print(f"  seq={r.mark.sequence:>3} {r.mark.category:<10} {local:%H:%M:%S}  -> UNRECORDED GAP")
        else:
            print(
                f"  seq={r.mark.sequence:>3} {r.mark.category:<10} {local:%H:%M:%S}  -> global={r.global_seconds:8.1f}s "
                f"[{r.anchor:<12}] window=({r.interval.start_seconds:.1f}, {r.interval.end_seconds:.1f})"
            )

    white = sum(1 for r in active_marks if r.category == "white_goal")
    black = sum(1 for r in active_marks if r.category == "black_goal")
    print(f"\nWatch tally: white {white} - black {black}")
    if final_score:
        print(f"Confirm final score was {final_score} -- a mismatch means presses were missed or mis-tapped.")
    if pending_decrements:
        total = sum(c for _, c in pending_decrements)
        detail = ", ".join(f"{category}: {count}" for category, count in pending_decrements)
        print(
            f"\n*** {total} UNRESOLVABLE decrement(s) ({detail}) -- no earlier press in that counter to cancel, "
            "so this tally may be off. Ask Kaveh what each decrement was meant to undo before trusting it in "
            "Step 1/3/4. ***"
        )

    if out:
        out_path = Path(out)
        marks.write_ingest_report_csv(resolved, out_path)
        print(f"\nWrote {out_path}")


def _parse_goal_box(text: str | None) -> tuple[float, float, float, float] | None:
    if text is None:
        return None
    try:
        x0, y0, x1, y1 = (float(part) for part in text.split(","))
    except ValueError:
        raise SystemExit(f"--goal-box expects x0,y0,x1,y1 as frame fractions, got {text!r}") from None
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise SystemExit(f"--goal-box fractions must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1, got {text!r}")
    return x0, y0, x1, y1


def cmd_infer_camera(cfg: Config, out_dir: str | None, n_frames: int, goal_box: str | None) -> None:
    chunks = discover_chunks(cfg.input.source_dir)
    override = _parse_goal_box(goal_box)
    results: list[camera_position.ChunkResult] = []
    for chunk in chunks:
        source = chunk.lrf_path or chunk.mp4_path
        print(f"Sampling chunk #{chunk.sequence}: {source.name} ({n_frames} frames)")
        frames = camera_position.sample_frames(source, chunk.duration_seconds, n_frames)
        results.append(camera_position.analyse_chunk(frames, chunk.sequence, source.name, override))

    game = camera_position.infer_game(results, chunks)
    halftime = game.halftime_seconds

    print(f"\n{'chunk':>5} {'start':>8} {'frames':>6} {'votes':>5} {'white':>5} {'other':>5} {'white%':>6}  {'goal':<11} verdict")
    by_seq = {c.sequence: c for c in chunks}
    for r in game.chunks:
        chunk = by_seq[r.sequence]
        pct = "-" if r.white_fraction is None else f"{r.white_fraction:.0%}"
        locator = r.goal.locator if r.goal else "none"
        half = "" if halftime is None else (" [H2]" if chunk.global_start_seconds >= halftime else " [H1]")
        print(
            f"{r.sequence:>5} {chunk.start_time:%H:%M:%S} {r.n_frames:>6} {r.n_votes:>5} {r.white_votes:>5} "
            f"{r.nonwhite_votes:>5} {pct:>6}  {locator:<11} {r.verdict}{half}"
            + (f"  ({r.reason})" if r.reason else "")
        )

    where = "no halftime gap detected" if halftime is None else f"halftime at global {halftime:.0f}s"
    print(f"\nHalves: first={game.first_half}, second={game.second_half} ({where}); swap as expected: {game.flip_as_expected}")
    print(f"Confidence: {game.confidence}")
    for warning in game.warnings:
        print(f"  WARNING: {warning}")
    if game.near_cam_team_first_half == "inconclusive":
        print("\nSuggested --near-cam-team-first-half: INCONCLUSIVE -- look at the contact sheet and/or ask Kaveh.")
    else:
        print(
            f"\nCamera is behind {game.behind_goal_first_half}'s goal in the first half, so it captures "
            f"{game.near_cam_team_first_half}'s shots.\nSuggested: --near-cam-team-first-half "
            f"{game.near_cam_team_first_half}"
        )

    target = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="infer_camera_"))
    target.mkdir(parents=True, exist_ok=True)
    sheet_path = target / "camera_contact_sheet.png"
    camera_position.contact_sheet(game.chunks).save(sheet_path)
    print(f"Contact sheet (green = voted white, magenta = not-white, yellow = goal): {sheet_path}")
    print("Eyeball it before trusting the suggestion: the boxed person should be the one at the near goal.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sunday Soccer Highlights Engine")
    parser.add_argument("--config", type=str, default=None, help="Path to a config YAML file (default: config/default.yaml)")
    parser.add_argument("--source-dir", type=str, default=None, help="Override input.source_dir")
    parser.add_argument(
        "--strategy", type=str, default=None, choices=["rms_energy", "onset_flux", "combined"], help="Override detection.strategy"
    )

    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("detect", help="Detect peaks only; writes events.json + a debug plot")
    subparsers.add_parser("render", help="Detect peaks and produce highlight clips/reel")
    subparsers.add_parser("batch-review", help="Run all named strategies, render small review clips + skim + negatives")
    review_sheet_parser = subparsers.add_parser(
        "review-sheet", help="(Re)generate fillable review_sheet.csv files from batch-review output"
    )
    review_sheet_parser.add_argument(
        "--prior-root",
        type=str,
        default=None,
        help="Path to a previous round's review_root (e.g. output/review_round1); "
        "when given, each new clip gets a guess/guess_basis column from time-overlap with those labels",
    )
    subparsers.add_parser("score", help="Compute precision/recall/F1 per strategy from filled-in review_sheet.csv files")
    export_parser = subparsers.add_parser(
        "export", help="Detect, then re-encode each highlight from the full-res source at export.* settings (for sharing)"
    )
    export_parser.add_argument(
        "--out-dir", type=str, default=None, help="Override export.dir (where the compressed highlight_NNN.mp4 files go)"
    )
    export_parser.add_argument(
        "--no-burn-in-time",
        action="store_true",
        help="Disable the burned-in wall-clock time-of-day overlay (on by default via export.burn_in_time)",
    )
    exposure_parser = subparsers.add_parser(
        "exposure-check",
        help="Report which picks are too dark and print the pick lines with `bright` added (run before export)",
    )
    exposure_parser.add_argument(
        "--review-sheet", required=True, help="Path to the review_sheet.csv containing the picked rows"
    )
    exposure_source = exposure_parser.add_mutually_exclusive_group(required=True)
    exposure_source.add_argument("--picks-file", help="Same pick file export-picks takes")
    exposure_source.add_argument("--picks", help="Same inline syntax as export-picks' --picks")
    exposure_parser.add_argument("--no-crop", action="store_true", help="Measure the full frame unless a pick says crop=...")
    export_picks_parser = subparsers.add_parser(
        "export-picks",
        help="Re-encode a user-specified subset of an existing review_sheet.csv's rows (by clip_file) "
        "from the full-res source at export.* settings -- for exporting just the final hand-picked clips",
    )
    export_picks_parser.add_argument(
        "--review-sheet", required=True, help="Path to the review_sheet.csv containing the picked rows"
    )
    picks_source = export_picks_parser.add_mutually_exclusive_group(required=True)
    picks_source.add_argument(
        "--clips", help="Comma-separated clip_file names to export, e.g. clip_055.mp4,clip_057.mp4"
    )
    picks_source.add_argument(
        "--picks-file",
        help="Text file, one pick per line: '<rank> [crop=left|center|right|near|far|wide|full] [trim=N|trim=A-B] [extend=N] [slomo|slomo=A-B|slomo=A-B@S|slomo@S] [stitch=A-B@CROP[@S]] [bright]' "
        "(e.g. 'r05 crop=left', 'r07 slomo=6.5-9', 'r09 slomo=4-7@0.5 crop=full', 'r04 trim=58', 'r01 slomo trim=0-25', "
        "'r23 extend=6', 'r55 stitch=20-26@far@0.5'); '#' comments and blank lines ignored",
    )
    picks_source.add_argument(
        "--picks", help="Same syntax as --picks-file, inline, picks separated by ';' (e.g. \"r03; r05 crop=left\")"
    )
    export_picks_parser.add_argument(
        "--no-crop",
        action="store_true",
        help="Ignore the sheet's action_region (export full frame unless a pick says crop=...)",
    )
    export_picks_parser.add_argument(
        "--out-dir", type=str, default=None, help="Override export.dir (where the compressed clips go)"
    )
    export_picks_parser.add_argument(
        "--crf", type=int, default=None, help="Override export.crf (higher = smaller file/lower quality), e.g. for a Telegram-size-limited copy"
    )
    export_picks_parser.add_argument(
        "--no-burn-in-time",
        action="store_true",
        help="Disable the burned-in wall-clock time-of-day overlay (on by default via export.burn_in_time)",
    )
    export_picks_parser.add_argument(
        "--no-ticker",
        action="store_true",
        help="Export without the broadcast caption bar and logos (on by default via export.ticker.enabled)",
    )
    telegram_post_parser = subparsers.add_parser(
        "telegram-post",
        help="Post a user-specified subset of already-exported clips (by clip_file) to a Telegram group via sendVideo. "
        "Sends no message text (the caption is burned into the video). Tracks sent clips to avoid double-posting.",
    )
    telegram_post_parser.add_argument(
        "--review-sheet", required=True, help="Path to the review_sheet.csv containing the picked rows (for game order)"
    )
    telegram_post_parser.add_argument(
        "--captions",
        action="store_true",
        help="Attach each clip's Farsi gemini_caption as message text, e.g. for --no-ticker exports",
    )
    telegram_post_parser.add_argument(
        "--clips-dir", required=True, help="Directory containing the already-exported clip files (e.g. export-picks' --out-dir)"
    )
    telegram_post_parser.add_argument(
        "--clips", required=True, help="Comma-separated clip_file names to post, e.g. clip_055.mp4,clip_057.mp4"
    )
    telegram_post_parser.add_argument(
        "--dry-run", action="store_true", help="Validate files/captions/credentials and print what would be sent, without posting"
    )
    telegram_post_parser.add_argument(
        "--silent", action="store_true", help="Send without a notification sound/buzz for the group (night posting)"
    )
    telegram_message_parser = subparsers.add_parser(
        "telegram-message",
        help="Post a one-off plain-text announcement to the Telegram group (no video attachment) via sendMessage.",
    )
    telegram_message_parser.add_argument(
        "--text", default=None, help="Message text (prefer --text-file for non-ASCII/Farsi to avoid shell encoding issues)"
    )
    telegram_message_parser.add_argument(
        "--text-file", default=None, help="Path to a UTF-8 file containing the message text (takes priority over --text)"
    )
    telegram_message_parser.add_argument(
        "--dry-run", action="store_true", help="Validate credentials and print what would be sent, without posting"
    )
    telegram_message_parser.add_argument(
        "--silent", action="store_true", help="Send without a notification sound/buzz for the group (night posting)"
    )
    golden_score_parser = subparsers.add_parser(
        "golden-score", help="Score the current --strategy/config against a pre-built golden event set (no rendering)"
    )
    golden_score_parser.add_argument(
        "--golden-events",
        type=str,
        default="testdata/golden_events.json",
        help="Path to a golden_events.json (default: testdata/golden_events.json)",
    )
    golden_score_parser.add_argument(
        "--vision",
        action="store_true",
        help="Also run the Phase 2 vision refinement pass and print its score alongside the audio-only one "
        "(calls the Claude API; requires vision.api_key_env, default ANTHROPIC_API_KEY, to be set)",
    )
    vision_highlights_parser = subparsers.add_parser(
        "vision-highlights",
        help="Detect, classify+caption each candidate with peak-anchored vision frames, "
        "render only the survivors as clips named '{seconds} - caption.mp4' "
        "(fast review-quality by default; --full-quality for the real 4K delivery encode)",
    )
    vision_highlights_parser.add_argument(
        "--full-quality",
        action="store_true",
        help="Render kept clips with cfg.export (4K/CRF18) instead of the fast cfg.review default. "
        "Slow and CPU-heavy -- don't run alongside another render job on this hardware.",
    )
    vision_compare_parser = subparsers.add_parser(
        "vision-compare",
        help="Classify every candidate via --provider {claude,gemini}, cache verdicts, sweep "
        "drop_confidence_threshold offline against the golden set -- pure measurement, no rendering",
    )
    vision_compare_parser.add_argument("--provider", choices=["claude", "gemini"], required=True)
    vision_compare_parser.add_argument(
        "--tag", required=True, help="Label for this run's verdict cache, e.g. 'claude-existing-prompt'"
    )
    vision_compare_parser.add_argument(
        "--golden-events", default="testdata/golden_events.json", help="Path to a golden_events.json"
    )
    label_audit_parser = subparsers.add_parser(
        "label-audit",
        help="Audit output/review/*'s existing human labels against a fresh Gemini description + Claude "
        "judge for each clip; render flagged (disagreeing) clips, write a full CSV report",
    )
    label_audit_parser.add_argument(
        "--limit", type=int, default=None, help="Only process the first N labeled rows (for a quick smoke test)"
    )
    pre_label_parser = subparsers.add_parser(
        "pre-label",
        help="Detect candidates in a brand-new recording, render small/fast clips, generate a Gemini "
        "description for each, and write a fillable review_sheet.csv (+events.json) for a first labeling pass",
    )
    pre_label_parser.add_argument(
        "--out-dir",
        required=True,
        help="Where to write events.json/clips/review_sheet.csv, flat -- the game's Review\\ folder",
    )
    pre_label_parser.add_argument(
        "--fps",
        type=int,
        default=None,
        help="Override Gemini describe-call fps sampling (default: generate_description's own default, currently 15 "
        "-- set 2026-08-30 by explicit request, not a re-swept value; 10 was the last sweep-validated default)",
    )
    pre_label_parser.add_argument(
        "--lrf-cache-dir",
        default=None,
        help="Redirect heavy .LRF reads to a local copy in this directory (source_dir's .MP4 files are still "
        "used for chunk discovery/duration, a small fast read) -- for an unreliable network/cloud source_dir",
    )
    pre_label_parser.add_argument(
        "--marks-csv", default=None, help="Union live-tagged marks (generic CSV) with the audio candidates"
    )
    pre_label_parser.add_argument(
        "--tally-csv",
        action="append",
        default=None,
        metavar="CATEGORY=PATH",
        help="Union live-tagged marks from a Tallies per-counter export, e.g. white_goal='.../white goal.csv'. "
        "Repeat once per counter. Adds a `source` column (audio/both/mark) to the review sheet",
    )
    pre_label_parser.add_argument(
        "--clock-offset-seconds",
        type=float,
        default=0.0,
        help="Seconds to add to every mark for watch-vs-camera clock skew (measure it first with ingest-marks)",
    )
    pre_label_parser.add_argument(
        "--near-cam-team-first-half",
        default=None,
        choices=["white", "black"],
        help="Which team's SHOTS the camera captures in the FIRST half, i.e. the attacking team -- the "
        "OPPOSITE of the team whose own goal the camera is behind (camera behind white's goal -> pass black). "
        "Swaps automatically after the auto-detected halftime gap. Drives review order's near-field-goal check ahead of Gemini's "
        "goal_this_end for any genuine goal tap. Omit to fall back to goal_this_end, same as before 2026-09-07",
    )
    pre_label_parser.add_argument(
        "--halftime-seconds",
        type=float,
        default=None,
        help="Global-timeline second where the second half starts, for a continuous recording with no gap between "
        "chunks at halftime (the auto-detector then picks a meaningless filename-rounding gap). Find it on a "
        "contact sheet; any second inside the empty-field stretch works",
    )
    pre_label_parser.add_argument(
        "--camera-position",
        default="end",
        choices=["end", "center"],
        help="Where the camera sits: `end` (default; next to one goal, far end unseen) or `center` (midfield on "
        "the sideline, both goals visible). `center` rewrites the Gemini prompt to 'either end', makes every "
        "genuine goal tap review tier 1, and cannot be combined with --near-cam-team-first-half",
    )
    pre_label_parser.add_argument(
        "--no-sync-clap",
        action="store_true",
        help="Treat NO mark as the kickoff clap-sync tap (default: the chronologically-first `moment` is assumed "
        "to be the clap and loses its review boost). Use for a game with no clap",
    )
    pre_label_parser.add_argument(
        "--work-dir",
        default=None,
        help="Local scratch dir for clean clips + the resume ledger (default: a stable folder under the system "
        "temp dir, derived from --out-dir). Keep it off Google Drive",
    )

    name_candidates_parser = subparsers.add_parser(
        "name-candidates",
        help="Rename pre-label candidates to r<rank>_s<score>_<wallclock>_c<id>.mp4 so the folder's "
        "default sort is the review order; updates review_sheet.csv + descriptions_cache.json to match",
    )
    name_candidates_parser.add_argument(
        "--review-dir",
        "--candidates-dir",  # deprecated alias, pre-2026-10-12 spelling
        dest="review_dir",
        required=True,
        help="The game's Review\\ folder (pre-label's --out-dir) to rename in place. --candidates-dir is a "
        "deprecated alias; for pre-2026-10-11 games point this at Tests\\pre_label\\candidates",
    )
    name_candidates_parser.add_argument(
        "--revert",
        action="store_true",
        help="Restore canonical clip_NNN.mp4 names (run this before re-running pre-label on a renamed folder)",
    )

    ingest_marks_parser = subparsers.add_parser(
        "ingest-marks",
        help="Report-only: map a wall-clock marks CSV onto the recording timeline, classify each mark "
        "as audio-peak-snapped/fixed-window/unrecorded-gap, print the white/black tally checksum",
    )
    ingest_marks_parser.add_argument(
        "--marks-csv", default=None, help="CSV with timestamp (ISO 8601 + UTC offset), category, sequence columns"
    )
    ingest_marks_parser.add_argument(
        "--tally-csv",
        action="append",
        default=None,
        metavar="CATEGORY=PATH",
        help="A Tallies app per-counter CSV export, e.g. white_goal='.../white goal.csv'. Repeat once per "
        "counter (Tallies exports one file per counter). Alternative to --marks-csv",
    )
    ingest_marks_parser.add_argument(
        "--out", default=None, help="Optional path to also write the resolved-marks report as a CSV"
    )
    ingest_marks_parser.add_argument(
        "--final-score",
        default=None,
        help="Known final score e.g. '6-4' (white-black), printed alongside the watch tally as a free correctness checksum",
    )
    ingest_marks_parser.add_argument(
        "--clock-offset-seconds",
        type=float,
        default=0.0,
        help="Seconds to add to every mark to correct watch-vs-camera clock skew. Run once without it, read the "
        "clap-sync residual off the report, then re-run with that value (never applied automatically)",
    )

    infer_camera_parser = subparsers.add_parser(
        "infer-camera",
        help="Report-only: infer which team defends the goal the camera sits behind (shirt-colour vote on "
        "sampled .LRF frames) and suggest --near-cam-team-first-half; writes a contact sheet to eyeball",
    )
    infer_camera_parser.add_argument(
        "--out-dir", default=None, help="Where to write camera_contact_sheet.png (default: a new temp dir)"
    )
    infer_camera_parser.add_argument(
        "--frames", type=int, default=36, help="Frames sampled per chunk by seeking (default 36)"
    )
    infer_camera_parser.add_argument(
        "--goal-box",
        default=None,
        metavar="X0,Y0,X1,Y1",
        help="Near goal's box as frame fractions, e.g. 0.05,0.45,0.25,0.8 -- only when the automatic "
        "red/white goal locator finds nothing",
    )

    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.source_dir:
        cfg.input.source_dir = args.source_dir
    if args.strategy:
        cfg.detection.strategy = args.strategy

    if args.command == "detect":
        cmd_detect(cfg)
    elif args.command == "render":
        cmd_render(cfg)
    elif args.command == "batch-review":
        cmd_batch_review(cfg)
    elif args.command == "review-sheet":
        cmd_review_sheet(cfg, args.prior_root)
    elif args.command == "score":
        cmd_score(cfg)
    elif args.command == "export":
        cmd_export(cfg, args.out_dir, burn_in_time=not args.no_burn_in_time)
    elif args.command == "exposure-check":
        pick_text = Path(args.picks_file).read_text(encoding="utf-8-sig") if args.picks_file else args.picks
        cmd_exposure_check(cfg, args.review_sheet, pick_text, use_sheet_crop=not args.no_crop)
    elif args.command == "export-picks":
        if args.picks_file:
            pick_text = Path(args.picks_file).read_text(encoding="utf-8-sig")
        elif args.picks:
            pick_text = args.picks
        else:
            pick_text = "\n".join(c.strip() for c in args.clips.split(",") if c.strip())
        cmd_export_picks(
            cfg,
            args.review_sheet,
            pick_text,
            args.out_dir,
            args.crf,
            burn_in_time=not args.no_burn_in_time,
            use_sheet_crop=not args.no_crop,
            ticker=not args.no_ticker,
        )
    elif args.command == "telegram-post":
        cmd_telegram_post(
            cfg,
            args.review_sheet,
            args.clips_dir,
            [c.strip() for c in args.clips.split(",")],
            args.dry_run,
            args.silent,
            captions=args.captions,
        )
    elif args.command == "telegram-message":
        cmd_telegram_message(cfg, args.text, args.text_file, args.dry_run, args.silent)
    elif args.command == "golden-score":
        cmd_golden_score(cfg, args.golden_events, args.vision)
    elif args.command == "vision-highlights":
        cmd_vision_highlights(cfg, args.full_quality)
    elif args.command == "vision-compare":
        cmd_vision_compare(cfg, args.provider, args.tag, args.golden_events)
    elif args.command == "label-audit":
        cmd_label_audit(cfg, args.limit)
    elif args.command == "pre-label":
        if args.marks_csv and args.tally_csv:
            raise SystemExit("Pass at most one of --marks-csv or --tally-csv")
        cmd_pre_label(
            cfg,
            args.out_dir,
            args.lrf_cache_dir,
            args.fps,
            args.marks_csv,
            args.tally_csv,
            args.clock_offset_seconds,
            args.near_cam_team_first_half,
            args.camera_position,
            args.no_sync_clap,
            args.work_dir,
            args.halftime_seconds,
        )
    elif args.command == "name-candidates":
        cmd_name_candidates(cfg, args.review_dir, args.revert)
    elif args.command == "ingest-marks":
        if bool(args.marks_csv) == bool(args.tally_csv):
            raise SystemExit("Pass exactly one of --marks-csv or --tally-csv")
        cmd_ingest_marks(
            cfg, args.marks_csv, args.tally_csv, args.out, args.final_score, args.clock_offset_seconds
        )
    elif args.command == "infer-camera":
        cmd_infer_camera(cfg, args.out_dir, args.frames, args.goal_box)


if __name__ == "__main__":
    main()
