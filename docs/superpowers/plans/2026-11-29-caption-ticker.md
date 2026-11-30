# Broadcast Caption Ticker Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `export-picks` and `seg_render.py` burn a channel-branded bar with a left-to-right scrolling Farsi caption, a goal tag and a corner logo into the share clips.

**Architecture:** `brand.py` draws pixels (Pillow + ffmpeg text shaping), `ticker.py` owns layout, caption cleaning, motion/tag timing and PNG caching, `render.py` composites inside the existing encode: static layers on footage time (before `setpts`), the caption on output time (after it).

**Tech Stack:** Python 3.11+, Pillow, fontTools (glyph coverage), ffmpeg 8.1.2, pytest.

**Spec:** `docs/superpowers/specs/2026-11-29-caption-ticker-design.md`

## Global Constraints

- Geometry is authored for a 2560 px wide frame and scales with output width.
- Bar 98 px high, 28 px side/bottom margin, 6 px radius, gradient `(34,40,56,238)`→`(7,9,14,238)`, 3 px highlight `(255,255,255,70)`, 7 px gold `(233,186,48)` bottom edge.
- Logo block 142 px, slanted left edge, gold; tag 54 px; goal tag red `(206,38,48)`; sparkle 40 px.
- Caption: Vazirmatn SemiBold 66 px, `(247,249,252)`; speed 325 px/s at 2560; repeat gap 150 px.
- Strings: `فوتبال` / `یکشنبه`, `گزارش هوشمند`, `گل برای تیم سفید!`, `گل برای تیم مشکی!`.
- Every Persian string is wrapped in U+202B … U+202C; text reaches ffmpeg only via `textfile=` with `expansion=none`.
- With the ticker off (or no caption argument), ffmpeg arguments are byte-for-byte today's; existing tests pass unmodified.
- One encode generation. Encode time with the ticker at most +15% on a real clip.
- Public repo: no video frames or personal data in committed files.
- No commits (Kaveh commits only on request); leave changes in the working tree.
- Run tests: `./.venv/Scripts/python.exe -m pytest -q` with the ffmpeg bin dir on `PATH`.

## Review Focus

- Caption containing `%{pts}`, `'`, `:`, `\`, `,` or `;` renders literally and never breaks the filter graph (Task 1).
- Caption with emoji, newlines or bidi control characters is cleaned; ZWNJ (U+200C) survives (Task 1).
- Caption that is empty after cleaning behaves like a blank one: corner logo only (Task 2).
- A 400-character caption and a 1280 px output width both render, with a positive text window (Task 2).
- A missing font or failed text shaping stops `export-picks` before the first frame is encoded (Task 5).

---

### Task 1: Fonts, config and text handling

**Files:**
- Create: `assets/fonts/Vazirmatn-SemiBold.ttf`, `assets/fonts/Vazirmatn-Bold.ttf`, `assets/fonts/OFL.txt` (from `rastikerdar/vazirmatn` tag `v33.003`)
- Create: `src/soccer_highlights/brand.py`
- Modify: `src/soccer_highlights/config.py` (`ExportConfig`), `pyproject.toml` (add `fonttools`)
- Test: `tests/test_ticker.py`

**Interfaces — Produces:**
- `config.TickerConfig(enabled=True, speed_px_per_second=325.0, repeat_gap_px=150, wordmark_top, wordmark_main, headline, goal_white, goal_black, font_caption="assets/fonts/Vazirmatn-SemiBold.ttf", font_bold="assets/fonts/Vazirmatn-Bold.ttf")`; `ExportConfig.ticker: TickerConfig`
- `brand.font_path(path: str) -> Path` (relative paths resolve against the repo root; missing file raises `FileNotFoundError` naming it)
- `brand.clean_caption(text: str, font: Path) -> str`
- `brand.rtl(text: str) -> str`
- `brand.shape_text(text: str, font: Path, size: int) -> PIL.Image.Image` (mode `L`, cropped to ink; wraps with `rtl`)

- [ ] **Step 1:** Copy the two TTFs from the session scratchpad (or download from the tag) and the tag's `OFL.txt` into `assets/fonts/`.
- [ ] **Step 2: Failing tests**

```python
def test_clean_caption_keeps_zwnj_and_drops_emoji_controls_and_newlines():
    raw = "  می‌رود‮ \U0001F600\nگل‏!  "
    assert brand.clean_caption(raw, FONT) == "می‌رود گل!"

def test_rtl_wraps_in_embedding_marks():
    assert brand.rtl("گل!") == "‫گل!‬"

def test_config_ticker_nested_override(tmp_path):  # yaml export.ticker.enabled: false -> cfg.export.ticker.enabled is False

@needs_ffmpeg
def test_shape_text_renders_filter_metacharacters_literally():
    mask = brand.shape_text("100% %{pts} 'a': b\\c, d; [e]", FONT, 40)
    assert mask.width > 300

@needs_ffmpeg
def test_end_punctuation_is_drawn_on_the_left():
    # leftmost ink column run of "گل!" is the narrow "!" stroke: narrower than 0.3 * size
```

- [ ] **Step 3:** Run `pytest tests/test_ticker.py -v`; expect import failures.
- [ ] **Step 4:** Implement. `clean_caption`: collapse whitespace, drop every `unicodedata` category `C*` character except U+200C/U+200D, drop code points absent from the font's cmap (fontTools), collapse again. `shape_text`: `drawtext` white on a black `lavfi` canvas wide enough for the string, via a UTF-8 temp `textfile`.
- [ ] **Step 5:** Tests pass.

### Task 2: Artwork, layout and cached PNGs

**Files:** Modify `brand.py`; Create `src/soccer_highlights/ticker.py`; Test `tests/test_ticker.py`

**Interfaces**
- Consumes: Task 1; `scoreboard.compute_layout(cfg, frame_width)` for the corner logo's height and inset.
- Produces (`brand`): `ball(d)`, `speed_mark(d, color)`, `sparkle(d, color=None)`, `logo_block(cfg, height, *, on_gold)`, `tag(cfg, text, height, *, goal)`.
- Produces (`ticker`):
  - `TickerLayout(frame_width, margin, bar_width, bar_height, plate_height, block_width, window_x, window_width, caption_y_from_bottom, speed, gap, bug_inset, bug_height)`
  - `compute_layout(cfg: ExportConfig, frame_width: int) -> TickerLayout`
  - `plate_png(cfg, frame_width, team: str) -> Path` (`""` normal tag, `"white"`/`"black"` goal tag; plate = bar + logo block + tag, `bar_width` x `plate_height`)
  - `bug_png(cfg, frame_width) -> Path`
  - `CaptionStrip(path: Path, text_width: int)`; `caption_png(cfg, frame_width, caption: str) -> CaptionStrip | None` — PNG is `window_width + text_width + window_width` wide (transparent padding), `None` when the cleaned caption is empty
  - `settings_digest(cfg: ExportConfig, frame_width: int) -> str`

Look values: the approved mockup (`b_final.py` / `brand_mockups.py` in the session scratchpad): block slant and type sizes scale with block height from 98 px references (slant 34, pad 18, wordmark 34/46, gap 10), mark 0.82 × height; tag slant 26, width = content + 96, right edge at block left + 30; caption window from `margin + 30` to block left − 30, vertically centred on the bar.

- [ ] **Step 1: Failing tests**

```python
def test_layout_at_reference_width():
    lay = ticker.compute_layout(ExportConfig(), 2560)
    assert (lay.margin, lay.bar_width, lay.bar_height, lay.speed) == (28, 2504, 98, 325.0)
    assert lay.window_x == 58 and lay.window_width > 1800

def test_layout_scales_to_half_width():
    lay = ticker.compute_layout(ExportConfig(), 1280)
    assert (lay.margin, lay.bar_height, lay.speed) == (14, 49, 162.5)
    assert lay.window_width > 800

@needs_ffmpeg
def test_plates_and_bug_have_layout_sizes_and_cache_by_content(): ...
@needs_ffmpeg
def test_caption_png_is_padded_by_one_window_each_side():   # width == 2*window + text_width
@needs_ffmpeg
def test_long_caption_is_not_truncated():                    # 400 chars -> text_width > window_width
@needs_ffmpeg
def test_caption_empty_after_cleaning_returns_none():        # "\U0001F600\n" -> None
```

- [ ] **Step 2:** Run; fail. **Step 3:** Implement; cache files in the temp dir keyed by a hash of every pixel input, as `scoreboard.chrome_png` does. **Step 4:** Tests pass.
- [ ] **Step 5:** Composite `plate_png`, `bug_png` and a caption over one frame in a scratch script; view it against the approved mockup.

### Task 3: Motion and goal-tag timing

**Files:** Modify `ticker.py`; Test `tests/test_ticker.py`

**Interfaces — Produces:**
- `scroll_x_expr(text_width: int, window_width: int, speed: float, gap: int, offset: float) -> str` — crop `x` for the padded strip: `max(0, window+text - speed*mod(t+offset, (window+text+gap)/speed))`
- `PlateWindow(team: str, enable: str | None)`; `plate_windows(score: ScoreOverlay | None, piece_start: float, piece_duration: float) -> list[PlateWindow]`

- [ ] **Step 1: Failing tests** (evaluate the expression with `max`/`mod` bound in Python)

```python
# text 1000, window 2000, speed 325, gap 150
assert x(t=0) == 3000                      # strip just off the left edge
assert x(t=1) == 2675                      # moves right as x falls
assert x(t=(2000 + 1000) / 325) == 0       # fully gone off the right
assert x(t=(3000 + 150) / 325) == 3000     # repeats
assert x(t=1, offset=2) == x(t=3, offset=0)

assert plate_windows(None, 0, 5) == [PlateWindow("", None)]
assert plate_windows(ScoreOverlay(1, 0), 0, 5) == [PlateWindow("", None)]
board = ScoreOverlay(1, 0, flip_seconds=3.0, flip_team="black")
assert plate_windows(board, 0, 5) == [PlateWindow("", "lt(t,3.000)"), PlateWindow("black", "gte(t,3.000)")]
assert plate_windows(board, 4, 5) == [PlateWindow("black", None)]
assert plate_windows(board, 0, 2) == [PlateWindow("", None)]
```

- [ ] **Step 2:** Run; fail. **Step 3:** Implement with the same boundaries as `render._score_filters`. **Step 4:** Pass.

### Task 4: Composite in the encode

**Files:** Modify `src/soccer_highlights/render.py` (`_encode_piece`, `encode_replay_piece`, `render_export_clip`); Test `tests/test_ticker_render.py`

**Interfaces**
- Consumes: Tasks 2–3.
- Produces: `render.TickerPiece(caption: str, output_offset: float = 0.0)`; `_encode_piece(..., ticker: TickerPiece | None = None)`; `encode_replay_piece(piece, out_path, cfg, score=None, crop=None, ticker=None)`; `render_export_clip(..., caption: str | None = None)` — `None` = unbranded, `""` = corner logo only.

Graph order: crop/scale → scoreboard → drawtext → plates (enable = footage time) → corner logo → `setpts`,`fps` → REPLAY badge → caption (`crop` with `scroll_x_expr`, then `overlay`). Looped PNG inputs; the caption input also gets `-framerate cfg.fps`. `-t` stays an output option. Branding applies only to `ExportConfig` with `cfg.ticker.enabled`, with or without a scoreboard; without one, audio is mapped explicitly.

- [ ] **Step 1: Failing tests** (recorder for `_run_ffmpeg`; PNG functions monkeypatched to fake paths)

```python
def test_no_ticker_args_identical_to_before()          # ticker=None == omitted, and == enabled=False with a TickerPiece
def test_live_order_plates_before_caption_and_t_is_output_option()
def test_goal_switch_uses_same_enable_as_scoreboard()  # both contain "gte(t,3.000)"
def test_replay_plates_before_setpts_caption_after()
def test_blank_caption_only_adds_corner_logo()
def test_clock_only_game_still_maps_audio_and_brands()
def test_input_indices_with_replay_badge_and_silent_audio()   # every [N:v] refers to the matching -i
def test_export_clip_output_offsets_accumulate_across_chunks_and_replay()
    # slices 5s + 3s, replay 2s source at 0.25x -> offsets [0.0, 5.0, 8.0]
```

- [ ] **Step 2:** Run; fail. **Step 3:** Implement. Offsets are the running sum of each piece's output seconds. **Step 4:** New tests and the whole existing suite pass.

### Task 5: Command line and segmented export

**Files:** Modify `src/soccer_highlights/cli.py` (`cmd_export_picks`, parser, dispatch), `.claude/skills/kaveh_soccer_highlights/scripts/seg_render.py`; Test `tests/test_ticker_render.py`

**Interfaces — Consumes:** Task 4. **Produces:** `--no-ticker` on both commands; `ticker.prepare(cfg: ExportConfig, captions: list[str]) -> None` builds every PNG up front.

`seg_render.py`: `output_offset` = sum of `output_seconds` of all earlier segments (live then replay); `plan["ticker"] = {"caption": ..., "settings": settings_digest(...)}` only when enabled.

- [ ] **Step 1: Failing tests**

```python
def test_export_picks_passes_row_caption_and_no_ticker_passes_none()
def test_export_picks_asset_failure_renders_nothing()   # prepare raises -> render_export_clip never called
def test_seg_render_offsets_run_through_live_and_replay_segments()
def test_seg_render_changed_caption_discards_segments()
def test_seg_render_disabled_plan_has_no_ticker_key()
```

- [ ] **Step 2:** Run; fail. **Step 3:** Implement. **Step 4:** Whole suite passes.

### Task 6: Real render, timing and docs

**Files:** Modify `processing.md` (Step 4), `SKILL.md` (settled decisions)

- [ ] **Step 1:** With no other heavy job running, export one short goal clip from today's sheet with `slomo`, and the same pick with `--no-ticker`, into a scratch dir; record both wall times.
- [ ] **Step 2:** Expected: ticker run ≤ 1.15 × plain run; same duration and frame count ±1.
- [ ] **Step 3:** Sample frames before and after the score flip, mid-replay and at each piece join: caption moving left to right, tag red exactly when the score changes, no jump at joins.
- [ ] **Step 4:** Document the look, `--no-ticker`, the bidi rule and the config keys.
- [ ] **Step 5:** `git status` shows only intended files; no media added.
