# Design: broadcast caption ticker on exported clips

Date: 2026-11-29. Status: approved by Kaveh 2026-11-29.

## Intent

Exported clips should look like a sports broadcast: the Gemini Farsi caption
scrolls along the bottom inside a channel-branded bar. Viewers read the
commentary while watching; Gemini's mistakes are part of the fun.

## Goals / non-goals / anti-goals

- Goals: rolling caption, channel logo, headline tag, corner logo, goal tag;
  on by default for `export-picks` and `seg_render.py`.
- Non-goals: review clips, Telegram post captions (both unchanged). The
  timelapse gets the corner logo only (added by Kaveh after approval, same day).
- Anti-goals: a caption proofreading gate; a second re-encode of a clip;
  covering the action; giving a goal away before the score changes.

## Constraints

- Weak laptop; exports already run far slower than realtime. Measure one real
  clip with and without the ticker; more than +15% encode time must be fixed.
- Pillow here cannot shape Persian. ffmpeg `drawtext` can.
- `drawtext` assumes a left-to-right paragraph. **Every Persian string must be
  wrapped in U+202B ... U+202C**, otherwise end punctuation and leading Latin
  words land on the wrong end (reproduced; U+200F alone is not enough).
- Captions are model output: pass them through `textfile=` with
  `expansion=none`, never inside the filter string. Strip line breaks, control
  characters and glyphs the font lacks (emoji).
- Public repo: no video frames or personal data in committed files.

## Approaches

1. **Composite inside the existing share encode (chosen).** Static chrome and a
   shaped caption strip are pre-rendered to PNG; ffmpeg moves the strip with a
   time expression and clips it to the bar. One encode generation; same pattern
   as the scoreboard.
2. `drawtext` with an animated `x`: less code, but no clean clipping inside a
   floating bar and the text is reshaped every frame.
3. Separate pass over finished clips: leaves `render.py` alone, but costs a
   second generation loss and encode, which the project already ruled out.

## Look (decided with samples)

Geometry is authored for a 2560 px wide frame and scales with output width.
Colours are the scoreboard's dark panel, gold `(233,186,48)` and white.

- **Bar:** 98 px high, 28 px from the sides and bottom, 6 px corner radius,
  vertical gradient `(34,40,56,238)` to `(7,9,14,238)`, 3 px faint top
  highlight, 7 px gold bottom edge.
- **Caption:** Vazirmatn SemiBold 66 px, near white, no icon.
- **Logo block:** gold, slanted left edge, 142 px high, flush with the right and
  bottom margins. Holds a two-line wordmark `فوتبال` / `یکشنبه` (Vazirmatn Bold)
  and the L2 mark (ball with three speed stripes), drawn in code.
- **Headline tag:** 54 px slanted tab on top of the bar, tucked against the logo
  block. White, `گزارش هوشمند`, with the Gemini sparkle at its right.
- **Goal tag:** same tab in red `(206,38,48)` with a white sparkle:
  `گل برای تیم سفید!` or `گل برای تیم مشکی!`.
- **Corner logo:** the mark and wordmark on the dark panel, top right, same
  height and top inset as the scoreboard.
- The REPLAY badge (top left) is unaffected.

## Behaviour

- Caption moves **left to right** at **325 px/s** (at 2560 wide), so the start
  of the sentence enters first. It starts just off screen when the clip starts,
  passes under the logo block, and repeats after a short gap.
- It is clipped to the area between the bar's left padding and the logo block.
- Position depends on **output time of the whole clip**: continuous across chunk
  boundaries, `seg_render.py` segments and replays. In slow-motion replays it
  keeps normal speed.
- Goal tag follows the scoreboard: it turns red on the same frame the score
  changes, using the same score data as the board for that piece (replays
  included). Clips without a score never show it.
- Caption text is the picked row's `gemini_caption` (review or post sheet).
  Blank caption: no bottom package; the corner logo stays.
- No truncation. Very long captions (past games: median 53, 95th percentile 75,
  maximum 183 characters) may not finish a pass in a short clip.
- `--no-ticker` on both export paths (and `export.ticker.enabled: false`) turns
  off every new overlay; the filter graph is then exactly today's.

## How it fits the code

- New module (suggested `soccer_highlights/ticker.py`): layout, chrome PNGs,
  caption strip, filter-graph stages. Cache PNGs by content hash as
  `scoreboard.chrome_png` does.
- `render._encode_piece` composites after scale/crop, and for replays after
  `setpts`/`fps` (like the REPLAY badge). It needs the piece's output-time
  offset, which differs from the existing source-time `clip_offset`.
- `render_export_clip` and `seg_render.py` compute that offset;
  `seg_render.py` adds caption and ticker settings to `plan.json` so a change
  discards stale segments.
- Config: `export.ticker` (enabled, speed, wordmark lines, tag texts, fonts).
- Fonts: commit Vazirmatn v33.003 SemiBold and Bold with `OFL.txt` under
  `assets/fonts/`.
- Tests: layout scaling, bidi wrapping and sanitising, scroll position across
  pieces and replays, goal-tag timing, `plan.json` invalidation, disabled path
  unchanged; one real short export checked by sampled frames.
- Update `processing.md` Step 4 and `SKILL.md`.

## Left to the builder

Exact paddings and gap length, filter-graph construction, cache layout, and the
sparkle and ball drawing details (match the approved samples).

## My calls (correct any)

- Goal tag included (offered as optional; read as accepted).
- Black team is `مشکی` in the tag.
- ~~Timelapse stays unbranded.~~ Changed 2026-11-29: corner logo on the
  timelapse, applied in its final mux.
- One switch turns the whole package off.
