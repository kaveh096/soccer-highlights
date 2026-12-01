---
name: kaveh_soccer_highlights
description: Kaveh's end-to-end pipeline for turning Sunday-morning recreational soccer recordings into a shared Telegram highlight reel (audio detection -> Gemini scoring -> manual pick -> export -> post). Use whenever Kaveh mentions Sunday soccer, highlight clips, the review sheet, Gemini scoring/describe, or posting highlights to Telegram.
---

# Kaveh's Sunday Soccer Highlights pipeline

This is Kaveh's personal, home-setup-specific playbook for `C:\dev\soccer-highlights`
(GitHub: `kaveh096/soccer-highlights`). It is not written to be portable to another
user/machine -- paths, hardware notes, and credentials setup are all specific to this
one setup. It exists so a fresh Claude Code session can pick up the recurring weekly
workflow cold, without re-deriving decisions already made and validated over several
prior sessions.

**[processing.md](processing.md)** is the actual weekly pipeline: one-time setup
(already done, reference only) + the recurring flow from raw recording to posted
Telegram clips, with exact commands and folder structure.

**`scripts/`** holds three promoted, reusable helpers. Know which is which:
- `seg_render.py` -- **weekly workflow** (processing.md Step 4). Exports one
  share-quality clip in resumable segments, for clips too long to finish in a
  single run on this laptop. Reach for it whenever a pick is longer than ~15s.
- `timelapse_render.py` -- **weekly workflow, every game** (processing.md Step 6;
  Kaveh, 2026-11-08, was "optional, only on request"). Speeds the whole game
  down to a short clip with the scoreboard/clock burned in. Runs after
  `name-candidates` (Step 1b) and BEFORE Kaveh starts reviewing, as the one heavy
  job at that point.
- `goal_search.py` -- **weekly workflow, only when the tap-vs-Gemini check
  says so** (processing.md Step 1c -> 1d). Scans a stretch of `.LRF` footage
  with Gemini for goals no rendered clip contains (typically a late tap) and
  cuts review clips of the candidates for Kaveh to confirm.

## The one-sentence pipeline

Raw multi-hour DJI recording -> audio peak detection finds candidate moments ->
Gemini watches each candidate and scores it 1-5 for highlight-worthiness (+ writes
an English description and a Farsi caption) -> Kaveh scans the whole ranked sheet
himself and picks the real favorites (score is for *sorting*, not an automatic
cutoff) -> the picks are checked for darkness (brightening is offered, never
automatic) -> they get re-encoded at share quality, with a scoreboard burned into
the video (running score + time of day, or just the time on a game with no watch
marks) and the broadcast ticker scrolling the Farsi caption under it -> posted to
a Telegram group as bare videos (no message text: the caption is already in the
picture).

## Where the deep history lives (don't duplicate it here)

- **`README.md`** (repo root) -- the full technical design history: audio-detection
  Rounds 1-4, the Vision AI (Phase 2) section (Claude vs. Gemini provider comparison,
  label audit, pre-labeling, describe-prompt revision). This is the authoritative
  record of *why* things are the way they are. This skill documents *what to run
  today*; go to README when you need the historical rationale behind a settled
  decision.
- **Claude Code memory** (`project_phase2_vision.md`, `project_soccer_highlights_hardware.md`,
  `project_soccer_highlights_workflow.md`) -- cross-session context that predates
  this skill. Memory can go stale; this skill and the current repo state are more
  authoritative for anything operational.

## Settled decisions -- don't re-litigate without new evidence

- **Audio detection**: `onset_flux` strategy (Round 3/4 in README). Settled;
  rarely worth touching.
- **Vision provider**: Gemini native video for the describe/score pass
  (`generate_description` in `label_audit.py`). Don't re-propose GPT-4o/AWS
  Rekognition/Google Video Intelligence -- already considered and rejected (README).
- **Two separate Gemini/vision code paths exist -- know which one is live:**
  - `label_audit.py`'s `generate_description` / `_DESCRIBE_PROMPT_V2` -- **this is
    the live, production path.** Used by `pre-label`. This is what the whole
    weekly workflow runs on.
  - `vision.py` / `vision_gemini.py`'s `classify_confirm` (Rounds 1-4 experiment,
    `vision-highlights`/`vision-compare` commands) -- **concluded, not part of the
    weekly workflow.** Gemini won that comparison (F1 0.432) but was never wired
    into a production render path; the whole describe/score approach superseded it
    with a different framing (1-5 score instead of binary confirm+caption). Don't
    edit this path expecting it to affect real output, and don't confuse its
    prompts/config with `_DESCRIBE_PROMPT_V2`.
- **The 1-5 score is for sorting/triage, not an automated filter.** Kaveh's actual
  workflow is scanning the whole ranked sheet, not trusting `score>=4` as a hard
  cutoff. Don't design features around a hard threshold without checking this is
  still true.
- **The burned-in goal counter flips at the TAP, not at the goal or the audio
  peak** (Kaveh's explicit call, 2026-09-05 -- don't "fix" it to the peak). A
  broadcast score graphic also lags the goal; tap-anchoring behaves identically
  whether or not audio found a peak, and doubles as feedback on tap speed. Two
  consequences: peak-anchored goal clips are stretched to cover their own tap
  (capped 10s past the peak, `marks.score_flip_cap_seconds`) and so routinely
  exceed the ~15s single-run export limit, and the derived score is worth a
  glance before exporting, since one missed tap shifts every later clip's
  counter. That check is cheap rather than a gate: Kaveh doesn't need to
  remember the final score himself -- a dozen other players will answer over
  Telegram in seconds.
  - **This is the decision most likely to be revisited after 2026-09-06.**
    Kaveh is explicitly open to pivoting the flip to the audio peak if real
    tap timestamps turn out to stretch clips consistently. That pivot is a
    config/policy change in `marks.score_for_interval`, not a rewrite -- so
    gather the evidence (how many clips got extended, by how much) before
    proposing it.
- **The scoreboard is a Pillow-drawn PNG composited by ffmpeg, plus drawtext
  for the parts that change** (`soccer_highlights/scoreboard.py`, design signed
  off 2026-09-05). Chrome (panel, team pills, gold rule) is static and cached;
  the score and clock are `drawtext` on top, since the score flips mid-clip and
  the clock ticks per frame. Two traps live in that split: the score text draws
  **digits only** (the names are already in the PNG's pills), and the panel is
  **measured from the configured clock format** (sizing it for a stand-in string
  runs the clock off the end). Both bit during implementation and both now have
  tests. A game with no marks gets no board at all -- the clock falls back to
  its old standalone box, so audio-only games look exactly as they did.
- **Time-of-day burn-in happens in the final share encode (processing.md Step
  4), never as a separate pass and never at posting time.** `export-picks` /
  `export` / `seg_render.py` all bake the clock in while re-encoding the pick,
  so by the time Step 5's `telegram-post` runs, the clips already carry it --
  posting is a pure upload and must stay that way. On by default;
  `--no-burn-in-time` opts out per invocation. Review/pre-label clips
  deliberately stay clean. Don't add a re-encode step after export to overlay a
  timestamp: that would cost a second full generation loss on this laptop's
  slowest path for something the export encode already does for free.
- **The broadcast ticker is on by default for exports** (Kaveh, 2026-11-29,
  chosen from samples: logo "L2 speed", the network-package layout, Vazirmatn
  SemiBold, 325 px/s left to right, floating small bar, Gemini sparkle in the
  headline tag), plus the corner logo on every game's timelapse. No caption
  proofreading step -- he rejected it. Composited in
  the same share encode, never a second pass. `--no-ticker` opts out
  (processing.md Step 4).
- **The weekly flow is "quick share": `verdict`/`notes` stay blank.** Kaveh
  posts highlights soon after the game, picking clips straight off
  `gemini_score` + `gemini_description`. Don't treat an unlabeled
  `review_sheet.csv` as unfinished or broken, and don't assume a sheet with
  posted clips has ground-truth verdicts in it.
- **`_DESCRIBE_PROMPT_V2` / `gemini-flash-latest` / fps=10 / schema-enforced JSON**
  is the current production default (`generate_description`'s defaults, set
  2026-07-31, validated against 66 hand-labeled clips). **Pro model
  (`gemini-pro-latest`) was a clear regression** -- it doesn't even perceive the
  same clear goals flash does. Don't switch to pro without new evidence.
- **Live tagging (watch marks) is part of the weekly flow as of 2026-09-06.**
  Kaveh wears a Pixel Watch running **Tallies** with three counters --
  `white goal`, `black goal`, `moment` -- and taps during the game, because
  audio detection provably misses real goals in a small no-crowd recreational
  game. **Every game now needs its three tally CSV exports collected into
  `<date>\Raw\` -- ask for them, see processing.md Step 0b.** They cannot be
  recovered after the fact. The marks union with audio candidates (never
  replace them) and produce the `source` column that finally makes recall
  measurable. Settled and not worth re-litigating: phone-side capture
  (Tasker/MacroDroid/BT clicker) is ruled out (no offline queue -- marks get
  lost or wrongly timestamped), the camera position is per-game config rather
  than a watch button, and there is no dedicated sync button (the clap +
  `moment` tap IS the sync).
- **Review order is four tap-driven groups (Kaveh, 2026-11-11): near goals,
  far goals, moments, everything else; inside each, Gemini score descending
  then game time ascending** (`marks.review_tier` / `review_sort_key`; detail in
  processing.md Step 1b). The history below explains why taps, not Gemini,
  decide group membership -- its "tier 1/2/3..." wording predates the
  four-group scheme.
- **Review order trusts taps over Gemini when they actively disagree**
  (Kaveh, 2026-09-07, after reviewing Sep-06's real ranked sheet and finding
  Gemini goal false positives on clips he'd explicitly tapped `moment`, i.e.
  *not* a goal). `marks.review_tier`: a genuine goal tap
  (`white_goal`/`black_goal`) decides tier 1 via `is_near_cam_goal` (the
  per-game camera setup, see below) with Gemini's `goal_this_end` **not
  consulted at all**; a `moment` tap can **never** reach tier 1 regardless of
  what Gemini claims; an untapped clip (no mark at all) still falls back to
  `goal_this_end`, since there's nothing to value over Gemini there. This
  cuts both ways -- it also promotes a real tapped goal Gemini badly
  underscored (seen on Sep-06: a confirmed near-cam goal tap Gemini scored
  2/5, invisible under the old score-only ranking, surfaced near the top
  once the tap alone was trusted).
  - **`--near-cam-team-first-half {white,black}`** (`pre-label`) is the
    per-game camera input this needs -- which team's SHOTS the camera
    captures in the FIRST half (the attacking team, i.e. the OPPOSITE of the
    team whose own goal the camera is behind: behind white's goal -> pass
    `black`), swapping automatically at the auto-detected halftime boundary
    (`discovery.detect_halftime_seconds`, the single largest inter-chunk
    recording gap). Giving it the goal-owner inverts the tiering (hit
    2026-10-04; see processing.md's gotchas index). Omit it and goal-tapped clips fall
    back to `goal_this_end`, same as before 2026-09-07 -- forgetting this
    input degrades gracefully, it doesn't break the run.
  - **Same-category fixed-window marks that are close enough to overlap now
    merge into one clip** (`marks._merge_same_category_fixed_windows`) --
    two taps for what's really one event (typically an accidental
    double-tap) used to render as two 90%-overlapping near-duplicate clips.
    Cross-category pairs never merge. The existing "N goal taps inside one
    clip -- only the first is drawn" warning is the signal a merge folded in
    a likely double-tap; nothing auto-corrects the score for it.
  - **The fixed-window fallback lookback is 15s, not 60s** (`MarksConfig.
    goal_lookback_seconds`/`moment_lookback_seconds`, revised 2026-09-07 from
    a full real game's worth of oversized 65s fallback clips -- evidence-based
    now, not the original provisional guess). Lookahead stays 5s.
  - **Open, not yet automated**: reliably telling "two real close-together
    goals" apart from "one goal, accidentally double-tapped" well enough to
    auto-correct the derived score (rather than merging the clip and leaving
    the score as-is for Kaveh to eyeball) needs labeled real examples to
    validate against -- deliberately deferred to the post-export Sep-06
    analysis pass below, not guessed at mid-pipeline.
  - **First real-game correction, for calibration**: Sep-06's tally showed
    black 11, but two black-goal taps 6.8s apart with no audio peak near
    either and near-identical Gemini descriptions turned out to be one goal,
    double-tapped -- the later tap removed directly from the source CSV
    (2026-09-08, Kaveh's explicit instruction; the earlier session had
    instead worked around it downstream, which he considers the wrong fix
    once a real duplicate is confirmed).
- **The tap-vs-Gemini check is the complement of "taps beat Gemini"**
  (2026-10-04, processing.md Step 1c): a tap is trusted on *whether* a goal
  happened, not on *when*. A tapped goal clip scoring <3 (or not describing
  a goal) is a mandatory look, not a drop -- on Oct-04 two late taps
  produced clips that began after the ball was in the net. Gemini can't be
  trusted either way near the tap boundary. A goal recovered with
  `goal_search.py` (Step 1d) is only real once Kaveh confirms it by
  watching, and its clip still flips the score at the tap.
- **The camera's side is inferred from footage, not asked for** (2026-10-12,
  `infer-camera`, processing.md Step 0d). The camera never moves within a
  game -- the TEAMS swap ends at halftime, so the team behind whose goal it
  sits flips (Oct-11: same red pop-up goal near-left in every chunk, halftime
  gap 10:24 -> 10:52). The inference votes the shirt colour of whoever stands
  nearest the near goal over ~36 sampled frames per chunk, classifying
  **white vs not-white** -- never "black": the other team wears teal, orange,
  magenta or dark depending on the week. It is **advisory and prefers
  `inconclusive` to a wrong answer**: thin votes, an overcast sky, no goal
  found, a first half that disagrees with itself, or no swap at halftime all
  return no suggestion, and the contact sheet is the human gate. Don't turn
  it into an unattended input to `pre-label`.
- **A game folder has exactly three subfolders: `Raw\`, `Review\`, `Share\`**
  (Kaveh's call, 2026-10-12; first used for the Oct-11 game). Named after what
  you *do* in them: `Raw\` = inputs (`tally_*.csv` only since 2026-11-08; the video stays on
  the memory card), `Review\`
  = everything `pre-label` writes and a human picks from -- FLAT (rank-named
  clips, `review_sheet.csv`, `post_sheet.csv`, `events.json`,
  `descriptions_cache.json`, `DECREMENTS_PENDING.txt`, `gsNN_` goal-search
  clips), `Share\` = everything posted -- FLAT (exported clips,
  `timelapse_final.mp4`, `.telegram_sent.json`). This replaces
  `Tests\pre_label\candidates\`, `Tests\goal_search\` and `Sharable\`. Games
  before 2026-10-11 keep the old layout; every command takes explicit paths, so
  they still work (`--review-dir` just points at the old `candidates\`).
  Metadata filenames were deliberately NOT renamed.
- **A decrement (Tallies' minus button) cancels the press right before it**
  (Kaveh's explicit instruction, 2026-11-08, in `load_tallies_csv`; it
  REVERSES the 2026-09-07 rule). Per category CSV, a decrement drops the most
  recent still-active positive press (LIFO by time), so +1, -1, +1, +1 keeps
  only the 3rd and 4th presses (real example, Black goal counter 2026-11-08:
  epochs ...401261 +1, ...740837 -1, ...828938 +1, ...039075 +1 -> two black
  goals). Rows with `count_change` 0 (AUTO_RESET_DAILY,
  RESET_FIRST_AND_SECOND_COUNT) are ignored. **Caveat that motivated the old
  rule (Sep-06): a decrement landed 2.5 minutes after the press it undid, so
  the pop is correct by construction ONLY when the decrement undoes the press
  right before it.** That is why it stays loud: every cancellation prints a
  `WARNING` line with the cancelled press's local time (America/Los_Angeles,
  hh:mm:ss) and the decrement's time, in `ingest-marks`, `pre-label` and the
  timelapse script. Glance at them against the footage. A decrement with NO
  earlier press to cancel (counter driven below zero) stays unresolved: it is
  counted, and `pre-label` writes `Review\DECREMENTS_PENDING.txt`
  (self-clearing on a rerun with nothing pending) and `ingest-marks` prints
  the `***` summary. Treat that file's existence as a hard stop: ask Kaveh
  what that decrement undoes before Step 3/4. (Sep-06 history: unresolved
  mis-taps were never fixed before export and the posted clips showed black
  at 12 instead of 10 -- hence the gate for what cannot be resolved
  automatically.)
- **Standing workflow preferences, Kaveh 2026-11-08** (details in processing.md):
  1. **Whole-game timelapse every game**, after `name-candidates`, before review
     (Step 6). Print the pick format once it is rendered or at least launched.
  2. **Raw videos are NOT copied to Google Drive** (slow sync, little value).
     `--source-dir` is the memory card for the whole game (Step 0c/0d/1/1b/1d/6
     and the Step 4 exports); the card stays inserted until exports are done.
     Only the tiny `tally_*.csv` files go into `<date>\Raw\` on Drive.
  3. **Don't re-render review overlays.** Everything baked into them (crop boxes,
     dot colour/position, tap times, halftime) must be final BEFORE `pre-label`:
     retime late taps, confirm crop boxes and halftime first (pre-flight checklist
     at the top of Step 1).
  4. **Any clip added to Review\ later** (goal-search `gsNN_`, merged/derived
     rows) must be given an `rNN_`-style prefix, or the folder stops sorting in
     review order (`name-candidates` only names the sheet's rows).
- **Taps outside their own clip are now reported, not just discoverable in
  hindsight** (`marks.marks_outside_their_clip`, added 2026-09-08). A tap
  that lands outside its owning candidate's rendered window (even after
  `extend_for_score_flip`) makes that clip's score flip at a midpoint
  instead of visibly at the tap -- easy to miss until someone notices a
  clip's score just... changed, with no visible reason. Both `ingest-marks`
  (pre-render estimate) and `pre-label` (against the actual final
  candidates) print this list now.
- **`telegram-post` always sends in chronological (game) order**, regardless
  of what order `--clips` lists them in (fixed 2026-09-08, after Sep-06
  posted in review-rank order and read confusingly out of game order).
  Sorting happens inside the command itself, by the sheet's
  `start_seconds` -- nothing to remember when picking clips off the ranked
  sheet, which is naturally NOT chronological order.
- **Step 5b is now the "final message" of every game** (Kaveh, 2026-11-21;
  it began as the raw-footage Drive-link announcement, settled 2026-09-08, and
  stopped being about raw footage on 2026-11-15). One short Farsi message, plain
  sentences with NO bullet points, after the clips and timelapse are posted: how
  many clips were posted, the final score, when the game was played (date and
  time), where the Drive folder is (the Review folder holds every candidate, the
  Share folder the posted clips -- the link is the same every week and lives in
  Claude's private memory, `reference_raw_footage_drive_link.md`, NOT in this
  public repo), then the weather for BOTH Sundays at the Adabestan Persian School
  (zip 95126) -- how it was on game day and the forecast for the upcoming Sunday
  -- each only if data is available. Details, the
  template and the weather lookup are in processing.md Step 5b.
- **A game's watch-tagging quirks are worth a dedicated post-export pass, not
  fixed reactively mid-review.** Sep-06 was the first real game with Tallies
  data, and surfaced things worth analyzing properly once the picks are
  locked in and exported: how well the assumed press-lag windows actually
  held up, whether other double-taps are hiding in the data, and whether a
  real "was this one goal or two" auto-correction is worth building from
  labeled examples. Kaveh's own plan (2026-09-07): come back to this after
  export, not before.
- **Camera position is per game: `end` (behind a goal, the default) or
  `center` (midfield sideline, first used 2026-10-18)** -- `pre-label
  --camera-position center` swaps the describe prompt's "this end" wording
  for "either end", tiers every goal tap first, and replaces Step 0d. Ask
  Kaveh where the camera was if he doesn't say. No kickoff clap ->
  `--no-sync-clap`.
- **Zoom = a static per-clip crop, not ball tracking** (2026-10-18, Kaveh as
  PM, Claude as TL). Gemini's describe call also returns `action_region`
  (left/center/right third); export crops a 2560x1440 window of the 4K
  source there (1.5x, no upscale), whole clip including the slow-mo replay.
  Rejected, don't re-propose without new evidence: ball detection/tracking
  (ball ~10-20px at 4K, blur/occlusion, no GPU -- and a wrong crop cuts the
  goal out, a recall regression), auto-pan, zoom only on replays (Kaveh
  said no), a separate single-frame vision call before render (the frame
  often lands after the shot; drawing the box before Gemini would contaminate
  scoring). The cyan box burned into each review clip is the human gate --
  Kaveh corrects a wrong region with `crop=` in his pick line. Auto-pan from
  motion on the `.LRF` is the possible v2 if static crops prove too loose.
- **End-cam games crop to `near`/`far`/`wide` boxes, not thirds** (2026-10-26, `wide`
  added 2026-11-01). Boxes come from `crop.boxes`; near/far are chosen from the goal
  tap + halftime swap (never Gemini), every other clip gets `wide` (the whole field),
  see processing.md Step 3. **Camera-mount specific: Step 0e (confirm all three on a
  reference frame, Kaveh picks from 3 candidates each) is REQUIRED before every
  end-cam `pre-label`** -- Nov-01's mount differed from Oct-25's.
- **Slow-mo is a replay appended after the live clip, picked per clip by
  Kaveh** (2026-10-18). Default window [dot-3.5s, dot+1s] at 0.25x = 18s of
  replay, true 4x from the 120fps source. The dot in each review clip
  marks the slow-mo center -- ONE dot (audio peak, else tap - 3s), because
  showing peak and tap separately was rejected as confusing. **The single
  dot is colored by its source** (Kaveh, 2026-11-08), **always preferring
  blue, then red, then yellow**: **blue** = the clip owns a goal tap
  (`white_goal`/`black_goal`), **red** = it owns a `moment` tap, **yellow** =
  neither (audio-only). The color is the TAP's even when the dot's position
  sits on the audio peak that tap corroborated (`source=both`; position =
  peak, else tap - 3s) -- the first version colored those yellow and Kaveh
  corrected it on Nov-08 (r10, a tapped goal). Sheet column
  `slomo_center_source` (`peak|goal_tap|moment_tap`; older sheets lack it ->
  yellow). The replay
  wears a **REPLAY badge** (2026-10-19): a small panel under the scoreboard
  (flashing gold dot, "REPLAY", the speed), same dark panel/gold accent as the
  board, composited after the slow-mo stretch so it blinks in real playback
  time. `replay_badge: false` in `ExportConfig` turns it off.
- **A human's `trim=N` / `slomo` mark lags the action** (Oct-18 R01: mark 31,
  ball struck at 28.0, in at ~29.3). The default replay window [N-2, N+1] then
  starts after the shot. Check the first replay frames against the live part
  and set `slomo=A-B` explicitly (start ~0.5s before the strike) when the
  strike is earlier than the mark.
- **Picks come as structured lines** (`r07 slomo=6.5-9 crop=left`, format in
  processing.md Step 3). **Print that format to Kaveh when the candidates
  are ready for review** (after the Step 6 timelapse is rendered or at least
  launched), every game, without being asked. `trim=N` (2026-10-19)
  exports only a window around second N of the review clip (10s before, 4s
  after, stretched to cover the score-flip tap, capped at N+15s with a loud
  warning); Kaveh gives just that one number. The scoreboard is rebased onto
  the window and the counter still flips at the TAP, not the goal.
  2026-11-20: Kaveh usually gives start-end seconds when shortening a long
  clip, so `trim=A-B` exports exactly [A, B] (never stretched to the tap; a
  loud warning if the flip falls after B); `trim=N` stays for the single-second
  form. `extend=N` (<=30) adds N seconds of source after the clip's end;
  `stitch=A-B@crop[@speed]` appends a replay of A-B in another crop (muted only if slowed)
  (normal speed unless `@speed`), and cannot be combined with `slomo` yet.
- **Dark footage is checked on every game, fixed only on request** (Kaveh,
  2026-11-30). After the picks arrive and before export, run `exposure-check`
  (processing.md Step 3b); if picks come out dark, say which and offer the
  `bright` pick token. Never add it unasked: it costs noise and file size.
- **Recall-first.** Throughout audio tuning and vision work, the standing priority
  is "don't miss real events" over "don't bombard with false positives." A change
  that only cuts precision at the cost of recall is not obviously a net win.
- **Read Gemini's score as a sort key, not a verdict.** It has never awarded a 5
  for a genuinely skillful goal, under-scores some keeper saves, and has missed
  the odd real goal (and overcalled non-goals) -- which is why picks are
  eyeballed and taps outrank it for goals.

## Home-setup specifics worth knowing up front

- **Hardware**: old, weak laptop (i5-4300U, 2 core/4 thread, no HW video decode).
  Software H.265/HEVC decode of the full 4K source runs ~16-18x slower than
  realtime. This is why the pipeline prefers the `.LRF` proxy (720p H.264,
  ~1/16th the size) for everything except the final share-quality export.
  **Measured end-to-end export cost is worse than that: ~37x realtime**
  (2026-08-23, sources on the Drive path) -- ~20x is decode floor, the rest is
  `preset medium` encode. Budget ~2.2 hours for a 10-clip batch, and see
  processing.md Step 4 before planning any export work.
- **This laptop has been interrupted by sleep and by the terminal app closing
  overnight**, more than once, during long unattended jobs -- not just a one-off.
  Every long-running step in this pipeline is designed to be resumable
  (incremental, position-keyed caching that only retries what actually failed).
  Trust that design; don't add fresh incremental-save logic from scratch if an
  existing resumable command already covers the case.
- **A killed job can leave a plausible-looking but broken artifact.** Two
  instances found 2026-08-23, both now fixed but worth recognizing the pattern:
  a truncated video with no `moov` atom that a `size > 0` check called "done"
  (use `render.is_playable()`), and a JSON cache written as a growing prefix
  (`entries[:i+1]`) that discarded 30 already-cached rows when killed mid-loop.
  **When adding any resume/skip check, validate the artifact, don't just stat
  it** -- and write whole files, not prefixes.
- **A memory card read error used to pass as a finished export** (2026-11-30,
  fixed): ffmpeg ends the input there and exits 0. Export and timelapse encodes
  now fail on it, retry, and keep the display awake (processing.md Step 4).
  Review clips and goal search are still lenient.
- **Anything over ~15s of footage cannot be exported in one command run** at 37x
  realtime. Use `scripts/seg_render.py`, and render to a local dir rather than
  straight to the Google Drive path (large writes there stall and get killed).
- **Check for other running render/API jobs before starting a heavy one** --
  `Get-CimInstance Win32_Process | Where-Object Name -match 'ffmpeg|python'` (this
  has bitten a prior session: two heavy jobs competing for this weak CPU at once).
- **Kaveh sometimes runs concurrent Claude Code sessions** against this same repo.
  Check `git status`/`git log` at the start of a session for changes another
  session may have already made.
