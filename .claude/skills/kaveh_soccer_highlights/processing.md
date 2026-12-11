# Processing: raw recording -> posted Telegram highlights

All commands below assume the repo root (`C:\dev\soccer-highlights`) as cwd and the
project venv: `./.venv/Scripts/python.exe` (Bash/Git Bash) or `.\.venv\Scripts\python.exe`
(PowerShell). The package is installed editable (`pip install -e .`), so
`from soccer_highlights import ...` and `python -m soccer_highlights.cli ...` both work
from anywhere once the venv is active.

---

## Part 1: One-time setup (already done -- reference/troubleshooting only)

Skip this section for a normal weekly run. Come back to it if: ffmpeg breaks, a new
Telegram bot/group is needed, or `.env` gets lost/needs rotating.

### ffmpeg

System ffmpeg must be a **modern** build -- an old ~2015 build was the actual
laptop-speed bottleneck for local rendering, not the CPU. Installed via:
```
winget install --id Gyan.FFmpeg
```
Current install path:
```
C:\Users\Kaveh\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.1.2-full_build\bin
```

**Gotcha**: the Claude Code Bash tool's shell session caches `$PATH` at session
start and does **not** pick up Windows PATH changes made mid-session or in a prior
session. If any command below fails with `FileNotFoundError: [WinError 2]` on
`ffprobe`/`ffmpeg`, check `echo $PATH | tr ':' '\n' | grep ffmpeg`. Fix by
prepending the bin dir in the **same** command that runs the pipeline (a separate
`export` doesn't persist across Bash tool calls):
```bash
export PATH="/c/Users/Kaveh/AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe/ffmpeg-8.1.2-full_build/bin:$PATH"
```
Prepend this to every `soccer_highlights.cli` invocation below that touches video
(everything except pure-analysis steps).

### Telegram bot + group

Already done for the "Soccer for Fun" group -- bot `@sunday_soccer_highlights_bot`.
Reference procedure if it ever needs redoing (new bot, new group, token rotation):

1. **Create the bot**: message **@BotFather** on Telegram -> `/newbot` -> name +
   unique username ending in `bot`. It replies with an HTTP API token.
2. **Add the bot to the group**: use the group's actual "Add Member"/"Add People"
   UI and search for the bot by username. **Typing the bot's `@username` in a chat
   message is NOT the same as adding it as a member** -- if the bot was never
   formally added, mentioning it in text does nothing (confirmed the hard way).
3. **Find the group's chat ID** -- this is the fiddly part:
   - Telegram bots default to **privacy mode ON**: a bot that's a group member
     still only *receives* messages that either start with `/` or `@`-mention it
     by username. A plain "hi" is invisible to it even as a member.
   - Send a message in the group that satisfies one of those (e.g.
     `@sunday_soccer_highlights_bot test`, or any `/command`).
   - Then call (read-only, safe): `https://api.telegram.org/bot<TOKEN>/getUpdates`
     (or the diagnostic snippet below). Look for a `"chat":{"id": -100xxxxxxxxxx,
     "type":"supergroup"|"group", "title": "..."}` entry -- **group/supergroup IDs
     are negative numbers.** If nothing shows up, also check
     `getWebhookInfo` -- if a webhook URL is set, `getUpdates` returns nothing at
     all (the two are mutually exclusive); `pending_update_count` there is
     Telegram's own authoritative count of what it's tried to deliver.
   ```python
   import soccer_highlights  # triggers .env loading -- import this first
   import os, json, urllib.request
   token = os.environ.get('TELEGRAM_BOT_TOKEN')
   with urllib.request.urlopen(f'https://api.telegram.org/bot{token}/getUpdates', timeout=30) as resp:
       print(json.dumps(json.load(resp), indent=2, ensure_ascii=False))
   ```
4. **Store both as env vars in `.env`** (repo root, gitignored):
   ```
   TELEGRAM_BOT_TOKEN=<token>
   TELEGRAM_CHAT_ID=<the negative group id>
   GEMINI_API_KEY=<key>
   ANTHROPIC_API_KEY=<key>
   ```
   `.env` auto-loads for every entry point (`soccer_highlights/__init__.py` calls
   `load_dotenv` at import time) -- no need to also set Windows user env vars,
   though the Gemini/Anthropic keys happen to be set both ways historically.

**Security note (this actually happened once):** never paste a real bot token
into a chat message. If it happens, treat it as compromised immediately --
@BotFather -> `/mybots` -> select the bot -> API Token -> **Revoke current
token**, generate a new one, update `.env`. Don't wait to see if it's actually
been misused first.

### Python env / dependencies

```bash
cd C:/dev/soccer-highlights
./.venv/Scripts/python.exe -m pip install -e .
```
Key deps: `numpy`, `scipy`, `pyyaml`, `matplotlib`, `anthropic`, `python-dotenv`.
`GEMINI_API_KEY`/`ANTHROPIC_API_KEY`/`TELEGRAM_BOT_TOKEN`/`TELEGRAM_CHAT_ID` all
come from `.env` (see above) -- these are dedicated, project-scoped API keys for
cost-tracking purposes, not shared personal keys.

---

## Part 2: Data location and folder structure

Per-game outputs live on Google Drive, per game date, **not** in the repo
(`repo/output` and `repo/testdata` were removed once this reorg happened).
**Raw video is NOT on Drive any more (Kaveh, 2026-11-08):** it stays on the memory
card (`--source-dir`, see Step 0). Games before 2026-11-08 still have their video
in `Raw\`:

```
G:\My Drive\Photos and Movies\Sunday Soccer\<date>\
  Raw\                              tally CSVs only since 2026-11-08 (capital "Raw"); older
                                    games also hold DJI_*_D.MP4 + .LRF here
    tally_white_goal.csv            the three Tallies watch exports, one per
    tally_black_goal.csv            counter -- live-tagged marks for this game
    tally_moment.csv                (see Step 0b; absent if the watch wasn't used)
  Review\                           FLAT -- everything you look at to decide
    clip_001.mp4 ... clip_NNN.mp4     review-quality renders (1280px/30fps/
                                       crf23/veryfast/stereo, from .LRF) --
                                       the SAME file a human watches and Gemini
                                       scores.
                                       After Step 1b they are r01_s5_..._c032.mp4
    review_sheet.csv                  clip_file/start/end/duration/max_peak_score/
                                       verdict/notes/source/gemini_score/
                                       gemini_caption/gemini_description --
                                       verdict/notes stay blank (unused in the
                                       weekly flow). `source` is only
                                       meaningful on a watch-tagged game (Step 0b)
    post_sheet.csv                    derived pick sheet (Step 4b), only if needed
    events.json                       raw detected intervals
    descriptions_cache.json           resumable Gemini describe-call cache
    DECREMENTS_PENDING.txt            only while a Tallies decrement has no press to cancel
    gsNN_<hhmmss>_g<sec>.mp4          goal_search.py review clips (Step 1d), if any
  Share\                            FLAT -- everything that gets posted
    <exported clips>.mp4              final share-quality exports (2560px, CRF
                                       override for Telegram, from full-res .MP4)
    timelapse_final.mp4               whole-game timelapse (Step 6), if made
    .telegram_sent.json               tracks which clip_files have been posted,
                                       so a rerun never double-posts
```

Three folders, named for what you do in them (2026-10-12): `Raw\` in, `Review\`
decide, `Share\` post. `pre-label --out-dir` IS the `Review\` folder -- it writes
flat into it, no `candidates\` subfolder. The metadata filenames are unchanged.

**Games before 2026-10-11 use the old layout** -- `Tests\pre_label\candidates\`
(where `Review\` now is), `Tests\goal_search\` and `Sharable\` (where `Share\`
now is). Nothing migrated: every command takes explicit paths, so
`name-candidates --review-dir` (alias `--candidates-dir`), `export-picks
--review-sheet`, `telegram-post --clips-dir` etc. simply point at the old folders.

Every command below needs an explicit `--source-dir` (global CLI flag, points at
the memory card for the whole game, e.g. `D:/DCIM/DJI_001` -- see Step 0; an older
game's `Raw\` on Drive works the same way) and/or `SOCCER_HL__...` env var
override -- `config/default.yaml`'s defaults still point at old repo-relative
paths that no longer exist.

---

## Part 3: The recurring weekly workflow

**The weekly flow is "quick share."** Steps 0/1/1b (detect + render + Gemini
describe/score, rename), Step 1c's tap-vs-Gemini check on a watch-tagged game,
then Kaveh watches clips soon after the game and picks `clip_file`s to
export/post straight off the ranked sheet -- `gemini_score` plus a quick skim of
`gemini_description` is enough to decide. **`verdict`/`notes` are left blank**,
deliberately; don't treat an unlabeled `review_sheet.csv` as unfinished, and
don't assume a sheet with posted clips has ground-truth verdicts in it.

### Step 0 -- point `--source-dir` at the memory card (raw video is NOT copied to Drive)

**Standing preference, Kaveh 2026-11-08: raw videos are no longer copied to Google
Drive** (it takes too long to sync and has little value). The card is the
source for the WHOLE game: `--source-dir "D:/DCIM/DJI_001"` (adjust the drive
letter) for Step 0c/0d/1/1b/1d/6 and the Step 4 exports. **The card must stay
inserted until the exports are done** -- don't let Kaveh reformat or reuse it
before then. Card reads are local, so none of the Google-Drive-path slowness
this skill otherwise warns about applies to the video. Only the tiny tally CSVs
go into `<date>\Raw\` on Drive (Step 0b: `tally_white_goal.csv`,
`tally_black_goal.csv`, `tally_moment.csv`); outputs (`Review\`, `Share\`) stay on
Drive as before.

Worked example (the order to follow): `ingest-marks` (Step 0c) -> camera
position (0d) -> crop boxes confirmed (0e) -> late taps retimed + the pre-flight
checklist (Step 1) -> `pre-label` (~45 min, card as source) -> `name-candidates`
(1b) -> **whole-game timelapse (Step 6, ~20 min idle, every game)** -> print the
pick format; Kaveh reviews and picks -> exports from the card -> post clips ->
post the timelapse -> Step 5b final message. The timelapse is the
one heavy job between 1b and review; don't start anything else heavy alongside it.

**Older games only** (footage already on Drive): if Drive sync is flaky reading
freshly-uploaded `.LRF` files from `Raw\` (seen as ffmpeg `0xC0000006
STATUS_IN_PAGE_ERROR`), pass `--lrf-cache-dir "C:/local/lrf/<date>"` to `pre-label`
and `robocopy` the `.LRF`s there first. A card source needs none of this.

### Step 0b -- ASK KAVEH FOR THE WATCH TALLY EXPORTS

**Do this every game, before Step 1, without waiting to be asked.** If Kaveh
mentions a new game or points at a new `Raw\` folder, the first thing to check
is whether the watch tallies came with it -- the exports are easy to forget
(they're a separate manual step on the watch, done after the game is over and
the phone is back in hand) and there is **no way to recover them later**. A
game processed without them silently loses the recall measurement for good.

Say something like: *"Did you export the Tallies counters for this game? They
need to be in `<date>\Raw\`."*

The ritual, for reference:
1. On the watch, Tallies exports **one CSV per counter**, so there are
   **three** files: white goal, black goal, moment.
2. They land in Google Drive under whatever name Tallies gives them (a
   free-form string like `soccer tally test - white goal - Sep 2.csv`) -- often
   in the game's date folder rather than in `Raw\`.
3. **Copy them under the stable convention** into the game's `Raw\` folder
   (keep the Drive-export originals where they are): `tally_white_goal.csv`,
   `tally_black_goal.csv`, `tally_moment.csv`. Nothing parses the filename --
   the category is passed explicitly on the command line -- but a stable name
   is what makes the Step 0c/Step 1 commands copy-pasteable between games.

Since 2026-11-08 `Raw\` holds only these three CSVs (the video stays on the card);
`discover_chunks` globs `DJI_*_D.MP4` only, so on an older game that still has
video in `Raw\` they sit there harmlessly.

**If the tallies are missing**, say so plainly and carry on -- everything below
degrades to audio-only exactly as before. Don't silently skip the `--tally-csv`
flags and let a `source`-less sheet imply the watch simply found nothing.

**Don't swap in a re-exported tally CSV without diffing it.** Tallies can
record a decrement differently on a second export: on 2026-10-04 the first
`moment` export logged the minus press as `count_change` +1 with a lower
`count`, the re-export as -1. If Kaveh wants that press kept as a moment, keep
the ORIGINAL file in `Raw\` -- `load_tallies_csv` keys on the sign of
`count_change`, so the re-export turns that press into a decrement that
cancels the press before it (a printed `WARNING`; or, with nothing earlier to
cancel, an unresolved one -> `DECREMENTS_PENDING.txt`) and it stops being a mark.

### Step 0c -- measure the clap-sync offset (`ingest-marks`)

Run this **before** Step 1, because Step 1 wants the resulting offset. It is
report-only: it renders nothing and costs no API calls, just an audio-detection
pass.

```bash
export PATH="/c/Users/Kaveh/AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe/ffmpeg-8.1.2-full_build/bin:$PATH"
cd C:/dev/soccer-highlights
./.venv/Scripts/python.exe -m soccer_highlights.cli \
  --source-dir "D:/DCIM/DJI_001" \
  ingest-marks \
  --tally-csv "white_goal=G:/.../<date>/Raw/tally_white_goal.csv" \
  --tally-csv "black_goal=G:/.../<date>/Raw/tally_black_goal.csv" \
  --tally-csv "moment=G:/.../<date>/Raw/tally_moment.csv" \
  --final-score "<white>-<black>"
```

What to read off the output:

- **The clap-sync residual.** Kaveh claps in front of the camera and taps
  `moment` at the same instant at kickoff, so the two are simultaneous by
  construction and any difference is watch-vs-camera clock skew. Since he
  synced the camera RTC to his phone (2026-09-02) and the watch runs off the
  same phone clock, **expect ~0**. DJI filename timestamps are only
  1-second-resolution, so anything within ~2s is noise, not skew -- the command
  says so itself and only suggests a correction past that. If it does suggest
  one, pass it as `--clock-offset-seconds` to **both** this command and Step 1.
- **"no audio peak within Ns of the first moment mark"** means either the clap
  wasn't detected or the skew is bigger than the search window -- check whether
  the camera RTC sync actually took before trusting any mark for that game.
- **The white/black tally vs. the real final score.** Ask Kaveh for the score;
  a mismatch means presses were missed or mis-tapped, and it's the only free
  check on the watch data that exists. **Always ask** -- he always knows it.
- **Marks in an unrecorded gap.** These were marked while the camera was
  stopped between chunks. They can't be rendered at all; report them as
  "marked but not recorded" rather than letting them vanish.
- **Taps that land outside their own clip** (added 2026-09-08, after Sep-06
  posting surfaced a clip whose score never visibly flipped). `ingest-marks`
  now runs the same union+extend logic pre-label will, purely as a report --
  no render, no API calls -- and lists any tap still outside its clip's
  window even after `extend_for_score_flip`. That clip's score falls back to
  a midpoint flip instead of the tap, which is silent unless you're looking
  for it. A handful is normal on a real game (slow presses past the cap);
  a lot of them is worth checking `score_flip_cap_seconds` or the game's
  press-lag assumptions before running Step 1.

**No clap and an unsynced camera (Oct-25, 2026-10-29)**: `ingest-marks`' clap
residual is meaningless then (it treated a real `moment` as the clap, +29s).
Estimate the skew from the goal taps instead: sweep a window offset `c` over the
audio peaks around each goal tap and look for the one where the strongest peaks
repeatedly sit (Oct-25: c = +10.5 s, 5/8 goal taps, z = 5.2 vs random taps).
Peaks trail the tap by `skew - tap_delay`, so the offset to pass is c + 2-3 s
(Oct-25: **+12 s**, confirmed by Kaveh on three test clips -- the goal landed on
the yellow dot). Symptoms of a big skew: the dot sits 10-20 s before the goal,
tapped clips (the whole top of the ranking) look dull, and taps snap to the
wrong peak. Fix = `--clock-offset-seconds` on `pre-label` (it shifts MARKS only,
never the camera timeline); rerun on a fresh Review folder (the describe cache is
position-keyed). Prevention: sync the camera RTC to the phone, and clap at kickoff.

**DST Sunday (Nov-01, 2026-11-01)**: the camera is synced the night BEFORE; on the
fall-back Sunday it stays on PDT while the phone/watch (and so the tally epochs,
converted with `RECORDING_TZ`) are on PST -> the camera filenames are exactly **one
hour ahead** -> pass `--clock-offset-seconds 3600` to `ingest-marks`, `pre-label`
and `timelapse_render.py`. Confirm it: ~60% of the taps should snap to an audio
peak and the first taps should land minutes (not -55 min) into chunk 1. The
burned-in clock and the `NNNa` tag in clip names then show CAMERA time (an hour ahead of
real time); that is cosmetic. Spring-forward is the mirror image (-3600).

**Continuous recording through halftime** (the camera is not paused): chunks are
back to back, so `detect_halftime_seconds` finds no real gap and returns a bogus
filename-rounding boundary (Nov-01: 5280s, the chunk 5/6 seam), which silently
mis-tiers every second-half goal. Find the empty-field stretch on a contact sheet
(`ffmpeg -skip_frame nokey -i chunk.LRF -vf "fps=1/60,scale=320:-1,tile=6x3"`, one
per candidate chunk) and pass any second inside it as `pre-label --halftime-seconds`
(Nov-01: 3000, empty field 2540-3530). `infer-camera` has no override: skip it and
ask Kaveh (or use the same contact sheet) for the camera side.

### Step 0d -- infer the camera position (`infer-camera`)

**Skip this step when the camera is at center field** (Kaveh says so; pass
`pre-label --camera-position center` instead). `infer-camera` only answers
"which team's goal is the camera behind".

Report-only, no render and no API calls (~1-2 min: 36 single-frame ffmpeg
seeks per chunk off the `.LRF`). Replaces asking Kaveh "whose shots does the
camera see" every game -- ask only when it comes back inconclusive.

```bash
export PATH="/c/Users/Kaveh/AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe/ffmpeg-8.1.2-full_build/bin:$PATH"
cd C:/dev/soccer-highlights
./.venv/Scripts/python.exe -m soccer_highlights.cli \
  --source-dir "D:/DCIM/DJI_001" \
  infer-camera --out-dir "C:/local/scratch/camera_<date>" \
  [--frames 36] [--goal-box x0,y0,x1,y1]
```

What it does (`soccer_highlights/camera_position.py`): the camera sits behind
one goal for the whole game and does not move -- the *teams* swap ends at
halftime. Per chunk it locates that near goal in the median background (red
pop-up frame first, then a white metal frame; `--goal-box` is a manual
override in frame fractions), finds the person nearest it in each sampled
frame, and votes whether that person's torso is **white or not-white** (never
"black": the other team wears teal, orange, magenta or dark). Chunks are
mapped to halves with the same recording-gap halftime detector `pre-label`
uses, and the second half must read as the OPPOSITE of the first.

Reading the output:

- **Per-chunk table**: `votes` are frames with a person at the goal; `white%`
  >= 60% -> white defends the near goal, <= 30% -> not-white, in between or
  fewer than 12 votes -> inconclusive. A chunk can also be voided outright
  (`no near goal found`, `overcast scene`) -- shown, never combined.
- **`Suggested: --near-cam-team-first-half X`** is already inverted for the
  flag's semantics (camera behind white's goal -> `black`). `INCONCLUSIVE`
  means no suggestion -- read the warnings, look at the contact sheet, or ask
  Kaveh.
- **The contact sheet is the gate** (`camera_contact_sheet.png`, one row per
  chunk): green box = voted white, magenta = not-white, yellow = the goal
  footprint. Check that the boxed person really stands at the near goal and
  that a green/magenta label matches the shirt you see. A confident table
  over a sheet of boxes on net shadow or far-field players is still wrong.
- **Confidence `high`** needs both a readable first half and an opposite
  second half. `medium` = second half unreadable or no halftime gap (only the
  first chunk answers; a later opposite chunk is accepted as swap evidence).
  Any of: second half reads the SAME team, conclusive chunks disagreeing
  inside the first half, or an unreadable first half -> no suggestion.

**Worked example, Oct-11**: same red pop-up goal near-left in all three
chunks; chunk 1 (09:59, before the 10:24 -> 10:52 gap) 29/31 white, chunks 2-3
1/24 and 1/29 -> behind white's goal first half, behind black's second ->
`--near-cam-team-first-half black`.

**Validation (2026-10-12), be honest about what this does and doesn't show.**
Truth is Kaveh's memory notes, not labeled frames:

| Game | Setup | Result | vs. truth |
|---|---|---|---|
| Oct-11 | red pop-up goal, sunny | H1 white 94% (31 votes), H2 4% / 3% -> `black`, high | consistent (white goal first half) |
| Oct-04 | white metal goal, sunny, 5 chunks | H1 96% / 100%, H2 4% / 0%, 10 s stub inconclusive (5 votes) -> `black`, high | matches |
| Sep-27 | red pop-up, overcast, camera bumped mid-chunk 1, no recording gap | chunk 1 voided (overcast guard), chunks 2-3 no goal found, chunk 4 not-white 24/24 -> **inconclusive** | truth (white goal first half) not recovered; it does NOT report a wrong answer |
| Aug-30 / Aug-23 | unlabeled (`.MP4`+`.LRF` on Drive) | **not run** -- skipped while a render held the CPU; Sep-06 can't run (`.LRF` only) | no further evidence beyond the three games above |

Known limits: **overcast skies are refused** (ground/shirts meter ~2x darker
under a bright grey sky and the white threshold is not validated there --
Sep-27 is the only overcast data and it is not enough to tune on); a keeper
standing *inside* the goal mouth is ignored on purpose (net shadow and net
flapping read as people there); someone standing motionless for > half the
chunk is absorbed into the median background; a camera that is bumped is
re-aligned on the red frame only (no white-goal alignment); games where the
red/white locator finds nothing need `--goal-box`; a continuous recording
(Sep-27: chunks back to back, halftime has no gap) can only be answered from
the first chunk. Needs `.MP4`+`.LRF` pairs (Sep-06's `Raw\` has `.LRF` only
-> `discover_chunks` finds nothing).

### Step 0e -- confirm the crop boxes on a reference frame (REQUIRED before Step 1)

**Every end-cam game, before `pre-label`, without being asked** (Kaveh, 2026-11-01).
This is one half of the standing preference **"Don't re-render review overlays"**
(Kaveh, 2026-11-08): everything baked into the review overlays (crop boxes, dot
colour/position, tap times, halftime) must be final BEFORE `pre-label`; see the
pre-flight checklist at the top of Step 1.
`pre-label` bakes each clip's crop region into the sheet and draws the cyan box
into every review clip; exports resolve `crop.boxes` at render time. The boxes
are tied to ONE camera mount, and the mount changes week to week (Oct-25 -> Nov-01
the camera was further back and the near goal moved from the left edge to the
right edge, so the old near box would have cut it off). Skipping this step costs a
15-minute overlay re-render or stale cyan boxes for the whole review. Skip it
only for `--camera-position center` games (Gemini's thirds, no boxes).

1. Pull 1-2 frames from a chunk's `.LRF` with players at both ends (one `ffmpeg
   -ss <t> -i x.LRF -frames:v 1` per frame, ~1280x720, seconds on a card read).
2. Read off, in frame pixels: the near goal (mouth + net + pole), the far goal
   (usually a tiny orange rectangle), the court's corners, and the baseline.
3. Draw 3 candidates per box, all 16:9 (`[x0, y0, s, s]`: width and height are the
   SAME fraction, which keeps the aspect), and send Kaveh one image per box: full
   frame with the boxes on top, the crop each would produce underneath. He picks.
   - `near`: the goal + pole + near corner + the field in front of it; anchor it to
     the side the goal is on; end it at the baseline (no foreground tarmac).
   - `far`: the goal + the corner(s) + the field in front of it; tight is fine
     (export upscales ~2x).
   - `wide`: the whole field with both goals, centred on the field, not on a goal.
     This is the DEFAULT crop for every clip that has no goal side of its own
     (moments, audio-only, a tap without a known end).
4. Write the three boxes into `crop.boxes` in `config/default.yaml` (keep the
   previous values in the comment), run `pytest tests/test_crop.py`, then Step 1.

How a clip gets its region (`crop.candidate_region`): goal tap -> `near`/`far` from
the tap team + halftime swap; anything else -> `wide`. `crop=near|far|wide|full` in
a pick overrides. If boxes were changed AFTER `pre-label` already ran, exports pick
up the new boxes automatically (names resolve at export), blank `action_region` rows
need to become `wide` (patch `review_sheet.csv`, back it up first) and the cyan
boxes in the review clips stay stale unless the overlay pass is re-run
(`name-candidates --revert`, `pre-label` again, `name-candidates`; ~15 min).

### Step 1 -- detect candidates + Gemini describe (`pre-label`)

**Pre-flight checklist -- go through it before launching** (Kaveh, 2026-11-08:
**"Don't re-render review overlays."** Everything baked into the review clips
-- crop boxes, dot colour and position, tap times, halftime -- must be final
BEFORE `pre-label`, because fixing any of it afterwards means the ~15 min
overlay pass again plus a rename round-trip):

1. **Clock skew** known (Step 0c; `--clock-offset-seconds`, DST Sundays).
2. **Camera side** known (Step 0d `infer-camera`, or `--camera-position center`).
3. **Halftime second** known -- on a continuous recording (no gap between
   chunks) get it from a contact sheet and pass `--halftime-seconds`.
4. **Crop boxes confirmed** on a reference frame (Step 0e), end-cam games.
5. **Late taps retimed** in the working tally CSV (Step 1c, "retime before
   `pre-label`"); original kept as `tally_*.orig.csv`.
6. **Decrement handling** checked: the `ingest-marks` WARNING lines for each
   cancelled press glanced at, and any unresolvable decrement settled with
   Kaveh (`DECREMENTS_PENDING.txt`, SKILL.md settled decisions).
7. **No other heavy job running** (`Get-CimInstance Win32_Process | Where-Object
   Name -match 'ffmpeg|python'`; no Drive sync burst, no other agent).

```bash
export PATH="/c/Users/Kaveh/AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe/ffmpeg-8.1.2-full_build/bin:$PATH"
cd C:/dev/soccer-highlights
./.venv/Scripts/python.exe -m soccer_highlights.cli \
  --source-dir "D:/DCIM/DJI_001" \
  pre-label \
  --out-dir "G:/My Drive/Photos and Movies/Sunday Soccer/<date>/Review" \
  [--tally-csv "white_goal=G:/.../<date>/Raw/tally_white_goal.csv"] \
  [--tally-csv "black_goal=G:/.../<date>/Raw/tally_black_goal.csv"] \
  [--tally-csv "moment=G:/.../<date>/Raw/tally_moment.csv"] \
  [--clock-offset-seconds <from Step 0c, usually omit>] \
  [--near-cam-team-first-half {white,black}] \
  [--camera-position {end,center}] \
  [--no-sync-clap] \
  [--work-dir <local scratch, default under %TEMP%>]
```

**Order inside `pre-label`** (2026-10-18): clean review clips are rendered
into a LOCAL work dir -> Gemini scores those clean clips -> the sheet is
written -> an overlay pass re-encodes each 1280px clip with the **crop box**
(cyan outline of its `action_region`) and the **slow-mo center dot**
(top-right, ~36 frames, colored by what it is anchored on: yellow = audio
peak, blue = goal tap, red = `moment` tap; 2026-11-08) and publishes it flat
into `Review\`. Gemini never sees
an overlay. The overlay pass costs ~8-9s per 10s clip (~12-15 min for ~55
clips). Every step is resumable via `pre_label_ledger.json` in the work dir
(signature match + `is_playable()`); a failed overlay publishes the clean clip
with a loud warning and is retried on the next run.

**`--camera-position center`** (2026-10-18, first used Oct-18): the camera sits
at midfield on the sideline and sees both goals. Swaps the describe prompt's
"goal at THIS end" wording for "goal clearly visible at either end" (the JSON
key stays `goal_this_end`), puts every genuine goal tap in tier 1, and is
rejected in combination with `--near-cam-team-first-half`. Skip Step 0d for a
center-cam game. The descriptions cache records the prompt variant per entry
and refuses to reuse an entry written under the other variant.

**`--no-sync-clap`** (2026-10-18): use when there was no kickoff clap + `moment`
tap. Without it the chronologically-first `moment` is assumed to be the clap
and loses its review boost.

**New sheet columns** (2026-10-18): `action_region` (`left|center|right`, from
the same Gemini call -- the field is ordered last in the schema so it can't
steer the score; blank = unknown = full frame at export) and `slomo_center_s`
(seconds from the clip's start: the audio peak, or tap - 3s when the clip has
no peak; this is where the dot shows) and `slomo_center_source`
(`peak|goal_tap|moment_tap`, 2026-11-08: the dot's color, preferring blue
(goal tap) > red (`moment` tap) > yellow (audio only), even when a tapped clip's
dot position sits on its audio peak; blank = no dot; a sheet without the column
renders yellow).

**`--near-cam-team-first-half`** (added 2026-09-07): which team's SHOTS the
camera captures in the FIRST half, i.e. the **attacking** team -- the
opposite of the team whose own goal the camera is behind (camera behind
white's goal -> pass `black`). **Run Step 0d (`infer-camera`) and use its
suggestion** -- it is derivable from the footage after all; ask Kaveh only
when it comes back inconclusive, and phrase that question as "whose shots
does the camera see", not "whose goal is it behind". Drives review order's near-field-goal tier
ahead of Gemini's `goal_this_end` for any genuine goal tap (see SKILL.md's
settled-decisions list). Halftime is auto-detected from the recording gap;
omitting the flag just falls back to `goal_this_end`, not a broken run.
Passing the goal-owner instead inverts the tiering (hit 2026-10-04).
Sanity check after Step 1/1b: tier-1 goal clips' Gemini descriptions should
read as near-goal; if they say "far end", the flag is inverted.

**Pass the same `--tally-csv` flags here that Step 0c used.** They union the
watch marks with the audio candidates, so a goal the watch caught but audio
missed becomes a real rendered, Gemini-scored clip in the same sheet as
everything else, and the sheet gains a **`source` column**:

| `source` | meaning |
|---|---|
| `audio` | an audio candidate no mark corroborated |
| `both` | an audio candidate a mark landed on -- audio found it too |
| `mark` | **no audio peak near the mark: an event audio detection missed** |

`mark` rows are the whole point of the watch. Counting them against the total
real events is the recall number this project has never been able to measure.
Provenance follows the mark's *anchor*, not interval overlap -- see
`marks.union_with_audio`, which documents why crediting audio for a merely
overlapping candidate would erase a real miss.

Omitting the flags is a deliberate, tested no-op: no marks means behavior
identical to the audio-only pipeline, so forgetting the watch degrades
gracefully instead of breaking the week's run.

Requires `GEMINI_API_KEY`. What it does, in order: audio peak detection
(`onset_flux`) -> render each candidate at review quality from the `.LRF` -> a
Gemini describe call per clip (`_DESCRIBE_PROMPT_V2`, `gemini-flash-latest`,
fps=10, schema-enforced JSON -- current production default, see SKILL.md's
settled-decisions list) -> writes `review_sheet.csv` with `gemini_score` (1-5),
`gemini_caption` (Farsi), `gemini_description` (English) filled in, `verdict`/
`notes` left blank (unused).

**Expect this to take a while but not forever**: LRF-based review renders run
~0.33x realtime on this laptop -- a full game's worth of candidates (60-70 clips)
renders in well under 15 minutes. The describe calls are the slower part.

**Gemini 503 "high demand" congestion is common and not a bug.** `pre-label`
re-runs detection+render every time (**confirmed 2026-09-06: there is no
skip-if-exists check on the render loop at all** -- re-running always
redoes the full render pass, ~35-40 min on this laptop for a full game),
but the describe step IS resumable (`descriptions_cache.json`, only retries
`null` entries) -- a re-run costs a full render redo but pays for Gemini
calls only once per clip. Expect needing 2-3 retry rounds during a sustained
congestion window (seen 37->23->6->1->0 failures across rounds in practice,
and separately 27->9->3->0 on Aug-30). If a JSON cache read mid-write looks
truncated (fewer entries than expected), that's a transient race with the
writer, not real data loss -- re-check a moment later. A single Gemini
`402`/`429 RESOURCE_EXHAUSTED` (prepayment credits depleted, not congestion;
seen twice in one run on 2026-11-29) needs
Kaveh to add credits at ai.studio/projects before any retry will help --
don't burn a render pass retrying a billing error. For a lone straggler
clip after credits are fixed, it's cheaper to call
`label_audit.generate_description` directly on the already-rendered clip
and patch `descriptions_cache.json` + `review_sheet.csv` by hand than to
redo a full render pass for one clip (done this way 2026-09-06).

**Gemini "The read operation timed out" is a different failure: the 60s
`gemini.request_timeout_seconds` default is too short for fps=10 video
uploads.** Hit 2026-10-04: 20/61 describe calls failed this way; 17 recovered
at 240s, the last 3 at 420s. Raise it for the run without editing config --
the env override reaches `pre-label`'s describe calls (verified 2026-10-05):
`SOCCER_HL__GEMINI__REQUEST_TIMEOUT_SECONDS=420` (Bash prefix, or
`$env:SOCCER_HL__GEMINI__REQUEST_TIMEOUT_SECONDS = "420"` before a PowerShell
`Start-Process`). If the renders are already done and only describes failed,
don't re-run `pre-label` (it redoes the whole render pass): a scratch script
that loads the config with the higher timeout and calls
`label_audit.run_describe_only` over the sheet's rows, in sheet order with
`tap_context=marks.tap_claim(mark_category)`, retries only the `null`
entries -- the cache is position-keyed, so the `LabeledRow`s must match the
cache's order, `strategy` and `clip_file` exactly (it raises on a mismatch).
`run_describe_only` doesn't touch the sheet: patch the `gemini_score`/
`goal_this_end`/`gemini_caption`/`gemini_description` columns of
`review_sheet.csv` from the cache before Step 1b.

**Checking `descriptions_cache.json` success count: use the nested `describe`
field, not list-entry truthiness.** Each entry is always a dict (`{strategy,
clip_file, start_seconds, end_seconds, describe}`), so `v is not None` over the
list is always true and silently overcounts successes -- this cost a whole
monitoring cycle of wrong progress reports on Aug-30 before being caught. Count
real successes with:
```bash
python -c "import json; d=json.load(open(r'<out_dir>/descriptions_cache.json', encoding='utf-8')); missing=[v['clip_file'] for v in d if v.get('describe') is None]; print(len(d)-len(missing), '/', len(d), 'missing:', missing)"
```

**If a `pre-label` run launched via the Bash tool's `run_in_background` gets
killed with empty output before finishing (seen repeatedly on Aug-30, killed
within seconds to a few minutes, with zero stdout captured even right before
the kill) -- this is the tool's own background-task tracking, not the OS, not
Drive I/O, and not the laptop sleeping.** Confirmed by: no reboot
(`Get-CimInstance Win32_OperatingSystem | select LastBootUpTime`), no orphaned
process left behind, and it recurred even with `PYTHONUNBUFFERED=1` and zero
other Bash/PowerShell calls interleaved. Workaround: launch fully detached from
PowerShell instead, which escapes the tool's tracking entirely --
```powershell
$env:PATH = "C:\Users\Kaveh\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.1.2-full_build\bin;" + $env:PATH
$env:PYTHONUNBUFFERED = "1"
$argList = @(
  "-u", "-m", "soccer_highlights.cli",
  "--source-dir", '"D:/DCIM/DJI_001"',
  "pre-label",
  "--out-dir", '"G:/My Drive/Photos and Movies/Sunday Soccer/<date>/Review"',
  "--fps", "15"
)
Start-Process -FilePath "C:\dev\soccer-highlights\.venv\Scripts\python.exe" -ArgumentList $argList `
  -WorkingDirectory "C:\dev\soccer-highlights" `
  -RedirectStandardOutput "C:\local\lrf\pre_label_out.log" -RedirectStandardError "C:\local\lrf\pre_label_err.log" `
  -WindowStyle Hidden -PassThru
```
**Each path-bearing argument must be its own array element wrapped in embedded
double-quotes** (`'"G:/My Drive/..."'`) -- `Start-Process -ArgumentList` joins
array elements with spaces without preserving quoting otherwise, so an
unquoted path with spaces silently splits into multiple argv tokens and
argparse fails with a confusing `invalid choice` error pointing at a path
fragment. Poll progress with `Get-Process -Id <pid> -ErrorAction
SilentlyContinue` (gone = exited) and by tailing the redirected log files --
don't wrap this launch in the Bash tool's `run_in_background` at all, since
that's the thing being worked around. Use a fresh pair of `-Redirect*` log
filenames per retry round (`_out2.log`, `_out3.log`, ...) so you can tell
rounds apart.

Separately, **for an older game whose footage is on Drive** (a card source is
local and doesn't have this problem): on a same-day freshly-uploaded game,
reading `.LRF`/`.MP4` directly off the Google Drive path during detection can be
extremely slow
(one Aug-30 attempt sat for 20+ min with zero output before being killed,
`ffprobe` metadata reads were fast (~1.7s) but the ffmpeg audio-decode child
hadn't even started yet) -- always do the `robocopy ... *.LRF` local-cache
step (Step 0's older-games note, `--lrf-cache-dir`) proactively for
a same-day Drive-hosted game, not just when you actually see the `STATUS_IN_PAGE_ERROR`
symptom. `robocopy` exits with code 1 on a normal successful copy (its
convention for "files copied", not failure) -- don't read that as an error.

**On a watch-tagged game, `pre-label` also prints the score it derived from
the marks and fills in four `score_*` columns.** Two things to do with that:

- **Glance at the printed score against the real final score before
  exporting.** One missed tap silently shifts every later clip's counter. This
  is a cheap sanity check, not a blocker -- Kaveh doesn't have to remember the
  final score himself, since a dozen other players will confirm it over
  Telegram in seconds. If it disagrees, fix the `score_white`/`score_black`
  columns by hand (that is exactly why they live in the sheet) or blank them
  to skip the counter for that game.
- **Goal clips get longer.** A clip whose tap landed after the audio peak is
  stretched to cover it (capped at `marks.score_flip_cap_seconds`, 10s past
  the peak), so a 14s goal clip becomes up to ~21s -- which puts it over the
  ~15s single-run export limit. Expect `seg_render.py` to be the normal path
  for goal clips now, not the exception.
- **A decrement (Tallies' minus button) cancels the press right before it**
  (Kaveh, 2026-11-08; see SKILL.md's settled-decisions list). `load_tallies_csv`
  resolves each decrement against the latest unpaired press of that category
  and prints a `WARNING` per cancellation (cancelled press time, decrement
  time, America/Los_Angeles) -- skim those lines at Step 0c/Step 1 and check
  them against the footage, because the rule is only right when the minus
  undoes the press right before it (Sep-06's did not). Only a decrement with
  NO earlier press to cancel stays unresolved: then `pre-label` writes
  `Review\DECREMENTS_PENDING.txt` and prints a `***`-bracketed warning naming
  the count per category. **Treat that file's existence as a hard stop**:
  before Step 3/4, ask Kaveh what that decrement was meant to undo, then fix
  the source tally CSV and re-run `pre-label` (the marker clears itself on a
  clean rerun), or hand-correct `score_white`/`score_black` for every
  affected row and delete the file. `ingest-marks` prints the same summary at
  Step 0c, before any render. (Sep-06: unresolved mis-taps were never
  corrected before export and the posted clips showed black at 12, not 10.)
- **The score shown in a clip is "as of that clip's start," not the game's
  final tally** -- if the picked clips don't include one covering the very
  last goal of the game, no posted clip will ever show the true final
  score, even with perfectly correct data. Not a bug, just how the flip
  design works; mention the real final score separately (e.g. in the Step
  5b final message) if the picks don't happen to end on the last goal.
- **A tap that lands outside its own clip** (see Step 0c) makes that clip's
  score flip at a midpoint instead of visibly at the tap -- `pre-label`
  prints the same list Step 0c does, worth a glance here too since it now
  reflects the actual rendered candidates, not a pre-render estimate.

### Step 1b -- rename candidates into review order (`name-candidates`)

Run this **only once `pre-label` has fully finished** (every row scored -- the
command refuses otherwise, since rank is derived from the score and would go
stale the moment another describe retry lands).

```bash
./.venv/Scripts/python.exe -m soccer_highlights.cli \
  --source-dir "D:/DCIM/DJI_001" \
  name-candidates \
  --review-dir "G:/.../<date>/Review"
```

Renames `clip_002.mp4` -> `r01_s4_746a_c002.mp4`: **r**eview rank, gemini
**s**core, wall-clock time, and the canonical **c**lip id. The point is that the
folder's default A-Z sort becomes the review order (four groups, see below)
instead of burying the good clips among the 2s.

Sanity check the ranking before trusting it: tier-1 goal clips' Gemini
descriptions should read as near-goal; if they say "far end", the
`--near-cam-team-first-half` flag was given the wrong team (see Step 1).

**On a watch-tagged sheet, rank is four plain groups** (Kaveh, 2026-11-11,
`marks.review_tier`; replaced the 2026-09-07 five-tier scheme): group 1 = near
goals (a `white_goal`/`black_goal` tap at the camera's end, per
`--near-cam-team-first-half` + halftime), group 2 = far goals (any other goal
tap), group 3 = moments (a `moment` tap; the kickoff clap-sync tap excluded),
group 4 = everything else (untapped clips, even ones Gemini calls a goal, and
the clap-sync tap). WITHIN each group: Gemini score descending, then game time
ascending. `rNN_` is the global rank over that order, so a plain A-Z sort of
the folder reads group 1, 2, 3, 4. Taps still beat Gemini for group
membership (a `moment` tap is never a goal group, whatever Gemini claims --
SKILL.md, "taps beat Gemini"); Gemini's score only orders clips inside a
group. A sheet without `mark_category`/`goal_this_end` (an older or audio-only
game) falls back to the original plain score-desc sort. With
`--camera-position center`, every genuine goal tap is group 1 (both goals are in
view; group 2 is empty).

- The `c0NN` token is what keeps every rename reversible and keeps the review
  sheet, the describe cache, `export-picks` and `telegram-post` all resolving to
  one identity. Don't strip it.
- It rewrites `clip_file` in `review_sheet.csv` **and** `descriptions_cache.json`
  in the same pass, so the cache's position-keyed check still passes and no
  Gemini call gets re-paid for.
- The time is **wall-clock, not elapsed footage time** -- `discover_chunks` sums
  durations only, so media time drifts from real time by however long the camera
  was stopped (41.5 min across a 110.3 min window on Aug-23). The tag re-anchors
  through each chunk's own filename timestamp so it matches what you remember.
- **Any clip added to the folder later must also get an `rNN_`-style prefix** so
  the Review folder still sorts in review order. `name-candidates` only names
  the rows that are in `review_sheet.csv` when it runs: it ranks them by the
  tiered sort and writes `r{rank:02d}_s{score}_{clock}_c{id}.mp4` (`r01`, `r02`,
  ...). Goal-search `gsNN_` clips (Step 1d) and merged/derived rows (Step 4b)
  are not in that rename, and a bare `gs01_...` sorts BEFORE `r01_...` in A-Z
  order -- so give each one an `rNN_` name that puts it where Kaveh should see
  it, rather than re-running `name-candidates` (which reshuffles every rank).
- `--revert` restores canonical names and round-trips byte-identically. **Run it
  before re-running `pre-label` on an already-renamed folder** -- `pre-label`
  re-renders to canonical names and would otherwise leave both namings side by
  side and trip the cache mismatch check.
- Renaming after posting would break `.telegram_sent.json`'s double-post
  protection (it keys on `clip_file`). Order is always rename -> export -> post.

**Next: launch the whole-game timelapse (Step 6) now** -- it runs every game
(Kaveh, 2026-11-08), after `name-candidates` and BEFORE Kaveh starts reviewing,
as the one heavy job at this point.

### Step 1c -- tap-vs-Gemini check (do this before ranking is trusted)

**Every watch-tagged game, after `pre-label`, before Step 3 picks.** The
ranking trusts taps over Gemini (SKILL.md's settled decisions), and that is
right about *whether* a goal happened -- but a tap can be right about "a goal
happened" and wrong about "when". The clip window is built around the tap (15s
fixed-window lookback, or the nearest audio peak), so a late tap produces a
clip that starts after the ball is already in the net, and nothing in the
ranking flags it.

Hit 2026-10-04: Kaveh was swapping goalkeeper gloves for the first goals and
tapped ~22s late. `c011` (`source=mark`, `black_goal`) scored 2 and described
routine midfield play; `c012` (`source=both`, `white_goal`) scored 1 and
described the goalkeeper taking off his gloves. The real goal was ~22s before
the tap; the clip started 8s after it.

**Retime late taps BEFORE `pre-label`, not after** (Kaveh, 2026-11-08). The tap
time is baked into the clip window, the dot position and the score flip, which
are all burned into the review overlays. When a tap is known to be late (Kaveh
says so, or an earlier look at the footage shows it), edit that CLICK row's
`timestamp` (epoch ms) in the working copy `Raw\tally_*.csv` to about 3 s after
the real goal (the pipeline assumes taps trail the event by ~3 s), and keep the
untouched export as `tally_*.orig.csv` -- never edit the original export itself.
The cheaper fixes below (post_sheet rows, goal-search) are for taps found late
after the review clips already exist.

**The rule:** every row with a genuine goal tap (`mark_category` in
`white_goal`/`black_goal`, i.e. `source` `mark` or `both`) whose
`gemini_score` < 3, or whose `gemini_description` doesn't describe a goal /
ball in the net, is a probable "tap fell outside the actual goal clip" case.
It is a mandatory look, not a drop. Recovery, cheapest first:

1. **Watch the clip and its neighbouring candidates.** The true goal is
   usually just before the clip; tier/score ordering will have buried it, so
   look up the rows with the next-earlier `start_seconds` in the sheet, not
   the next rank.
2. **Shift the window earlier / extend it.** Add a row to the derived
   `post_sheet.csv` (Step 4b -- never hand-edit `review_sheet.csv`) with an
   earlier `start_seconds`, keeping `end_seconds` past the tap so the score
   still flips at the tap -- and recompute `score_flip_seconds` (tap global
   second minus the new `start_seconds`), since it is an offset into the
   clip.
3. **Merge adjacent candidates** via `post_sheet.csv` (Step 4b) when the goal
   is split across two clips.
4. **The goal isn't in any existing clip** (audio missed it too) -> Step 1d.

**Cross-check with tally arithmetic.** If the white+black tap counts match the
real final score (Oct-04: 7-9, they did), then a clip that looks like a goal
but has no tap, or a tap with no goal anywhere near it, almost always means a
mis-timed tap, not an extra or missing goal. Read the disagreement by
direction:

| Disagreement | Suspect first |
|---|---|
| Tapped goal clip, low score / no goal described | The clip window (late tap) -- this step |
| High-score goal-looking clip, no tap | Gemini (it called crossbar/post shots goals on Oct-04, and captioned untapped clips as goals), or a late tap whose clip merged into a later one |

Gemini can't be trusted either way near a tap boundary: the same clip can be
underscored because the goal is outside it, or overscored because of
celebration audio from a goal just before it.

### Step 1d -- goal-search recovery (when 1c finds a goal that no clip contains)

`scripts/goal_search.py` scans a stretch of raw footage with Gemini for every
ball-in-goal moment, independent of audio and tap windows. Use it only when
Step 1c has a tapped goal that no existing clip shows. Found the missing first
black goal on 2026-10-04 (global ~607 = 09:57:08; the tap was at 629.9).

**Pick the range from the taps.** A tap always comes AFTER its goal: scan from
the previous goal's tap (or kickoff) to a little past the suspect tap. Global
seconds are the review sheet's `start_seconds` axis.

```bash
export PATH="/c/Users/Kaveh/AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe/ffmpeg-8.1.2-full_build/bin:$PATH"
cd C:/dev/soccer-highlights
./.venv/Scripts/python.exe .claude/skills/kaveh_soccer_highlights/scripts/goal_search.py \
  --source-dir "D:/DCIM/DJI_001" \
  --start-seconds 0 --end-seconds 660 \
  --camera-note "camera behind white's goal in the first half, black attacks the near goal" \
  --out-dir "C:/local/scratch/goal_search_<date>"
# second pass, same out-dir, for far-end goals:
#   ... same flags ... --far-crop
# then cut review clips of the top candidates:
#   ... same flags ... --render-top 4 --review-dir "G:/My Drive/Photos and Movies/Sunday Soccer/<date>/Review"
```

What it does (full detail in the script's docstring):
- Cuts the range from the **`.LRF` proxy only** into 105s windows overlapping
  15s (`--window-seconds`/`--overlap-seconds`), ~640px, 10fps, small bitrate,
  with `T=<global second>` burned into every frame so Gemini's timestamps map
  straight back. Wall clock = the owning chunk's filename timestamp + offset
  (`discover_chunks`); the table prints both.
- One `gemini-flash-latest` call per window (not pro) with a purpose-built
  "list every ball-in-goal moment" prompt and schema, not
  `_DESCRIBE_PROMPT_V2`. `--camera-note` is the per-game camera/team context,
  same information as `--near-cam-team-first-half` but as free text for the
  stretch being scanned (say which half). `--timeout-seconds` defaults to 420
  and `--retries` to 3: the 60s default timed out ~1/3 of the same day's
  `pre-label` describe calls, and even at 420s the Oct-04 far-crop pass had
  2 of 6 windows time out once before a retry succeeded.
- `--far-crop` is a second pass on an 880x330 full-res crop of the
  middle/far pitch (`--crop` to change it), aimed at far-end goals and kickoff
  restarts. Far-end recall is poor even so; a far-end miss is "not found",
  not "no goal".
- Consolidates both passes' window JSONs in `--out-dir` and prints a ranked
  table (global second, wall clock, status, confidence, end, team,
  rationale). `probable` = two independent windows agree or a corroborator
  (celebration, keeper fetching the ball, kickoff restart after); `possible`
  = a single uncorroborated claim; `restart-only` = a restart with no goal
  claim before it (look for an unseen goal in the ~2 min before). Check the
  candidates against the tap constraints yourself: the goal must precede its
  tap, and the totals must still match the final score.
- `--render-top N` cuts `gsNN_<hhmmss>_g<globalsecond>.mp4` review clips
  (~12s before to ~10s after, 1280px/30fps/crf23/veryfast/stereo AAC) into
  `<out-dir>/review`, then copies them to `--review-dir`.
- Resumable: a window with a valid JSON is skipped; rerun the identical
  command after an interruption or for `FAILED windows`.

**Cost**: ~17 flash calls for ~12 minutes of footage (both passes, retries
included); Gemini itself takes ~20-90s per window. The window encodes are
what vary: a 65s window encoded in 16s on an idle laptop (2026-10-05 retest,
one call, found the goal), but each 105s window took 2.5-5 min on Oct-04
while other jobs were running, and the two passes took over an hour of wall
time end to end. Run it with nothing else heavy going.

**Only Kaveh can confirm a goal.** Send him the review clip names and what
each candidate claims; never report a candidate as confirmed from Gemini's
output alone. Ask: "Is there a goal in `gs01_095708_g607.mp4`, and which
team?"

**Once confirmed, add it to `post_sheet.csv`** (next to `review_sheet.csv`;
Step 4b) and export/post it like any other pick. The Oct-04 recipe:
- Window from ~12s before the real goal to just past the (late) tap --
  595.0 -> 636.0 (41s) there -- so the burned-in score flips at the TAP, per
  the settled decision. Do not move the flip to the real goal.
- Columns: `clip_file` = the `gsNN_...mp4` name; `start_seconds`,
  `end_seconds`, `duration_seconds`; `source=mark`; `mark_category`
  (`black_goal` there); `score_white`/`score_black` = the score as of the
  clip START; `score_flip_seconds` = tap global second - `start_seconds`
  (629.9 - 595.0 = 34.9); `score_flip_team`; `goal_this_end=True` for a
  near-end goal.
- Caption/description: run `label_audit.generate_description(clip,
  duration, cfg.gemini, tap_context=marks.tap_claim("<category>"))` on the
  review clip with `cfg.gemini.request_timeout_seconds = 420` and a few
  retries (`generate_description` returns None on failure rather than
  retrying itself); put the result in `gemini_score`/`gemini_caption`/
  `gemini_description`.
- Export with `seg_render.py --review-sheet <post_sheet.csv> --clip gsNN_...`
  (Step 4), then sample one frame before and one after the flip
  (`ffmpeg -ss <t> -i clip.mp4 -frames:v 1 out.png`) and check the score
  changes. Pass the same `post_sheet.csv` to `telegram-post` (Step 5).

### Step 2 -- keep the sheet pristine: DO NOT open the CSVs in Excel

No command here, just the standing gotcha that Steps 4b/5/5b keep pointing at.
`review_sheet.csv` has no BOM (deliberately, so `csv.DictReader(...,
encoding="utf-8")` reads the header correctly elsewhere in the codebase) -- which
means **Excel's default save silently mangles the Farsi `gemini_caption` column
into literal `?` characters**, real byte-level data loss and not a display issue.
Tally CSVs are vulnerable too: re-saving a raw export from a spreadsheet adds
thousands separators to the epoch timestamps (Sep-27's `"1,790,529,761,521"`).

- Don't open the originals in a spreadsheet. If you must, work on a **copy**
  (e.g. `review_sheet_copy.csv`) and import it via *Data -> From Text/CSV* with
  UTF-8 explicitly selected.
- Always source captions for export (Step 4, burned into the video) from the
  original, untouched `review_sheet.csv` (or a `post_sheet.csv` derived from
  it, Step 4b).

### Step 3 -- decide the final picks

No command for this -- read the ranked sheet, watch clips as needed, decide which
`clip_file`s are the real highlights. Typically the score>=4 clips plus any
score-3 clips whose `notes`/`gemini_description` make them worth including (a
near-miss, a funny moment, etc.) -- gemini_score is a triage aid, not the
final word. **This is the actual decision step** -- Kaveh watches the
higher-ranked clips directly and picks off the ranked order +
`gemini_description`/caption text; nothing is written back to the sheet.

**When candidates are ready for review (after Step 1b/1c, and once the Step 6
timelapse is rendered or at least launched), Claude prints the pick format below
to Kaveh, unprompted**, so he can write his picks in it (added 2026-10-18). One line per pick, rank first, optional tokens in any
order:

```
<rank> [crop=near|far|wide|left|center|right|full] [trim=N | trim=A-B] [extend=N]
      [slomo | slomo=A-B | slomo=A-B@S | slomo@S] [stitch=A-B@CROP[@S]] [bright]

r03                       # export as-is; crop = the sheet's action_region (the cyan box)
r04 trim=58               # export [48s, 62s] around the goal; extended to cover the tap
r05 crop=left             # the box was wrong -> override the crop
r07 slomo                 # replay [dot-3.5s, dot+1s] at 0.25x, appended after the clip
r07 slomo=6.5-9           # custom window, seconds on the review clip's own timeline
r09 slomo=4-7@0.5 crop=full   # custom speed; full = no crop
r01 slomo trim=0-25       # export exactly [0s, 25s]; replay centred on the sheet's dot
r23 extend=6              # whole review clip plus 6 more seconds from the source
r55 stitch=20-26@far      # after the live clip, replay 20-26s cut with the far box, normal speed
r55 stitch=20-26@far@0.5  # same at half speed
r03 bright                # lift a dark clip (Step 3b says which ones need it)
```

- `<rank>` = the `rNN` prefix of the rank-named review file (`r3` and a full
  `clip_file` name also work).
- **`near` / `far` crops** (2026-10-26, end-cam games): explicit 16:9 boxes in
  `crop.boxes` (`config/default.yaml`), signed off by Kaveh on a reference frame
  of the Oct-25 field -- near = pop-up goal + area in front, far = far goal +
  area in front. `pre-label` assigns near/far to goal-tapped clips, from the
  tap team + halftime swap (`is_near_cam_goal`); every other clip gets `wide`
  (2026-11-01, the whole field; Gemini's thirds are a different geometry) unless a
  pick says `crop=near|far|wide|full`.
  Center-cam games still use Gemini's left/center/right. The boxes are tied to
  one camera mount: re-draw and re-confirm on a frame if the framing changes.
  Export width stays 2560, so the far box (~1440px of 4K) is upscaled ~1.8x.
- The dot in each review clip marks the default slow-mo center (blue = the clip has a goal
  tap, else red = a `moment` tap, else yellow = audio only -- see `slomo_center_source`); the
  cyan box is the crop export will use unless `crop=` overrides it.
- `trim=N` (2026-10-19), N = the second on the review clip's own timeline where
  the goal/moment happens: exports [N-10, N+4] instead of the whole 40-110s
  candidate. If the sheet's score flip (the tap) lands after N+4 the window
  stretches to tap+1.5s so the counter visibly flips; if the tap is more than
  15s after N it stops at N+15 and prints a loud `WARNING` (the score will not
  change in that clip). A flip before the window starts the clip on the
  post-flip score. `slomo` with trim defaults to [N-2, N+1]; slomo windows stay
  on the original review-clip timeline. Tokens may be separated by spaces
  and/or commas, any case (`R04 trim=58, slomo`). Defaults: `trim:` in
  `config/default.yaml`.
- `trim=A-B` (2026-11-20; Kaveh usually gives start-end seconds when shortening a
  long clip -- `trim=N` stays for the single-second form), A < B in seconds on the
  review clip's timeline, A >= 0: exports exactly [A, B]. **Never auto-stretched**
  to cover the score-flip tap (the human chose the window); a flip after B prints a
  loud `WARNING` that the counter will not flip in that clip, a flip before A
  starts the clip on the post-flip score. B past the clip's end is clamped to it
  with a printed warning (`extend` is how to go past it). `slomo` with `trim=A-B`
  and no explicit window centres on the sheet's dot, but only if the dot lies
  inside [A, B]; otherwise validation fails and asks for `slomo=A-B` (no guessing).
- `extend=N` (2026-11-20), 0 < N <= 30: adds N seconds of SOURCE footage after
  the live window (after any trim), so `r23 extend=6` is the whole review clip plus
  6s from the card. Crosses chunk boundaries like any other export; scoreboard
  and clock keep running through the added seconds. A warning prints if the
  footage runs out. Slow-mo/stitch windows are unaffected.
- `stitch=A-B@CROP[@S]` (2026-11-20): after the live clip (in its own crop), append
  a replay of review-clip seconds [A, B] cut with `CROP` (any `crop=` value; named
  boxes resolve through the same config lookup) at normal speed, or at
  speed S in (0, 1] (`@0.5`). Audio: the source audio at normal speed, muted (silent
  AAC track) only when S != 1 (Kaveh, 2026-11-21); scoreboard with the score
  as of the replay's source moment, clock on true wall-clock, REPLAY badge (the
  speed is shown only when S != 1). One `stitch` per pick; **it cannot be combined
  with `slomo` yet** (validation error).
- `bright` (2026-11-30): exposure lift for that pick, live part and replays
  alike. Off unless written; Step 3b decides where to offer it.
- Save the lines as-is to `Review\picks.txt` (UTF-8) and pass it straight to
  Step 3b, then Step 4. Every line is validated before anything renders; all bad
  lines are reported together.

### Step 3b -- darkness check, then offer the fix (`exposure-check`)

**Run this on the picks of every game, before Step 4.** The camera meters for the
whole frame, so under a bright sky, or on a far crop under cloud, the pitch comes
out underexposed (2026-11-29: 11 of 15 picks). The check takes a few minutes at
most and changes nothing:

```bash
cd C:/dev/soccer-highlights
./.venv/Scripts/python.exe -m soccer_highlights.cli \
  --source-dir "D:/DCIM/DJI_001" \
  exposure-check \
  --review-sheet "G:/My Drive/Photos and Movies/Sunday Soccer/<date>/Review/review_sheet.csv" \
  --picks-file "G:/.../<date>/Review/picks.txt"
```

It prints one brightness figure per pick (the 60th-percentile luma of the whole
export crop, pooled over five frames, from the `.LRF` proxy) with the share of the
crop that is in shadow (pixels under luma 40), marks the dark ones, and prints
the pick lines again with `bright` added to those. A mid-high percentile reads
the lit part of the picture, so a tree's shadow across the field does not make a
sunny clip look dark (the old lower-half median flagged 6 fine Dec-06 clips for
that). If a flagged pick shows a high shadow share (over ~40%), look at a frame:
the percentile can fall into the shade there.

- **No pick is dark:** say so in one line and go on to Step 4.
- **Some are dark:** tell Kaveh which ones and **ask** whether to brighten them.
  It is his optional step, never applied on its own. Name the cost: shadow noise
  about doubles on the darkest clips, files grow up to ~60% at the same CRF,
  encoding is ~10% slower, and softness on an upscaled far crop stays. If he says
  yes, save the printed lines as `Review\picks.txt`.
- Show him a before/after frame when the look is new to him or a figure is close
  to the threshold.
- The threshold (`export.brighten.dark_below_luma: 70`, percentile
  `luma_percentile: 60`, 2026-12-11) rests on TWO labelled games: Nov-29's dim
  picks measure 42-62, fine picks (Nov-29 and Dec-06) 76-100. Look at a frame
  before trusting a value within a few points of it, and move the threshold in
  `config/default.yaml` if it proves wrong. Winter brings more cast shadow and
  dark days: note which picks Kaveh judges dark or fine and re-check the margin.
- Re-doing an already exported clip: add `bright` to its line and delete that
  output first (both export commands skip a finished file). `seg_render.py`
  discards stale segments by itself.
- The curve and saturation boost live under `export.brighten`. Stronger lifts
  were tried and rejected (the grass turned grey).
- The whole-game timelapse is not brightened.

### Step 4 -- export share-quality clips (`export-picks`)

**Sources come from the memory card** (`--source-dir "D:/DCIM/DJI_001"`; raw video is
not on Drive since 2026-11-08) -- confirm the card is still inserted and readable
before starting, and keep it in until every export is done.

```bash
export PATH="/c/Users/Kaveh/AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe/ffmpeg-8.1.2-full_build/bin:$PATH"
cd C:/dev/soccer-highlights
./.venv/Scripts/python.exe -m soccer_highlights.cli \
  --source-dir "D:/DCIM/DJI_001" \
  export-picks \
  --review-sheet "G:/My Drive/Photos and Movies/Sunday Soccer/<date>/Review/review_sheet.csv" \
  --picks-file "G:/.../<date>/Review/picks.txt" \
  --crf 30 \
  --out-dir "G:/My Drive/Photos and Movies/Sunday Soccer/<date>/Share"
```
`--picks-file` (Step 3's format), `--picks "r03; r05 crop=left"` (same
grammar inline) and the older `--clips clip_0NN.mp4,...` are mutually
exclusive. `--no-crop` ignores the sheet's `action_region` for the whole run.

**Crop and slow-mo at export** (2026-10-18):
- **Crop**: a 2/3 x 2/3 window of the 4K frame (2560x1440, `crop:` in
  `config/default.yaml`, geometry in `soccer_highlights/crop.py` -- shared
  with the review box so they can't disagree), cut BEFORE scaling, so it is
  1.5x the detail at the same share width with no upscale. Default = the
  sheet's `action_region`; blank or an older sheet without the column = full
  frame, byte-identical to the pre-crop filter chain.
- **Slow-mo replay**: appended after the live clip; decodes the 119.88fps
  source at full rate and stretches pts BEFORE the fps filter, so 0.25x is
  true 4x slow-mo from real frames (no interpolation). Muted (a silent AAC
  track matching the source layout keeps concat/Telegram clean), same crop,
  scoreboard on with the score as of that moment, clock showing true
  wall-clock (ticks slowly). Live and replay parts are encoded with identical
  settings and joined by stream-copy concat. A REPLAY badge (flashing gold dot,
  "REPLAY", speed) hangs under the scoreboard for the replay only; it is
  overlaid after setpts+fps so the blink (`replay_badge_flash_hz`, default
  1.25) is in output time. Only drawn when there is a scoreboard.
- **Cost**: a default 3s window = 12 output seconds -- budget ~3-5 extra
  minutes per slow-mo pick on this laptop, and more `--crf` headroom for the
  50MB limit. A long window (e.g. 8s at 0.25x = 32s) is one long segment.
- **Trim** (2026-10-19): `trim=N` cuts the live part to [start+t0, start+t1]
  (`picks.trim_window`); burn-in clock epoch, scoreboard (rebased flip) and
  seg_render's `plan.json` all follow the trimmed window. The slow-mo replay is
  still cut from the full clip and keeps the original-timeline score. A trimmed
  clip over ~15s still goes through `seg_render.py`.
  `trim=A-B` (2026-11-20, `picks.explicit_trim_window`) takes the same path with
  exactly [A, B] and no tap stretch; `extend=N` lengthens the live interval, so
  slices, clock epoch and scoreboard follow it (`ResolvedPick.live_window`).
- **Stitch** (2026-11-20): reuses the slow-mo replay machinery
  (`render.build_pick_replay`): silent-AAC track only when slowed (a 1x stitch keeps the source audio), identical encode
  settings, stream-copy concat, replay-timeline score and clock; its pieces carry
  their own crop and speed, and the REPLAY badge omits the speed at 1x. In
  `seg_render.py` it is the last resumable segment, and its window, crop and
  resolved box are in `plan.json`, so changing the stitch (or a config box)
  discards stale segments. Budget like slow-mo: output seconds = window / speed.
- **Re-exporting a pick with different options**: `export-picks` skips an
  existing playable output regardless of crop/slow-mo -- delete the old file
  first.
- **`seg_render.py`** (clips >15s) takes the same grammar: `--pick "r07
  slomo=6.5-9 crop=left"` inline, or `--clip r07 --picks-file picks.txt`. The
  replay (slow-mo or stitch) is its last resumable segment, and a `plan.json`
  next to the segments discards stale segments if the crop / slow-mo / stitch /
  trim / extend plan changed between runs. Examples: `--pick "r23 extend=6"`,
  `--pick "r55 stitch=20-26@far@0.5"`.
Re-encodes just the picked clips (by `clip_file`, reading start/end straight from
the sheet -- no re-detection, no index-drift risk) from the **full-res 4K `.MP4`**
(never the `.LRF`) at `export.*` settings, with `--crf` overriding the archival
default (18) **for this invocation only** -- it doesn't touch `config/default.yaml`
or persist anywhere; the plain `export` command (every detected candidate, not just
picks) still uses CRF 18 unless you pass the flag there too.

**Every `export-picks` / `seg_render.py` clip carries the broadcast ticker**
(2026-11-29; design in
`docs/superpowers/specs/2026-11-29-caption-ticker-design.md`): a bottom bar
scrolling the row's `gemini_caption` left to right, the `فوتبال یکشنبه` logo
block, a `گزارش هوشمند` tag with the Gemini sparkle that turns into a red goal
tag on the same frame the scoreboard changes, and a corner logo top right.
`--no-ticker` (both commands) or `export.ticker.enabled: false` removes all of
it. The timelapse carries only the corner logo (Step 6). Review clips and the
plain `export` command stay unbranded. This is part of the standard weekly
flow: nothing to switch on.

- The caption is whatever the sheet holds -- no proofreading gate (Kaveh:
  Gemini's mistakes can be funny). To change a burned-in caption after an
  export, edit the cell AND delete that clip's output file: both commands skip
  a finished output. (For a half-rendered clip, `seg_render.py` notices the
  new caption and discards its old segments by itself.)
- A blank caption (clip Gemini never described) exports with the corner logo
  only. A sheet with no `gemini_caption` column is not branded at all.
- Scroll position follows the clip's output time: continuous across chunk and
  segment joins, normal speed through slow-mo replays. 325 px/s at 2560 wide;
  a very long caption may not finish one pass in a short clip.
- **Any new Persian string drawn by ffmpeg must be wrapped in U+202B ...
  U+202C** (`brand.rtl`): drawtext assumes a left-to-right paragraph and puts
  end punctuation on the wrong end. Shaping lives in `soccer_highlights/brand.py`,
  layout and timing in `ticker.py`; strings, speed and fonts under
  `export.ticker`. Fonts are vendored in `assets/fonts/` (Vazirmatn, OFL).
- Missing fonts or failed shaping stop the export before the first frame.
- Measured cost (2026-11-29): none -- 0.98x the plain export's CPU seconds on
  a two-plate segment, and slightly smaller output.

**The wall-clock time of day is burned into every exported clip** (top-left,
e.g. `Aug 30 07.46.36 AM`), added 2026-08-31. It's on by default; pass
`--no-burn-in-time` to turn it off for one invocation. Only exports get it --
`pre-label` review clips stay clean.

- The clock is anchored per source chunk's own filename timestamp, not by
  adding elapsed seconds to a session start, so it doesn't inherit the
  continuous-recording drift that makes media time run early (same
  re-anchoring `name-candidates` does -- the burned-in time and the clip's
  `746a` name tag agree, which is a free sanity check on any exported clip).
- A clip spanning a chunk boundary correctly **jumps** the clock across the
  camera-stop gap rather than interpolating through it.
- **Measured cost: none.** Paired local re-encodes came out at 80.3s (on) vs
  81.1s (off) -- the overlay is below noise, and output size moved -0.04%, so
  it doesn't change the CRF-vs-50MB calculus below. (Full export runs on this
  laptop vary ±30% run to run from Drive I/O, so don't try to read the
  overlay's cost out of an end-to-end export timing.)
**A scoreboard is burned in** on any game that has watch marks (design signed
off 2026-09-05): a dark bar top-left with a WHITE pill, the score, a BLACK
pill, and the clock past a gold rule. It reads the `score_*` columns straight
from the sheet -- so it is only as right as those columns, and Step 1's score
check is what stands between a wrong tally and a wrong score in the group.

- **No marks means no scoreboard.** With blank score columns the clock falls
  back to the plain box it has always been drawn in, so an audio-only game
  looks exactly as it did before. A scoreboard with empty pills and no
  numbers would be worse than none.
- **How it is built** (`soccer_highlights/scoreboard.py`): the chrome --
  panel, pills, gold rule -- is drawn once with Pillow and composited by
  ffmpeg `overlay`; the score and clock stay `drawtext` on top, because both
  change (the score flips, the clock ticks). Geometry is authored for a
  2560px frame and scaled by the actual output width. The chrome PNG is
  cached in the temp dir, keyed by everything that affects its pixels.
- **The board is ~37% of frame width.** If that ever needs trimming, the
  clock is the cheapest thing to pull back out of the bar.
- Inside the board the clock is time-only (`scoreboard_time_format`); the
  standalone fallback clock keeps its date. The panel is measured from the
  configured format, so changing the format resizes the panel to match --
  don't hardcode a width.

- **The score flips at the TAP, not at the goal.** Deliberate: a broadcast
  score graphic also updates a beat late, it behaves identically whether or
  not audio found a peak, and it doubles as feedback on how fast the tap was.
- If a press was too slow to cover within the cap, the flip falls back to the
  clip's midpoint -- deterministic, and dependent on neither audio nor press
  timing, which are the two things that failed in that case.
- Both `export-picks` and `seg_render.py` read the same columns, so a long
  clip rendered in segments gets the identical overlay. The flip is rebased
  per segment/per chunk-piece; if you ever see the score change in the wrong
  place, that arithmetic is the first suspect.
- Tunables live in `ExportConfig` (`burn_in_time`, `burn_in_time_format`,
  `burn_in_font_path`, `burn_in_font_size`, `burn_in_margin_px`; plus
  `burn_in_score`, `scoreboard_scale`, `scoreboard_time_format`,
  `score_home_label`/`score_away_label`, and the bold/narrow font paths the
  board draws with). Two hard
  constraints, both verified against ffmpeg 8.1.2 and both documented in the
  code: the time format **must not contain a `:`** (drawtext's
  `%{pts:gmtime:...}` splits its own arguments on colons and dies with
  `%{pts} requires at most 3 arguments`), and the font must be given as a
  **file path, never a `font=<family>` name** (fontconfig has no config file
  on this Windows box, so a family name segfaults ffmpeg outright).

**Pick CRF per clip, not once for the batch.** Telegram's Bot API `sendVideo` has
a hard **50MB** per-file limit, and that limit is *per file* -- so a single global
CRF either busts the cap on the longest clip or throws away quality on all the
short ones. Measured on the Aug-23 game: output size varies **~5x with scene
motion at a fixed CRF** (1.6-3.5 MB/s at CRF 18 across that game's clips). What
that worked out to in practice, and a reasonable starting point for a new game:

| clip duration | CRF | resulting size |
|---|---|---|
| <= 14s | 18 | 23-47MB |
| ~18s | 22 | 23-26MB |
| 40-45s | 24-30 | 25-35MB |

**Re-measure instead of extrapolating.** The usual "+6 CRF halves the bitrate"
rule of thumb was badly wrong on this footage: on a static wide-shot clip the
real factor was ~1.25x per *single* CRF step (9.8MB at CRF 30 -> 88.7MB at CRF 20
on the same clip -- a 9x swing over 10 steps). Render one clip, read the actual
size, then solve for the CRF the rest need.

**Speed: budget ~37x realtime**, not the ~10x figure in `ExportConfig`'s older
comment (that benchmark was not run against sources on the Drive path).
Re-measured 2026-08-23: 5s of footage took 188s end to end. Decode alone is a
~20x realtime floor; `preset medium` adds ~88s per 5s, `preset veryfast` only
~36s. A 10-clip / ~208s batch is therefore **~2.2 hours**. Don't run it alongside
another heavy render/encode job.

**Budget two figures, idle vs contended.** On 2026-10-04, with nothing else
running, `seg_render.py` rendered the 41s `gs01` clip in ~7 min (~10x
realtime, not 37x). Earlier the same day, exports ran ~18 min per clip while
a 42GB robocopy to Drive, Drive's own sync, and two agents competed for the
CPU. Don't run the Drive copy (or any other heavy job) at the same time as
exports; finish one, then start the other.

**Render to a LOCAL out-dir, then copy to `Share\`.** Writing a large file
straight to the Google Drive path is what stalled and killed the first Aug-23
attempts -- Drive FS warnings in the Windows event log lined up exactly with the
deaths (`Get-WinEvent -FilterHashtable @{LogName='System'; ID=42,107,1}`).

**For any clip over ~15s of footage, use `scripts/seg_render.py` instead.** At
37x realtime, ~15s is all that fits in a 10-minute command timeout, and long
unattended runs on this laptop get killed often enough that a 25-minute
single-shot render is a coin flip. `seg_render.py` splits one clip into
segments, renders only the missing ones (one per invocation by default), and
stream-copy concats when they're all present -- rerun the identical command
until it prints `DONE`:

```bash
./.venv/Scripts/python.exe .claude/skills/kaveh_soccer_highlights/scripts/seg_render.py \
  --source-dir "D:/DCIM/DJI_001" \
  --review-sheet "G:/.../post_sheet.csv" \
  --clip "r30_31_s2_821a_c025_c026.mp4" --crf 24 \
  --out-dir "C:/local/scratch/export" [--seg-seconds 11.0] [--max-segments 1]
```

**A failed card read fails the export** (2026-11-30: a render finished `DONE`
with its last 3.7s frozen and silent). ffmpeg's default is to treat a read error
as the end of the file and exit 0, so `export-picks`, `export`, `seg_render.py`
and `timelapse_render.py` run it with `-xerror`, retry a failed encode up to 3
times (30s apart), and give a file its final name only after a successful encode
(a leftover `*.partial.mp4` is a killed or interrupted run; safe to delete). If
all 3 attempts fail the command stops with a message: check the card, rerun to
resume. `export.fail_on_read_error: false` restores the lenient behaviour, only
for a file that fails every time -- watch that clip afterwards. These four also
keep the display awake while they render (`power.keep_awake`). `pre-label`'s
review clips and `goal_search.py` do neither.

**Always verify an export before trusting it.** A killed render leaves a large
file with no `moov` atom that no player will open. `export-picks` and
`seg_render.py` both now check with `render.is_playable()` (an `ffprobe`
duration read) rather than `size > 0`, and delete-and-re-render anything
truncated -- but if you produce clips any other way, check them yourself:
`ffprobe -v error -show_entries format=duration -of csv=p=0 clip.mp4`.

### Step 4b -- merging two adjacent candidates into one clip

When two candidates are really one moment split in half, don't hand-edit
`review_sheet.csv` (it stays the pristine record of what the pipeline produced). Build a small derived
**`post_sheet.csv`** next to it with the same `clip_file`/`start_seconds`/
`end_seconds`/`gemini_caption` columns, one row per final pick, and give the
merged row the earlier clip's start and the later clip's end -- the gap between
them gets filled in automatically since the export just cuts one interval. Join
the two Farsi captions for the merged row. Then point **both** `export-picks`
and `telegram-post` at `post_sheet.csv`; both only need those columns, and the
real `review_sheet.csv` stays pristine.

The same file carries the other derived rows: a window shifted earlier for a
late tap (Step 1c), and a goal recovered by `goal_search.py` (Step 1d has the
full column recipe). Copy the `score_*` columns along with the row so the
scoreboard renders, and fix caption typos here, not in `review_sheet.csv`.

### Step 5 -- post to Telegram (`telegram-post`)

**Always dry-run first:**
```bash
cd C:/dev/soccer-highlights
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe -m soccer_highlights.cli \
  telegram-post \
  --review-sheet "G:/My Drive/Photos and Movies/Sunday Soccer/<date>/Review/review_sheet.csv" \
  --clips-dir "G:/My Drive/Photos and Movies/Sunday Soccer/<date>/Share" \
  --clips clip_0NN.mp4,clip_0MM.mp4,... \
  --dry-run
```
Confirms: files exist and are under the 50MB limit, the send order, and that bot
credentials work (`getMe` check).

**No message text is attached** (Kaveh, 2026-11-30): the ticker already burns the
Farsi caption into each video (Step 4), so a clip posts as a bare video. Add
`--captions` only when the clips were exported without the ticker
(`--no-ticker`); it attaches `gemini_caption` (falling back to the clip_file
name), and `PYTHONIOENCODING=utf-8` then keeps the Farsi dry-run output from
crashing a cp1252 Windows console.

**Posted in chronological (game) order automatically, not the order `--clips`
lists them in** (fixed 2026-09-08, after Sep-06 was posted in rank/score
order and read confusingly out of game order) -- `telegram-post` sorts by
the sheet's `start_seconds` internally regardless of how you pass `--clips`.
Nothing to remember here; just pass whichever clip_files you picked, in any
order.

**Clips arrive here already carrying the burned-in time of day** -- that
happens in Step 4's export encode, not here. `telegram-post` is a pure upload
and should stay one: it never re-encodes, so there's nothing to overlay at this
stage. If a posted clip is missing the timestamp, the fix is upstream (re-export
it), not a post-processing pass.

**Posting at night: add `--silent`** (2026-11-10; `telegram-post` and `telegram-message`): sends with
`disable_notification`, so the group's phones don't buzz. The Nov-08 exports finished at 03:30 and
the group is a dozen dads; check the clock before the real send.

**Then the real send**, same command minus `--dry-run`. Successfully-sent clips are
recorded in `<clips-dir>/.telegram_sent.json`; **a rerun skips anything already
in that file**, so it's always safe to re-run after a partial failure without
double-posting to the group.

**Upload timeouts**: `request_timeout_seconds` covers the whole upload, not just
the connect, so it has to fit the largest file the 50MB cap allows on a home
upstream link. The old 120s default died mid-upload on a 45MB clip (2026-08-23)
right after succeeding on a 24MB one; the default is now 900s. If a future
connection is slower still, raise it for one run without editing config:
`SOCCER_HL__TELEGRAM__REQUEST_TIMEOUT_SECONDS=1800`. Posting in batches of ~3
clips also keeps any single failure cheap, and the sent-file makes resuming free.

`--review-sheet` here only needs `clip_file`/`start_seconds` (plus
`gemini_caption` with `--captions`) -- point it at the **original**
`review_sheet.csv` or `post_sheet.csv`, not an Excel-edited copy (Step 2's
warning).

### Step 5b -- the final group message (`telegram-message`)

**Every game, after the clips and the timelapse are posted** (Kaveh, 2026-11-21).
Until 2026-11-15 this was the "raw footage lives here" announcement; raw video no
longer goes to Drive, but the shared Drive folder still holds the Review
candidates and the Share exports, so the message stays and its job changed. Past
versions (Aug-30, Oct-04/11/18/25, Nov-01, Nov-08) were checked when this was
rewritten, and the useful parts of each are folded in below.

**What it says -- a few Farsi sentences, plain prose, NO bullet points:**
1. How many clips were posted (the highlight clips; mention the whole-game
   timelapse separately if it went out).
2. The final score, white first: `سفید ۳ - ۲ مشکی` (the score at the end of the
   real game, not the last scoreboard value if the camera died early).
3. When the game happened: the date and the clock time it was played (first to
   last recorded chunk on the card, `ingest-marks`/`name-candidates` print the
   local times; e.g. Sunday 15 Nov, about 9:45 to 11:30).
4. Where the Drive folder is: the shared Sunday Soccer link, then
   `<date> ← Review` (every candidate clip, not only the highlights) and
   `Share` (what was posted). The link is the same every week and lives in
   Claude's private memory (`reference_raw_footage_drive_link.md`) -- never in
   this public repo. Read it from memory; ask Kaveh if memory is unavailable.
5. **Weather for BOTH Sundays, each only if data is available** (Kaveh,
   2026-11-21: past messages carried only the game day's weather; now both).
   Location is the Adabestan Persian School, **651 Dana Ave, San Jose, CA 95126**
   (AccuWeather location key 347630 for 95126). Load the AccuWeather tools with
   ToolSearch first (`widgets-search-claude`, `-daily-claude`, `-hourly-claude`,
   `-historical-claude`), otherwise a web search.
   - *The game that happened*: what the weather was on game day. AccuWeather's
     historical tool returns only climate normals, not observed weather (checked
     Nov-08 and Nov-15), so use what Kaveh told you at the start of the session
     (Nov-15: "perfect weather") or what the footage plainly shows (sunny, clear,
     overcast, wet) -- one short clause, no invented temperatures. If neither
     exists, leave it out.
   - *The upcoming Sunday* (the next calendar Sunday after the day you post;
     posting on a Sunday means the following one): the daily forecast for that
     date -- sky, high temperature (give °C with °F in brackets) and rain
     chance. The daily forecast covers the whole day and the hourly one only the
     next ~12 hours, so say it is for the whole day rather than implying a
     morning figure you do not have.
   **Never invent or guess either one**; a missing half is simply omitted.
6. Only if it applies, one sentence on anything that makes the clips misleading
   -- the camera died early and the last goals are unrecorded, a goal was
   outside the frame, some clips are muted for privacy (Oct-18's message had all
   three). Do not name scorers (no face recognition, Kaveh's rule from Nov-08).

Mechanics (`telegram-message`, added 2026-08-31, a one-off plain-text
`sendMessage`, no video):

```bash
cd C:/dev/soccer-highlights
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe -m soccer_highlights.cli   telegram-message --text-file "<UTF-8 .txt with the Farsi message>" --dry-run
```
then the same command minus `--dry-run` (add `--silent` at night). **Always write
the Farsi text to a UTF-8 file and pass `--text-file`**, never the text inline on
the command line -- RTL text as a raw shell argument risks the same
console-encoding mangling as Step 2's mojibake warning, and unlike clips there is
no `.telegram_sent.json` guard against a duplicate send, so get the dry-run output
right before sending for real. Write the file from Python with
`encoding='utf-8'` (Write tool is fine too) and read the dry-run back.

Shape of the Nov-21 message, as a template (not a fixed script; the numbers,
dates, link and forecast change every week):

```
سلام به همه! این هفته ۱۹ کلیپ و تایم‌لپس کل بازی رو گذاشتم. نتیجه نهایی بازی سفید ۳ - ۲ مشکی شد؛ بازی یکشنبه ۱۵ نوامبر از حدود ۹:۴۵ تا ۱۱:۳۰ بود. همه کلیپ‌های کاندید توی پوشه Review و کلیپ‌های ارسال‌شده توی پوشه Share این بازی هست:
<Drive link> ← 2026-Nov-15
هوای بازی: <یک عبارت کوتاه>. پیش‌بینی هوا برای یکشنبه آینده در مدرسه ادبستان (سن‌هوزه): <آسمان، دما، احتمال باران>.
```

### Step 6 -- whole-game timelapse, EVERY game (`timelapse_render.py`)

**Runs every game (Kaveh, 2026-11-08; was "optional, only on request"): right after
`name-candidates` (Step 1b) and BEFORE Kaveh starts reviewing, as the one heavy job
at that point** -- it is numbered 6 because it was added last, not because it comes
last. Added 2026-09-29 after a 25-minute single-chunk prototype landed well ("fun",
"one funny clip to share"). Speeds the ENTIRE game's recorded footage (every chunk,
back to back) down to a short clip (Kaveh's first full-game ask: 40s), with the real
scoreboard/clock burned in and a real-speed audio snippet laid under it, sized to
fit Telegram's 50MB cap. Sources from the memory card like every other step.

```bash
export PATH="/c/Users/Kaveh/AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe/ffmpeg-8.1.2-full_build/bin:$PATH"
cd C:/dev/soccer-highlights
./.venv/Scripts/python.exe .claude/skills/kaveh_soccer_highlights/scripts/timelapse_render.py \
  --source-dir "D:/DCIM/DJI_001" \
  --tally-csv "white_goal=G:/.../<date>/Raw/tally_white_goal.csv" \
  --tally-csv "black_goal=G:/.../<date>/Raw/tally_black_goal.csv" \
  --clock-offset-seconds <from Step 0c, usually omit> \
  --out-dir "C:/local/scratch/timelapse_<date>" \
  --out-duration-seconds 40
```

**Always sources from the `.LRF` proxy, never the 4K masters.** A literal speed-up needs to fully decode every source frame before `setpts`/`fps` can discard most of them -- there's no way around that cost regardless of hardware. At the 4K masters' established ~20x-realtime decode floor, a full ~82-minute game would take **over a day**; the `.LRF` proxy ran close to 1x realtime on the chunk-1 prototype (1493s of source in ~1500s wall time), putting a full game at roughly 80-90 minutes instead. Re-measured 2026-10-04 on an idle machine, reading the `.LRF`s from the memory card: the whole game finished in ~18 minutes. Budget ~18 minutes idle and the 80-90 figure when anything else is competing for the CPU (see Step 4's idle-vs-contended note). Since the final output is also compressed to fit 50MB at ~40s (~10Mbps) and blurred by a 100x+ speedup either way, there is no visible quality argument for paying the 4K cost -- don't second-guess this without a real reason tied to a specific game.

**Design, for when this needs revisiting**: draws the scoreboard/clock against REAL time first (reusing `render.py`'s existing per-clip drawtext building blocks almost verbatim -- `_drawtext_score_stage`, `_drawtext_clock_stage`, `scoreboard.chrome_png`), THEN applies `setpts`/`fps` as the LAST stage of the filter graph to compress time. This means the already-correctness-tested score-flip and clock logic never has to know a speedup is coming -- it draws at real speed exactly like a normal export, and `setpts` squeezes the correct frames down afterward. The one real extension over the existing code is `_score_segments`, which generalizes `render._score_filters` (built for a single candidate clip, so it only ever handles 0-1 goals) to the several real goals a whole ~25-minute chunk contains -- it walks `marks.score_events()`'s sorted (time, team) list into contiguous (start, end, white, black) windows per chunk.

**Two-phase, deliberately resumable like `seg_render.py`**: phase 1 (per-chunk decode+overlay+speed-compress) is the expensive ~80-90 minute part, and renders one file per chunk with an `is_playable` skip-if-exists check -- that cost must never be paid twice on this laptop's history of sleep/terminal-closure interruptions. Phase 2 (concat the now-tiny per-chunk pieces, mux in a real-speed audio snippet, pick a final CRF to land under 50MB) operates on an already-short master, so it's cheap to re-run repeatedly while tuning size -- rerun with just `--final-crf` bumped (no need to redo phase 1) if the first pass comes out over the cap.

**Verify with sampled frames before trusting it, not just `ffprobe`.** The scoreboard/clock math here is a genuine extension of tested code, not a reuse of an already-verified path -- pull several frames at random/spread-out timestamps (`ffmpeg -ss <t> -i timelapse_final.mp4 -frames:v 1 out.png`) and eyeball that the score and clock actually look right (score only goes up, never resets; clock generally moves forward through the compressed timeline, jumping at halftime rather than running backward) before calling it done or posting it.

**Audio** is one continuous real-speed snippet (not per-goal synced bursts) from a lively stretch of play, picked via `--audio-start-seconds` (a global game-second) -- pick something worth hearing (e.g. the moments around a clean near-cam goal), don't rely on the default heuristic without checking it lands somewhere good.

**Corner logo** (Kaveh, 2026-11-29, standard every game): the final mux puts the
ticker's channel logo top right, matching the scoreboard's height. It is applied
in phase 2, so adding or removing it (`--no-ticker`) re-runs only that cheap
pass over the existing master. No caption bar on the timelapse.

**Filing**: the render goes to a local scratch dir (never straight to Drive); copy `timelapse_final.mp4` into the game's `Share\` folder so the game's posted artifacts live in one place.

**Posting**: not part of `telegram-post`'s sheet-driven flow (it isn't a `review_sheet.csv` row) -- send it as a separate `telegram.send_video` call with its own short Farsi caption (it has no ticker, so this one keeps its text), after the regular picked clips.

---

## Known gotchas, quick index

| Symptom | Cause | Fix |
|---|---|---|
| `FileNotFoundError` on ffprobe/ffmpeg | Bash tool's cached `$PATH` predates ffmpeg reinstall | Prepend the WinGet bin dir in the *same* command |
| Farsi captions show as `?` | Excel silently re-saved the CSV in a non-UTF-8 codepage | Source captions from the untouched original sheet |
| `UnicodeEncodeError` printing captions | Windows console is cp1252, not UTF-8 | `PYTHONIOENCODING=utf-8` on the command |
| Gemini `402 ... prepayment credits are depleted` partway through `pre-label` | Prepaid balance ran out; every later describe fails | Kaveh tops up at ai.studio/projects, then retry only the `null` cache entries with a `run_describe_only`-style scratch script and patch the sheet (Step 1) -- no re-render. All taps first |
| Persian `!` or `.` drawn at the wrong end, or a leading Latin word on the far side | drawtext assumes a left-to-right paragraph; U+200F alone does not fix it | Wrap the whole string in U+202B ... U+202C (`brand.rtl`) |
| Gemini `503 high demand` | Provider-side congestion, not a bug | Re-run the same command; resumable caching only retries failures |
| `telegram-post` "chat not found" | Bot never actually received a group message (privacy mode) | Send a `/command` or `@mention` in the group, then re-check `getUpdates` |
| Background job silently dies, no error | Laptop sleep, or the terminal app closing overnight | Check `Get-CimInstance Win32_OperatingSystem \| select LastBootUpTime`; design for resumability, not a one-shot fix |
| Two heavy jobs compete for CPU | Another render/API job still running | `Get-CimInstance Win32_Process \| Where-Object Name -match 'ffmpeg\|python'` before starting a heavy step |
| Render dies partway, leaves a big file | Killed mid-encode -- no `moov` atom written | Never trust `size > 0`; `render.is_playable()` / `ffprobe` it. `export-picks` + `seg_render.py` now auto-delete and re-render these |
| Long render killed repeatedly, no progress | Writing straight to the Google Drive path stalls (Drive FS events in the Windows event log) | Render to a local dir, copy to `Share\` after |
| Pitch looks murky in exported clips | Camera exposed for the bright sky, or a far crop under cloud | Step 3b: `exposure-check`, then `bright` on the picks Kaveh approves |
| `Error during demuxing` / `attempt 1/3 failed` during an export or timelapse | The memory card read failed (reader reset, loose card) | It retries by itself; if it gives up, reseat the card and rerun the same command |
| Screen stays on through a long export or timelapse | Intended: renders request the display so the laptop doesn't idle into Modern Standby | Nothing to do. Lid close / power button still sleep it |
| Clip too long to render in one run | ~37x realtime means >15s of footage blows a 10-min timeout | `scripts/seg_render.py`, rerun until `DONE` |
| Exported clip over 50MB | One global CRF can't fit both long and short clips; size varies ~5x with motion | Per-clip CRF (Step 4 table); re-measure, don't extrapolate the +6-CRF rule |
| `telegram-post` times out mid-upload | `request_timeout_seconds` covers the whole upload | Default is now 900s; raise via `SOCCER_HL__TELEGRAM__REQUEST_TIMEOUT_SECONDS`, post in small batches |
| `pre-label` background run killed with zero output | The Bash tool's own `run_in_background` tracking, not the OS/Drive/sleep | Launch detached via PowerShell `Start-Process` instead (Step 1); poll `Get-Process -Id` + the redirected log file |
| `descriptions_cache.json` progress looks higher than it is | Each entry is always a dict, so `v is not None` over the list is always true | Check the nested field: `v.get('describe') is None` per entry |
| Export dies with `%{pts} requires at most 3 arguments` | A `:` in `export.burn_in_time_format` -- drawtext splits its own args on colons | Use `.`/`-` separators in the time format |
| ffmpeg segfaults during an export | `font=<family>` needs fontconfig, which has no config file on this Windows box | Always give `burn_in_font_path` an explicit font FILE path |
| Burned-in clock reads hours off (e.g. 8:46 AM shows as 3:46 PM) | Feeding a true UTC epoch to drawtext's `gmtime`, which then renders UTC | `slice_start_epoch` reinterprets the naive local DJI timestamp as UTC on purpose -- don't "fix" it into a real tz conversion |
| Watch tallies missing for a game, found out too late | The exports are a separate manual step on the watch and can't be recovered afterwards | Ask at Step 0b, every game, before Step 1 -- never after |
| `source` column absent or all `audio` | `--tally-csv` flags weren't passed to `pre-label` | Re-run Step 1 with them; don't read a `source`-less sheet as "the watch found nothing" |
| Clap sync reports no peak near the moment mark | Clap not detected, or skew exceeds the search window | Check the camera RTC sync actually took before trusting that game's marks |
| Marks reported "marked but not recorded" | Tapped while the camera was stopped between chunks | Nothing to render -- report them, don't let them silently vanish |
| `pre-label` detection hangs with zero output on a same-day game | Reading `.LRF`/`.MP4` straight off Drive for a freshly-uploaded game can be very slow (older games only; a card `--source-dir` is local) | `robocopy` the `.LRF`s local first (`--lrf-cache-dir`) proactively, don't wait for the `STATUS_IN_PAGE_ERROR` symptom |
| A detached `pre-label` process looks dead (`Get-Process -Id <launcher_pid>` shows 0% CPU or nothing) but the log is still growing | The venv `python.exe` launcher PID is a stub; the real work runs in a CHILD process with a different PID | Check `Get-CimInstance Win32_Process \| Where-Object {$_.Name -eq 'python.exe'}` for the real worker, or just compare the log/cache file's `LastWriteTime` to now -- recent write means alive, full stop |
| A PowerShell `Where-Object {$_.CommandLine -match ...}` filter via the Bash tool's nested `-Command` string returns empty even though the process is alive | Backslash-escaping `\$_` inside the Bash tool's double-quoted `-Command` string breaks the filter silently | Don't escape `$_`; if it still misbehaves, skip the filter and just check `LastWriteTime` |
| Full 5-chunk audio decode gets OOM-killed | This laptop has only 8GB RAM, and other concurrent work (browser, other Claude sessions, other scripts) eats into the ~4GB typically free | Don't re-run `_run_detection`/`extract_audio_samples` just to recompute categories/provenance -- reconstruct from `events.json`'s cached peaks instead (no decode), cross-checking against the sheet's real `source` column before trusting it |
| Near-cam goal tiering looks inverted (far-end goals ranked first, tier-1 descriptions say "far end") | `--near-cam-team-first-half` was given the team whose goal the camera is behind; it takes the team whose shots the camera captures (the attacker) | Cheap: `name-candidates --revert`, flip `is_near_cam_goal` True/False on the goal-tap rows of `review_sheet.csv`, then `name-candidates` again -- no render, no Gemini calls (done 2026-10-04). A `pre-label` re-run with the attacking team also works but redoes the full ~35-40 min render pass |
| `infer-camera` says `inconclusive` / `no near goal found` / `overcast scene` | Thin votes, goal locator found no red or white frame, or a grey sky voids shirt colour; a continuous recording has no halftime gap to place the second half with | Read the warnings and the contact sheet; retry with `--goal-box`; otherwise ask Kaveh "whose shots does the camera see" (Step 0d) |
| `infer-camera` contact sheet shows boxes on net, shadows or far-field players | Goal footprint wrong (e.g. only one red pole found), or the real keeper is inside the mouth and ignored | Don't trust the table; pass `--goal-box`, or ask Kaveh |
| Tapped goal clip scores <3, describes midfield play or a stoppage (e.g. keeper swapping gloves) | Tap landed well after the goal; the 15s lookback / peak-anchored window starts after the ball is in the net | Step 1c (watch neighbours, shift the window earlier in `post_sheet.csv`); if no clip contains the goal, Step 1d `goal_search.py` |
| High-score clip "is a goal" but has no tap, while tap totals match the final score | Gemini hallucination (post/crossbar shots, captions on untapped clips) or a late tap credited to a later clip | Watch it; trust the tally arithmetic over Gemini (Step 1c) |
| Gemini describe `The read operation timed out` on ~1/3 of clips | 60s `gemini.request_timeout_seconds` default is too short for fps=10 video uploads | `SOCCER_HL__GEMINI__REQUEST_TIMEOUT_SECONDS=420`; retry only the failed rows via `run_describe_only` in a scratch script, not a full `pre-label` re-run (Step 1). Hit 2026-10-04: 20/61 failed, 17 recovered at 240s, last 3 at 420s |
| Farsi caption reads fine but contains a non-word (e.g. "شواب" for "شوت") | Gemini emits wrong-but-valid characters, not only `?` mojibake | No proofreading gate; if one is worth fixing, edit `post_sheet.csv` before export (after export, also delete the clip's output and re-export) |
| Exports far slower than the same work idle | A Drive copy/sync or another agent competing for the CPU | Run heavy jobs one at a time (Step 4: ~10x realtime idle vs ~18 min/clip contended on Oct-04) |
| Where do the raw MP4/.LRF live for a new game? | Since 2026-11-08 raw video is NOT copied to Drive (slow sync, little value) | `--source-dir` = the memory card (`D:/DCIM/DJI_001`) for the whole game, card stays inserted until exports are done; only the tally CSVs go to `<date>\Raw\` (Step 0) |
| Every tap lands ~55 min before the camera's first chunk / "marked but not recorded" on a DST Sunday | Camera synced before the clock change, still on the old offset; tallies are true local time | `--clock-offset-seconds +3600` (fall back) / `-3600` (spring forward), Step 0c |
| Second-half goals tiered as near/far wrongly on a game with no halftime pause | `detect_halftime_seconds` returned a filename-rounding boundary (no recording gap) | `pre-label --halftime-seconds <empty-field second>`, Step 0c |
| Posted captions are gibberish or contain odd characters (Nov-08: r03, r04, r10 -- whole captions of random Arabic-script letters; r36/r40 stray letters) | Gemini sometimes degenerates mid-caption, and a regeneration can degenerate again | Character-check every caption against the Persian alphabet before export (it is burned into the video), redo or hand-write the bad ones in `post_sheet.csv`; normalise Arabic yeh/kaf (U+064A/U+0649/U+0643) to Persian (U+06CC/U+06A9) |
| Caption says "goal" on a clip where the scoreboard does not move (or says "narrowly missed" on a real goal) | Gemini overcalls goals and sometimes ignores `tap_context`; Nov-08 had 7 goal-claiming non-goals and a goal captioned as a miss | The real goals are the tap-confirmed ones: regenerate non-goals with `tap_context` "NOT a goal", hand-write goal captions (Gemini kept saying "narrowly wide" for r18 even when told it was a goal) |
| `telegram-post` dies with `TimeoutError: The read operation timed out` mid-batch | The server never answered, but the message MAY have been posted (Nov-08 r02: message 226 was in the group) -- a rerun would double-post it | Probe, don't retry blind: `editMessageReplyMarkup` on last_sent_id+1 (chat_id + message_id only) answers "message is not modified" (exists, the bot's) or "message to edit not found"; record a posted clip in `.telegram_sent.json` by hand, then rerun. The loader now raises a clear error instead of crashing |
| Review-clip cyan boxes / exports cut the goal off | `crop.boxes` were drawn for a different camera mount | Step 0e before every end-cam `pre-label` |
| Tally CSVs sit in the game folder under Drive-export names, not in `Raw\` | Tallies/Drive exports use free-form names and land next to the date folder | Copy them into `Raw\` as `tally_white_goal.csv` / `tally_black_goal.csv` / `tally_moment.csv`; keep the originals untouched (Step 0b) |
| A tap landed minutes after the real goal (clip starts after the ball is in, dot and score flip in the wrong place) | Overlays, dot position and score flips are baked from the TAP time at `pre-label` | RETIME that CLICK row in the working `tally_*.csv` BEFORE `pre-label`; never edit the original export, keep it as `tally_*.orig.csv` (Step 1c). Retiming after the fact means re-running the overlay pass |
