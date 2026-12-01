# PROGRESS — scaling the seat demo to 32 seats

**How to resume:** read this file top to bottom, find the first unchecked step,
read its "Next action" line, continue from there. Do not redo checked steps.
Each finished step has its test numbers and a git commit on branch
`feature/32-seats` (the old 3-seat demo is untouched on `main`).

Python: always use `venv\Scripts\python.exe` from the repo root.

## Fixed decisions (from the user)

- Pose is the main approach (segmentation only if pose clearly fails on some rows).
- Seat states: `VACANT` (0), `OCCUPIED` (1), `ITEM` (2 = bag, no person). ITEM is its own state.
- Camera: a mobile phone used as CCTV (IP Webcam / RTSP / HTTP stream), front-left
  corner, about 2.3 m high, students facing the camera. It may shift or be re-mounted,
  so there must be an easy re-check / re-align against a reference frame.
- 8 benches x 4 seats = 32 seats: columns `L` and `R`, rows 1 (front) to 4 (back),
  seat positions 1-4 from image-left to image-right. Seat id = `L2-3` etc.
- Backend sends only small change packets over a persistent WebSocket, a full
  snapshot when a viewer connects, no video. The detector needs an auth token.
- Not now: booking, more than the two known rooms. Keep the packet format documented.
- (2026-11-30 / 12-01) 3D is back as a website front door: see "Website plan" below.
- (2026-11-30) The viva may be in either of two rooms: 4 seats per bench (2 x 4 benches,
  `config/layout.json`, room `classroom-1`) or 3 seats per bench (2 x 5 benches,
  `config/layout_3seat.json`, room `classroom-3seat`). Both must work without changing
  anything on Render.
- (2026-11-28) Never commit or push without being asked; keep this file updated after
  every change (see `CLAUDE.md`).
- Accuracy first, then speed. Low latency to remote viewers.

## Website plan (the user's vision, 2026-11-30 / 12-01)

The website is a scroll story that ends in the app. Built so far: part 1 (branch
`feature/scroll-intro`). Parts 2-5 are ideas agreed in chat, NOT built yet.

1. **Intro page (`frontend/index.html`, built).** Public, no login. A simple 3D model of
   the real college block ("ING block", photos shown in chat, not in the repo): L-shaped,
   **3 floors** + roof band, white with green panels, 3 tall blue glass strips, external
   stair on the right. Kept simple on purpose: each floor is just **rooms seen from
   outside / above** (floor tiles + partition walls), no furniture.
   - Scroll: the floor slices come together while the building turns -> the **ground
     floor** is picked (floors above go see-through) -> **one room** on it lights up
     (the camera classroom) -> "Open the room" button, or keep scrolling to the very end
     and it opens by itself.
   - **Which room is the real one is not known yet**: `REAL_ROOM` in `src/intro.js`
     (placeholder `G-R2`; room ids and rectangles are in `ROOMS_COMMON`). Change it once
     the user knows. The 1st floor has an open space at the front (behind the balcony)
     running back to the stairs inside, plus rooms - modelled roughly, "not perfect".
   - "Live seat map →" button on every stage skips the story.
   - Later maybe: replace the code-made building with a Blender `.glb` (one object per
     floor + roof; see the comment at the top of `intro.js`).
2. **Inside view of the room (NOT built).** The page "Open the room" leads to. A 3D view
   of the classroom from inside where the chairs are coloured live (free / occupied /
   bag) from the WebSocket, built from `/api/layout` so the 3-seat room works too. Keep
   the 2D map (`live.html`) as a toggle / fallback. Until it exists, `NEXT_PAGE` in
   `intro.js` = `live.html`.
3. **Login / register (NOT built).** Before the inside view: not logged in -> login /
   register; logged in -> straight in. Render's free plan has no permanent disk, so users
   must live in a hosted service (Supabase auth, recommended) or our own login in
   `backend/main.py` + a hosted Postgres. A one-click "Demo login" for the viva.
   Open questions for the user: who may view (anyone / college emails only), which provider.
4. **Admin page (NOT built).** Detector online / offline, active room, camera-moved
   warnings, last update. Admin role only.
5. **Occupancy history (NOT built).** Backend stores every change in the database ->
   charts (busiest hours, average free seats) for the report's evaluation chapter.

Warning given to the user: step 9 (mounted-phone field test) is the core of the project
and still open; the website work should not push it too close to the viva.

## Environment facts (checked 2026-11-16)

- Windows 11, Python 3.14.5, ultralytics 8.4.147, torch 2.14 + CUDA, OpenCV 5.0.
- GPU: NVIDIA RTX 5050 Laptop, 8 GB. 12 CPU threads.
- `scipy` and `lap` are NOT installed, so Hungarian matching and tracking are
  implemented in this repo (no new dependencies).
- `websockets` 17.1 is installed (used for the detector client).
- No `gh`, no `railway` CLI, Docker daemon not running.
- `images/` is NOT committed (it has personal photos). Tests read it from disk.
- `layout/` (photos of the college block: first / ground / second floor, outside areas) is
  in `.gitignore` too (added 2026-12-01); it is local reference material for the 3D intro.

## Steps

- [x] **Step 1 — Image test harness.** Script that runs a model on an image / video /
  stream and saves an annotated image plus JSON. Hand-checked ground truth for the
  AI image (where each person and bag is). Baseline numbers for the old model.
- [x] **Step 2 — 32-seat layout + calibration.** `config/layout.json` (logical seats),
  calibration file (4 clicks per bench, auto-split into 4 seats + anchors),
  calibration for the AI test image, ground truth per seat, overlay check.
  Also: reference-frame alignment check / re-align tool.
- [x] **Step 3 — Switch to pose.** Compare pose model sizes and input sizes
  (with and without crop). Per-row recall and ms per frame. Pick one.
- [x] **Step 4 — Person-to-seat assignment** (Hungarian, one person per seat).
  Per-row seat accuracy on the AI image and its variants.
- [x] **Step 5 — Bags and the ITEM state.** Bag detection mapped to seats.
- [x] **Step 6 — Smoothing over time.** Tracking, dwell time, seated check, hold on
  occlusion. Tested on a simulated sequence built from the images. Real clip later.
- [x] **Step 7 — Threaded pipeline.** Capture thread (latest frame only), inference
  thread, headless option. fps and frame-to-state delay.
- [x] **Step 8 — Transport + backend.** Persistent WebSocket, change-only packets,
  snapshot on connect, detector auth token, backend reads the 32-seat layout from
  config, protocol doc, latency script. Railway fix or exact instructions.
- [x] **Step 8b — Render + new website.** Railway expired: backend moved to Render, new
  2D seat-map page on Vercel, home demos through the whole chain (2026-11-28/29).
- [x] **Step 8c — Two rooms + first real clip.** 3-seat room layout with automatic room
  switching, per-frame pipeline viewer, two fixes found on a real class clip (2026-11-30).
- [x] **Step 8d — Scroll intro with a 3D building** (branch `feature/scroll-intro`,
  2026-11-30). Sample building made in code; Blender model later.
- [ ] **Step 9 — Field test on real video from a MOUNTED phone.** Partly started: one
  hand-held clip tested (step 8c). Still needs a mounted, longer recording.

## Current status (2026-11-30)

**Live system:**
- Backend on Render: `https://fyp-demo-70f8.onrender.com` (free plan: sleeps after ~15 min
  idle, first request then takes up to a minute; open `/health` before a demo). Token:
  `DETECTOR_TOKEN` set on Render and in the local `.env` (same value).
- Website on Vercel: `https://fyp-demo-five.vercel.app` (deploys from the GitHub repo; it
  currently shows branch `feature/32-seats`). Root directory `frontend`.
- Detector runs on the laptop; `config/settings.json` points it at Render.
- Render and Vercel deploy on push. Step 8c is committed on `feature/32-seats` (9138941);
  if it is not pushed yet, Render will refuse a 3-seat detector until it is.

**Branches:** `feature/32-seats` = step 8c committed (9138941). `feature/scroll-intro`
(made from it): the user committed intro version 2 as `a9df282 basic 3d view page` (not
pushed, no upstream); version 3 (3 floors, rooms, auto-open, back-cache fix), the browser
test and these notes are **uncommitted** on top. Vercel builds whatever branch it is set
to; the intro only goes live once that branch is pushed and selected (or merged).

**Next action (needs the user):**
0. Website (see "Website plan"): look at the scroll intro (`cd frontend`, `npm run dev`,
   open the address it prints) and say what to change; tell which ground-floor room has
   the camera (`REAL_ROOM`); decide whether to commit it. Next to build, when the user
   says so: part 2 (inside 3D view with live seat colours), then part 3 (login).
1. Commit and push step 8c (user's decision; suggest the command, do not run it).
2. Confirm the 3-seat room: is it really 5 benches per side x 3 seats? (Guessed from the
   video; the nearest row may be cut off.) If not, regenerate `config/layout_3seat.json`
   with `make_layout(...)` in `detection/layout.py`.
3. At college (either room): phone mounted front corner ~2.3 m, IP Webcam at 1920x1080,
   phone and laptop on the same Wi-Fi (college IPs seen: phone `10.21.7.22`, laptop
   `10.21.7.69`; reachable). The phone IP goes in the command, no file edit or push needed:
   - `venv\Scripts\python.exe detection\calibrate_layout.py --source http://PHONE-IP:8080/video`
     (add `--layout 3seat` in the 3-seat room) -> `config/calibration.json`
   - `venv\Scripts\python.exe detection\detector.py --source http://PHONE-IP:8080/video`
   - record a longer clip for tuning:
     `venv\Scripts\python.exe tools\record_clip.py --source http://PHONE-IP:8080/video --seconds 300 --out clips\class_test1.mp4`
4. Field-test the known hard case (person standing at an empty seat) on mounted footage.

**Demos at home** (no camera): commands in the step 8b log below.

## Log

(Each finished step adds an entry here: what was built, test numbers, decisions.)

### Step 8d — done (2026-11-30 / 12-01): scroll intro with a 3D building (branch `feature/scroll-intro`)

Why: the user wants a cinematic front page in front of the app (see "Website plan" at the
top). Went through three versions in chat; this entry describes the current one.
History: (1) 2026-11-30 generic 4-floor glass box, click floor -> zoom into a furnished
static classroom -> click -> live map. (2) 2026-12-01 modelled on the college block photo.
(3) 2026-12-01 user: keep it simple - 3 floors, rooms seen from outside only, ground floor
is the real one, one of its rooms lights up, button or scroll-to-end opens the next page.
The in-page zoom, room furniture, "Back"/Escape and `?zoom=1` were removed in (3).

Built (all in `frontend/`):
- `index.html` = the intro; the live seat map moved unchanged to `live.html` (got a
  "← Building view" link, style in `src/style.css`). `vite.config.js` builds both pages.
- `src/intro.js` (three.js 0.170.0, exact version in `package.json`) + `src/intro.css`.
  Building made in code, modelled on the college block: L-shaped (wing R 24 x 13 m with
  3 tall blue glass strips; wing L 12 x 27 m, green), 3 floors of 3.6 m + a roof band
  piece. Ground floor: open entrance on columns in front of wing L. 1st floor: balcony
  with glass railing and the open space behind it back to the inner stair core. 2nd floor:
  green wall, AC units, block sign. Leaning green column (ground + 1st), green right end
  with an external zig-zag stair. Glass strips, column and stair are cut per floor so they
  line up when stacked. Inside: rooms only (tiles + partition walls with door gaps,
  corridor in wing R, stair core with steps); ids `G-R1..R3`, `G-L1..L3`, `1-..`, `2-..`
  (`2-L4`, `2-L5` extra on the top floor).
  - Constants at the top: `FLOORS` 3, `REAL_FLOOR` 0, `REAL_ROOM` 'G-R2' (PLACEHOLDER),
    `NEXT_PAGE` 'live.html', room rectangles `ROOMS_COMMON` / `ROOMS_TOP_EXTRA`.
  - Scroll: 0-0.42 assemble + turn; 0.45-0.62 ground floor picked (teal outline, floors
    above see-through); 0.62-0.80 room glows (tile, frame, light, phone camera marker),
    outer walls of the ground floor fade, camera moves above the room's front; 0.88-1
    "Open the room →" button. Captions per stage (the room caption shows the room id).
  - Auto-open: holding at the very end (p >= 0.985) for 0.9 s opens `NEXT_PAGE` (a bar
    fills). Only armed after the user was above p 0.95 in this visit, so Back from the
    next page (scroll restored at the end) does not bounce forward again.
  - Clicking the lit room opens `NEXT_PAGE`; clicking the building earlier jumps to p 0.9.
  - "Live seat map →" top right on every stage. `?backend=` is passed on.
  - Test hook: `?p=0.8` fixes the progress (no auto-open then).
  - Draws only when something moved; reduced motion respected; without WebGL the buttons
    still work. Blender later: see the comment at the top of `intro.js`.
- `tools/test_intro_page.mjs`: drives headless Chrome over the DevTools protocol (how to
  run it is at the top of the file; click positions assume 1280x800 and room G-R2).

Tests (version 3):
- `npm run build` OK: intro JS ~480 kB (~123 kB gzipped, mostly three.js).
- `tools/test_intro_page.mjs` against `vite preview`, 1280x800: **13/13 pass**: start
  stage, both links keep `?backend=`, early click jumps to the lit room without opening,
  click on the lit room opens `live.html?backend=...`, live page has the seat map and the
  back link, mouse-wheel to the end auto-opens, Back returns and stays, scrolling up and
  down again auto-opens, stopping at p 0.9 does not open, the button opens.
- Screenshots checked by eye at p = 0, 0.25, 0.44, 0.6, 0.72, 0.95 (room view pulled back
  after the first look: it was too close and cluttered by the see-through floors).

Bugs found by the browser test and fixed:
1. A click in the gap between two floating floors did not count as "on the building".
2. Back button + the browser's back/forward cache: the page came back with `leaving = true`
   kept, so nothing (scroll end, room click) could open the next page any more. Now reset
   on `pageshow`.

NOT tested: a real phone (headless Chrome cannot go below ~500 px wide); touch scrolling
and auto-open on a phone (the mobile address bar changes the page height); Safari/iOS;
speed on a weak phone (software rendering was used here); Vercel serving `live.html`
(needs a push). Which room is really the camera room is unknown (placeholder G-R2).

### Step 8c — done (2026-11-30): two rooms, real clip, viewer tool

Why: the user does not know whether the viva is in the 4-seat or the 3-seat room, and
recorded two short real clips (`images/class_vid1.mp4` 6.7 s, `images/class_vid2.mp4`
13.8 s, 848x478, hand-held, camera at the front looking to the back wall). The 3-seat
room has 5 benches per side (nearest one partly cut off), 3 chairs per bench.

Built:
- `config/layout_3seat.json` (room `classroom-3seat`, 2 x 5 benches x 3 = 30 seats).
  `detection/layout.py`: `find_layout()` / `layout_files()`; a calibration loads the layout
  of the room it names (its `"layout"` field). `make_layout` text is generic.
- `detection/calibrate_layout.py --layout 3seat`.
- Backend (`backend/main.py`): knows `config/layout.json` + every `config/layout_*.json`.
  A detector hello for another known room switches the backend to that room: viewers get a
  new snapshot (new `room`, all seats 0, `updated: null`, status `offline`). Unknown rooms
  are still refused. `/health` lists `rooms`. Dockerfile copies both layout files.
- Website (`frontend/src/main.js`): seats per bench from the layout (3 or 4 columns); a
  snapshot for another room makes it fetch `/api/layout`, redraw and reconnect.
- `PROTOCOL.md`: "Two rooms" section.
- `tools/visualize_clip.py`: per frame a 4-panel picture (camera / calibration / what the
  model saw in this frame, with skeletons and seat matches / smoothed result) + seat map +
  reasons in text, plus `panels.mp4` and `viewer.html` (slider, play). Output `results/<name>/`.
- `detection/detector.py --loop`: play a video file over and over (short demo clips).
- `CLAUDE.md`: rules for every session (read/update this file, no auto commit/push).

Test calibration (not for live use): `config/calibration.class_vid2.json` (3-seat room),
corners placed by eye from a pixel grid on the 6 s frame (`images/class_vid2_frame6s.png`,
points in `tests/class_vid2_points.json`).

Two bugs found on the real clip, fixed:
1. **One person counted twice.** The pose model gave a seated student a tight box and a
   tall box (legs under the desk); they overlap little, so NMS kept both, with the same
   shoulders. The copy was matched to a free seat one row nearer (R2-1 OCCUPIED 6.4-12.8 s,
   nobody there). Fix: `detection/people.py: merge_same_person` (both shoulders within 0.35
   shoulder widths -> keep the more confident one), called in `SeatPipeline._observe`.
2. **Half-hidden, fidgeting back-row student never counted.** Box ~40 px wide, the shoulder
   point jitters and leans -> speed above `assign.max_speed` 0.35 -> "moving", evidence
   ignored. Fix: `max_speed` 0.35 -> 0.6 body widths/s (walking is about 2).

Results on `class_vid2.mp4` from 1 s, camera check off (hand-held):
`venv\Scripts\python.exe tools\visualize_clip.py --video images\class_vid2.mp4 --calibration config\calibration.class_vid2.json --name viz_class_vid2 --no-align --start 1`
- 3.0 s R3-1 + R3-2 OCCUPIED (two students) ✓; 4.2 s R4-1 OCCUPIED (student behind) ✓;
  6.0 s L2-3 ITEM (bag) ✓; 7.1 s R4-2 OCCUPIED and 9.8 s R4-1 VACANT (the student behind
  leaned over: one person on 2 seats for 2.7 s); the man who walks in and stands in the
  aisle at the end gets no seat ✓. No false seat.
- With the camera check ON the whole clip is held: hand-held drift 8-36 px while seats are
  25-40 px wide. A mounted phone is required. `class_vid1.mp4` moves up to 55 px: unusable.
- Low resolution (848x478) makes back-row seats tiny: stream and record at 1920x1080.

Regression checks after the two fixes: simulated clip (`tools\eval_sequence.py`) identical to
step 6 (16/16 changes, walker 100 %, stander 100 %, only the known hard case wrong);
`tools\test_seat_accuracy.py` 1371/1376 = 99.64 % (unchanged); `test_logic` 22/22,
`test_layout` 9/9, `test_stream` 7/7, `test_backend` 14/14 (new room-switch test),
`test_transport` 7/7, `test_alignment` 42/42.
End to end on this laptop: local backend (starts as the 4-seat room) + detector with the
3-seat calibration (`--loop`, camera check off) -> backend switched to `classroom-3seat`,
the website showed the 30-seat map live (3 occupied, 1 bag, 26 free).
NOT tested: a page that is already open while the room switches, in a real browser (the
backend side is tested); Render with this code (not pushed yet).

### Step 8b — done (2026-11-28/29): Render, new website, home demos

- Railway expired. Backend deployed on **Render** (Web Service, Docker runtime, branch
  `feature/32-seats`, health check `/health`, env `DETECTOR_TOKEN`). URL
  `https://fyp-demo-70f8.onrender.com`. `config/settings.json` `backend.ws_url` =
  `wss://fyp-demo-70f8.onrender.com/ws/detector`. Remote latency
  (`results/step8_latency/remote.json`): 200 changes to 5 viewers, 0 lost, detector -> viewer
  median 80 ms, 95 % under 85 ms.
- New website (replaces the old 3-seat 3D page, which spoke the old protocol): `frontend/`
  is a 2D seat map built from `/api/layout`, live from `/ws/seats` (snapshot, numbered
  deltas, reconnect, faded "last known" seats when the detector is not live, counts, dark
  mode, phone layout). Backend address: `?backend=` in the URL, `VITE_BACKEND_URL`,
  localhost, else Render. Vercel `https://fyp-demo-five.vercel.app` serves it. three.js removed.
- Home demos through detector -> Render -> website, all correct:
  - AI class photo: `venv\Scripts\python.exe detection\detector.py --source "images\aeb6d06a-8bd5-427e-ae50-4d2545d0aa70.png" --calibration config\calibration.ai_test.json --headless` -> 25 occupied, 2 bags, 5 free.
  - Real empty room + bag: `--source "images\WhatsApp Image 2026-11-16 at 5.59.20 PM (3).jpeg" --calibration config\calibration.real_photo3.json` -> L3-3 bag, rest free.
  - Half-full fake class made with `tools/scene_sim.py` (`results/demo_partial/partial_class.png`,
    truth next to it) with `calibration.ai_test.json` -> 32/32 right.
- Only one detector may write at a time: stop a demo before starting the real one.
- Booking does not exist (viewers are read-only). Phone stream at college checked from
  the laptop (`http://10.21.7.22:8080/video`, 1920x1080 frame received).

### Step 8 — done (2026-11-18), on this computer only (Railway not deployed)

Built:
- `backend/main.py` — the new backend (the 3-seat one stays on `main`). Holds the 32
  seat states from `config/layout.json` in memory. Detector WebSocket `/ws/detector`:
  Bearer token, then hello (room + protocol version) → welcome, then snapshot / delta /
  status / heartbeat; 12 s of silence = offline; a newer connection replaces the older.
  Viewer WebSocket `/ws/seats`: snapshot on connect, then numbered change packets and
  status packets; a viewer that falls behind is disconnected, never skipped. HTTP
  `/health`, `/api/layout`, `/api/seats`. No video.
- `detection/transport.py` — the detector's sender (`Publisher`): its own thread, one
  persistent WebSocket, after every (re)connect the full state then the status,
  heartbeat every 3 s, refusals explained in the log (token, room). `ws_base` /
  `detector_url` accept any usual address form.
- `detection/detector.py` — sends its first full state only after 6 s of watching
  (status `starting` until then), and the states before the status.
- `PROTOCOL.md` (packet format), `DEPLOY.md` (exact Railway steps).
- Deployment: `Dockerfile` (Python 3.14, `CMD ["python", "main.py"]`), `railway.json`
  (Dockerfile builder, healthcheck `/health`, restart on failure), `Procfile`,
  `requirements.txt` with exact versions, `main.py` reads PORT itself.
- Tools: `tools/viewer_client.py`, `tools/fake_detector.py`, `tools/measure_latency.py`,
  `tools/e2e_local.py`, `tools/test_detector_restart.py`, `tools/check_deploy.py`,
  `tools/_net.py`. Tests: `tests/test_backend.py`, `tests/test_transport.py`.
- Settings: `backend.ws_url` (the Railway address in `config/settings.json`),
  `backend.heartbeat_s`. Token only in the environment or `.env`.
  `config/seats_config.json` deleted. `images/` added to `.gitignore`.

Problems found while testing, and fixed:
1. A restarted detector blanked the seat map. It sent its states on the first frame,
   when every seat is still VACANT, so viewers saw every occupied seat go empty until
   the detector had watched long enough. Measured with the old behaviour: all 27
   occupied/bag seats VACANT at 0.6 s while the status said `live`, people back after
   3.0 s, bags after 6.0 s (71.7 wrong seat-seconds). Now: no change at all on the
   viewer (0 wrong seat-seconds).
2. The backend reported `live` as soon as a detector connected, before it had said
   anything. Now only the detector's own status packets change it.
3. Stopping the detector lost its last changes: once `close()` was called the sender
   quit after one more packet. 19 of 20 changes queued just before `close()` never
   arrived (5 of 5 trials). Now everything queued is sent first.
4. Anyone with the token could write without saying which room or protocol version.
   Now hello must come first; a refused connection disturbs no running detector.
5. The HTTP handlers ran in a thread pool next to the event loop that changes the
   states. Now they run on the event loop.
6. With 500 viewers a new one got HTTP 403 (looks permanent). Now close code 1013.
7. Railway: the start command needed a shell to expand `$PORT`, and the Python version
   was Railway's choice (websockets 17 needs 3.11+). Now a Dockerfile.

Tests:
- `venv\Scripts\python.exe tests\test_backend.py` → 13/13. Token, hello first,
  wrong room/version refused, snapshot then numbered deltas, no packet when nothing
  changed, bad packets rejected and change nothing, status only from the detector,
  restarted detector keeps the last states, replacement (4000) and a failed hello
  disturbs nothing, viewer limit, read-only viewers, silent detector dropped. Sizes:
  snapshot 407 bytes, one changed seat 64 bytes, 31 seats at once 334 bytes.
- `venv\Scripts\python.exe tests\test_transport.py` → 7/7, against a real backend
  process: order `starting` → states → `live`, wrong token and wrong room explained,
  changes made while the backend was down are there when it is back, `close()` sends
  everything queued, heartbeats.
- `venv\Scripts\python.exe tools\e2e_local.py` → stand-in phone → detector → backend
  (own process) → viewer, whole 126 s clip (`results/step8_e2e/summary.json`):
  - **16 of 16 true changes reached the viewer.** Event in the video → viewer:
    person arrives median 1.96 s (max 2.05), leaves 4.56 s (max 5.55), bag 4.98 s
    (max 5.08).
  - Hop detector → backend → viewer: median 0.7 ms, max 1.2 ms. 16 change packets,
    1166 bytes in total, 0 numbering gaps. Camera bump corrected.
  - Detector: 9.5 fps (cap 10), frame-to-state median 45.6 ms, 95 % under 89.7 ms.
  - Final state wrong only on L3-3: the known hard case at the end of the clip (step 6).
- `venv\Scripts\python.exe tools\measure_latency.py --local` → 200 changes to 5
  viewers: 0 lost, 0 numbering gaps, detector → viewer median 1.5 ms, 95 % under
  3.2 ms, worst 6.8 ms. Wrong token refused and explained, nothing changed. Backend
  stopped and started again: the 3 changes made meanwhile were there 1.1 s later.
- `venv\Scripts\python.exe tools\test_detector_restart.py` → the numbers in problem 1
  (`results/step8_restart/summary.json`). After a restart the viewer sees `starting`
  for about 7 s, then `live` with unchanged seats.
- `venv\Scripts\python.exe tools\check_deploy.py` → 7/7: only the files the
  Dockerfile copies, a clean Python 3.14.5 environment, `pip install -r requirements.txt`,
  `python main.py` answering after 2.4 s (`results/step8_deploy_check/summary.json`).
- By hand: `tools\viewer_client.py` + `tools\fake_detector.py` against a local backend
  (map, one 208-byte packet for the start state, then 64-65 bytes per change).
  `detection\detector.py --source <AI image> --calibration config\calibration.ai_test.json --settings <file with backend.ws_url> --headless --seconds 12`
  with the token in the environment: the viewer saw `starting` after 1.1 s, then one
  packet with 25 OCCUPIED + 2 ITEM and `live` at 23.2 s (model loading is most of
  that), `offline` after the stop. Final state = ground truth.
- `tests\test_logic.py` 22/22, `tests\test_layout.py` 9/9, `tests\test_stream.py` 7/7,
  `tools\test_alignment.py` 42/42.

Decisions and limits:
- **Railway is NOT deployed** and the cause of the old failures is not confirmed (the
  deploy logs need the user's account; no railway CLI here). Deploying needs a push of
  `feature/32-seats` (or a merge to `main`), which is the user's call. `DEPLOY.md`
  has the steps and what to look for in the logs.
- The backend keeps states in memory only. After a backend restart viewers see
  `updated: null` and `offline` until the detector reconnects (within 5 s).
- One detector at a time: a second sender with the token pushes the first off, and
  they keep alternating. Run the test tools against the deployed backend only while
  the real detector is off (`DEPLOY.md`).
- After the detector starts, viewers get its states about 6 s after it starts
  watching (plus model loading). Until then they see the last known states and `starting`.
- `frontend/` (the old 3-seat 3D page) still speaks the old protocol and does not
  work with this backend. A new seat map is "not now"; it should be built on `PROTOCOL.md`.
- NOT TESTED: the Docker build itself (Docker not running), Linux, Railway's network,
  the real phone stream.
- Timing caveat: during this session the CPU was about half busy with other programs
  (WhatsApp, the audio service, a browser). The timings above were taken under that load.

### Step 7 — done (2026-11-17)

Built:
- `detection/detector.py` — the new entry point (replaces the 3-seat one; the old
  `calibrate_zones.py` is deleted, both stay on `main`). A reader thread keeps the
  newest frame, this loop processes it, hands changes to the sender, and runs the
  camera-moved check in the background. `--headless`, `--source`, `--max-fps`,
  `--no-send`, `--seconds`, `--device`. Status: `live`, `camera_lost`, `misaligned`.
  One log line per change (one summary line when many seats change at once).
- `detection/winperf.py` — asks Windows not to throttle the detector as a background
  program (power throttling off, priority one step up, 1 ms timers).
- `tools/mjpeg_sim_server.py` — a stand-in phone: serves a video file as an MJPEG
  stream in IP Webcam's format, in real time, 30 frames per second, each frame stamped
  with its send time. `tools/bench_pipeline.py`, `tools/record_clip.py` (records the
  raw phone stream to a clip for the field test), `tests/test_stream.py`.
- Settings: `pipeline.max_fps` (10), `pipeline.camera_lost_after_s`, small bag model
  on CPU (`model.item_model_cpu`).

Problems found by the live test, and fixed:
1. The picture fell 1.7 s behind the stream at full speed. The reader thread was
   starved by the inference thread and frames queued in the network buffers. Now it
   reads in 1 MB pieces, the thread hand-over time is 1 ms instead of 5 ms, and only
   the newest complete frame is ever kept. Stream delay after the fix: under 1 ms.
2. The fast camera-moved probe (phase correlation) raised false alarms every 2 s on
   compressed video, freezing the seat states half the time. Replaced by a normalised
   template match on a blurred thumbnail: 0 px on lighting / noise / JPEG changes,
   notices a 6 px nudge.
3. The full camera check took 0.85 s inside the detector (OpenCV runs on one thread
   there). The reference frame's features are now computed once: 0.35 s.
4. With a frame-rate cap the loop took a frame that had been waiting. It now sleeps
   until just before its slot and takes the next frame to arrive.
5. A camera stream must never go through a system proxy: `trust_env = False`.

Tests:
- `venv\Scripts\python.exe tests\test_stream.py` → 7/7 (MJPEG parsing with and
  without length headers and in tiny pieces, junk between frames, failover to the
  next source, file playback in real time, a real local HTTP stream).
- `venv\Scripts\python.exe tools\bench_pipeline.py --cpu` → `results/step7_bench/`.
  Speed per frame on this laptop when it is free (RTX 5050):
  people 30.9 ms + seat logic 1.6 ms = **32.5 ms, up to 30.8 frames per second**.
  The bag check adds 29 ms once a second. Without a GPU (small models): 343 ms per
  frame, 2.9 frames per second.
- Live run: stand-in phone (30 fps, 1448x1086) → detector, whole 126 s clip:
  - 16 of 16 true changes reported, 0 unexpected changes, camera bump corrected.
    The same in every run.
  - Delay from the moment in the video to the detector's report: person arrives
    2.0-2.1 s, person leaves 4.6-4.7 s (back row up to 5.8 s), bag 4.4-4.9 s. Almost
    all of it is the deliberate waiting time of the seat logic.
  - **Frame-to-state delay** (frame arrives → seat states updated), capped at 10 fps:
    median 43 ms, 95 % under 78 ms on a free machine
    (`results/step7_bench/earlier_run_free_machine.txt`). At full speed: median
    58 ms, 95 % under 142 ms.
- `detector.py --source <AI image> --headless --no-send --seconds 7` → 25 OCCUPIED
  after 2 s, 2 ITEM after 5 s. The window drawing was checked as a saved picture
  (`results/step7_bench/img/render.jpg`): states, seat ids on people, counts, status.
- `tests\test_logic.py` 22/22, `tests\test_layout.py` 9/9, `tools\test_alignment.py` 42/42.

Decisions and limits:
- Default cap `max_fps` 10: seat states need seconds anyway, and it leaves the laptop
  cooler. Set 0 for full speed.
- TIMING CAVEAT: during this step the laptop was also running a game client. Its
  speed swung by a factor of up to 7 from minute to minute. `summary.json` holds the
  last run, taken under that load (frame-to-state median 85 ms at 10 fps, 69 ms at
  full speed). Every result carries a `machine_probe_ms` (about 90 = free). The seat
  results were identical in all runs; only the milliseconds moved.
- NOT TESTED: the real phone stream (the phones were not streaming when this ran:
  192.168.1.78 / .71 / .67 port 8080 closed). The reader was tested against the
  stand-in server only. The live window (`cv2.imshow`, keys) was not exercised.

### Step 6 — done (2026-11-17), tested on a SIMULATED clip only

Built:
- `tools/make_sim_sequence.py` — a scripted 126 s clip at 10 fps made from the AI
  class photo (`results/step6_sim/sim.mp4`, not committed; `truth.json` is). 13 people
  at the start, then 8 arrivals, 5 departures, a bag left behind by its owner, a bag
  appearing and one removed, a person walking down the aisle and back, a person
  standing in the aisle for 12 s, the light fading to dark and back with changes in
  the dark, and the camera being bumped (turned about 1 degree) at 76 s. The last 12 s
  are a known hard case: a person standing at an empty seat without sitting.
  It is not real video: people pop in and out of seats, removed people leave a blur.
- `tools/eval_sequence.py` — runs `SeatPipeline.process` over a clip with a truth
  file and reports the delay of every true change, how often the state was right
  outside a grace time, every wrong stretch and every wrong-way change.
  `--save-video` writes `annotated.mp4` to watch. Works for a real clip too once it
  has a truth file in the same format.
- `AutoAligner` got a fast probe (about 1 ms per frame: has the top band of the
  picture jumped?) and an `uncertain` flag. While it is set, `process(hold=True)`
  freezes all seat states. Settings: `align` block in `detection/settings.py`.
- `PersonInfo.size` and `.below` are recorded for every seated person (for tuning).

Tests:
- `venv\Scripts\python.exe tools\make_sim_sequence.py`, then
  `venv\Scripts\python.exe tools\eval_sequence.py --save-video` (10 fps):
  - 16 true seat changes, **0 missed**.
  - Delay, median / max: person arrives 2.0 / 2.1 s. Person leaves 4.9 / 5.6 s.
    Person leaves and bag stays (straight to ITEM) 4.6 s. Bag appears 4.1 s.
    Bag removed 5.1 s. Owner returns to a seat with a bag 1.9 s.
  - Right state outside the grace time: **100 %** in the normal parts, while someone
    walks the aisle, while someone stands in the aisle, and in the dark.
    Rows 1, 2, 4: 100 %. Row 3: 99.77 % (the tail of the hard case).
  - 31 changes reported, **0 wrong-way changes** outside the hard case.
  - Camera bump at 76.0 s: noticed at once, corrected at 78.0 s, no wrong state.
- `--every 5` (2 fps, like a slow machine): same accuracy, delays 1.5-2.0 s to
  arrive and 4.5-5.0 s to leave.
- `--no-align` (camera check off): after the bump row 4 falls to 93 %, 2 wrong-way
  changes, the bag on R4-4 is never reported. So the check is needed.
- `venv\Scripts\python.exe tools\run_on_image.py --source results\step6_sim\sim.mp4 --calibration config\calibration.ai_test.json --every 5 --max-frames 60 --name step6_video_path`
  → the harness's video path works (annotated.mp4 + per-frame JSON).
- `tests\test_logic.py` 22/22, `tests\test_layout.py` 9/9, `tools\test_alignment.py` 42/42.

Decisions and limits:
- Timing: `occupy_after_s` 2.0, `vacate_after_s` 4.0 (+0.5 per row back),
  `item_after_s` / `item_clear_s` 5.0, bag detector every 1.0 s. These set the delays
  above; they are the price for not flickering.
- KNOWN FAILURE (reproduced in the clip): a person standing still at an empty seat is
  taken for sitting on the empty seat BEHIND them (L3-3 shown OCCUPIED for 12 s). No
  box or keypoint rule separates this safely without real footage (it depends on
  whether legs under the real desks end up inside the person's box). To settle in
  step 9 with `PersonInfo.below` and `assign.max_below_desk`.
- Everything here checks the timing logic, not real-world detection: in the clip
  every person looks identical from frame to frame. Real video is step 9.

### Step 5 — done (2026-11-16)

Built:
- `tools/compare_bag_models.py` — 8 detectors, each run once at a very low threshold,
  then scored at 5 confidence thresholds. Bags: the 2 bags in the AI photo x 11
  variants (22 small bags) and the real bag in the 6 empty-room photos.
- `detection/assign.py: assign_items` — a bag goes to the seat whose desk-top cell
  its box overlaps most; if it touches no desk (bag on a chair or just behind the
  desk edge) its resting point must be in the seat's bag zone. A "bag" lying mostly
  inside the box of a person who is not on that seat is ignored (sleeve, hood, bag
  being carried). A bag in front of the person on the same seat is kept, so the seat
  goes OCCUPIED → ITEM without a VACANT gap when they leave it behind.
- `config/calibration.real_photo3.json` + `tests/real_photo3_points.json` — one REAL
  empty-room photo (hand-held, from the camera corner) calibrated by eye. Left
  column measured, right column mostly outside that picture and only roughly placed.
- `tools/test_real_photos.py`, `tests/test_logic.py` (22 checks, no model needed).

Tests:
- `venv\Scripts\python.exe tools\compare_bag_models.py` → table in
  `results/step5_bag_models/table.md`. Bags score low, so the threshold matters:
  yolo26l at 0.15 finds 22/22 + 6/6 with no false bag; at 0.25 it loses 3 of 22.
- `venv\Scripts\python.exe tools\test_seat_accuracy.py` (3 states, stills, no
  smoothing) → **1371 of 1376 seat decisions right (99.64 %)**.
  Row 1: 344/344. Row 2: 344/344. Row 3: 344/344. Row 4 (back): 339/344 (98.6 %).
  ITEM: 48 of 51 found. The 3 misses are all the small back-row bag (62 x 29 px) in
  the dark+noise and blurred variants (confidence 0.05-0.13, below the 0.15 limit).
  The 2 other errors are the step 4 artifact (blur left by my people-removal).
- `venv\Scripts\python.exe tools\test_real_photos.py` → real photos, no AI image:
  calibrated photo: bag = ITEM on L3-3, the other 31 seats VACANT, the 2 people
  holding the phone are detected but get no seat. Three other hand-held photos
  (camera at a different spot and angle, layout moved 124-510 px) are re-aligned
  automatically and give the same answer. Two very different views are refused
  ("cannot compare"), which is the right outcome. 4 pass, 0 fail, 2 refused.
- `venv\Scripts\python.exe tests\test_logic.py` → 22/22.

Decisions and limits:
- Bag detector: **yolo26l, 1280 px, confidence 0.15**, run once a second
  (`logic.item_every_s`), about 42 ms each time. Lowering to 0.10 finds one more
  bag but adds 8 false ones (a black pouch on a desk read as "handbag").
- Only backpack / handbag / suitcase count as ITEM (`model.item_classes`). Laptops,
  books, bottles and phones on a desk do not.
- A bag on a chair in the back rows is mostly hidden behind the desk from this camera
  height and will often not be seen. A bag on the floor counts only if it is within a
  quarter of a seat width of a seat.
- The real photo showed that in a steep view the area above a desk overlaps the
  "shoulder zone" of the row in front; that is why the desk rule comes first.

### Step 4 — done (2026-11-16)

Built:
- `detection/assign.py` — shoulder point to nearest seat anchor, Hungarian matching
  (one person per seat), gate 0.6 seat widths, two "not seated here" rules (person much
  bigger than the seat; box reaching far below the seat's desk), `blocked_seats`
  (a seat hidden behind someone in front is "unknown", not "empty"), `assign_items`.
- `detection/tracker.py` — small own tracker, gives each person a speed.
- `detection/state.py` — per-seat person and bag buckets, all timing in seconds.
- `detection/pipeline.py` — `SeatPipeline.process(frame, t)` for video,
  `.settle(frame)` for stills. `tools/run_on_image.py --calibration ...` uses it.
- `tools/scene_sim.py` — cuts every person and bag out of the AI photo (segmentation
  masks), paints the room empty behind them, and puts any subset back. This gives
  partly filled classes with known truth. The emptied areas are blurry, not real.
- `tools/test_seat_accuracy.py`, `tools/test_shift_tolerance.py`.

Tests (people only, each picture judged alone, no smoothing over time):
- `venv\Scripts\python.exe tools\run_on_image.py --source images\aeb6d06a-8bd5-427e-ae50-4d2545d0aa70.png --calibration config\calibration.ai_test.json --name step4_ai_image`
  → 32/32 seats right on the AI image (25 OCCUPIED, 2 ITEM, 5 VACANT).
- `venv\Scripts\python.exe tools\test_seat_accuracy.py --no-items` → 43 pictures,
  1376 seat decisions, **1374 right (99.85 %)**.
  Row 1: 344/344. Row 2: 344/344. Row 3: 344/344. Row 4 (back): 342/344 (99.4 %).
  Full class x 11 variants: 352/352. 30 partly filled classes: 958/960. Empty: 64/64.
  The 2 errors are the same thing twice: seat L4-4 shown OCCUPIED when empty, only
  under heavy JPEG compression. The "person" is the dark blur my own people-removal
  left there (read as a person seen from behind). A test artifact, not fixed.
- `venv\Scripts\python.exe tools\test_shift_tolerance.py` → layout moved off the
  desks on purpose: no loss up to 8 px (0.09 back-row seat widths) in any direction;
  at 16 px the back row drops to 88 % in the worst direction; at 40 px overall 88 %.
  So the back row needs the layout within about 10 % of a seat width. The background
  re-alignment corrects from 6 %.

Decisions and limits:
- Sitting vs standing cannot be read from keypoints (step 3 finding). A person
  standing still next to an empty seat can be matched to the seat behind them. Only
  time (step 6) guards against that. To be tuned on the real clip.
- The gate (0.6) and the anchor rule were set on one AI picture. Real seats should
  get anchors learned from footage of real people (not built yet).

### Step 3 — done (2026-11-16)

Built: `tools/compare_models.py` (models x input sizes x full/cropped, per-row people
found, false people, shoulder quality, ms per frame; `--variants stress`, `--confs`,
`--cpu`) and `tools/variants.py` (11 standard variants: dark, very dark + noise,
bright, haze, warm light, blur, heavy JPEG, half / third resolution, sensor noise;
12 stress variants: blur 1-4, resolution x0.5-x0.25, motion blur, combinations).

Test: `venv\Scripts\python.exe tools\compare_models.py` (10 pose models x 3 sizes x
2 views, 25 people x 11 variants = 275 people per row of the table, plus the 6 empty
photos). Full tables: `results/step3_models/table.md`, `results/step3_models_stress/`.

What the numbers say:
- Input size decides, not model size. People found out of 275, cropped view:
  640 px: 157-257. 960 px: 240-264. 1280 px: 262-275 (7 of 10 models find all 275).
  At 640 px the back row is almost never found (0-48 of 66).
- Lighting variants cost nothing at 1280 px. Blur and low resolution are what lose
  back-row people.
- Stress set at 1280 px cropped (300 people): every model finds 300/300 at
  confidence 0.15; at 0.25 yolo11m drops to 288, yolo11s to 297.
- Cropping to the seat area is 10-25 % faster and equal or better at 1280 px.
- False people over all 23 variants and 6 empty photos: 0-9 per model.

Decision: **yolo26l-pose, 1280 px, cropped to the seats, confidence 0.20.**
- 275/275 on the standard set with 0 false people, 300/300 on the stress set with 1
  duplicate box, about 40 ms per frame on the RTX 5050 (FP16).
- Row by row on the standard set: row 1 77/77, row 2 77/77, row 3 55/55, row 4 66/66.
- Why the large model when small ones also score 100 %: accuracy first. The test
  cannot separate the models, 40 ms is far below what is needed, and the larger
  model had the fewest false people. Re-run this script on real frames in step 9.
- No GPU: the engine switches to yolo26s-pose (318 ms per frame on this CPU, also
  275/275). yolo26l-pose on CPU takes about 1 s per frame.
- Pose does not fail on any row at 1280 px, so segmentation is not needed.

Known limit found here: the pose model also "sees" hips and legs that are hidden
behind the desk, so keypoints cannot tell a sitting person from a standing one.
The seat logic therefore relies on position, box bottom, size and time (step 6).

### Step 2 — done (2026-11-16)

Built:
- `config/layout.json` — the logical room: 8 benches, 32 seats, fixed order. This is
  the file the backend and any frontend read. No picture coordinates in it.
- `detection/layout.py` — `Calibration`: 4 desk-top corners per bench (normalised
  0..1), split into 4 seats with a perspective-correct split. Each seat gets a cell on
  the desk, an anchor (where a seated person's shoulders appear) and a bag zone.
  Also `roi()` (crop box around all seats) and `warnings()` (seats the camera cannot see).
- `detection/calibrate_layout.py` — click tool: 4 clicks per bench, any order, grey
  border so corners outside the picture can be clicked, undo / redo / edit, saves the
  calibration plus the frame as reference frame. `--points file.json` builds one
  without a window. The click logic is a class without a window, so it is tested.
- `detection/align.py` — camera-moved check: matches fixed details between the
  reference frame and the current picture (SIFT + RANSAC homography), reports the
  shift in px and in seat widths, writes a before/after picture, `--apply` saves the
  correction. `AutoAligner` does the same in the background for the detector (needs
  two checks in a row to agree before it corrects). The correction is stored as one
  homography on top of the original corners, so repeated corrections do not stack.
- `detection/stream.py` — frame sources that always give the newest frame (MJPEG over
  HTTP with lazy decoding, snapshot URL, RTSP / webcam via OpenCV, video file in real
  time, still image) with failover between several URLs. Written now because the
  tools need it; its speed test belongs to step 7.
- `config/settings.json` — the phone stream URLs (taken from the old config).
- `config/calibration.ai_test.json` + `tests/ai_test_points.json` — calibration for
  the AI test image. `tests/ground_truth_seats.json` — true state of all 32 seats
  there: 25 OCCUPIED, 2 ITEM (L3-4, R4-4), 5 VACANT (R1-4, R2-2, R3-1, R3-3, R4-1).

Tests:
- `venv\Scripts\python.exe tests\test_layout.py` → 9/9 pass. Worst distance from a
  person's shoulders to the correct seat anchor: 0.34 seat widths (next seat is at
  least 0.65 away).
- `venv\Scripts\python.exe tools\test_alignment.py` → 42/42 pass. 7 simulated camera
  movements (none, shifts, roll, pan/tilt up to 8 degrees with zoom) x 3 lighting
  conditions x 2 references (with people, and an emptied room). Worst error after
  correction 0.2 px (0.002 seat widths). About 330 ms per check (background thread).
- `detection\align.py` run by hand: shifted picture → "SHIFTED" and saved with
  `--apply`; same picture again → "ALIGNED"; unrelated picture → "cannot compare".

Decisions and limits:
- Anchor rule: shoulders = 0.45 desk depths behind the far desk edge, then 0.35 seat
  widths up. Fitted on the AI image. Per-seat anchors can override it
  (`"anchors"` in the calibration) once real footage exists.
- In the AI image several far desk corners are hidden behind people and bench R1 runs
  out of the picture, so those corners are estimates. R1-4 is outside the picture and
  is reported as "camera cannot judge".
- The alignment test simulates a camera that turns, zooms or shifts. If the phone is
  moved to a different spot (not just turned), one homography is only approximate:
  look at `results/align/check.jpg`, and recalibrate if it does not fit.
- The click window itself (mouse, keys) could not be exercised here; only its logic
  was. First real use is the user's calibration on the phone picture.

### Step 1 — done (2026-11-16)

Built:
- `tools/run_on_image.py` — runs on an image, a folder, a video file or a stream URL.
  Writes `results/<name>/summary.json` (committed) and annotated pictures in
  `results/<name>/img/` (not committed).
- `detection/engine.py` (model wrapper, optional crop), `detection/people.py`
  (shoulder reference point), `detection/evaluate.py` (scoring), `detection/draw.py`,
  `detection/hungarian.py` (own matching code, self-test passes on 300 random cases),
  `detection/settings.py`.
- `tests/ground_truth.json` — 25 people and 2 bags in the AI image, 1 bag in each of the
  6 empty-room photos. People positions were proposed by yolo11x-pose at 1920 px and
  checked by eye (25 of 25, no extras).

Test: `venv\Scripts\python.exe tools\run_on_image.py --source images --name step1_baseline_yolov8n_640 --person-model yolov8n.pt --imgsz 640 --conf 0.4 --item-model yolov8n.pt --item-imgsz 640`

Baseline = the old demo's model (YOLOv8n, 640 px, conf 0.4):
- People found: 23 of 25. Row 1: 7/7, row 2: 7/7, row 3: 5/5, row 4 (back): 4/6.
- False people on the 6 empty photos: 0.
- Bags found: 0 of 8.
- The video path of the harness gets its first real test in step 6.

### Railway finding (2026-11-16, before step 1)

GitHub's public deployment records for this repo show the Railway project
"ideal-amazement" deployed commit `9c0b56b` on 2026-09-11: build `success` at 14:37,
then `failure` 11 seconds later, two more attempts, `failure` again, and one more
`failure` on 2026-10-12. So the service has no running deployment, which is why the
URL answers `404 Application not found`. Root cause needs the deploy log in the
Railway dashboard (see step 8).
