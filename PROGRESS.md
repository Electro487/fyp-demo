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
- Not now: 3D/2D seat map, booking, multi-room. Keep the packet format documented.
- Accuracy first, then speed. Low latency to remote viewers.

## Environment facts (checked 2026-11-16)

- Windows 11, Python 3.14.5, ultralytics 8.4.147, torch 2.14 + CUDA, OpenCV 5.0.
- GPU: NVIDIA RTX 5050 Laptop, 8 GB. 12 CPU threads.
- `scipy` and `lap` are NOT installed, so Hungarian matching and tracking are
  implemented in this repo (no new dependencies).
- `websockets` 17.1 is installed (used for the detector client).
- No `gh`, no `railway` CLI, Docker daemon not running.
- `images/` is NOT committed (it has personal photos). Tests read it from disk.

## Steps

- [x] **Step 1 — Image test harness.** Script that runs a model on an image / video /
  stream and saves an annotated image plus JSON. Hand-checked ground truth for the
  AI image (where each person and bag is). Baseline numbers for the old model.
- [x] **Step 2 — 32-seat layout + calibration.** `config/layout.json` (logical seats),
  calibration file (4 clicks per bench, auto-split into 4 seats + anchors),
  calibration for the AI test image, ground truth per seat, overlay check.
  Also: reference-frame alignment check / re-align tool.
- [ ] **Step 3 — Switch to pose.** Compare pose model sizes and input sizes
  (with and without crop). Per-row recall and ms per frame. Pick one.
- [ ] **Step 4 — Person-to-seat assignment** (Hungarian, one person per seat).
  Per-row seat accuracy on the AI image and its variants.
- [ ] **Step 5 — Bags and the ITEM state.** Bag detection mapped to seats.
- [ ] **Step 6 — Smoothing over time.** Tracking, dwell time, seated check, hold on
  occlusion. Tested on a simulated sequence built from the images. Real clip later.
- [ ] **Step 7 — Threaded pipeline.** Capture thread (latest frame only), inference
  thread, headless option. fps and frame-to-state delay.
- [ ] **Step 8 — Transport + backend.** Persistent WebSocket, change-only packets,
  snapshot on connect, detector auth token, backend reads the 32-seat layout from
  config, protocol doc, latency script. Railway fix or exact instructions.
- [ ] **Step 9 — Field test on real video.** Needs the user's recording. Not started.

## Current status

**Next action:** Step 3 — write `tools/compare_models.py`: run pose models
(yolo11 n/s/m/l/x-pose, yolo26 if it downloads) at 640/960/1280 px, full frame and
cropped to `Calibration.roi()`, on the AI image and its lighting / blur / low-resolution
variants. Report people found per row, false people on the empty photos, and ms per
frame. Pick the default and write it into `detection/settings.py`.

## Log

(Each finished step adds an entry here: what was built, test numbers, decisions.)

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
