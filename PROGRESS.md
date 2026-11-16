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
- [ ] **Step 2 — 32-seat layout + calibration.** `config/layout.json` (logical seats),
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

**Next action:** Step 2 — write `config/layout.json`, `detection/layout.py`, the click
calibration tool, the calibration for the AI test image and the per-seat ground truth.

## Log

(Each finished step adds an entry here: what was built, test numbers, decisions.)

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

Test: `venv\Scripts\python.exe toolsun_on_image.py --source images --name step1_baseline_yolov8n_640 --person-model yolov8n.pt --imgsz 640 --conf 0.4 --item-model yolov8n.pt --item-imgsz 640`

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
