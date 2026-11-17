"""Test the camera re-alignment on simulated camera movements.

The AI test image is moved the way a shifted or re-mounted phone would move the
picture (pan / tilt / roll / zoom / plain shift), optionally with a lighting change,
and with the reference frame either as-is or with all people removed (an empty-room
reference against a full class is the realistic case). Because the movement is known,
the error of the recovered seat positions can be measured exactly.

Run:  venv\\Scripts\\python.exe tools\\test_alignment.py
Out:  results/step2_alignment/summary.json  (+ img/ pictures, not committed)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from detection.align import AutoAligner, check_alignment, side_by_side  # noqa: E402
from detection.layout import load_calibration, normalise_homography, warp  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from variants import jpeg, noise  # noqa: E402

AI_IMAGE = ROOT / "images" / "aeb6d06a-8bd5-427e-ae50-4d2545d0aa70.png"
PASS_ERR = 0.05   # seat widths


def camera_move(w, h, pan=0.0, tilt=0.0, roll=0.0, zoom=1.0, dx=0.0, dy=0.0, f=None):
    """Homography caused by rotating the camera (degrees), zooming, then shifting the picture."""
    f = f or 0.8 * w
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    K2 = np.array([[f * zoom, 0, w / 2 + dx], [0, f * zoom, h / 2 + dy], [0, 0, 1.0]])
    p, t, r = np.radians([pan, tilt, roll])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    H = K2 @ Rz @ Rx @ Ry @ np.linalg.inv(K)
    return H / H[2, 2]


def gamma(img, g):
    lut = np.array([255.0 * (i / 255.0) ** g for i in range(256)]).clip(0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def remove_people(img, boxes):
    """Crude empty-room version: paint over every person box (enough for this test)."""
    mask = np.zeros(img.shape[:2], np.uint8)
    for x1, y1, x2, y2 in boxes:
        mask[int(y1) - 6:int(y2) + 6, int(x1) - 6:int(x2) + 6] = 255
    small = cv2.resize(img, None, fx=0.5, fy=0.5)
    small_mask = cv2.resize(mask, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST)
    filled = cv2.inpaint(small, small_mask, 4, cv2.INPAINT_TELEA)
    filled = cv2.resize(filled, (img.shape[1], img.shape[0]))
    out = img.copy()
    out[mask > 0] = filled[mask > 0]
    return out


MOVES = {
    "no movement": {},
    "small shift (12, -8 px)": {"dx": 12, "dy": -8},
    "shift (45, 30 px)": {"dx": 45, "dy": 30},
    "roll 2 deg": {"roll": 2},
    "pan 2, tilt -1 deg": {"pan": 2, "tilt": -1},
    "pan 5, tilt 3, roll 2 deg, zoom 1.05": {"pan": 5, "tilt": 3, "roll": 2, "zoom": 1.05},
    "pan -8, tilt -4, roll -4 deg, zoom 0.95": {"pan": -8, "tilt": -4, "roll": -4, "zoom": 0.95},
}
LIGHT = {"same light": None, "darker": 1.9, "brighter": 0.6}


def main():
    if not AI_IMAGE.exists():
        sys.exit("images/ folder not found")
    out = ROOT / "results" / "step2_alignment"
    (out / "img").mkdir(parents=True, exist_ok=True)
    cal = load_calibration(ROOT / "config" / "calibration.ai_test.json")
    img = cv2.imread(str(AI_IMAGE))
    h, w = img.shape[:2]
    gt = json.loads((ROOT / "tests" / "ground_truth.json").read_text())["images"][AI_IMAGE.name]
    boxes = [g["box"] for g in gt["persons"]]
    refs = {"reference with people": img, "empty-room reference": remove_people(img, boxes)}
    cv2.imwrite(str(out / "img" / "empty_reference.jpg"), refs["empty-room reference"])

    rows, worst = [], 0.0
    for ref_name, ref in refs.items():
        for move_name, kw in MOVES.items():
            H = camera_move(w, h, **kw)
            truth = cal.with_view(normalise_homography(H, (w, h), (w, h))).seats(w, h)
            moved_boxes = []
            for b in boxes:
                c = warp(H, [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]])
                moved_boxes.append([c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()])
            for light_name, g in LIGHT.items():
                cur = cv2.warpPerspective(img, H, (w, h))
                if g:
                    cur = gamma(cur, g)
                rep = check_alignment(cal, cur, ref, person_boxes=moved_boxes)
                row = {"reference": ref_name, "movement": move_name, "light": light_name, **rep.to_dict()}
                if rep.ok:
                    est = cal.with_view(rep.H_norm).seats(w, h)
                    err = np.array([np.linalg.norm(a.anchor - b.anchor) / b.scale for a, b in zip(est, truth)])
                    errpx = np.array([np.linalg.norm(a.anchor - b.anchor) for a, b in zip(est, truth)])
                    row["error_seat_max"] = round(float(err.max()), 4)
                    row["error_px_max"] = round(float(errpx.max()), 2)
                    worst = max(worst, float(err.max()))
                row["pass"] = bool(rep.ok and row.get("error_seat_max", 9) < PASS_ERR)
                rows.append(row)
                print(f"{'PASS' if row['pass'] else 'FAIL'}  {ref_name[:10]:<10} {move_name:<40} {light_name:<10} "
                      f"inliers {rep.inliers:>4}  shift {rep.shift_px_max:6.1f}px  "
                      f"error {row.get('error_px_max', float('nan')):5.2f}px  {rep.ms:5.0f} ms")

    # one before/after picture to look at
    H = camera_move(w, h, **MOVES["pan 5, tilt 3, roll 2 deg, zoom 1.05"])
    cur = cv2.warpPerspective(img, H, (w, h))
    rep = check_alignment(cal, cur, refs["empty-room reference"])
    cv2.imwrite(str(out / "img" / "check_pan5_tilt3.jpg"), side_by_side(cur, cal, cal.with_view(rep.H_norm)))

    # the background checker: frozen until the first check, a bump is noticed by the fast
    # probe, the correction waits for two agreeing checks and is then applied exactly once
    updates = []
    auto = AutoAligner(cal, lambda c, r: updates.append(c), check_every_s=1000, retry_s=0, log=lambda *_: None,
                       probe_every_s=0)
    auto.ref = refs["empty-room reference"]
    start_unsure = auto.uncertain
    auto.submit(img, boxes, block=True)
    state_before, unsure_after_first = auto.state, auto.uncertain
    quiet = max(auto.probe(gamma(img, 1.9)),               # same view, darker / noisy / compressed: must not fire
                auto.probe(noise(gamma(img, 0.6), 10)), auto.probe(jpeg(img, 20)))
    quiet_ok = not auto.uncertain and not auto.due()
    small = cv2.warpPerspective(img, camera_move(w, h, dx=6, dy=0), (w, h))
    small_px = auto.probe(small)                           # a 6 px nudge must already be noticed
    small_ok = auto.uncertain
    auto._suspect = False
    shifted = cv2.warpPerspective(img, camera_move(w, h, dx=30, dy=-18, roll=1.0), (w, h))
    probe_px = auto.probe(shifted)
    fired = auto.uncertain and auto.due()
    auto.submit(shifted, None, block=True)
    after_one, unsure_mid = len(updates), auto.uncertain
    auto.submit(shifted, None, block=True)
    after_two = len(updates)
    settled = not auto.uncertain and auto.probe(shifted) < 2.0 and not auto.due()
    auto_ok = (start_unsure and state_before == "aligned" and not unsure_after_first and quiet_ok and small_ok and fired
               and after_one == 0 and unsure_mid and after_two == 1 and auto.state == "corrected" and settled)
    print(f"{'PASS' if auto_ok else 'FAIL'}  background checker: frozen at start -> aligned -> lighting change ignored "
          f"(probe {quiet:.1f} px) -> 6 px nudge noticed (probe {small_px:.0f} px) -> bump noticed (probe {probe_px:.0f} px) "
          f"-> 2 checks -> corrected once")

    passed = sum(r["pass"] for r in rows)
    summary = {"cases": len(rows), "passed": passed, "worst_error_seat_widths": round(worst, 4),
               "pass_limit_seat_widths": PASS_ERR, "background_checker_ok": auto_ok,
               "median_ms": round(float(np.median([r["ms"] for r in rows])), 1), "rows": rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"\n{passed}/{len(rows)} cases passed, worst error {worst:.3f} seat widths, "
          f"median {summary['median_ms']} ms per check")
    sys.exit(0 if passed == len(rows) and auto_ok else 1)


if __name__ == "__main__":
    main()
