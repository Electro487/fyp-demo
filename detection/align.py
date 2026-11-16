"""Has the camera moved? Compare the current picture with the reference frame.

The reference frame is the picture the benches were marked on. If the phone shifts
or is re-mounted, the seat layout no longer sits on the desks. This tool measures the
shift by matching fixed details (window, walls, ceiling, desk edges) between the two
pictures and can move the whole layout to fit again, without re-clicking anything.

  venv\\Scripts\\python.exe detection\\align.py                    check the live stream
  venv\\Scripts\\python.exe detection\\align.py --image now.jpg    check a saved picture
  venv\\Scripts\\python.exe detection\\align.py --apply            check, and save the correction

It writes results/align/check.jpg: the seat layout drawn on the current picture,
before (left) and after (right) the correction. Look at it to confirm the fit.
The detector does the same check by itself while running (settings: "align").
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from detection.layout import Calibration, load_calibration, normalise_homography, warp  # noqa: E402

ALIGNED_TOLERANCE = 0.06   # seat widths: below this the layout counts as still fitting


@dataclass
class AlignReport:
    ok: bool = False              # the match between the two pictures can be trusted
    reason: str = ""
    H_norm: np.ndarray | None = None   # reference -> current, normalised coordinates
    candidates: int = 0
    inliers: int = 0
    inlier_ratio: float = 0.0
    rotation_deg: float = 0.0
    zoom: float = 1.0
    shift_px_mean: float = 0.0    # how far the seat anchors moved, relative to the layout in use
    shift_px_max: float = 0.0
    shift_seat_max: float = 0.0   # the same, in seat widths
    ms: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def aligned(self) -> bool:
        return self.ok and self.shift_seat_max < ALIGNED_TOLERANCE

    def to_dict(self):
        return {"ok": self.ok, "reason": self.reason, "candidates": self.candidates, "inliers": self.inliers,
                "inlier_ratio": round(self.inlier_ratio, 3), "rotation_deg": round(self.rotation_deg, 2),
                "zoom": round(self.zoom, 4), "shift_px_mean": round(self.shift_px_mean, 1),
                "shift_px_max": round(self.shift_px_max, 1), "shift_seat_max": round(self.shift_seat_max, 3),
                "aligned": self.aligned, "ms": round(self.ms, 1)}


def _prepare(img, max_dim, ignore_boxes_px):
    """Grey, contrast-normalised, resized copy plus a mask. Returns (gray, mask, scale)."""
    h, w = img.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)  # evens out lighting changes
    mask = np.full(gray.shape, 255, dtype=np.uint8)
    for b in ignore_boxes_px or []:
        x1, y1, x2, y2 = [int(round(v * scale)) for v in b]
        pad = int(0.1 * max(x2 - x1, y2 - y1))
        mask[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad] = 0
    return gray, mask, scale


def estimate_view(ref_img, cur_img, ignore_ref=None, ignore_cur=None, max_dim: int = 1280,
                  min_inliers: int = 30, min_ratio: float = 0.2) -> AlignReport:
    """Find the homography that maps the reference picture onto the current one.

    ignore_ref / ignore_cur: boxes (x1, y1, x2, y2 px) to leave out, e.g. people or a
    clock overlay, because they are not fixed parts of the room.
    """
    t0 = time.perf_counter()
    rep = AlignReport()
    g1, m1, s1 = _prepare(ref_img, max_dim, ignore_ref)
    g2, m2, s2 = _prepare(cur_img, max_dim, ignore_cur)
    sift = cv2.SIFT_create(nfeatures=5000)
    k1, d1 = sift.detectAndCompute(g1, m1)
    k2, d2 = sift.detectAndCompute(g2, m2)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        rep.reason = "too few details in the picture to compare"
        return rep
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
    rep.candidates = len(good)
    if len(good) < max(8, min_inliers):
        rep.reason = f"only {len(good)} matching details found"
        return rep
    src = np.float32([k1[m.queryIdx].pt for m in good]) / s1
    dst = np.float32([k2[m.trainIdx].pt for m in good]) / s2
    method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
    H, inl = cv2.findHomography(src, dst, method, 3.0, maxIters=5000, confidence=0.999)
    rep.ms = (time.perf_counter() - t0) * 1000
    if H is None:
        rep.reason = "could not fit the two pictures onto each other"
        return rep
    rep.inliers = int(inl.sum())
    rep.inlier_ratio = rep.inliers / len(good)
    hr, wr = ref_img.shape[:2]
    hc, wc = cur_img.shape[:2]
    # local behaviour of H at the picture centre: rotation and zoom
    c = np.array([wr / 2.0, hr / 2.0])
    e = 1.0
    p0, px, py = warp(H, [c, c + [e, 0], c + [0, e]])
    J = np.column_stack([px - p0, py - p0])
    rep.zoom = float(np.sqrt(abs(np.linalg.det(J)))) * (wr / wc)
    rep.rotation_deg = float(np.degrees(np.arctan2(J[1, 0], J[0, 0])))
    corners = warp(H, [[0, 0], [wr, 0], [wr, hr], [0, hr]])
    convex = cv2.isContourConvex(np.float32(corners).reshape(-1, 1, 2))
    if rep.inliers < min_inliers or rep.inlier_ratio < min_ratio:
        rep.reason = f"match too weak ({rep.inliers} of {len(good)} details agree)"
    elif not convex or not (0.6 < rep.zoom < 1.6) or abs(rep.rotation_deg) > 25:
        rep.reason = "the pictures differ too much (not the same view)"
    else:
        rep.ok = True
        rep.H_norm = normalise_homography(H, (wr, hr), (wc, hc))
    return rep


def load_reference(cal: Calibration):
    p = cal.reference_frame_path()
    if p is None or not p.exists():
        return None
    return cv2.imread(str(p))


def check_alignment(cal: Calibration, frame, ref_img=None, person_boxes=None, ignore_ref=None,
                    extra_ignore=None, max_dim: int = 1280) -> AlignReport:
    """Compare frame with the calibration's reference frame; report how far the seats moved."""
    if ref_img is None:
        ref_img = load_reference(cal)
    if ref_img is None:
        return AlignReport(reason="no reference frame saved with this calibration")
    h, w = frame.shape[:2]
    ignore_cur = list(person_boxes or []) + [[r[0] * w, r[1] * h, r[2] * w, r[3] * h] for r in (extra_ignore or [])]
    hr, wr = ref_img.shape[:2]
    ign_ref = list(ignore_ref or []) + [[r[0] * wr, r[1] * hr, r[2] * wr, r[3] * hr] for r in (extra_ignore or [])]
    rep = estimate_view(ref_img, frame, ign_ref, ignore_cur, max_dim)
    if rep.ok:
        now = cal.seats(w, h)
        new = cal.with_view(rep.H_norm).seats(w, h)
        d = np.array([np.linalg.norm(a.anchor - b.anchor) for a, b in zip(now, new)])
        rel = d / np.array([s.scale for s in now])
        rep.shift_px_mean, rep.shift_px_max = float(d.mean()), float(d.max())
        rep.shift_seat_max = float(rel.max())
    return rep


class AutoAligner:
    """Runs alignment checks in the background while the detector works.

    Call submit(frame, person_boxes) now and then (it returns at once). When two checks
    in a row agree that the camera moved, on_update(new_calibration, report) is called.
    """

    def __init__(self, cal: Calibration, on_update, check_every_s: float = 30.0, retry_s: float = 5.0,
                 tolerance: float = ALIGNED_TOLERANCE, max_shift: float = 3.0, extra_ignore=None, log=print):
        self.cal = cal
        self.ref = load_reference(cal)
        self.on_update = on_update
        self.check_every_s, self.retry_s = check_every_s, retry_s
        self.tolerance, self.max_shift = tolerance, max_shift
        self.extra_ignore = extra_ignore or []
        self.log = log
        self.enabled = self.ref is not None
        self.last_report: AlignReport | None = None
        self.state = "unknown"        # aligned | corrected | misaligned | unknown
        self._pending = None
        self._bad = 0
        self._next = 0.0
        self._busy = False
        self._lock = threading.Lock()
        if not self.enabled:
            log("[align] no reference frame: camera-movement checks are off")

    def due(self, now: float | None = None) -> bool:
        return self.enabled and not self._busy and (now or time.monotonic()) >= self._next

    def submit(self, frame, person_boxes=None, block: bool = False):
        if not self.due():
            return False
        self._busy = True
        args = (frame.copy(), [list(map(float, b)) for b in (person_boxes or [])])
        if block:
            self._work(*args)
        else:
            threading.Thread(target=self._work, args=args, name="auto-align", daemon=True).start()
        return True

    def _work(self, frame, boxes):
        try:
            rep = check_alignment(self.cal, frame, self.ref, boxes, extra_ignore=self.extra_ignore)
            self.last_report = rep
            wait = self.check_every_s
            if not rep.ok:
                self._bad += 1
                self._pending = None
                if self._bad == 3:
                    self.state = "misaligned"
                    self.log(f"[align] WARNING: the picture no longer matches the reference frame ({rep.reason}). "
                             "Check the phone, then run detection\\align.py or recalibrate.")
            else:
                self._bad = 0
                if rep.shift_seat_max < self.tolerance:
                    self._pending = None
                    if self.state not in ("aligned", "corrected"):
                        self.state = "aligned"
                elif rep.shift_seat_max > self.max_shift:
                    self.state = "misaligned"
                    self.log(f"[align] WARNING: the camera moved a lot ({rep.shift_px_max:.0f} px). "
                             "Run detection\\align.py to check, or recalibrate.")
                else:
                    h, w = frame.shape[:2]
                    new = self.cal.with_view(rep.H_norm)
                    anchors = np.array([s.anchor for s in new.seats(w, h)])
                    scales = np.array([s.scale for s in new.seats(w, h)])
                    agree = (self._pending is not None and
                             float((np.linalg.norm(anchors - self._pending, axis=1) / scales).max()) < self.tolerance)
                    if agree:
                        with self._lock:
                            self.cal = new
                        self._pending = None
                        self.state = "corrected"
                        self.log(f"[align] camera moved by {rep.shift_px_mean:.0f} px on average: seat layout corrected")
                        self.on_update(new, rep)
                    else:
                        self._pending = anchors
                        wait = self.retry_s
            self._next = time.monotonic() + wait
        except Exception as e:  # never let a check kill the detector
            self.log(f"[align] check failed: {type(e).__name__}: {e}")
            self._next = time.monotonic() + self.check_every_s
        finally:
            self._busy = False


def side_by_side(frame, cal_before: Calibration, cal_after: Calibration | None):
    from detection import draw

    h, w = frame.shape[:2]
    left = draw.draw_layout(frame.copy(), cal_before.seats(w, h))
    draw.hud(left, ["layout in use now"])
    if cal_after is None:
        return left
    right = draw.draw_layout(frame.copy(), cal_after.seats(w, h))
    draw.hud(right, ["after correction"])
    return np.hstack([left, right])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibration", default=None, help="default config/calibration.json")
    ap.add_argument("--image", help="check this saved picture instead of the live stream")
    ap.add_argument("--source", help="stream URL / webcam index (default: config/settings.json)")
    ap.add_argument("--apply", action="store_true", help="save the correction into the calibration file")
    ap.add_argument("--out", default=str(ROOT / "results" / "align"))
    args = ap.parse_args()

    cal = load_calibration(args.calibration)
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            sys.exit(f"cannot read {args.image}")
    else:
        from detection.settings import load_settings
        from detection.stream import grab_one

        frame = grab_one(args.source or load_settings()["stream"]["urls"])
    h, w = frame.shape[:2]
    for msg in cal.warnings(w, h):
        print("WARNING:", msg)

    rep = check_alignment(cal, frame)
    print(f"Reference frame: {cal.reference_frame_path()}")
    if not rep.ok:
        print(f"RESULT: cannot compare. {rep.reason}.")
        print("If the phone was moved to a clearly different place, mark the benches again:")
        print("  venv\\Scripts\\python.exe detection\\calibrate_layout.py")
        new = None
    else:
        print(f"Matched details: {rep.inliers} of {rep.candidates} agree.")
        print(f"Seat positions are off by {rep.shift_px_mean:.0f} px on average, {rep.shift_px_max:.0f} px at most "
              f"({rep.shift_seat_max:.2f} seat widths). Rotation {rep.rotation_deg:+.1f} deg, zoom x{rep.zoom:.3f}.")
        if rep.aligned:
            print("RESULT: ALIGNED. The seat layout still fits. Nothing to do.")
            new = None
        else:
            new = cal.with_view(rep.H_norm)
            print("RESULT: SHIFTED. The seat layout needs the correction.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "check.jpg"), side_by_side(frame, cal, new), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"Picture to look at: {out / 'check.jpg'}")
    if new is not None:
        if args.apply:
            backup = cal.path.with_suffix(".bak.json")
            backup.write_text(cal.path.read_text(encoding="utf-8"), encoding="utf-8")
            new.save(cal.path)
            print(f"Correction saved to {cal.path} (old file kept as {backup.name}).")
        else:
            print("Not saved. Run again with --apply to save the correction.")


if __name__ == "__main__":
    main()
