"""Mark where the benches are in the camera picture.

You click the 4 corners of each bench's DESK TOP, in any order. The tool splits the
bench into its seats and works out the rest.

Two rooms are known: the default (config/layout.json: 2 x 4 benches, 4 seats each) and
--layout 3seat (config/layout_3seat.json: 2 x 5 benches, 3 seats each). The calibration
remembers its room, so the detector, backend and website follow it automatically.

  venv\\Scripts\\python.exe detection\\calibrate_layout.py                  (live phone stream)
  venv\\Scripts\\python.exe detection\\calibrate_layout.py --layout 3seat   (the 3-seat room)
  venv\\Scripts\\python.exe detection\\calibrate_layout.py --image f.jpg   (a saved frame)
  venv\\Scripts\\python.exe detection\\calibrate_layout.py --edit          (fix single benches)

Keys:  SPACE  freeze / unfreeze the live picture      Z  undo the last click
       N / P  next / previous bench                    R  redo this bench
       S      save                                     Q or ESC  quit without saving

Tips: do it with the room EMPTY so all desk edges are visible. If a corner is hidden
or just outside the picture, click where it would be (the grey border is clickable).
The frame you calibrate on is saved as the reference frame for later re-alignment.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from detection.layout import (CALIBRATION_PATH, Calibration, Layout, calibration_from_pixels,  # noqa: E402
                              find_layout, load_calibration, load_layout, order_quad, seat_geometry, DEFAULT_ANCHOR_RULE)

MARGIN = 0.12        # clickable grey border around the picture, as a fraction of its width
MAX_VIEW = (1400, 820)


class CalibrationSession:
    """All the click logic, without any window, so it can be tested."""

    def __init__(self, frame_size, layout: Layout, existing: Calibration | None = None):
        self.w, self.h = frame_size
        self.layout = layout
        self.bench_ids = [b["id"] for b in layout.benches]
        self.points: dict[str, list] = {b: [] for b in self.bench_ids}
        self.current = 0
        if existing is not None:
            size = np.array([self.w, self.h], dtype=float)
            for b, quad in existing.benches.items():
                if b in self.points:
                    self.points[b] = [tuple(p) for p in (quad * size)]

    @property
    def bench(self) -> str:
        return self.bench_ids[self.current]

    def done(self, bench: str | None = None) -> bool:
        return len(self.points[bench or self.bench]) == 4

    def complete(self) -> bool:
        return all(len(p) == 4 for p in self.points.values())

    def click(self, x: float, y: float):
        pts = self.points[self.bench]
        if len(pts) == 4:      # clicking on a finished bench starts it again
            pts.clear()
        pts.append((float(x), float(y)))
        if len(pts) == 4:
            self.points[self.bench] = [tuple(p) for p in order_quad(pts)]
            self._advance()

    def _advance(self):
        for step in range(1, len(self.bench_ids) + 1):
            i = (self.current + step) % len(self.bench_ids)
            if not self.done(self.bench_ids[i]):
                self.current = i
                return

    def undo(self):
        if not self.points[self.bench] and self.current > 0:
            self.current -= 1
        if self.points[self.bench]:
            self.points[self.bench].pop()

    def redo_bench(self):
        self.points[self.bench].clear()

    def goto(self, delta: int):
        self.current = (self.current + delta) % len(self.bench_ids)

    def calibration(self, reference_frame: str | None = None, note: str = "") -> Calibration:
        if not self.complete():
            missing = [b for b in self.bench_ids if not self.done(b)]
            raise ValueError(f"benches not marked yet: {missing}")
        return calibration_from_pixels(self.points, (self.w, self.h), self.layout, reference_frame, note)

    # ---- drawing ----------------------------------------------------------
    def describe(self) -> str:
        b = self.layout.by_id[self.layout.seats_of[self.bench][0]]
        col = "LEFT" if b["column"] == "L" else "RIGHT"
        row = {1: "FRONT row"}.get(b["row"], f"row {b['row']} from the front")
        n = len(self.points[self.bench])
        todo = "click to redo, or N for next" if n == 4 else f"click corner {n + 1} of 4 of the desk top"
        return f"Bench {self.bench}  ({col} column, {row}):  {todo}"

    def render(self, frame, margin_px: int) -> np.ndarray:
        canvas = cv2.copyMakeBorder(frame, margin_px, margin_px, margin_px, margin_px,
                                    cv2.BORDER_CONSTANT, value=(70, 70, 70))
        off = np.array([margin_px, margin_px], dtype=float)
        for b in self.bench_ids:
            pts = self.points[b]
            active = b == self.bench
            color = (0, 255, 255) if active else (60, 220, 60)
            for p in pts:
                cv2.circle(canvas, tuple(np.int32(np.array(p) + off)), 5, color, -1)
            if len(pts) == 4:
                quad = np.array(pts, dtype=float)
                ids = self.layout.seats_of[b]
                for sid, g in zip(ids, seat_geometry(quad, len(ids), DEFAULT_ANCHOR_RULE)):
                    cv2.polylines(canvas, [np.int32(g["cell"] + off)], True, color, 2 if active else 1, cv2.LINE_AA)
                    a = np.int32(g["anchor"] + off)
                    cv2.circle(canvas, tuple(a), 6, (0, 0, 255), -1)
                    c = np.int32(g["cell"].mean(axis=0) + off)
                    cv2.putText(canvas, sid, (c[0] - 18, c[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
                    cv2.putText(canvas, sid, (c[0] - 18, c[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            elif len(pts) > 1:
                cv2.polylines(canvas, [np.int32(np.array(pts) + off)], False, color, 1, cv2.LINE_AA)
        return canvas


def grab_frame(source):
    """One frame from a stream URL, webcam index or video file."""
    from detection.stream import grab_one

    return grab_one(source)


def run_gui(frame_source, layout: Layout, out_path: Path, existing: Calibration | None, live_source=None):
    frame = frame_source
    frozen = frame is not None
    cap = None
    if frame is None:
        from detection.stream import open_source

        cap = open_source(live_source)
        ok, frame = cap.read(wait=5.0)
        if not ok:
            sys.exit(f"no picture from {live_source}")
    h, w = frame.shape[:2]
    session = CalibrationSession((w, h), layout, existing)
    margin_px = int(MARGIN * w)
    scale = min(MAX_VIEW[0] / (w + 2 * margin_px), MAX_VIEW[1] / (h + 2 * margin_px), 1.0)
    win = "Seat calibration"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and frozen_state["on"]:
            session.click(x / scale - margin_px, y / scale - margin_px)

    frozen_state = {"on": frozen}
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)
    saved = None
    while True:
        if not frozen_state["on"] and cap is not None:
            ok, live = cap.read()
            if ok:
                frame = live
        canvas = session.render(frame, margin_px)
        if scale < 1.0:
            canvas = cv2.resize(canvas, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        lines = [session.describe() if frozen_state["on"] else "Live picture. Press SPACE to freeze it, then click.",
                 "SPACE freeze   Z undo   R redo bench   N/P next/prev   S save   Q quit"
                 + ("   ALL BENCHES MARKED: press S" if session.complete() else "")]
        for i, t in enumerate(lines):
            cv2.putText(canvas, t, (10, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
            cv2.putText(canvas, t, (10, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.imshow(win, canvas)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" ") and cap is not None:
            frozen_state["on"] = not frozen_state["on"]
        elif key == ord("z"):
            session.undo()
        elif key == ord("r"):
            session.redo_bench()
        elif key == ord("n"):
            session.goto(+1)
        elif key == ord("p"):
            session.goto(-1)
        elif key == ord("s"):
            if session.complete():
                saved = save(session, frame, out_path)
                break
            print("Not saved: some benches are not marked yet.")
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()
    return saved


def save(session: CalibrationSession, frame, out_path: Path, note: str = "") -> Path:
    out_path = Path(out_path)
    ref_name = out_path.stem + ".ref.jpg"
    cal = session.calibration(reference_frame=ref_name, note=note)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        backup = out_path.with_suffix(".bak.json")
        backup.write_text(out_path.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"old calibration kept as {backup.name}")
    cv2.imwrite(str(out_path.parent / ref_name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cal.save(out_path)
    print(f"saved {out_path} and reference frame {ref_name}")
    for msg in cal.warnings():
        print("WARNING:", msg)
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", help="calibrate on this saved picture instead of the live stream")
    ap.add_argument("--source", help="stream URL / webcam index (default: the stream in config/settings.json)")
    ap.add_argument("--out", default=str(CALIBRATION_PATH), help="where to save (default config/calibration.json)")
    ap.add_argument("--edit", action="store_true", help="start from the existing calibration in --out")
    ap.add_argument("--points", help="no window: read {bench: 4 pixel points} from this JSON file")
    ap.add_argument("--note", default="")
    ap.add_argument("--layout", default=None,
                    help="which room: '3seat' (config/layout_3seat.json) or a room id / file; default config/layout.json (4 seats per bench)")
    args = ap.parse_args()

    layout = find_layout(args.layout)
    print(f"room layout: {layout.room['id']} ({len(layout.benches)} benches, {len(layout.seats)} seats)")
    out = Path(args.out)
    frame = cv2.imread(args.image) if args.image else None
    if args.image and frame is None:
        sys.exit(f"cannot read {args.image}")

    if args.points:
        if frame is None:
            sys.exit("--points needs --image")
        h, w = frame.shape[:2]
        session = CalibrationSession((w, h), layout)
        for bench, pts in json.loads(Path(args.points).read_text(encoding="utf-8")).items():
            session.points[bench] = [tuple(p) for p in order_quad(pts)]
        save(session, frame, out, args.note)
        return

    existing = load_calibration(out, layout) if args.edit and out.exists() else None
    source = args.source
    if frame is None and source is None:
        from detection.settings import load_settings

        source = load_settings()["stream"]["urls"]
    run_gui(frame, layout, out, existing, live_source=source)


if __name__ == "__main__":
    main()
