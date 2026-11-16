"""How wrong can the seat layout be before seats get mixed up?

The layout is moved off the desks on purpose, by a growing number of pixels in four
directions, and the seat accuracy is measured each time (people only, still pictures:
the full class and 8 partly filled ones). This tells how exact the calibration clicks
must be and how much camera drift is harmless before the re-alignment has to step in.

Run:  venv\\Scripts\\python.exe tools\\test_shift_tolerance.py
Out:  results/step4_shift_tolerance/summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from detection.assign import assign_people  # noqa: E402
from detection.engine import Engine  # noqa: E402
from detection.layout import load_calibration, normalise_homography  # noqa: E402
from detection.settings import load_settings  # noqa: E402
from scene_sim import Scene  # noqa: E402
from test_seat_accuracy import build_cases  # noqa: E402

SHIFTS = [0, 8, 16, 24, 32, 40, 56]
DIRECTIONS = {"right": (1, 0), "left": (-1, 0), "down": (0, 1), "up": (0, -1)}


def main():
    out = ROOT / "results" / "step4_shift_tolerance"
    out.mkdir(parents=True, exist_ok=True)
    st = load_settings()
    st["model"]["item_model"] = None
    engine = Engine(**st["model"])
    cal = load_calibration(ROOT / "config" / "calibration.ai_test.json")
    scene = Scene()
    w, h = scene.w, scene.h
    roi = cal.roi(w, h)
    cases = [c for c in build_cases(scene, 30, 7) if c[1] == "original"][:9]
    detections = []
    for group, variant, present, bags in cases:
        img = scene.compose(present, bags)
        truth = {s: v == "OCCUPIED" for s, v in scene.truth(present, bags).items()}
        detections.append((engine.persons(img, roi), truth))
    base = cal.seats(w, h)
    back = float(np.mean([s.scale for s in base if s.row == 4]))
    front = float(np.mean([s.scale for s in base if s.row == 1]))
    print(f"{len(cases)} pictures. Seat width: {front:.0f} px in the front row, {back:.0f} px in the back row.")

    rows = []
    for d in SHIFTS:
        for name, (dx, dy) in DIRECTIONS.items():
            if d == 0 and name != "right":
                continue
            H = np.array([[1, 0, dx * d], [0, 1, dy * d], [0, 0, 1.0]])
            seats = cal.with_view(normalise_homography(H, (w, h), (w, h))).seats(w, h)
            per_row = {r: [0, 0] for r in (1, 2, 3, 4)}
            for persons, truth in detections:
                taken = {i.seat for i in assign_people(persons, seats, st["assign"]) if i.seat}
                for s in seats:
                    per_row[s.row][0] += 1
                    per_row[s.row][1] += (s.id in taken) == truth[s.id]
            tot = sum(v[0] for v in per_row.values())
            ok = sum(v[1] for v in per_row.values())
            rows.append({"shift_px": d, "direction": "none" if d == 0 else name,
                         "shift_in_back_row_seat_widths": round(d / back, 2), "accuracy": round(ok / tot, 4),
                         "per_row": {f"row {r}": round(v[1] / v[0], 4) for r, v in per_row.items()}})
            print(f"shift {d:>2} px {rows[-1]['direction']:<5} ({d / back:.2f} back-row seat widths): "
                  f"{ok}/{tot} = {ok / tot * 100:5.1f} %   rows " +
                  " ".join(f"{v[1] / v[0] * 100:.0f}" for v in per_row.values()))
    worst = {}
    for r in rows:
        worst[r["shift_px"]] = min(worst.get(r["shift_px"], 1.0), r["accuracy"])
    summary = {"pictures": len(cases), "seat_width_front_px": round(front), "seat_width_back_px": round(back),
               "worst_accuracy_by_shift_px": worst, "rows": rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("worst accuracy by shift:", worst)


if __name__ == "__main__":
    main()
