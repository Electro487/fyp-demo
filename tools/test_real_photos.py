"""Checks on the REAL empty-room photos (no AI picture involved).

One photo taken by hand from the camera corner ("... 5.59.20 PM (3).jpeg") has its
own calibration (config/calibration.real_photo3.json). The room is empty and one real
bag lies on the desk of seat L3-3. Three things are checked:

  1. That photo: the bag must come out as ITEM on L3-3, every other seat VACANT, and
     the two people holding the phone (bottom of the picture) must not take a seat.
  2. The other hand-held photos are treated as "the camera after it was moved":
     the re-alignment must either put the layout back so that the bag is again ITEM
     on L3-3, or say clearly that it cannot. These photos were taken from different
     spots, so they are a harder case than a phone that merely turned on its mount.
  3. Nothing else may be reported as occupied.

Run:  venv\\Scripts\\python.exe tools\\test_real_photos.py
Out:  results/step5_real_photos/summary.json  (+ img/, not committed)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from detection import draw  # noqa: E402
from detection.align import check_alignment, side_by_side  # noqa: E402
from detection.engine import Engine  # noqa: E402
from detection.layout import load_calibration  # noqa: E402
from detection.pipeline import SeatPipeline  # noqa: E402
from detection.settings import load_settings  # noqa: E402

PREFIX = "WhatsApp Image 2026-11-16 at "
REFERENCE = PREFIX + "5.59.20 PM (3).jpeg"
OTHERS = ["5.59.21 PM.jpeg", "5.59.21 PM (1).jpeg", "5.59.20 PM.jpeg", "5.59.20 PM (1).jpeg", "5.59.20 PM (2).jpeg"]
BAG_SEAT = "L3-3"


def main():
    out = ROOT / "results" / "step5_real_photos"
    (out / "img").mkdir(parents=True, exist_ok=True)
    st = load_settings()
    engine = Engine(**st["model"])
    cal = load_calibration(ROOT / "config" / "calibration.real_photo3.json")
    ref = cv2.imread(str(ROOT / "images" / REFERENCE))
    if ref is None:
        sys.exit("images/ folder not found")
    rows = []

    def run(name, img, calibration, note):
        pipe = SeatPipeline(engine, calibration, st, log=lambda *_: None)
        res = pipe.settle(img)
        not_vacant = {s: v for s, v in res.states.items() if v != "VACANT"}
        seated = [i.seat for i in res.infos if i.seat]
        ok = not_vacant == {BAG_SEAT: "ITEM"} and not seated
        vis = draw.draw_layout(img.copy(), pipe.seats, res.states)
        draw.draw_people(vis, res.persons)
        draw.draw_items(vis, res.items)
        cv2.imwrite(str(out / "img" / (Path(name).stem.replace(PREFIX, "") + ".jpg")), vis)
        row = {"photo": name.replace(PREFIX, ""), "what": note, "people_detected": len(res.persons),
               "people_given_a_seat": seated, "not_vacant": not_vacant,
               "bags": [{"seat": it.extra.get("seat"), "conf": round(it.conf, 2)} for it in res.items],
               "pass": bool(ok)}
        rows.append(row)
        return row

    r = run(REFERENCE, ref, cal, "calibrated photo")
    print(f"{'PASS' if r['pass'] else 'FAIL'}  calibrated photo: not vacant {r['not_vacant']}, "
          f"people detected {r['people_detected']}, seated {r['people_given_a_seat']}")

    for short in OTHERS:
        img = cv2.imread(str(ROOT / "images" / (PREFIX + short)))
        boxes = [p.box for p in engine.persons(img)]
        rep = check_alignment(cal, img, ref, person_boxes=boxes)
        if not rep.ok:
            rows.append({"photo": short, "what": "moved camera", "alignment": rep.to_dict(), "pass": None,
                         "result": "cannot compare: " + rep.reason})
            print(f"----  {short:<22} alignment refused: {rep.reason}")
            continue
        moved = cal.with_view(rep.H_norm)
        cv2.imwrite(str(out / "img" / ("align_" + Path(short).stem + ".jpg")), side_by_side(img, cal, moved))
        r = run(PREFIX + short, img, moved, "moved camera, layout re-aligned")
        r["alignment"] = rep.to_dict()
        print(f"{'PASS' if r['pass'] else 'FAIL'}  {short:<22} aligned with {rep.inliers} matching details, "
              f"moved {rep.shift_px_mean:.0f} px on average: not vacant {r['not_vacant']}, seated {r['people_given_a_seat']}")

    summary = {"reference": REFERENCE, "expected": {BAG_SEAT: "ITEM"}, "rows": rows,
               "passed": sum(1 for r in rows if r["pass"]), "failed": sum(1 for r in rows if r["pass"] is False),
               "refused": sum(1 for r in rows if r["pass"] is None)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"\npassed {summary['passed']}, failed {summary['failed']}, alignment refused {summary['refused']}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
