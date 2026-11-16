"""Step 5: which detector finds the bags, and at which confidence?

Bags to find: the 2 bags in the AI class photo in 11 variants (22 small bags, on
desks between people) and the 1 real bag in each of the 6 empty-room photos.
A bag counts as found if a backpack / handbag / suitcase box overlaps it (IoU 0.3).
Every model is run once at a very low threshold; the table then shows what each
confidence threshold would have found and how many false bags it would have added.

Run:  venv\\Scripts\\python.exe tools\\compare_bag_models.py
Out:  results/step5_bag_models/summary.json and table.md
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402

from detection.engine import Engine, box_iou  # noqa: E402
from detection.evaluate import load_ground_truth  # noqa: E402
from detection.layout import load_calibration  # noqa: E402
from variants import make_variants  # noqa: E402

AI_NAME = "aeb6d06a-8bd5-427e-ae50-4d2545d0aa70.png"
MODELS = ["yolo11s.pt", "yolo11m.pt", "yolo11l.pt", "yolo11x.pt", "yolo26s.pt", "yolo26m.pt", "yolo26l.pt", "yolo26x.pt"]
THRESHOLDS = [0.10, 0.15, 0.25, 0.35, 0.50]


def match(items, gt_bags):
    """Return ({bag id: best confidence or 0}, [confidence of every unmatched box])."""
    best = {g["id"]: 0.0 for g in gt_bags}
    false = []
    for it in items:
        hit = None
        for g in gt_bags:
            if box_iou(it.box, g["box"]) >= 0.3:
                hit = g["id"]
        if hit is None:
            false.append(round(float(it.conf), 3))
        else:
            best[hit] = max(best[hit], float(it.conf))
    return best, false


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--sizes", nargs="*", type=int, default=[1280])
    args = ap.parse_args()
    out = ROOT / "results" / "step5_bag_models"
    out.mkdir(parents=True, exist_ok=True)
    gt_all = load_ground_truth()
    img = cv2.imread(str(ROOT / "images" / AI_NAME))
    h, w = img.shape[:2]
    roi = load_calibration(ROOT / "config" / "calibration.ai_test.json").roi(w, h)
    variants = make_variants(img)
    real = [(n, cv2.imread(str(ROOT / "images" / n)), g) for n, g in gt_all.items() if g["kind"].startswith("empty")]

    rows = []
    for model in args.models:
        for size in args.sizes:
            try:
                eng = Engine(person_model="yolo26n-pose.pt", item_model=model, item_imgsz=size, item_conf=0.05)
            except Exception as e:
                print(f"SKIP {model}: {type(e).__name__}: {str(e)[:80]}")
                break
            ai_conf, ai_false, real_conf, real_false = [], [], [], []
            detail = {}
            for name, im in variants.items():
                best, false = match(eng.items(im, roi), gt_all[AI_NAME]["bags"])
                ai_conf += list(best.values())
                ai_false += false
                detail[name] = {k: round(v, 2) for k, v in best.items()}
            for name, im, g in real:
                best, false = match(eng.items(im), g["bags"])
                real_conf += list(best.values())
                real_false += false
                detail[name[-22:]] = {k: round(v, 2) for k, v in best.items()}
            for _ in range(3):
                eng.items(img, roi)
            ts = []
            for _ in range(12):
                t0 = time.perf_counter()
                eng.items(img, roi)
                ts.append((time.perf_counter() - t0) * 1000)
            row = {"model": model, "imgsz": size, "ms_gpu": round(statistics.median(ts), 1), "detail": detail, "by_threshold": {}}
            for thr in THRESHOLDS:
                row["by_threshold"][str(thr)] = {
                    "ai_found": sum(c >= thr for c in ai_conf), "ai_total": len(ai_conf),
                    "real_found": sum(c >= thr for c in real_conf), "real_total": len(real_conf),
                    "false_ai": sum(c >= thr for c in ai_false), "false_real": sum(c >= thr for c in real_false)}
            rows.append(row)
            print(f"{model:<12} {size}  {row['ms_gpu']:5.1f} ms  " + "  ".join(
                f"@{t}: {v['ai_found']}/{v['ai_total']}+{v['real_found']}/{v['real_total']} false {v['false_ai']}+{v['false_real']}"
                for t, v in row["by_threshold"].items()))
            del eng

    (out / "summary.json").write_text(json.dumps({"thresholds": THRESHOLDS, "rows": rows}, indent=1), encoding="utf-8")
    lines = ["| model | size | ms/frame | " + " | ".join(f"conf {t}: AI bags, real bags, false" for t in THRESHOLDS) + " |",
             "|---|---|---|" + "---|" * len(THRESHOLDS)]
    for r in rows:
        cells = [f"{v['ai_found']}/{v['ai_total']}, {v['real_found']}/{v['real_total']}, {v['false_ai'] + v['false_real']}"
                 for v in r["by_threshold"].values()]
        lines.append(f"| {r['model'].replace('.pt', '')} | {r['imgsz']} | {r['ms_gpu']} | " + " | ".join(cells) + " |")
    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
