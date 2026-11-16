"""Step 3: compare pose models, input sizes and cropping.

For every combination it reports
  * people found on the AI test image and on 10 variants of it (lighting, blur,
    low resolution, noise), split by row (row 1 = front, row 4 = back),
  * false people: on those pictures and on the 6 empty-room photos,
  * how good the shoulder points are (needed for seat assignment),
  * milliseconds per frame on this machine.

Run:  venv\\Scripts\\python.exe tools\\compare_models.py
      venv\\Scripts\\python.exe tools\\compare_models.py --models yolo11m-pose.pt --sizes 1280 --cpu
Out:  results/step3_models/summary.json and table.md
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
import numpy as np  # noqa: E402

from detection.engine import KP_LSHOULDER, KP_RSHOULDER, Engine  # noqa: E402
from detection.evaluate import in_any, load_ground_truth, score_people  # noqa: E402
from detection.layout import load_calibration  # noqa: E402
from detection.people import reference_point  # noqa: E402
from variants import make_stress_variants, make_variants  # noqa: E402

AI_NAME = "aeb6d06a-8bd5-427e-ae50-4d2545d0aa70.png"
DEFAULT_MODELS = ["yolo11n-pose.pt", "yolo11s-pose.pt", "yolo11m-pose.pt", "yolo11l-pose.pt", "yolo11x-pose.pt",
                  "yolo26n-pose.pt", "yolo26s-pose.pt", "yolo26m-pose.pt", "yolo26l-pose.pt", "yolo26x-pose.pt"]


def time_engine(engine, frame, roi, warm=3, runs=15):
    for _ in range(warm):
        engine.persons(frame, roi)
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        engine.persons(frame, roi)
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)


def evaluate(engine, roi, variants, gt_ai, empties):
    rows = {}
    found = false_ai = both_sh = 0
    sh_err = []
    missed_where = {}
    for name, img in variants.items():
        persons = engine.persons(img, roi)
        sc = score_people(persons, gt_ai)
        found += sc["found"]
        false_ai += len(sc["false"])
        for k, v in sc["per_row"].items():
            a = rows.setdefault(k, [0, 0])
            a[0] += v["gt"]
            a[1] += v["found"]
        if sc["missed"]:
            missed_where[name] = sc["missed"]
        gts = {g["id"]: g for g in gt_ai["persons"]}
        for gid, idx in sc["matches"].items():
            p = persons[idx]
            ok = p.kpts is not None and p.kpts[KP_LSHOULDER][2] >= 0.35 and p.kpts[KP_RSHOULDER][2] >= 0.35
            both_sh += ok
            g = gts[gid]
            (rx, ry), _ = reference_point(p)
            sh_err.append(np.hypot(rx - g["shoulders"][0], ry - g["shoulders"][1]) / (g["box"][2] - g["box"][0]))
    false_empty = 0
    for img, gt in empties:
        persons = engine.persons(img)   # empty photos have other viewpoints: no crop
        false_empty += sum(1 for p in persons if not in_any(p.box, gt.get("ignore", [])))
    total = len(variants) * len(gt_ai["persons"])
    return {
        "people_total": total, "people_found": found, "recall": round(found / total, 4),
        "per_row": {k: {"gt": v[0], "found": v[1]} for k, v in sorted(rows.items())},
        "false_people_ai": false_ai, "false_people_empty": false_empty,
        "both_shoulders": round(both_sh / max(1, found), 4),
        "shoulder_error_mean": round(float(np.mean(sh_err)), 4) if sh_err else None,
        "shoulder_error_max": round(float(np.max(sh_err)), 4) if sh_err else None,
        "missed": missed_where,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    ap.add_argument("--sizes", nargs="*", type=int, default=[640, 960, 1280])
    ap.add_argument("--confs", nargs="*", type=float, default=[0.25])
    ap.add_argument("--variants", choices=["standard", "stress"], default="standard")
    ap.add_argument("--crop-only", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="also time each model on the CPU")
    ap.add_argument("--name", default="step3_models")
    args = ap.parse_args()

    out = ROOT / "results" / args.name
    out.mkdir(parents=True, exist_ok=True)
    gt_all = load_ground_truth()
    gt_ai = gt_all[AI_NAME]
    img = cv2.imread(str(ROOT / "images" / AI_NAME))
    h, w = img.shape[:2]
    variants = make_variants(img) if args.variants == "standard" else make_stress_variants(img)
    empties = [(cv2.imread(str(ROOT / "images" / n)), g) for n, g in gt_all.items() if g["kind"].startswith("empty")]
    cal = load_calibration(ROOT / "config" / "calibration.ai_test.json")
    roi = cal.roi(w, h)
    print(f"variants: {len(variants)}  empty photos: {len(empties)}  crop box: {roi}")

    rows = []
    for model in args.models:
        for size in args.sizes:
            try:
                engine = Engine(person_model=model, person_imgsz=size, person_conf=args.confs[0], item_model=None)
            except Exception as e:  # e.g. weights not available
                print(f"SKIP {model}: {type(e).__name__}: {str(e)[:80]}")
                break
            for conf in args.confs:
                engine.person_conf = conf
                for crop in ((True,) if args.crop_only else (False, True)):
                    r = evaluate(engine, roi if crop else None, variants, gt_ai, empties)
                    r.update(model=model, imgsz=size, crop=crop, conf=conf,
                             ms_gpu=round(time_engine(engine, img, roi if crop else None), 1))
                    if args.cpu:
                        cpu = Engine(person_model=model, person_imgsz=size, person_conf=conf, item_model=None, device="cpu")
                        r["ms_cpu"] = round(time_engine(cpu, img, roi if crop else None, warm=1, runs=4), 1)
                    rows.append(r)
                    pr = " ".join(f"{k[-1]}:{v['found']}/{v['gt']}" for k, v in r["per_row"].items())
                    print(f"{model:<18} {size:>5} {'crop' if crop else 'full':<5} conf {conf:.2f} found {r['people_found']}/{r['people_total']} "
                          f"rows[{pr}] false {r['false_people_ai']}+{r['false_people_empty']} "
                          f"shoulders {r['both_shoulders']:.2f} err {r['shoulder_error_mean']:.3f} "
                          f"{r['ms_gpu']:.0f} ms" + (f" cpu {r['ms_cpu']:.0f} ms" if args.cpu else ""))
            del engine

    (out / "summary.json").write_text(json.dumps({"confs": args.confs, "variants": list(variants), "crop_box": roi,
                                                  "rows": rows}, indent=1), encoding="utf-8")
    lines = ["| model | size | view | conf | people found | row 1 | row 2 | row 3 | row 4 (back) | false people (test pics + empty photos) | both shoulders seen | ms/frame GPU |" + (" ms/frame CPU |" if args.cpu else ""),
             "|---|---|---|---|---|---|---|---|---|---|---|---|" + ("---|" if args.cpu else "")]
    for r in rows:
        pr = [f"{v['found']}/{v['gt']}" for v in r["per_row"].values()]
        lines.append(f"| {r['model'].replace('.pt', '')} | {r['imgsz']} | {'crop' if r['crop'] else 'full'} | {r['conf']} | "
                     f"{r['people_found']}/{r['people_total']} | " + " | ".join(pr) +
                     f" | {r['false_people_ai']} + {r['false_people_empty']} | {r['both_shoulders'] * 100:.0f}% | {r['ms_gpu']} |"
                     + (f" {r['ms_cpu']} |" if args.cpu else ""))
    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
