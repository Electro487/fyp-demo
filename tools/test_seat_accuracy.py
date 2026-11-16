"""Seat accuracy on still pictures: is every one of the 32 seats given the right state?

Three sets, all built from the AI class photo (see tools/scene_sim.py):
  full    the full class, as-is and in 10 lighting / blur / resolution variants
  partial 30 random classes, 40-95 % full, bags present or not, each in one of the variants
  empty   nobody there (with and without the bags)

Each picture is judged on its own (no smoothing over time), so this is the raw
per-frame accuracy. Reported per row (row 1 = front, row 4 = back) and per bench.

Run:  venv\\Scripts\\python.exe tools\\test_seat_accuracy.py                 (people + bags)
      venv\\Scripts\\python.exe tools\\test_seat_accuracy.py --no-items      (people only)
Out:  results/<name>/summary.json  (+ img/ examples, not committed)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402

from detection import draw  # noqa: E402
from detection.engine import Engine  # noqa: E402
from detection.layout import load_calibration  # noqa: E402
from detection.pipeline import SeatPipeline  # noqa: E402
from detection.settings import load_settings  # noqa: E402
from scene_sim import Scene  # noqa: E402
from variants import make_variants  # noqa: E402

STATES = ("VACANT", "OCCUPIED", "ITEM")


def build_cases(scene: Scene, n_partial: int, seed: int):
    rng = random.Random(seed)
    names = list(make_variants(scene.base).keys())
    cases = [("full", v, None, None) for v in names]
    for k in range(n_partial):
        n = rng.randint(int(0.4 * len(scene.person_ids)), int(0.95 * len(scene.person_ids)))
        present = frozenset(rng.sample(scene.person_ids, n))
        bags = frozenset(b for b in scene.bag_ids if rng.random() < 0.5)
        cases.append(("partial", names[k % len(names)], present, bags))
    cases.append(("empty", "original", frozenset(), frozenset(scene.bag_ids)))
    cases.append(("empty", "original", frozenset(), frozenset()))
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-items", action="store_true", help="people only: a bag seat counts as VACANT")
    ap.add_argument("--name", default=None)
    ap.add_argument("--partial", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--item-model", default=None)
    ap.add_argument("--item-conf", type=float, default=None)
    ap.add_argument("--person-model", default=None)
    args = ap.parse_args()
    name = args.name or ("step4_seat_accuracy" if args.no_items else "step5_seat_accuracy_items")
    out = ROOT / "results" / name
    (out / "img").mkdir(parents=True, exist_ok=True)

    st = load_settings()
    if args.no_items:
        st["model"]["item_model"] = None
    if args.item_model:
        st["model"]["item_model"] = args.item_model
    if args.item_conf is not None:
        st["model"]["item_conf"] = args.item_conf
    if args.person_model:
        st["model"]["person_model"] = args.person_model
    engine = Engine(**st["model"])
    cal = load_calibration(ROOT / "config" / "calibration.ai_test.json")
    pipe = SeatPipeline(engine, cal, st, log=lambda *_: None)
    scene = Scene()
    seats = cal.layout.seats

    per = {}     # (set, kind, key) -> [n, correct]
    confusion = {}
    errors, rows, saved = [], [], 0
    for idx, (group, variant, present, bags) in enumerate(build_cases(scene, args.partial, args.seed)):
        img = make_variants(scene.compose(present, bags))[variant]
        truth = scene.truth(present, bags)
        if args.no_items:
            truth = {s: ("VACANT" if v == "ITEM" else v) for s, v in truth.items()}
        res = pipe.settle(img)
        wrong = []
        for s in seats:
            want, got = truth[s["id"]], res.states[s["id"]]
            ok = want == got
            for key in ((group, "row", f"row {s['row']}"), (group, "bench", s["bench"]), (group, "all", "all"),
                        ("overall", "row", f"row {s['row']}"), ("overall", "all", "all")):
                a = per.setdefault(key, [0, 0])
                a[0] += 1
                a[1] += ok
            confusion[(want, got)] = confusion.get((want, got), 0) + 1
            if not ok:
                wrong.append({"seat": s["id"], "truth": want, "predicted": got})
        n_people = len(scene.person_ids) if present is None else len(present)
        rows.append({"case": idx, "set": group, "variant": variant, "people": n_people,
                     "bags": sorted(scene.bag_ids if bags is None else bags), "wrong": wrong})
        if wrong:
            errors.append(rows[-1])
        if wrong or (group == "partial" and saved < 3):
            saved += group == "partial" and not wrong
            vis = draw.draw_layout(img.copy(), pipe.seats, res.states)
            draw.draw_people(vis, res.persons)
            draw.draw_items(vis, res.items)
            for w_ in wrong:
                seat = next(x for x in pipe.seats if x.id == w_["seat"])
                cv2.circle(vis, tuple(int(v) for v in seat.anchor), 26, (0, 0, 255), 3)
            cv2.imwrite(str(out / "img" / f"case{idx:02d}_{group}{'_ERR' if wrong else ''}.jpg"), vis)
        print(f"case {idx:02d} {group:<8} {variant:<24} people {n_people:>2} bags {len(rows[-1]['bags'])}  "
              f"wrong {len(wrong)}" + (f"  {wrong}" if wrong else ""))

    def table(group, kind):
        return {k[2]: {"seats": v[0], "correct": v[1], "accuracy": round(v[1] / v[0], 4)}
                for k, v in sorted(per.items()) if k[0] == group and k[1] == kind}

    summary = {
        "name": name, "items": not args.no_items, "config": st["model"],
        "pictures": len(rows), "seat_decisions": per[("overall", "all", "all")][0],
        "overall": table("overall", "all")["all"],
        "per_row": table("overall", "row"),
        "by_set": {g: {"all": table(g, "all")["all"], "per_row": table(g, "row"), "per_bench": table(g, "bench")}
                   for g in ("full", "partial", "empty")},
        "confusion": {f"{a}->{b}": n for (a, b), n in sorted(confusion.items())},
        "errors": errors,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("\nOVERALL", summary["overall"])
    for r, v in summary["per_row"].items():
        print(f"  {r}: {v['correct']}/{v['seats']} = {v['accuracy'] * 100:.1f} %")
    for g, v in summary["by_set"].items():
        print(f"  set {g:<8}: {v['all']['correct']}/{v['all']['seats']}")
    print("  confusion (truth->predicted):", summary["confusion"])
    print(f"saved {out}")


if __name__ == "__main__":
    main()
