"""Scoring against hand-checked ground truth (tests/ground_truth*.json)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from detection.engine import ROOT, Item, Person, box_iou
from detection.hungarian import linear_sum_assignment
from detection.people import reference_point

GT_PATH = ROOT / "tests" / "ground_truth.json"
GT_SEATS_PATH = ROOT / "tests" / "ground_truth_seats.json"

STATE_NAMES = ("VACANT", "OCCUPIED", "ITEM")


def load_ground_truth(path=GT_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)["images"]


def in_any(box, regions) -> bool:
    cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    return any(r[0] <= cx <= r[2] and r[1] <= cy <= r[3] for r in regions)


def row_of(bench: str) -> str:
    """'L4' -> 'row 4' (row 1 = front, row 4 = back)."""
    return f"row {bench[1:]}"


def score_people(persons: list[Person], gt: dict, gate: float = 0.5) -> dict:
    """One-to-one match of detections to ground-truth people by shoulder position."""
    gts = gt.get("persons", [])
    ignore = gt.get("ignore", [])
    matches = {}
    if gts and persons:
        refs = np.array([reference_point(p)[0] for p in persons], dtype=float)
        cost = np.full((len(gts), len(persons)), 1e6)
        for i, g in enumerate(gts):
            width = g["box"][2] - g["box"][0]
            d = np.hypot(refs[:, 0] - g["shoulders"][0], refs[:, 1] - g["shoulders"][1]) / width
            cost[i] = np.where(d <= gate, d, 1e6)
        rows, cols = linear_sum_assignment(cost)
        matches = {gts[r]["id"]: int(c) for r, c in zip(rows, cols) if cost[r, c] < 1e5}
    used = set(matches.values())
    false = [i for i, p in enumerate(persons) if i not in used and not in_any(p.box, ignore)]
    missed = [g["id"] for g in gts if g["id"] not in matches]
    per_row = {}
    for g in gts:
        key = row_of(g["bench"])
        tot, hit = per_row.get(key, (0, 0))
        per_row[key] = (tot + 1, hit + (g["id"] in matches))
    return {
        "gt": len(gts), "found": len(matches), "missed": missed, "false": false,
        "recall": round(len(matches) / len(gts), 4) if gts else None,
        "per_row": {k: {"gt": v[0], "found": v[1]} for k, v in sorted(per_row.items())},
        "matches": matches,
    }


def score_bags(items: list[Item], gt: dict, iou_thr: float = 0.3) -> dict:
    gts = gt.get("bags", [])
    used, found = set(), []
    for g in gts:
        best, best_iou = None, iou_thr
        for i, it in enumerate(items):
            if i in used:
                continue
            v = box_iou(it.box, g["box"])
            if v >= best_iou:
                best, best_iou = i, v
        if best is not None:
            used.add(best)
            found.append(g["id"])
    return {
        "gt": len(gts), "found": len(found),
        "missed": [g["id"] for g in gts if g["id"] not in found],
        "false": [i for i in range(len(items)) if i not in used],
    }


def score_seats(pred: dict, truth: dict, layout_seats: list[dict]) -> dict:
    """Compare predicted seat states with ground truth.

    pred / truth: {seat_id: "VACANT" | "OCCUPIED" | "ITEM"}.
    Returns overall accuracy, per-row and per-bench numbers and the list of errors.
    """
    per_row, per_bench, errors = {}, {}, []
    correct = 0
    for s in layout_seats:
        sid = s["id"]
        want, got = truth[sid], pred.get(sid, "VACANT")
        ok = want == got
        correct += ok
        for table, key in ((per_row, f"row {s['row']}"), (per_bench, s["bench"])):
            tot, hit = table.get(key, (0, 0))
            table[key] = (tot + 1, hit + ok)
        if not ok:
            errors.append({"seat": sid, "truth": want, "predicted": got})
    n = len(layout_seats)
    fmt = lambda t: {k: {"seats": v[0], "correct": v[1], "accuracy": round(v[1] / v[0], 4)} for k, v in sorted(t.items())}
    return {"seats": n, "correct": correct, "accuracy": round(correct / n, 4),
            "per_row": fmt(per_row), "per_bench": fmt(per_bench), "errors": errors}
