"""Drawing helpers for annotated output frames (debug window and test images)."""
from __future__ import annotations

import cv2
import numpy as np

from detection.engine import KP_LSHOULDER, KP_RSHOULDER, Item, Person
from detection.people import reference_point

# BGR colours
C_PERSON = (0, 220, 255)
C_ITEM = (255, 0, 255)
C_MISS = (0, 0, 255)
C_STATE = {"VACANT": (90, 200, 60), "OCCUPIED": (40, 40, 230), "ITEM": (0, 165, 255)}


def _text(img, text, org, color, scale=0.5):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_people(img, persons: list[Person], labels: dict | None = None):
    for i, p in enumerate(persons):
        x1, y1, x2, y2 = [int(v) for v in p.box]
        cv2.rectangle(img, (x1, y1), (x2, y2), C_PERSON, 1)
        if p.kpts is not None:
            for k in (KP_LSHOULDER, KP_RSHOULDER):
                x, y, c = p.kpts[k]
                if c >= 0.35:
                    cv2.circle(img, (int(x), int(y)), 3, C_PERSON, -1)
        (rx, ry), _ = reference_point(p)
        cv2.drawMarker(img, (int(rx), int(ry)), (255, 255, 255), cv2.MARKER_CROSS, 10, 2)
        label = (labels or {}).get(i, f"{p.conf:.2f}")
        _text(img, label, (x1, max(12, y1 - 4)), C_PERSON, 0.45)
    return img


def draw_items(img, items: list[Item]):
    for it in items:
        x1, y1, x2, y2 = [int(v) for v in it.box]
        cv2.rectangle(img, (x1, y1), (x2, y2), C_ITEM, 2)
        _text(img, f"{it.name} {it.conf:.2f}", (x1, max(12, y1 - 4)), C_ITEM, 0.45)
    return img


def draw_missed(img, gt: dict, people_score: dict | None, bag_score: dict | None):
    if people_score:
        missed = set(people_score["missed"])
        for g in gt.get("persons", []):
            if g["id"] in missed:
                x, y = [int(v) for v in g["shoulders"]]
                cv2.circle(img, (x, y), 18, C_MISS, 3)
                _text(img, "MISSED", (x - 28, y - 22), C_MISS, 0.5)
    if bag_score:
        missed = set(bag_score["missed"])
        for g in gt.get("bags", []):
            if g["id"] in missed:
                x1, y1, x2, y2 = [int(v) for v in g["box"]]
                cv2.rectangle(img, (x1, y1), (x2, y2), C_MISS, 2)
                _text(img, "BAG MISSED", (x1, y1 - 6), C_MISS, 0.5)
    return img


def draw_layout(img, seats: list, states: dict | None = None, show_ids: bool = True, alpha: float = 0.28):
    """Draw seat cells, anchors and (optionally) the state colour of each seat.

    seats: list of calibrated seats (objects with .id, .cell (4x2 px), .anchor (x, y)).
    states: {seat_id: "VACANT" | "OCCUPIED" | "ITEM"} or None for a neutral overlay.
    """
    overlay = img.copy()
    for s in seats:
        color = C_STATE.get((states or {}).get(s.id, ""), (200, 200, 200))
        cv2.fillPoly(overlay, [np.int32(s.cell)], color)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    for s in seats:
        color = C_STATE.get((states or {}).get(s.id, ""), (200, 200, 200))
        cv2.polylines(img, [np.int32(s.cell)], True, color, 1, cv2.LINE_AA)
        ax, ay = int(s.anchor[0]), int(s.anchor[1])
        cv2.circle(img, (ax, ay), 5, color, -1)
        cv2.circle(img, (ax, ay), 5, (0, 0, 0), 1)
        if show_ids:
            cx, cy = np.mean(s.cell, axis=0)
            _text(img, s.id, (int(cx) - 16, int(cy) + 4), (255, 255, 255), 0.4)
    return img


def hud(img, lines: list[str]):
    h = 22 * len(lines) + 12
    w = 12 + max(len(t) for t in lines) * 10
    box = img[6:6 + h, 6:6 + w]
    if box.size:
        img[6:6 + h, 6:6 + w] = (box * 0.3).astype(np.uint8)
    for i, t in enumerate(lines):
        _text(img, t, (14, 28 + 22 * i), (255, 255, 255), 0.55)
    return img
