"""Which person sits in which seat.

Every seat has an anchor: the place in the picture where the shoulders of someone
sitting there appear. A person is matched to the seat whose anchor is closest to
their shoulder point, with three rules:

* one person per seat, one seat per person (Hungarian matching, so two people
  leaning towards the same seat still end up on two seats),
* the distance must be below a gate (in seat widths), so people in the aisle match nothing,
* the person must look seated AT THAT SEAT: not much bigger than the seat (someone
  standing nearer the camera lines up with seats further back), and their box must
  not reach far below that seat's desk (a person standing in the open does).

Keypoints are NOT used to tell sitting from standing: the pose model also draws
confident hips and legs for people whose lower body is hidden behind a desk
(measured in step 3), so that cue is not reliable. Time does the rest: someone
standing still next to an empty seat for seconds can still be taken for sitting on
the seat behind them; see detection/state.py and PROGRESS.md (limits).

All distances are in seat widths of the seat in question, so the same numbers work
for the big front rows and the small back rows.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from detection.engine import Person
from detection.hungarian import linear_sum_assignment
from detection.layout import SeatGeom
from detection.people import reference_point, shoulder_width

DEFAULTS = {
    "gate": 0.6,              # max distance shoulders -> anchor, in seat widths
    "max_size_ratio": 1.25,   # shoulder width / seat width above this = too near the camera for this seat
    "max_below_desk": 1.6,    # box bottom this far (seat widths) below the desk's near edge = standing in front
    "max_speed": 0.35,        # body widths per second above this = walking / moving, not sitting still
    "min_kp_conf": 0.35,
}
_BIG = 1e6


@dataclass
class PersonInfo:
    ref: tuple            # shoulder point (x, y) px
    kind: str             # how it was obtained: shoulders / one_shoulder / head / box
    seat: str | None = None
    dist: float | None = None     # distance to the seat anchor, seat widths
    reject: str | None = None     # why this person is not counted as seated
    speed: float = 0.0            # body widths per second
    track: int | None = None
    moving: bool = False
    size: float | None = None     # shoulder width / seat width (diagnostic, for tuning max_size_ratio)
    below: float | None = None    # box bottom below the seat's near desk edge, seat widths (for max_below_desk)


def looks_standing(p: Person, seat: SeatGeom, cfg: dict) -> bool:
    """True if the person's box reaches far below this seat's desk (standing in front of it).

    Seated people measured on the test image end 0.1-0.3 seat widths ABOVE the near
    desk edge (hands on the desk). The limit is generous because real desks are open
    underneath and visible legs may pull the box down.
    """
    near_y = float(seat.cell[2:, 1].mean())
    return bool(p.box[3] - near_y > cfg["max_below_desk"] * seat.scale)


def assign_people(persons: list[Person], seats: list[SeatGeom], cfg: dict | None = None,
                  speeds: list | None = None, tracks: list | None = None) -> list[PersonInfo]:
    cfg = {**DEFAULTS, **(cfg or {})}
    infos = []
    for i, p in enumerate(persons):
        ref, kind = reference_point(p, cfg["min_kp_conf"])
        info = PersonInfo(ref=(float(ref[0]), float(ref[1])), kind=kind)
        if speeds is not None:
            info.speed = float(speeds[i])
            info.moving = info.speed > cfg["max_speed"]
        if tracks is not None:
            info.track = tracks[i]
        infos.append(info)
    usable = [s for s in seats if s.visible]
    if not persons or not usable:
        for info in infos:
            info.reject = "no_seat_near"
        return infos

    anchors = np.array([s.anchor for s in usable], dtype=float)
    scales = np.array([s.scale for s in usable], dtype=float)
    refs = np.array([i.ref for i in infos], dtype=float)
    dist = np.linalg.norm(refs[:, None, :] - anchors[None, :, :], axis=2) / scales[None, :]
    cost = np.where(dist <= cfg["gate"], dist, _BIG)
    why = [None] * len(persons)
    for i, p in enumerate(persons):
        near = np.nonzero(dist[i] <= cfg["gate"])[0]
        if len(near) == 0:
            continue
        sw = shoulder_width(p, cfg["min_kp_conf"])
        for j in near:
            if sw is not None and sw / scales[j] > cfg["max_size_ratio"]:
                cost[i, j], why[i] = _BIG, "too_big"
            elif looks_standing(p, usable[j], cfg):
                cost[i, j], why[i] = _BIG, "standing"
    rows, cols = linear_sum_assignment(cost)
    for r, c in zip(rows, cols):
        if cost[r, c] < _BIG / 2:
            infos[r].seat = usable[c].id
            infos[r].dist = round(float(dist[r, c]), 3)
            sw = shoulder_width(persons[r], cfg["min_kp_conf"])
            infos[r].size = None if sw is None else round(float(sw / scales[c]), 3)
            near_y = float(usable[c].cell[2:, 1].mean())
            infos[r].below = round(float((persons[r].box[3] - near_y) / scales[c]), 3)
    for i, info in enumerate(infos):
        if info.seat is None:
            info.reject = why[i] or ("no_free_seat" if (dist[i] <= cfg["gate"]).any() else "no_seat_near")
    return infos


def blocked_seats(persons: list[Person], infos: list[PersonInfo], seats: list[SeatGeom]) -> set:
    """Seats whose view is covered by somebody in front, so 'nobody seen' proves nothing.

    A seat is blocked if its anchor lies inside the box of a person who is not sitting
    on it and who is nearer to the camera (lower in the picture) or was rejected as
    standing / too big.
    """
    taken = {i.seat for i in infos if i.seat}
    out = set()
    for s in seats:
        if s.id in taken:
            continue
        ax, ay = s.anchor
        for p, info in zip(persons, infos):
            x1, y1, x2, y2 = p.box
            pad = 0.12 * (x2 - x1)
            if not (x1 + pad <= ax <= x2 - pad and y1 <= ay <= y2):
                continue
            in_front = info.ref[1] > ay + 0.25 * s.scale
            if in_front or info.reject in ("standing", "too_big"):
                out.add(s.id)
                break
    return out


def _covered(inner, outer) -> float:
    """Fraction of box `inner` that lies inside box `outer`."""
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1) / area


def assign_items(items, seats: list[SeatGeom], persons=None, infos=None, tolerance: float = 0.25,
                 covered_limit: float = 0.6, min_desk_overlap: float = 0.12) -> dict:
    """Map each detected bag to a seat. Returns {seat_id: best confidence}.

    1. Desk first: the seat whose desk-top cell the bag's box overlaps most, if that
       overlap is a real share of the bag or of the cell. A bag standing on a desk is
       the common, clearly visible case, and in a steep camera view the area above a
       desk also belongs to the "shoulder zone" of the row in front, so the desk has
       to win.
    2. Otherwise (bag on a chair, or sitting just behind the desk edge): the bag's
       resting point (a quarter of the way up its box) must be inside the seat's bag
       zone, or within `tolerance` seat widths of it.

    A "bag" that lies mostly inside the box of a person who is NOT sitting on that
    seat is ignored: it is most likely part of that person (dark sleeve, hood, a
    backpack being worn or carried past). A bag in front of the person sitting on the
    same seat is kept, so that the seat turns ITEM without a gap when they leave it behind.
    """
    import cv2

    out = {}
    for it in items:
        x1, y1, x2, y2 = [float(v) for v in it.box]
        box_poly = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
        box_area = max(1e-6, (x2 - x1) * (y2 - y1))
        best, best_score, how = None, 0.0, None
        for s in seats:
            cell = np.float32(s.cell)
            inter, _ = cv2.intersectConvexConvex(box_poly, cell)
            score = inter / max(1e-6, min(box_area, cv2.contourArea(cell)))
            if score >= min_desk_overlap and score > best_score:
                best, best_score, how = s, score, "desk"
        if best is None:
            pt = ((x1 + x2) / 2.0, y2 - 0.25 * (y2 - y1))
            best_d = None
            for s in seats:
                d = float(cv2.pointPolygonTest(np.float32(s.zone), pt, True)) / s.scale  # > 0 inside
                if d >= -tolerance and (best_d is None or d > best_d):
                    best, best_d, how = s, d, "zone"
        if best is None:
            continue
        if persons is not None and infos is not None:
            if any(info.seat != best.id and _covered(it.box, p.box) >= covered_limit
                   for p, info in zip(persons, infos)):
                it.extra["ignored"] = "part of a person"
                continue
        it.extra["seat"] = best.id
        it.extra["by"] = how
        out[best.id] = max(out.get(best.id, 0.0), float(it.conf))
    return out
