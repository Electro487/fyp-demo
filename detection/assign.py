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


def assign_items(items, seats: list[SeatGeom], tolerance: float = 0.25) -> dict:
    """Map each detected bag to a seat. Returns {seat_id: best confidence}.

    The bag's resting point (a quarter of the way up from the bottom of its box) must
    be inside the seat's bag zone, or within `tolerance` seat widths of it.
    """
    import cv2

    out = {}
    for it in items:
        x1, y1, x2, y2 = it.box
        pt = (float((x1 + x2) / 2.0), float(y2 - 0.25 * (y2 - y1)))
        best, best_d = None, None
        for s in seats:
            d = cv2.pointPolygonTest(np.float32(s.zone), pt, True)  # > 0 inside
            d = float(d) / s.scale
            if d >= -tolerance and (best_d is None or d > best_d):
                best, best_d = s, d
        if best is not None:
            it.extra["seat"] = best.id
            out[best.id] = max(out.get(best.id, 0.0), float(it.conf))
    return out
