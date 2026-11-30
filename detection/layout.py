"""Seat layout and camera calibration.

Two files, on purpose:

* config/layout.json       - the LOGICAL room: which seats exist (ids, bench, row).
                             Shared by the detector, the backend and any frontend.
* config/calibration.json  - the CAMERA view: where each bench is in the picture.
                             Only the detector needs it. It changes when the phone moves.

Calibration stores, for every bench, the four corners of its desk top (normalised
0..1 image coordinates). Everything else is derived from those four points:

* the desk is split into 4 seat cells with a perspective-correct split,
* each seat gets an ANCHOR: the place in the picture where the shoulders of a person
  sitting there appear (behind the far desk edge, and a bit up),
* each seat gets an ITEM ZONE: where a bag left on that seat or its desk would appear.

Naming: the FAR edge of a desk is the one next to the students (upper in the picture),
the NEAR edge is the one towards the camera. Corners are stored far-left, far-right,
near-right, near-left. Seat position 1 is at the image-left end of the bench.
"""
from __future__ import annotations

import copy
import datetime
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAYOUT_PATH = ROOT / "config" / "layout.json"
CALIBRATION_PATH = ROOT / "config" / "calibration.json"

STATES = ("VACANT", "OCCUPIED", "ITEM")  # packet codes 0, 1, 2

# How far the shoulders of a seated person are from the far desk edge:
#   back: behind the far edge, in units of the desk depth (along the desk plane)
#   up:   above that point, in units of the seat width (straight up in the picture)
# Fitted on the test image (see PROGRESS.md, step 2). Per-seat anchors learned from
# real footage override this rule (calibration["anchors"]).
DEFAULT_ANCHOR_RULE = {"back": 0.45, "up": 0.35}


# --------------------------------------------------------------------------- logical layout
class Layout:
    def __init__(self, data: dict):
        self.data = data
        self.room = data["room"]
        self.seats: list[dict] = data["seats"]
        self.benches: list[dict] = data["benches"]
        self.seat_ids = [s["id"] for s in self.seats]
        self.by_id = {s["id"]: s for s in self.seats}
        self.seats_of = {b["id"]: [s["id"] for s in self.seats if s["bench"] == b["id"]] for b in self.benches}
        if len(set(self.seat_ids)) != len(self.seat_ids):
            raise ValueError("layout has duplicate seat ids")


def load_layout(path=None) -> Layout:
    with open(path or LAYOUT_PATH, "r", encoding="utf-8") as f:
        return Layout(json.load(f))


def layout_files() -> list[Path]:
    """Every room layout the project knows: config/layout.json (the default) and config/layout_*.json."""
    return [LAYOUT_PATH] + sorted(p for p in LAYOUT_PATH.parent.glob("layout_*.json") if p != LAYOUT_PATH)


def find_layout(which=None) -> Layout:
    """A layout by room id ("classroom-3seat"), short name ("3seat"), or file path. None = the default."""
    if which is None or str(which) == "":
        return load_layout()
    p = Path(str(which))
    if p.suffix == ".json" and (p.exists() or (ROOT / p).exists()):
        return load_layout(p if p.exists() else ROOT / p)
    known = []
    for f in layout_files():
        lay = load_layout(f)
        short = f.stem[len("layout_"):] if f.stem.startswith("layout_") else "default"
        known.append(f"{lay.room['id']} ({f.name})")
        if str(which) in (lay.room["id"], short, f.name, f.stem):
            return lay
    raise ValueError(f"no room layout {which!r}; known: {', '.join(known)}")


def make_layout(room_id="classroom-1", room_name="Class Room", columns=("L", "R"), rows=4, per_bench=4) -> dict:
    """Build the logical layout dict (used once to create config/layout.json)."""
    benches, seats = [], []
    for col in columns:
        for row in range(1, rows + 1):
            bench = f"{col}{row}"
            benches.append({"id": bench, "column": col, "row": row})
            for pos in range(1, per_bench + 1):
                seats.append({"id": f"{bench}-{pos}", "bench": bench, "column": col, "row": row, "pos": pos})
    return {
        "version": 1,
        "room": {"id": room_id, "name": room_name},
        "about": [
            "Seen from the camera at the front of the room, looking at the students.",
            f"Columns: L = left in the picture, R = right. Rows: 1 = front (nearest the camera), {rows} = back.",
            f"pos: 1..{per_bench} from picture-left to picture-right along the bench.",
            "The order of 'seats' is fixed: a seat's index in this list never changes.",
        ],
        "states": {"0": "VACANT", "1": "OCCUPIED", "2": "ITEM"},
        "columns": list(columns),
        "rows": rows,
        "seats_per_bench": per_bench,
        "benches": benches,
        "seats": seats,
    }


# --------------------------------------------------------------------------- geometry
def order_quad(points) -> np.ndarray:
    """Sort 4 desk corners (any order) into far-left, far-right, near-right, near-left."""
    pts = np.asarray(points, dtype=float).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    ring = pts[np.argsort(ang)]  # cyclic order
    edge_len = [np.linalg.norm(ring[(i + 1) % 4] - ring[i]) for i in range(4)]
    # the two long edges are opposite each other: edges (0, 2) or (1, 3)
    first = 0 if edge_len[0] + edge_len[2] >= edge_len[1] + edge_len[3] else 1
    e_a = (ring[first], ring[(first + 1) % 4])
    e_b = (ring[(first + 2) % 4], ring[(first + 3) % 4])
    far, near = (e_a, e_b) if (e_a[0][1] + e_a[1][1]) <= (e_b[0][1] + e_b[1][1]) else (e_b, e_a)
    fl, fr = sorted(far, key=lambda p: p[0])
    nl, nr = sorted(near, key=lambda p: p[0])
    return np.array([fl, fr, nr, nl], dtype=float)


_UNIT = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)


def desk_homography(quad_px: np.ndarray) -> np.ndarray:
    """Map desk coordinates (u along the bench 0..1, v from far 0 to near 1) to pixels."""
    return cv2.getPerspectiveTransform(_UNIT, np.asarray(quad_px, dtype=np.float32))


def warp(H: np.ndarray, pts) -> np.ndarray:
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    hom = np.hstack([pts, np.ones((len(pts), 1))]) @ np.asarray(H, dtype=float).T
    return hom[:, :2] / hom[:, 2:3]


@dataclass
class SeatGeom:
    id: str
    bench: str
    column: str
    row: int
    pos: int
    cell: np.ndarray        # (4, 2) px: this seat's part of the desk top
    far_center: np.ndarray  # (2,) px: middle of the seat's far desk edge
    anchor: np.ndarray      # (2,) px: where a seated person's shoulders appear
    scale: float            # seat width in px (local size unit for all thresholds)
    zone: np.ndarray        # (N, 2) px: where a bag left on this seat appears
    visible: bool           # False if the anchor is outside or at the edge of the frame
    learned: bool = False   # anchor came from real observations, not from the rule


def seat_geometry(quad_px, n_seats, rule, up=(0.0, -1.0)):
    """Split one desk quad into seats. Returns a list of dicts (cell, far_center, anchor, scale, zone)."""
    H = desk_homography(quad_px)
    up = np.asarray(up, dtype=float)
    out = []
    for k in range(n_seats):
        u0, u1, um = k / n_seats, (k + 1) / n_seats, (k + 0.5) / n_seats
        cell = warp(H, [[u0, 0], [u1, 0], [u1, 1], [u0, 1]])
        far_c = warp(H, [[um, 0]])[0]
        scale = float(np.linalg.norm(cell[1] - cell[0]))
        behind = warp(H, [[um, -rule["back"]], [u0, -rule["back"]], [u1, -rule["back"]]])
        anchor = behind[0] + up * rule["up"] * scale
        # Bag zone: the desk cell, extended back and up to the shoulder line.
        top = behind[1:] + up * rule["up"] * scale
        zone = np.array([top[0], top[1], cell[1], cell[2], cell[3], cell[0]])
        out.append({"cell": cell, "far_center": far_c, "anchor": anchor, "scale": scale, "zone": zone})
    return out


# --------------------------------------------------------------------------- calibration
class Calibration:
    """Bench positions in the picture (normalised), plus everything derived from them."""

    def __init__(self, data: dict, layout: Layout | None = None, path: str | Path | None = None):
        self.data = data
        # The calibration names the room it was made for, so a 3-seat room's calibration
        # brings the 3-seat layout with it.
        self.layout = layout or find_layout(data.get("layout"))
        if self.layout.room["id"] != data.get("layout", self.layout.room["id"]):
            raise ValueError(f"calibration is for room {data.get('layout')!r}, not {self.layout.room['id']!r}")
        self.path = Path(path) if path else None
        self.frame_size = tuple(data["frame_size"])
        self.rule = {**DEFAULT_ANCHOR_RULE, **data.get("anchor_rule", {})}
        self.benches = {b: np.asarray(q, dtype=float).reshape(4, 2) for b, q in data["benches"].items()}
        self.anchor_overrides = {s: np.asarray(a, dtype=float) for s, a in data.get("anchors", {}).items()}
        self.edge_margin = float(data.get("edge_margin", 0.01))
        # Homography from the reference frame to the current camera view (normalised
        # coordinates). Identity until the camera is found to have moved (see align.py).
        self.view = np.asarray(data.get("view_homography") or np.eye(3), dtype=float).reshape(3, 3)
        missing = [b["id"] for b in self.layout.benches if b["id"] not in self.benches]
        if missing:
            raise ValueError(f"calibration has no desk corners for benches: {missing}")
        self._cache: dict = {}

    # ---- derived geometry -------------------------------------------------
    def seats(self, w: int, h: int) -> list[SeatGeom]:
        key = (int(w), int(h))
        if key in self._cache:
            return self._cache[key]
        size = np.array([w, h], dtype=float)
        view = self.view_px(w, h)
        geoms = {}
        for bench in self.layout.benches:
            ids = self.layout.seats_of[bench["id"]]
            quad = warp(view, self.benches[bench["id"]] * size)
            for sid, g in zip(ids, seat_geometry(quad, len(ids), self.rule)):
                meta = self.layout.by_id[sid]
                learned = sid in self.anchor_overrides
                if learned:
                    shift = warp(view, self.anchor_overrides[sid][None] * size)[0] - g["anchor"]
                    g["anchor"] = g["anchor"] + shift
                    g["zone"][:2] = g["zone"][:2] + shift
                ax, ay = g["anchor"]
                m = self.edge_margin * w
                visible = (m <= ax <= w - m) and (m <= ay <= h - m)
                geoms[sid] = SeatGeom(sid, meta["bench"], meta["column"], meta["row"], meta["pos"],
                                      g["cell"], g["far_center"], g["anchor"], g["scale"], g["zone"],
                                      bool(visible), learned)
        out = [geoms[s] for s in self.layout.seat_ids]
        self._cache[key] = out
        return out

    def roi(self, w: int, h: int, pad=(0.7, 1.3, 0.7, 0.35)):
        """Box around all seats: (x1, y1, x2, y2) px. pad = left, top, right, bottom in seat widths."""
        seats = self.seats(w, h)
        xs1, ys1, xs2, ys2 = [], [], [], []
        for s in seats:
            pts = np.vstack([s.zone, s.anchor[None]])
            xs1.append(pts[:, 0].min() - pad[0] * s.scale)
            ys1.append(pts[:, 1].min() - pad[1] * s.scale)
            xs2.append(pts[:, 0].max() + pad[2] * s.scale)
            ys2.append(pts[:, 1].max() + pad[3] * s.scale)
        return (int(max(0, min(xs1))), int(max(0, min(ys1))), int(min(w, max(xs2))), int(min(h, max(ys2))))

    def aspect_matches(self, w: int, h: int, tol: float = 0.02) -> bool:
        cw, ch = self.frame_size
        return abs((w / h) / (cw / ch) - 1.0) <= tol

    def warnings(self, w: int | None = None, h: int | None = None) -> list[str]:
        w, h = (w, h) if w else self.frame_size
        out = []
        if not self.aspect_matches(w, h):
            out.append(f"frame is {w}x{h} but the calibration was made on {self.frame_size[0]}x{self.frame_size[1]} "
                       "(different shape): recalibrate")
        hidden = [s.id for s in self.seats(w, h) if not s.visible]
        if hidden:
            out.append("seats at or beyond the edge of the picture (the camera cannot judge them): " + ", ".join(hidden))
        return out

    # ---- camera movement -------------------------------------------------
    def view_px(self, w: int, h: int) -> np.ndarray:
        """The reference-to-current homography in pixel coordinates of a w x h frame."""
        S = np.diag([float(w), float(h), 1.0])
        return S @ self.view @ np.linalg.inv(S)

    def with_view(self, H_norm) -> "Calibration":
        """Copy of this calibration seen through homography H_norm.

        H_norm maps reference-frame points to current-view points, both in normalised
        (0..1) coordinates: see normalise_homography(). The desk corners stay stored in
        reference-frame coordinates, so repeated re-alignments never accumulate error.
        """
        Hn = np.asarray(H_norm, dtype=float).reshape(3, 3)
        Hn = Hn / Hn[2, 2]
        data = copy.deepcopy(self.data)
        data["view_homography"] = Hn.round(8).tolist()
        return Calibration(data, self.layout, self.path)

    # ---- editing ----------------------------------------------------------
    def with_anchors(self, anchors_px: dict, w: int, h: int) -> "Calibration":
        """Set per-seat anchors given in CURRENT-view pixels (stored in reference coordinates)."""
        size = np.array([w, h], dtype=float)
        back = np.linalg.inv(self.view_px(w, h))
        data = copy.deepcopy(self.data)
        merged = dict(data.get("anchors", {}))
        merged.update({s: (warp(back, np.asarray(a, dtype=float)[None])[0] / size).round(5).tolist()
                       for s, a in anchors_px.items()})
        data["anchors"] = merged
        return Calibration(data, self.layout, self.path)

    def save(self, path=None):
        p = Path(path or self.path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=1)
        self.path = p
        return p

    def reference_frame_path(self) -> Path | None:
        ref = self.data.get("reference_frame")
        if not ref or self.path is None:
            return None
        return (self.path.parent / ref).resolve()


def normalise_homography(H_px, src_size, dst_size) -> np.ndarray:
    """Turn a pixel homography (src image px -> dst image px) into normalised coordinates."""
    S_src = np.diag([float(src_size[0]), float(src_size[1]), 1.0])
    S_dst = np.diag([float(dst_size[0]), float(dst_size[1]), 1.0])
    Hn = np.linalg.inv(S_dst) @ np.asarray(H_px, dtype=float) @ S_src
    return Hn / Hn[2, 2]


def calibration_from_pixels(bench_points_px: dict, frame_size, layout: Layout | None = None,
                            reference_frame: str | None = None, note: str = "") -> Calibration:
    """Build a calibration from clicked corners. bench_points_px: {bench_id: 4 points, any order}."""
    w, h = frame_size
    size = np.array([w, h], dtype=float)
    data = {
        "version": 1,
        "layout": (layout or load_layout()).room["id"],
        "frame_size": [int(w), int(h)],
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "note": note,
        "reference_frame": reference_frame,
        "benches": {b: (order_quad(p) / size).round(5).tolist() for b, p in bench_points_px.items()},
        "anchors": {},
    }
    return Calibration(data, layout)


def load_calibration(path=None, layout: Layout | None = None) -> Calibration:
    p = Path(path) if path else CALIBRATION_PATH
    if not p.is_absolute() and not p.exists():
        p = ROOT / p
    with open(p, "r", encoding="utf-8") as f:
        return Calibration(json.load(f), layout, p)
