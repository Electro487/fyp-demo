"""Step 6: a scripted, simulated classroom clip with known truth for every frame.

Built from the AI class photo with tools/scene_sim.py (people and bags cut out and
put back at will). It is NOT real video: people pop in and out of seats instead of
walking to them, and removed people leave a blurry patch. It exists to test the
timing logic before a real clip is available.

What happens in the clip (seconds):
    0        13 people seated, a bag on L3-4
    5-11     5 people arrive one by one
    16, 18   2 people leave
    22-31    somebody walks down the aisle, front to back
    34-46    somebody stands still in the aisle beside row 2
    38       a bag is put on the desk of R2-1 while its owner sits there
    48       the owner of R2-1 leaves, the bag stays          -> ITEM
    52-72    the light fades to dark and comes back; 2 arrive and 1 leaves in the dark
    76       the camera gets bumped (turns a little) and stays there
    82, 84   1 arrives, 1 leaves
    88       a bag appears on R4-4                             -> ITEM
    90       the bag on L3-4 is taken away                     -> VACANT
    96       the owner of R2-1 comes back
    100-107  somebody walks up the aisle, back to front
    112-124  KNOWN HARD CASE: somebody stands at the empty seat L2-3 without sitting

Run:  venv\\Scripts\\python.exe tools\\make_sim_sequence.py
Out:  results/step6_sim/sim.mp4 and truth.json   (the mp4 is not committed)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from detection.layout import load_calibration  # noqa: E402
from scene_sim import Scene, paste, standing_person_sprite  # noqa: E402
from test_alignment import camera_move  # noqa: E402
from variants import gamma  # noqa: E402

FPS = 10
DURATION = 126.0
OUT = ROOT / "results" / "step6_sim"

START_PEOPLE = {0, 2, 3, 6, 8, 11, 13, 14, 15, 18, 20, 22, 24}
# (time, action, who)
PEOPLE_EVENTS = [
    (5.0, "enter", 1), (7.0, "enter", 19), (9.0, "enter", 9), (11.0, "enter", 4), (11.0, "enter", 16),
    (16.0, "leave", 13), (18.0, "leave", 0),
    (48.0, "leave", 15),
    (58.0, "enter", 21), (60.0, "enter", 5), (62.0, "leave", 8),
    (82.0, "enter", 12), (84.0, "leave", 22),
    (96.0, "enter", 15),
]
BAG_EVENTS = [(0.0, "on", "A"), (88.0, "on", "B"), (90.0, "off", "A")]
EXTRA_BAG = {"seat": "R2-1", "from": 38.0, "to": DURATION, "sprite": "A"}    # a copy of bag A on another desk
WALKERS = [
    {"from": 22.0, "to": 31.0, "direction": "to_back", "kind": "walker"},
    {"from": 34.0, "to": 46.0, "kind": "stander", "row": 2},
    {"from": 100.0, "to": 107.0, "direction": "to_front", "kind": "walker"},
]
HARD_CASE = {"from": 112.0, "to": 124.0, "seat": "L2-3"}       # standing at an empty seat, not sitting
LIGHT = [(0.0, 1.0), (52.0, 1.0), (56.0, 2.4), (68.0, 2.4), (72.0, 1.0), (DURATION, 1.0)]
CAMERA_BUMP = {"at": 76.0, "move": {"pan": 1.2, "roll": 0.8, "dx": 8, "dy": -5}}


class Sim:
    def __init__(self):
        self.scene = Scene()
        self.cal = load_calibration(ROOT / "config" / "calibration.ai_test.json")
        self.w, self.h = self.scene.w, self.scene.h
        self.seats = {s.id: s for s in self.cal.seats(self.w, self.h)}
        self._base_cache = {}
        self._sprite_cache = {}
        self.H_bump = camera_move(self.w, self.h, **CAMERA_BUMP["move"])
        # the aisle: feet positions and local seat width, from the front of the picture to the back
        pts = []
        for row in (1, 2, 3, 4):
            a, b = self.seats[f"L{row}-4"], self.seats[f"R{row}-1"]
            centre = (a.cell[1:3].mean(axis=0) + b.cell[[0, 3]].mean(axis=0)) / 2
            pts.append((centre[0], centre[1], (a.scale + b.scale) / 2))
        first, last = pts[0], pts[-1]
        self.aisle = [(first[0] + 45, self.h + 20.0, first[2] * 1.08)] + pts + [(last[0] - 18, last[1] - 32, last[2] * 0.95)]

    # ------------------------------------------------------------------ who / what is there
    def present(self, t):
        p = set(START_PEOPLE)
        for te, action, who in PEOPLE_EVENTS:
            if te <= t:
                (p.add if action == "enter" else p.discard)(who)
        return frozenset(p)

    def bags(self, t):
        b = set()
        for te, action, bag in BAG_EVENTS:
            if te <= t:
                (b.add if action == "on" else b.discard)(bag)
        return frozenset(b)

    def truth(self, t):
        tr = self.scene.truth(self.present(t), self.bags(t))
        if EXTRA_BAG["from"] <= t < EXTRA_BAG["to"] and tr[EXTRA_BAG["seat"]] == "VACANT":
            tr[EXTRA_BAG["seat"]] = "ITEM"
        return tr

    def transitions(self):
        """[(t, seat, old, new)] for every true change of a seat."""
        out, prev = [], self.truth(0.0)
        for i in range(1, int(DURATION * FPS)):
            t = i / FPS
            cur = self.truth(t)
            out += [(t, s, prev[s], cur[s]) for s in cur if cur[s] != prev[s]]
            prev = cur
        return out

    # ------------------------------------------------------------------ drawing
    def _aisle_at(self, f: float):
        """f = 0 (front edge of the picture) .. 1 (behind the last row) -> (x, y, seat width)."""
        seg = np.array(self.aisle)
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(seg[:, :2], axis=0), axis=1))]
        pos = f * d[-1]
        return tuple(np.interp(pos, d, seg[:, k]) for k in range(3))

    def _sprite(self, height, index=0):
        key = (int(round(height / 8) * 8), index)
        if key not in self._sprite_cache:
            self._sprite_cache[key] = standing_person_sprite(key[0], index)
        return self._sprite_cache[key]

    def _paste_standing(self, img, x, y, scale, index=0, cut_at_y=None):
        sprite, mask = self._sprite(2.9 * scale, index)
        top = y - sprite.shape[0]
        if cut_at_y is not None:                       # lower body hidden behind a desk
            keep = max(1, int(cut_at_y - top))
            sprite, mask = sprite[:keep], mask[:keep]
        paste(img, sprite, mask, x - sprite.shape[1] / 2, top)

    def frame(self, t):
        key = (self.present(t), self.bags(t))
        if key not in self._base_cache:
            self._base_cache[key] = self.scene.compose(*key)
        img = self._base_cache[key].copy()
        if EXTRA_BAG["from"] <= t < EXTRA_BAG["to"]:
            sprite, mask = self.scene.bag_sprite(EXTRA_BAG["sprite"])
            cell = self.seats[EXTRA_BAG["seat"]].cell
            cx, cy = cell.mean(axis=0)
            paste(img, sprite, mask, cx - sprite.shape[1] / 2, cy - sprite.shape[0] + 6)
        for w in WALKERS:
            if not (w["from"] <= t < w["to"]):
                continue
            if w["kind"] == "walker":
                f = (t - w["from"]) / (w["to"] - w["from"])
                x, y, sc = self._aisle_at(f if w["direction"] == "to_back" else 1.0 - f)
            else:
                x, y, sc = self.aisle[w["row"]]
                y += 0.35 * sc
            self._paste_standing(img, x, y, sc, index=0)
        if HARD_CASE["from"] <= t < HARD_CASE["to"]:
            s = self.seats[HARD_CASE["seat"]]
            far_y = float(s.cell[:2, 1].mean())
            # feet on the floor just behind the desk; the desk hides everything below its far edge
            self._paste_standing(img, s.far_center[0], far_y + 1.25 * s.scale, s.scale, index=0, cut_at_y=far_y)
        g = float(np.interp(t, [p[0] for p in LIGHT], [p[1] for p in LIGHT]))
        if abs(g - 1.0) > 1e-3:
            img = gamma(img, g)
        if t >= CAMERA_BUMP["at"]:
            img = cv2.warpPerspective(img, self.H_bump, (self.w, self.h))
        return img

    def segments(self):
        seg = [{"name": w["kind"], "from": w["from"], "to": w["to"]} for w in WALKERS]
        seg.append({"name": "hard_case_standing_at_seat", "from": HARD_CASE["from"], "to": HARD_CASE["to"],
                    "seat": HARD_CASE["seat"]})
        seg.append({"name": "dark", "from": 56.0, "to": 68.0})
        seg.append({"name": "after_camera_bump", "from": CAMERA_BUMP["at"], "to": DURATION})
        return seg


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sim = Sim()
    n = int(DURATION * FPS)
    writer = cv2.VideoWriter(str(OUT / "sim.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (sim.w, sim.h))
    for i in range(n):
        writer.write(sim.frame(i / FPS))
        if i % 200 == 0:
            print(f"frame {i}/{n}")
    writer.release()
    truth = {
        "fps": FPS, "frames": n, "duration_s": DURATION,
        "about": "Simulated clip made by tools/make_sim_sequence.py from the AI class photo.",
        "start": sim.truth(0.0),
        "transitions": [{"t": t, "seat": s, "from": a, "to": b} for t, s, a, b in sim.transitions()],
        "segments": sim.segments(),
        "camera_bump": CAMERA_BUMP,
    }
    (OUT / "truth.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")
    for t in (30.0, 40.0, 60.0, 118.0):
        cv2.imwrite(str(OUT / f"preview_{int(t):03d}s.jpg"), sim.frame(t))
    print(f"saved {OUT / 'sim.mp4'} ({n} frames at {FPS} fps), {len(truth['transitions'])} true seat changes")


if __name__ == "__main__":
    main()
