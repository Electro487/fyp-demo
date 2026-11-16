"""Checks for the seat layout, the calibration maths and the click logic.

Run:  venv\\Scripts\\python.exe tests\\test_layout.py
"""
from __future__ import annotations

import itertools
import json
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from detection.calibrate_layout import CalibrationSession, save  # noqa: E402
from detection.layout import (calibration_from_pixels, load_calibration, load_layout, order_quad,  # noqa: E402
                              seat_geometry, warp, normalise_homography, DEFAULT_ANCHOR_RULE)

AI_IMAGE = ROOT / "images" / "aeb6d06a-8bd5-427e-ae50-4d2545d0aa70.png"
AI_CAL = ROOT / "config" / "calibration.ai_test.json"


def test_layout_file():
    lay = load_layout()
    assert len(lay.seats) == 32 and len(lay.benches) == 8
    assert lay.seat_ids[0] == "L1-1" and lay.seat_ids[-1] == "R4-4"
    assert lay.seats_of["R3"] == ["R3-1", "R3-2", "R3-3", "R3-4"]


def test_order_quad_any_click_order():
    quads = [
        [[100, 200], [500, 190], [520, 240], [90, 250]],        # normal
        [[100, 300], [600, 480], [590, 560], [80, 400]],        # steeply slanted bench
        [[986, 920], [1586, 889], [1656, 943], [1041, 974]],    # partly outside the picture
    ]
    for q in quads:
        want = np.array(q, dtype=float)
        for perm in itertools.permutations(range(4)):
            got = order_quad([q[i] for i in perm])
            assert np.allclose(got, want), (perm, got)


def test_split_is_even_for_a_flat_view():
    quad = np.array([[100, 100], [500, 100], [500, 160], [100, 160]], dtype=float)
    seats = seat_geometry(quad, 4, DEFAULT_ANCHOR_RULE)
    assert [round(s["scale"]) for s in seats] == [100, 100, 100, 100]
    assert np.allclose(seats[2]["far_center"], [350, 100])
    # anchor: behind the far edge (smaller y) and up
    assert np.allclose(seats[0]["anchor"], [150, 100 - 0.45 * 60 - 0.35 * 100])


def test_split_cells_tile_the_desk():
    quad = np.array([[103, 972], [806, 938], [834, 983], [96, 1038]], dtype=float)
    seats = seat_geometry(quad, 4, DEFAULT_ANCHOR_RULE)
    assert np.allclose(seats[0]["cell"][0], quad[0]) and np.allclose(seats[3]["cell"][1], quad[1])
    for a, b in zip(seats, seats[1:]):
        assert np.allclose(a["cell"][1], b["cell"][0]) and np.allclose(a["cell"][2], b["cell"][3])
    area = sum(cv2.contourArea(np.float32(s["cell"])) for s in seats)
    assert abs(area - cv2.contourArea(np.float32(quad))) < 1.0
    # the nearer (left) end of this desk is bigger in the picture, so its seats are wider
    assert seats[0]["scale"] > seats[3]["scale"]


def _ai_points():
    return json.loads((ROOT / "tests" / "ai_test_points.json").read_text())


def test_click_session_matches_direct_build():
    lay = load_layout()
    pts = _ai_points()
    rng = random.Random(1)
    s = CalibrationSession((1448, 1086), lay)
    assert s.bench == "L1" and not s.complete()
    # a wrong click, undone, then a bench redone
    s.click(5, 5)
    s.undo()
    assert s.points["L1"] == []
    for bench in [b["id"] for b in lay.benches]:
        assert s.bench == bench, (s.bench, bench)
        order = list(range(4))
        rng.shuffle(order)
        for i in order:
            s.click(*pts[bench][i])
    assert s.complete()
    s.goto(+2)                      # after the last bench the cursor is on R4; +2 wraps to L2
    assert s.bench == "L2"
    for i in (2, 0, 3, 1):           # clicking on a finished bench replaces it
        s.click(*pts["L2"][i])
    cal = s.calibration()
    direct = calibration_from_pixels(pts, (1448, 1086), lay)
    for b in direct.benches:
        assert np.allclose(cal.benches[b], direct.benches[b])
    assert "L2" in s.describe() or s.complete()


def test_save_and_reload():
    lay = load_layout()
    s = CalibrationSession((1448, 1086), lay)
    for bench, p in _ai_points().items():
        s.points[bench] = [tuple(x) for x in order_quad(p)]
    frame = np.zeros((1086, 1448, 3), np.uint8)
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "cal.json"
        save(s, frame, out)
        cal = load_calibration(out, lay)
        assert cal.reference_frame_path().exists()
        assert len(cal.seats(1448, 1086)) == 32
        # same picture at another resolution: positions scale with it
        a = cal.seats(1448, 1086)[5].anchor
        b = cal.seats(724, 543)[5].anchor
        assert np.allclose(a / 2, b, atol=0.01)


def test_ai_calibration_fits_the_people():
    lay = load_layout()
    cal = load_calibration(AI_CAL, lay)
    seats = {s.id: s for s in cal.seats(1448, 1086)}
    assert [w for w in cal.warnings() if "R1-4" in w], cal.warnings()
    assert sum(not s.visible for s in seats.values()) == 1
    gt = json.loads((ROOT / "tests" / "ground_truth.json").read_text())["images"][AI_IMAGE.name]
    gts = json.loads((ROOT / "tests" / "ground_truth_seats.json").read_text())["images"][AI_IMAGE.name]
    worst = 0.0
    for g in gt["persons"]:
        sh = np.array(g["shoulders"])
        d = {sid: np.linalg.norm(sh - s.anchor) / s.scale for sid, s in seats.items()}
        nearest = min(d, key=d.get)
        assert nearest == gts["person_seat"][str(g["id"])], (g["id"], nearest)
        worst = max(worst, d[nearest])
    assert worst < 0.4, worst
    x1, y1, x2, y2 = cal.roi(1448, 1086)
    assert x1 == 0 and x2 == 1448 and 250 < y1 < 430 and y2 == 1086, (x1, y1, x2, y2)
    return f"worst person-to-anchor distance {worst:.2f} seat widths, roi {(x1, y1, x2, y2)}"


def test_view_homography_moves_the_layout():
    lay = load_layout()
    cal = load_calibration(AI_CAL, lay)
    w, h = 1448, 1086
    H = np.array([[1.01, 0.02, 14.0], [-0.015, 1.0, -9.0], [1e-5, -5e-6, 1.0]])
    moved = cal.with_view(normalise_homography(H, (w, h), (w, h)))
    for a, b in zip(cal.seats(w, h), moved.seats(w, h)):
        assert np.allclose(warp(H, a.cell), b.cell, atol=0.05)
    # stored corners are untouched: a second correction replaces the first, it does not stack
    again = moved.with_view(np.eye(3))
    assert np.allclose(again.seats(w, h)[0].cell, cal.seats(w, h)[0].cell, atol=1e-3)


def test_grab_one_from_image():
    from detection.stream import grab_one

    if not AI_IMAGE.exists():
        return "skipped (images/ not present)"
    assert grab_one(str(AI_IMAGE)).shape == (1086, 1448, 3)


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            note = fn()
            print(f"PASS {name}" + (f"  ({note})" if note else ""))
        except Exception as e:  # report every failure, then exit non-zero
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
