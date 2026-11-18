"""Step 8: what a remote viewer sees when the detector is restarted.

The detector watches the AI class photo (a still served as a 10 fps camera) and sends
to a backend on this machine. It is stopped and started again, as after a crash or a
laptop reboot, while a viewer stays connected the whole time.

Every seat starts VACANT inside a new detector and needs 2 s (person) or 5 s (bag)
of watching before it shows what is there. If the new detector sent its states at
once, the viewer would see every occupied seat go empty for a few seconds. The
detector therefore waits until its states have settled (status "starting").

Run 1 starts the detector the first time. Run 2 restarts it as it works now.
Run 3 restarts it the old way (states sent from the first frame), for comparison.

Run:  venv\\Scripts\\python.exe tools\\test_detector_restart.py
Out:  results/step8_restart/summary.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
from _net import LocalBackend, Viewer  # noqa: E402

from detection.detector import Detector  # noqa: E402
from detection.engine import Engine  # noqa: E402
from detection.layout import load_calibration  # noqa: E402
from detection.settings import load_settings  # noqa: E402
from detection.state import STATE_CODE  # noqa: E402
from detection.stream import open_source  # noqa: E402
from detection.transport import Publisher  # noqa: E402
from detection.winperf import keep_fast  # noqa: E402

CAL = ROOT / "config" / "calibration.ai_test.json"
IMAGE = ROOT / "images" / "aeb6d06a-8bd5-427e-ae50-4d2545d0aa70.png"
TRUTH = ROOT / "tests" / "ground_truth_seats.json"
RUN_S = 10.0


def viewer_timeline(packets, t_from, t_to, start_state):
    """Replay the viewer's packets between two times: wrong seat-seconds, changes, statuses."""
    state = dict(start_state)
    wrong_seat_s, t_prev = 0.0, t_from
    deltas, statuses = [], []
    worst = sum(state[s] != TRUE[s] for s in TRUE)
    for t, p in packets:
        if t < t_from or t > t_to:
            continue
        wrong_now = sum(state[s] != TRUE[s] for s in TRUE)
        wrong_seat_s += wrong_now * (t - t_prev)
        t_prev = t
        if p["type"] == "delta":
            state.update(p["changes"])
            deltas.append({"t": round(t - t_from, 2), "seats": len(p["changes"]),
                           "to_vacant": sum(1 for c in p["changes"].values() if c == 0)})
            worst = max(worst, sum(state[s] != TRUE[s] for s in TRUE))
        elif p["type"] == "status":
            statuses.append({"t": round(t - t_from, 2), "detector": p["detector"]})
    wrong_seat_s += sum(state[s] != TRUE[s] for s in TRUE) * (t_to - t_prev)
    return {"change_packets": deltas, "status_changes": statuses, "wrong_seat_seconds": round(wrong_seat_s, 1),
            "most_seats_wrong_at_once": worst, "wrong_at_end": [s for s in TRUE if state[s] != TRUE[s]]}, state


def run_detector(engine, cal, st, backend, settle_s=None, seconds=RUN_S):
    logs = []
    pub = Publisher(backend.ws + "/ws/detector", backend.token, cal.layout.room["id"], log=logs.append,
                    status="starting")
    src = open_source(str(IMAGE), log=logs.append)
    det = Detector(src, cal, st, publisher=pub, log=logs.append, engine=engine, settle_s=settle_s)
    det.run(seconds=seconds, headless=True, close=True)          # close() also closes the sender
    return det, logs


def main():
    global TRUE
    out = ROOT / "results" / "step8_restart"
    out.mkdir(parents=True, exist_ok=True)
    keep_fast()
    TRUE = {s: STATE_CODE[v] for s, v in json.loads(TRUTH.read_text(encoding="utf-8"))["images"][IMAGE.name]["seats"].items()}
    st = load_settings()
    cal = load_calibration(CAL)
    engine = Engine(**st["model"])
    warm = cv2.imread(str(IMAGE))
    roi = cal.roi(warm.shape[1], warm.shape[0], tuple(st["pipeline"]["crop_pad"]))
    for _ in range(3):
        engine.persons(warm, roi)
        engine.items(warm, roi)

    packets = []
    summary = {"picture": IMAGE.name, "truth": {"OCCUPIED": sum(v == 1 for v in TRUE.values()),
                                                "ITEM": sum(v == 2 for v in TRUE.values()),
                                                "VACANT": sum(v == 0 for v in TRUE.values())},
               "note": ("Run 1 starts from a fresh backend that has no data yet (all seats 0, 'updated' null), "
                        "so its wrong seat-seconds are the wait for the first states, not wrong live states. "
                        "Runs 2 and 3 start with the right states on the viewer."),
               "runs": {}}
    with LocalBackend() as backend:
        viewer = Viewer(backend.ws, on_packet=lambda now, p, size: packets.append((now, p)))
        assert viewer.connected.wait(10), "viewer could not connect"
        state = {s: 0 for s in TRUE}
        for name, settle in (("1_first_start", None), ("2_restart_now", None), ("3_restart_old_way", 0.0)):
            t0 = time.time()
            det, logs = run_detector(engine, cal, st, backend, settle_s=settle)
            time.sleep(0.5)                                      # the "offline" packet after the stop
            t1 = time.time()
            res, state = viewer_timeline(packets, t0, t1, state)
            res["settle_s"] = det.settle_s
            res["detector_frames"] = det.stats.frames
            res["detector_log"] = [m for m in logs if "status" in m or "[backend]" in m]
            summary["runs"][name] = res
            time.sleep(1.0)                                      # the detector is "down" for a moment
        summary["viewer_numbering_gaps"] = viewer.gaps
        viewer.close()

    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"truth: {summary['truth']}")
    for name, r in summary["runs"].items():
        packets_txt = ", ".join("{t} s: {seats} seats ({to_vacant} to VACANT)".format(**d) for d in r["change_packets"])
        status_txt = " -> ".join("{detector} at {t} s".format(**s) for s in r["status_changes"])
        print(f"{name}: settle {r['settle_s']} s")
        print(f"    change packets on the viewer: {packets_txt or 'none'}")
        print(f"    status: {status_txt}")
        print(f"    wrong seat-seconds on the viewer: {r['wrong_seat_seconds']}, most seats wrong at once: "
              f"{r['most_seats_wrong_at_once']}, wrong at the end: {r['wrong_at_end'] or 'none'}")
    print(f"viewer numbering gaps: {summary['viewer_numbering_gaps']}")
    print(f"saved {out / 'summary.json'}")


if __name__ == "__main__":
    main()
