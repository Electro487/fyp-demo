"""Step 8: the whole chain on this machine, with real processes and real sockets.

    stand-in phone (MJPEG stream of the simulated clip)
        -> detector (models, seat logic, camera check)
        -> backend (uvicorn, its own process, token required)
        -> viewer (WebSocket client)

For every true seat change in the clip it measures when the VIEWER received it,
counted from the moment the change happened in the video, and how much of that is
the hop detector -> backend -> viewer. It also checks that the viewer ends with the
true state of all 32 seats.

Run:  venv\\Scripts\\python.exe tools\\e2e_local.py                 (whole 126 s clip)
      venv\\Scripts\\python.exe tools\\e2e_local.py --seconds 40    (first part only)
Out:  results/step8_e2e/summary.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
from _net import LocalBackend, Viewer, free_port  # noqa: E402

from detection.detector import Detector  # noqa: E402
from detection.engine import Engine  # noqa: E402
from detection.layout import load_calibration  # noqa: E402
from detection.settings import load_settings  # noqa: E402
from detection.state import CODE_STATE  # noqa: E402
from detection.stream import open_source  # noqa: E402
from detection.transport import Publisher  # noqa: E402
from detection.winperf import keep_fast  # noqa: E402

SIM = ROOT / "results" / "step6_sim"
CAL = ROOT / "config" / "calibration.ai_test.json"
AI_IMAGE = ROOT / "images" / "aeb6d06a-8bd5-427e-ae50-4d2545d0aa70.png"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=None)
    args = ap.parse_args()
    out = ROOT / "results" / "step8_e2e"
    out.mkdir(parents=True, exist_ok=True)
    keep_fast()
    truth = json.loads((SIM / "truth.json").read_text(encoding="utf-8"))
    clip = args.seconds or truth["duration_s"]
    st = load_settings()
    cal = load_calibration(CAL)
    engine = Engine(**st["model"])
    warm = cv2.imread(str(AI_IMAGE))
    roi = cal.roi(warm.shape[1], warm.shape[0], tuple(st["pipeline"]["crop_pad"]))
    for _ in range(3):
        engine.persons(warm, roi)
        engine.items(warm, roi)

    phone_port = free_port()
    phone = subprocess.Popen([sys.executable, str(ROOT / "tools" / "mjpeg_sim_server.py"), "--port", str(phone_port)],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    backend = LocalBackend().start()
    try:
        phone.stdout.readline()
        viewer = Viewer(backend.ws)
        viewer.connected.wait(10)
        logs, reported = [], []
        pub = Publisher(backend.ws + "/ws/detector", backend.token, cal.layout.room["id"], log=logs.append,
                        status="starting")
        src = open_source(f"http://localhost:{phone_port}/video", log=logs.append)
        det = Detector(src, cal, st, publisher=pub, log=logs.append, engine=engine)
        det.on_changes = lambda ch, res, t_wall: reported.extend((time.time(), s, v) for s, v in ch)
        det.run(seconds=clip - 0.5, headless=True, close=False)
        det.run(seconds=6.5, headless=True, close=False)        # let the last changes come through
        info = json.loads(urllib.request.urlopen(f"http://localhost:{phone_port}/info", timeout=5).read())
        health = backend.health()
        time.sleep(0.5)
        final_viewer = dict(viewer.seats)
        det.close()
        viewer.close()
    finally:
        phone.terminate()
        backend.stop()

    t0 = info["t0"]
    # the true final state at the end of what was played
    state = dict(truth["start"])
    rows = []
    for tr in truth["transitions"]:
        if tr["t"] > clip:
            continue
        state[tr["seat"]] = tr["to"]
        hard = any(s["name"] == "hard_case_standing_at_seat" and s["from"] <= tr["t"] < s["to"] for s in truth["segments"])
        when = t0 + tr["t"]
        det_hit = next((r for r in reported if r[1] == tr["seat"] and r[2] == tr["to"] and r[0] >= when - 0.3), None)
        view_hit = next((d for d in viewer.deltas if tr["seat"] in d[1]["changes"]
                         and CODE_STATE[d[1]["changes"][tr["seat"]]] == tr["to"] and d[0] >= when - 0.3), None)
        rows.append({"t": tr["t"], "seat": tr["seat"], "to": tr["to"], "from": tr["from"], "hard_case": hard,
                     "detector_s": None if det_hit is None else round(det_hit[0] - when, 3),
                     "viewer_s": None if view_hit is None else round(view_hit[0] - when, 3),
                     "hop_ms": None if not (det_hit and view_hit) else round((view_hit[0] - det_hit[0]) * 1000, 1)})

    def kind(r):
        return "person arrives" if r["to"] == "OCCUPIED" else "person leaves" if r["from"] == "OCCUPIED" else "bag appears / removed"

    table = {}
    for r in rows:
        table.setdefault(kind(r), []).append(r["viewer_s"])
    table = {k: {"count": len(v), "missed": sum(x is None for x in v),
                 "median_s": round(statistics.median([x for x in v if x is not None]), 2) if any(x is not None for x in v) else None,
                 "max_s": max([x for x in v if x is not None], default=None)} for k, v in table.items()}
    hops = [r["hop_ms"] for r in rows if r["hop_ms"] is not None]
    # seats touched by the known hard case at the very end may still differ: report them, do not hide them
    wrong = {s: (CODE_STATE[final_viewer.get(s, 0)], state[s]) for s in state if CODE_STATE[final_viewer.get(s, 0)] != state[s]}
    summary = {
        "clip_seconds": clip, "true_changes": len(rows),
        "seen_by_viewer": sum(r["viewer_s"] is not None for r in rows),
        "event_to_viewer": table,
        "hop_detector_to_viewer_ms": {"median": round(statistics.median(hops), 1) if hops else None,
                                      "max": max(hops) if hops else None},
        "viewer_packets": {"changes": len(viewer.deltas), "snapshots": viewer.snapshots, "numbering_gaps": viewer.gaps,
                           "bytes_total_changes": sum(d[2] for d in viewer.deltas)},
        "viewer_final_state_wrong_seats": wrong,
        "backend": {"detector": health["detector"], "seq": health["seq"]},
        "detector": det.stats.summary(),
        "sender": {"packets": pub.sent, "connects": pub.connects},
        "rows": rows,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"true changes {len(rows)}, received by the viewer {summary['seen_by_viewer']}")
    for k, v in table.items():
        print(f"  {k:<24} n={v['count']} missed={v['missed']}  video -> viewer: median {v['median_s']} s, max {v['max_s']} s")
    print(f"hop detector -> backend -> viewer: median {summary['hop_detector_to_viewer_ms']['median']} ms, "
          f"max {summary['hop_detector_to_viewer_ms']['max']} ms")
    print(f"viewer: {len(viewer.deltas)} change packets, {summary['viewer_packets']['bytes_total_changes']} bytes in total, "
          f"{viewer.gaps} numbering gaps, {viewer.snapshots} snapshot")
    print(f"viewer's final state differs from the truth on: {wrong or 'no seat'}")
    print("detector:", json.dumps({k: v for k, v in det.stats.summary().items() if k in ("frames", "processed_fps", "frame_to_state_ms_median", "frame_to_state_ms_p95")}))
    for m in logs:
        if "[align]" in m or "[backend]" in m:
            print("   ", m)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
