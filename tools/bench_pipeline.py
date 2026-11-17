"""Step 7: speed of the detector, measured on this machine.

Part A, no stream: milliseconds per stage on one test frame (people model, seat
logic, bag model) and the frame rate that allows.

Part B, live: a stand-in phone (tools/mjpeg_sim_server.py, its own process) sends the
simulated clip as a 30 fps MJPEG stream; the real detector loop reads it. Measured:
  * frames received per second, frames processed per second,
  * frame-to-state delay: from a frame arriving to the seat states being updated,
  * for every true seat change in the clip: how long after the moment it happened in
    the video the detector reported it (this includes the deliberate waiting time of
    the seat logic, 2 s to sit down and 4-5.5 s to leave).

Run:  venv\\Scripts\\python.exe tools\\bench_pipeline.py                (both parts, about 5 minutes)
      venv\\Scripts\\python.exe tools\\bench_pipeline.py --skip-live    (part A only)
Out:  results/step7_bench/summary.json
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

import cv2  # noqa: E402

from detection.detector import Detector  # noqa: E402
from detection.engine import Engine  # noqa: E402
from detection.layout import load_calibration  # noqa: E402
from detection.pipeline import SeatPipeline  # noqa: E402
from detection.settings import load_settings  # noqa: E402
from detection.stream import open_source  # noqa: E402

from detection.winperf import keep_fast  # noqa: E402

AI_IMAGE = ROOT / "images" / "aeb6d06a-8bd5-427e-ae50-4d2545d0aa70.png"
CAL = ROOT / "config" / "calibration.ai_test.json"
SIM = ROOT / "results" / "step6_sim"


def machine_probe() -> int:
    """How fast is this machine for us right now? Milliseconds for a fixed piece of work.

    About 90 ms on this laptop when it is free. If another heavy program (a game, a
    video export) is running it can be several times more, and every timing in this
    benchmark is then worse than what the detector normally does.
    """
    best = None
    for _ in range(3):
        t0 = time.perf_counter()
        x = 0
        for i in range(2_000_000):
            x += i * i % 7
        took = (time.perf_counter() - t0) * 1000
        best = took if best is None else min(best, took)
    return round(best)


def stage_timing(st, n=120, device=None):
    engine = Engine(device=device, **st["model"])
    pipe = SeatPipeline(engine, load_calibration(CAL), st, log=lambda *_: None)
    frame = cv2.imread(str(AI_IMAGE))
    for i in range(5):
        pipe.process(frame, i * 0.1)
    rows = [pipe.process(frame, 1.0 + i * 0.1).ms for i in range(n)]
    with_items = [r for r in rows if r["items"] > 0]
    without = [r for r in rows if r["items"] == 0]
    med = lambda xs: round(statistics.median(xs), 1) if xs else None
    total = med([r["total"] for r in without])
    return {"machine_probe_ms": machine_probe(), "device": str(engine.device), "person_model": engine.person_model,
            "bag_model": engine.item_model, "frames": n,
            "people_ms": med([r["persons"] for r in rows]), "seat_logic_ms": med([r["logic"] for r in rows]),
            "bag_ms_when_it_runs": med([r["items"] for r in with_items]),
            "total_ms_normal_frame": total, "total_ms_frame_with_bag_check": med([r["total"] for r in with_items]),
            "max_fps": round(1000.0 / total, 1) if total else None}


def live_run(st, max_fps, port, send_fps, seconds=None):
    truth = json.loads((SIM / "truth.json").read_text(encoding="utf-8"))
    probe_before = machine_probe()
    # Load and warm the models BEFORE the clip starts playing, so start-up time is not
    # counted as detection delay.
    cal = load_calibration(CAL)
    engine = Engine(**st["model"])
    warm = cv2.imread(str(AI_IMAGE))
    roi = cal.roi(warm.shape[1], warm.shape[0], tuple(st["pipeline"]["crop_pad"]))
    for _ in range(3):
        engine.persons(warm, roi)
        engine.items(warm, roi)
    server = subprocess.Popen([sys.executable, str(ROOT / "tools" / "mjpeg_sim_server.py"), "--port", str(port),
                               "--fps", str(send_fps)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        server.stdout.readline()                     # "serving ..." line: the server is up
        url = f"http://localhost:{port}"
        logs, changes = [], []
        src = open_source(url + "/video", log=logs.append)
        det = Detector(src, cal, st, publisher=None, log=logs.append, max_fps=max_fps, engine=engine)
        det.on_changes = lambda ch, res, t_wall: changes.extend((time.time(), t_wall, s, v) for s, v in ch)
        clip = seconds or truth["duration_s"]
        t_begin = time.monotonic()
        det.run(seconds=clip - 0.5, headless=True, close=False)      # stop just before the clip ends
        received = {"frames": src.current.frames, "seconds": time.monotonic() - t_begin, "gap": src.longest_gap}
        det.run(seconds=6.0, headless=True)                          # let the last changes come through
        info = json.loads(urllib.request.urlopen(url + "/info", timeout=5).read())
    finally:
        server.terminate()
    t0 = info["t0"]
    delays = []
    for tr in truth["transitions"]:
        if seconds and tr["t"] > seconds:
            continue
        seg = [s["name"] for s in truth["segments"] if s["from"] <= tr["t"] < s["to"]]
        if "hard_case_standing_at_seat" in seg:
            continue
        hit = next((c for c in changes if c[2] == tr["seat"] and c[3] == tr["to"] and c[0] >= t0 + tr["t"] - 0.3), None)
        delays.append({"t": tr["t"], "seat": tr["seat"], "to": tr["to"], "from": tr["from"],
                       "delay_s": None if hit is None else round(hit[0] - (t0 + tr["t"]), 2)})
    group = {}
    for d in delays:
        key = "person arrives" if d["to"] == "OCCUPIED" else "person leaves" if d["from"] == "OCCUPIED" else "bag appears / removed"
        group.setdefault(key, []).append(d["delay_s"])
    table = {k: {"count": len(v), "missed": sum(x is None for x in v),
                 "median_s": round(statistics.median([x for x in v if x is not None]), 2) if any(x is not None for x in v) else None,
                 "max_s": max([x for x in v if x is not None], default=None)} for k, v in group.items()}
    wrong = [c for c in changes if (c[2], c[3]) not in {(tr["seat"], tr["to"]) for tr in truth["transitions"]}
             and not (c[3] == "OCCUPIED" and truth["start"][c[2]] == "OCCUPIED")
             and not (c[3] == "ITEM" and truth["start"][c[2]] == "ITEM")]
    out = {"machine_probe_ms": [probe_before, machine_probe()], "max_fps_setting": max_fps, "stream_sent_fps": send_fps,
           "stream_received_fps": round(received["frames"] / max(1e-6, received["seconds"]), 1),
           "stream_longest_gap_ms": round(received["gap"] * 1000),
           **det.stats.summary(), "changes_reported": len(changes), "true_changes": len(delays),
           "true_changes_missed": sum(d["delay_s"] is None for d in delays), "event_delay": table,
           "unexpected_changes": [(round(c[0] - t0, 1), c[2], c[3]) for c in wrong],
           "camera_check": [m for m in logs if "[align]" in m]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-live", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="also time the stages on the CPU")
    ap.add_argument("--seconds", type=float, default=None, help="live part: only the first N seconds of the clip")
    ap.add_argument("--port", type=int, default=8090)
    args = ap.parse_args()
    out = ROOT / "results" / "step7_bench"
    out.mkdir(parents=True, exist_ok=True)
    st = load_settings()
    keep_fast(print)
    idle = machine_probe()
    print(f"machine probe: {idle} ms (about 90 ms when this laptop is free; much more means it is busy "
          "and the numbers below are worse than normal)")
    summary = {"machine_probe_ms_at_start": idle, "stages_gpu": stage_timing(st)}
    print("stages:", json.dumps(summary["stages_gpu"]))
    if args.cpu:
        summary["stages_cpu"] = stage_timing(st, n=12, device="cpu")
        print("stages on CPU:", json.dumps(summary["stages_cpu"]))
    if not args.skip_live:
        if not (SIM / "sim.mp4").exists():
            sys.exit("results/step6_sim/sim.mp4 is missing: run tools\\make_sim_sequence.py first")
        summary["live"] = []
        for k, max_fps in enumerate((0, 10)):
            r = live_run(st, max_fps, args.port + k, 30, args.seconds)
            summary["live"].append(r)
            print(f"live, max_fps={max_fps}:", json.dumps({k2: v for k2, v in r.items() if k2 != 'camera_check'}))
            for m in r["camera_check"]:
                print("   ", m)
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
