"""A stand-in detector: sends made-up seat changes to the backend. No camera needed.

For building and testing a seat-map page, or checking a freshly deployed backend.

    venv\\Scripts\\python.exe tools\\fake_detector.py                                  (backend on this machine, port 8000)
    venv\\Scripts\\python.exe tools\\fake_detector.py --url wss://YOUR-APP.up.railway.app --rate 2

It uses the same sender and the same token as the real detector (DETECTOR_TOKEN in the
environment or in the .env file). Stop with Ctrl+C.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from detection.layout import load_layout  # noqa: E402
from detection.transport import Publisher, detector_url, read_token  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="ws://localhost:8000", help="backend address (ws:// or wss://)")
    ap.add_argument("--token", default=None)
    ap.add_argument("--rate", type=float, default=1.0, help="changes per second")
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    layout = load_layout()
    rng = random.Random(args.seed)
    state = {s: rng.choice([0, 0, 1, 1, 1, 2]) for s in layout.seat_ids}
    pub = Publisher(detector_url(args.url), args.token or read_token(), layout.room["id"])
    pub.set_snapshot(state, int(time.time() * 1000))
    if not pub.wait_connected(10):
        print("not connected yet; it keeps trying. Last error:", pub.last_error)
    start = time.monotonic()
    try:
        while args.seconds is None or time.monotonic() - start < args.seconds:
            time.sleep(rng.expovariate(args.rate) if args.rate > 0 else 1.0)
            seat = rng.choice(layout.seat_ids)
            new = rng.choice([c for c in (0, 1, 1, 2) if c != state[seat]])
            state[seat] = new
            pub.send_changes({seat: new}, int(time.time() * 1000))
            print(f"{time.strftime('%H:%M:%S')} {seat} -> {('VACANT', 'OCCUPIED', 'ITEM')[new]}", flush=True)
    except KeyboardInterrupt:
        pass
    pub.close()


if __name__ == "__main__":
    main()
