"""A viewer in the terminal: shows the seat map and every change as it arrives.

    venv\\Scripts\\python.exe tools\\viewer_client.py                                   (backend on this machine, port 8000)
    venv\\Scripts\\python.exe tools\\viewer_client.py --url wss://YOUR-APP.up.railway.app

It is what a seat-map page will do later: connect to /ws/seats, take the snapshot,
then apply the change packets. "age" is how old a change was when it arrived here
(needs this computer's clock and the detector's clock to agree to be exact).
Stop with Ctrl+C.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _net import Viewer  # noqa: E402

from detection.transport import ws_base  # noqa: E402

MARK = {0: ".", 1: "#", 2: "B"}
NAME = {0: "VACANT", 1: "OCCUPIED", 2: "ITEM"}


def seat_map(seats: dict) -> str:
    """Rows from the back of the room (top) to the front (bottom), as seen from the camera."""
    rows = sorted({int(s[1]) for s in seats}, reverse=True)
    lines = []
    for r in rows:
        left = "".join(MARK[seats[f"L{r}-{p}"]] for p in range(1, 5) if f"L{r}-{p}" in seats)
        right = "".join(MARK[seats[f"R{r}-{p}"]] for p in range(1, 5) if f"R{r}-{p}" in seats)
        lines.append(f"   row {r}   {left}   {right}")
    return "\n".join(lines) + "\n           (camera)        # occupied   B bag   . vacant"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="ws://localhost:8000", help="backend address (ws:// or wss://)")
    ap.add_argument("--seconds", type=float, default=None, help="stop after this many seconds")
    args = ap.parse_args()
    base = ws_base(args.url)

    def show(now, p, size):
        stamp = time.strftime("%H:%M:%S", time.localtime(now))
        kind = p.get("type")
        if kind == "snapshot":
            c = {k: sum(1 for v in p["seats"].values() if v == k) for k in (0, 1, 2)}
            print(f"[{stamp}] connected: detector {p['detector']}, occupied {c[1]}, bag {c[2]}, vacant {c[0]}  ({size} bytes)")
            print(seat_map(p["seats"]))
        elif kind == "delta":
            age = now * 1000 - p["ts"]
            what = ", ".join(f"{s} -> {NAME[c]}" for s, c in p["changes"].items())
            print(f"[{stamp}] #{p['seq']}  {what}   (age {age:.0f} ms, {size} bytes)")
        elif kind == "status":
            print(f"[{stamp}] detector is now: {p['detector']}")
        sys.stdout.flush()

    v = Viewer(base, on_packet=show)
    print(f"viewer connecting to {v.url} ...")
    start = time.monotonic()
    try:
        while args.seconds is None or time.monotonic() - start < args.seconds:
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    v.close()
    if v.seats:
        print(seat_map(v.seats))


if __name__ == "__main__":
    main()
