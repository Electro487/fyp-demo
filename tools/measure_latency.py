"""Step 8: how long does a seat change take from the detector to a viewer?

A stand-in detector (the same sender the real detector uses) and several viewers
run on THIS machine and all connect to the backend. Each change is stamped when it
is handed to the sender and timed when each viewer receives it. Because both ends
use the same clock, the result is exact also when the backend is far away:

    this machine --> backend (anywhere) --> this machine

Run against a backend on this machine (started and stopped automatically):
    venv\\Scripts\\python.exe tools\\measure_latency.py --local
Run against the deployed backend (token from DETECTOR_TOKEN or the .env file):
    venv\\Scripts\\python.exe tools\\measure_latency.py --url wss://YOUR-APP.up.railway.app

The local run also checks what happens when the backend goes away and comes back:
changes made meanwhile must be there afterwards.
Out: results/step8_latency/<name>.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _net import LocalBackend, Viewer  # noqa: E402

from detection.layout import load_layout  # noqa: E402
from detection.transport import Publisher, read_token, ws_base  # noqa: E402


def pct(values, q):
    values = sorted(values)
    if not values:
        return None
    k = min(len(values) - 1, int(round(q / 100 * (len(values) - 1))))
    return round(values[k] * 1000, 2)


def run(ws_base: str, token: str, viewers_n: int, changes_n: int, gap: float, log=print) -> dict:
    layout = load_layout()
    seats = layout.seat_ids
    viewers = [Viewer(ws_base) for _ in range(viewers_n)]
    for v in viewers:
        if not v.connected.wait(10):
            raise RuntimeError("a viewer could not connect to " + ws_base)
    logs = []
    pub = Publisher(ws_base.rstrip("/") + "/ws/detector", token, layout.room["id"], log=logs.append)
    state = {s: 0 for s in seats}
    pub.set_snapshot(state, int(time.time() * 1000))
    if not pub.wait_connected(10):
        raise RuntimeError("the detector connection failed: " + (pub.last_error or "; ".join(logs)))
    time.sleep(0.5)                                   # let the first snapshot settle

    lat, lost = [], 0
    for k in range(changes_n):
        seat = seats[k % len(seats)]
        state[seat] = (state[seat] + 1) % 3
        t_send = time.time()
        ts = int(t_send * 1000) + k                   # unique stamp per change
        pub.send_changes({seat: state[seat]}, ts)
        for v in viewers:
            arrived = v.wait_for_ts(ts, 3.0)
            if arrived is None:
                lost += 1
            else:
                lat.append(arrived - t_send)
        time.sleep(gap)
    sizes = [size for _, _, size in viewers[0].deltas]
    correct = all(v.seats == state for v in viewers)
    out = {
        "backend": ws_base, "viewers": viewers_n, "changes": changes_n,
        "deliveries": len(lat), "lost": lost, "gaps_in_numbering": sum(v.gaps for v in viewers),
        "latency_ms": {"median": pct(lat, 50), "p95": pct(lat, 95), "max": pct(lat, 100), "min": pct(lat, 0)},
        "delta_bytes": {"median": int(statistics.median(sizes)) if sizes else None, "max": max(sizes) if sizes else None},
        "snapshot_bytes": viewers[0].snapshot_bytes,
        "all_viewers_have_the_right_final_state": correct,
        "sender_packets": pub.sent,
    }
    out["_objects"] = (viewers, pub, state, logs)
    return out


def outage_test(backend: LocalBackend, viewers, pub, state, layout) -> dict:
    """Stop the backend, change seats meanwhile, start it again: is the state right afterwards?"""
    seats = layout.seat_ids
    backend.stop()
    time.sleep(1.0)
    changed = {}
    for seat in (seats[3], seats[17], seats[30]):
        state[seat] = (state[seat] + 1) % 3
        changed[seat] = state[seat]
        pub.send_changes({seat: state[seat]}, int(time.time() * 1000))
        time.sleep(0.2)
    t0 = time.monotonic()
    backend.start()
    ok_pub = pub.wait_connected(15)
    back_after = time.monotonic() - t0
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and not all(v.connected.is_set() and v.seats == state for v in viewers):
        time.sleep(0.05)
    fresh = Viewer(backend.ws)
    fresh.connected.wait(5)
    result = {"changes_while_backend_was_down": changed, "sender_reconnected": ok_pub,
              "seconds_until_reconnected": round(back_after, 1),
              "old_viewers_right_after_reconnect": all(v.seats == state for v in viewers),
              "new_viewer_right": fresh.seats == state, "sender_connects": pub.connects}
    fresh.close()
    return result


def wrong_token_test(backend: LocalBackend, layout, state, viewers) -> dict:
    """A sender with the wrong token: refused, explained, and nothing on the backend changes."""
    logs = []
    bad = Publisher(backend.ws + "/ws/detector", "not-the-token", layout.room["id"], log=logs.append)
    bad.set_snapshot({s: 1 for s in layout.seat_ids}, int(time.time() * 1000))
    connected = bad.wait_connected(2.5)
    bad.close()
    with urllib.request.urlopen(backend.http + "/api/seats", timeout=3) as r:
        seats = json.loads(r.read())["seats"]
    return {"connected": connected, "message": next((m for m in logs if "not connected" in m), ""),
            "backend_untouched": seats == state and all(v.seats == state for v in viewers)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--local", action="store_true", help="start a backend on this machine for the test")
    ap.add_argument("--url", help="backend address, e.g. wss://your-app.up.railway.app (or ws://host:8000)")
    ap.add_argument("--token", help="detector token (default: DETECTOR_TOKEN or the .env file)")
    ap.add_argument("--viewers", type=int, default=5)
    ap.add_argument("--changes", type=int, default=200)
    ap.add_argument("--gap", type=float, default=0.05, help="seconds between changes")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    if not args.local and not args.url:
        ap.error("give --local or --url")
    out_dir = ROOT / "results" / "step8_latency"
    out_dir.mkdir(parents=True, exist_ok=True)
    layout = load_layout()

    if args.local:
        with LocalBackend() as backend:
            res = run(backend.ws, backend.token, args.viewers, args.changes, args.gap)
            viewers, pub, state, logs = res.pop("_objects")
            res["backend"] = "this machine (uvicorn, own process)"
            res["wrong_token"] = wrong_token_test(backend, layout, state, viewers)
            res["backend_outage"] = outage_test(backend, viewers, pub, state, layout)
            for v in viewers:
                v.close()
            pub.close()
        name = args.name or "local"
    else:
        base = ws_base(args.url)
        res = run(base, args.token or read_token(), args.viewers, args.changes, args.gap)
        viewers, pub, state, logs = res.pop("_objects")
        for v in viewers:
            v.close()
        pub.close()
        name = args.name or "remote"

    (out_dir / f"{name}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    lm = res["latency_ms"]
    print(f"backend: {res['backend']}")
    print(f"{res['changes']} changes to {res['viewers']} viewers: {res['deliveries']} delivered, {res['lost']} lost, "
          f"{res['gaps_in_numbering']} numbering gaps, final state right: {res['all_viewers_have_the_right_final_state']}")
    print(f"detector -> viewer: median {lm['median']} ms, 95 % under {lm['p95']} ms, worst {lm['max']} ms")
    print(f"packet size: one change {res['delta_bytes']['median']} bytes, snapshot {res['snapshot_bytes']} bytes")
    if "wrong_token" in res:
        print(f"wrong token: connected={res['wrong_token']['connected']}, backend untouched={res['wrong_token']['backend_untouched']}")
        print(f"   sender said: {res['wrong_token']['message']}")
        print("backend outage:", json.dumps(res["backend_outage"]))
    print(f"saved {out_dir / (name + '.json')}")


if __name__ == "__main__":
    main()
