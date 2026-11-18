"""Checks for the detector's sender (detection/transport.py) against a real backend process.

Run:  venv\\Scripts\\python.exe tests\\test_transport.py
Each check starts the backend on this machine with the server's own start command
(python main.py, on a free port) and talks to it over real sockets.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from _net import LocalBackend, Viewer  # noqa: E402

from detection.layout import load_layout  # noqa: E402
from detection.transport import Publisher, detector_url, ws_base  # noqa: E402

LAYOUT = load_layout()
ROOM = LAYOUT.room["id"]
SEATS = LAYOUT.seat_ids


def wait(cond, timeout=5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return cond()


def seats_of(backend) -> dict:
    with urllib.request.urlopen(backend.http + "/api/seats", timeout=3) as r:
        return json.loads(r.read())


class Recorder:
    """A viewer that keeps every packet in order."""

    def __init__(self, backend):
        self.packets = []
        self.v = Viewer(backend.ws, on_packet=lambda now, p, size: self.packets.append(p))
        assert self.v.connected.wait(5), "viewer could not connect"

    def kinds(self):
        return [p["type"] + (":" + p["detector"] if p["type"] == "status" else "") for p in self.packets[1:]]

    def close(self):
        self.v.close()


def test_address_forms():
    cases = {
        "https://x.up.railway.app": "wss://x.up.railway.app/ws/detector",
        "https://x.up.railway.app/": "wss://x.up.railway.app/ws/detector",
        "wss://x.up.railway.app/ws/detector": "wss://x.up.railway.app/ws/detector",
        "wss://x.up.railway.app/ws/seats": "wss://x.up.railway.app/ws/detector",
        "x.up.railway.app": "wss://x.up.railway.app/ws/detector",
        "http://localhost:8000": "ws://localhost:8000/ws/detector",
        " ws://127.0.0.1:8000/ws/detector/ ": "ws://127.0.0.1:8000/ws/detector",
    }
    for given, want in cases.items():
        assert detector_url(given) == want, (given, detector_url(given))
    assert ws_base("https://x.up.railway.app/ws/seats") == "wss://x.up.railway.app"


def test_connect_sends_states_then_status_in_order():
    with LocalBackend() as be:
        rec = Recorder(be)
        logs = []
        pub = Publisher(detector_url(be.ws), be.token, ROOM, log=logs.append, status="starting", heartbeat_s=60)
        assert pub.wait_connected(5), logs
        assert wait(lambda: rec.kinds() == ["status:starting"]), rec.kinds()     # never "live" before the states
        state = {s: 0 for s in SEATS}
        state.update({"L1-1": 1, "R4-4": 2})
        pub.set_snapshot(state, 1000)
        pub.set_status("live")
        pub.set_status("live")                                                   # unchanged: nothing is sent
        pub.send_changes({"L1-2": 1}, 2000)
        want = ["status:starting", "delta", "status:live", "delta"]
        assert wait(lambda: rec.kinds() == want), rec.kinds()
        assert wait(lambda: pub.sent == 3), pub.sent                             # snapshot, live, delta: no 2nd live
        assert rec.packets[2]["changes"] == {"L1-1": 1, "R4-4": 2} and rec.packets[4]["changes"] == {"L1-2": 1}
        pub.close()
        assert wait(lambda: rec.kinds()[-1:] == ["status:offline"]), rec.kinds()
        assert rec.v.gaps == 0
        rec.close()


def test_wrong_token_is_explained():
    with LocalBackend() as be:
        logs = []
        pub = Publisher(detector_url(be.ws), "not-the-token", ROOM, log=logs.append)
        assert not pub.wait_connected(2)
        pub.close()
        assert any("refused the token" in m for m in logs), logs
        assert seats_of(be)["detector"] == "offline"


def test_wrong_room_is_explained():
    with LocalBackend() as be:
        logs = []
        pub = Publisher(detector_url(be.ws), be.token, "another-room", log=logs.append)
        pub.set_snapshot({s: 1 for s in SEATS}, 1)
        assert not pub.wait_connected(2)
        pub.close()
        assert any("refused this detector" in m and "another-room" in m for m in logs), logs
        snap = seats_of(be)
        assert snap["detector"] == "offline" and snap["seq"] == 0


def test_changes_during_an_outage_arrive_after_reconnect():
    be = LocalBackend()
    be.start()
    try:
        logs = []
        pub = Publisher(detector_url(be.ws), be.token, ROOM, log=logs.append, heartbeat_s=0.5)
        state = {s: 0 for s in SEATS}
        pub.set_snapshot(state, 1)
        assert pub.wait_connected(5)
        be.stop()
        assert wait(lambda: not pub.connected, 5), "sender did not notice the backend going away"
        for seat, code in (("L2-2", 1), ("R3-4", 2), ("L4-1", 1)):
            state[seat] = code
            pub.send_changes({seat: code}, int(time.time() * 1000))
        be.start()
        assert wait(lambda: pub.connects >= 2, 15), logs
        assert wait(lambda: seats_of(be)["seats"] == state, 5), seats_of(be)["seats"]
        assert seats_of(be)["detector"] == "live"
        pub.close()
    finally:
        be.stop()


def test_close_sends_everything_queued():
    with LocalBackend() as be:
        pub = Publisher(detector_url(be.ws), be.token, ROOM, log=lambda m: None)
        state = {s: 0 for s in SEATS}
        pub.set_snapshot(state, 1)
        assert pub.wait_connected(5)
        for k, seat in enumerate(SEATS[:20]):
            state[seat] = 1
            pub.send_changes({seat: 1}, 10 + k)
        pub.close()                                  # straight after queueing 20 changes
        snap = seats_of(be)
        assert snap["seats"] == state, [s for s in SEATS if snap["seats"][s] != state[s]]
        assert wait(lambda: seats_of(be)["detector"] == "offline", 3)


def test_heartbeats_while_nothing_changes():
    with LocalBackend() as be:
        pub = Publisher(detector_url(be.ws), be.token, ROOM, log=lambda m: None, heartbeat_s=0.2)
        assert pub.wait_connected(5)
        n0 = pub.sent
        time.sleep(1.1)
        beats = pub.sent - n0
        pub.close()
        assert beats >= 4, beats
        return f"{beats} heartbeats in 1.1 s at 0.2 s"


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    only = sys.argv[1:]
    failed = 0
    for name, fn in tests:
        if only and name not in only:
            continue
        box = {}

        def run(fn=fn, box=box):
            try:
                box["note"] = fn()
            except Exception as e:
                box["error"] = f"{type(e).__name__}: {e}"

        t = threading.Thread(target=run, daemon=True)
        t.start()
        t.join(60)
        if t.is_alive():
            failed += 1
            print(f"HANG {name}: no result after 60 s", flush=True)
        elif "error" in box:
            failed += 1
            print(f"FAIL {name}: {box['error']}", flush=True)
        else:
            print(f"PASS {name}" + (f"  ({box['note']})" if box.get("note") else ""), flush=True)
    print(f"{len(tests) - failed}/{len(tests)} passed", flush=True)
    os._exit(1 if failed else 0)


if __name__ == "__main__":
    main()
