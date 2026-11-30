"""Checks for the backend: who may write, what viewers receive, and in which order.

Run:  venv\\Scripts\\python.exe tests\\test_backend.py
Runs the app in-process (no network, no server to start).
"""
from __future__ import annotations

import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TOKEN = "test-token-123"
os.environ["DETECTOR_TOKEN"] = TOKEN

from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

import backend.main as backend  # noqa: E402

AUTH = {"Authorization": f"Bearer {TOKEN}"}
HELLO = {"type": "hello", "v": 1, "room": "classroom-1"}


def fresh():
    """A clean backend state and a client for it.

    Always used as `with fresh() as c:` so that every connection of a test runs on ONE
    event loop, as on the real server. (Without the `with`, the test client gives each
    WebSocket its own loop and packets between connections can get stuck.)
    """
    os.environ["DETECTOR_TOKEN"] = TOKEN
    backend.hub = backend.Hub(backend.load_layout())
    return TestClient(backend.app)


@contextmanager
def detector(c, status=None):
    """A detector connection that has said hello and been welcomed."""
    with c.websocket_connect("/ws/detector", headers=AUTH) as d:
        d.send_json(HELLO)
        w = d.receive_json()
        assert w["type"] == "welcome" and w["room"] == "classroom-1" and w["seats"] == 32, w
        if status:
            d.send_json({"type": "status", "state": status})
        yield d


def closed_with(ws) -> int | None:
    """The close code if the server has closed this connection, else None."""
    try:
        ws.receive_json()
        return None
    except WebSocketDisconnect as e:
        return e.code


def full(seats=None):
    state = {s: 0 for s in backend.hub.seat_ids}
    state.update(seats or {})
    return state


def refused(client, headers=None) -> bool:
    try:
        with client.websocket_connect("/ws/detector", headers=headers or {}):
            return False
    except Exception:
        return True


def test_http_endpoints():
    with fresh() as c:
        h = c.get("/health").json()
        assert h["status"] == "ok" and h["seats"] == 32 and h["detector"] == "offline" and h["token_configured"]
        assert c.get("/").json()["service"] == "seat-backend"
        lay = c.get("/api/layout").json()
        assert len(lay["seats"]) == 32 and lay["seats"][0]["id"] == "L1-1" and lay["states"] == {"0": "VACANT", "1": "OCCUPIED", "2": "ITEM"}
        snap = c.get("/api/seats").json()
        assert snap["type"] == "snapshot" and len(snap["seats"]) == 32 and set(snap["seats"].values()) == {0}


def test_viewer_gets_a_snapshot_first():
    with fresh() as c:
        with c.websocket_connect("/ws/seats") as v:
            snap = v.receive_json()
            assert snap["type"] == "snapshot" and snap["v"] == 1 and snap["room"] == "classroom-1"
            assert snap["detector"] == "offline" and snap["seq"] == 0 and len(snap["seats"]) == 32
            assert snap["updated"] is None                             # nothing has ever been received


def test_detector_needs_the_right_token():
    with fresh() as c:
        assert refused(c)                                              # no token
        assert refused(c, {"Authorization": "Bearer wrong"})
        assert refused(c, {"Authorization": TOKEN})                    # not in the "Bearer ..." form
        os.environ["DETECTOR_TOKEN"] = ""
        assert refused(c, AUTH)                                        # backend has no token set: nobody gets in
        os.environ["DETECTOR_TOKEN"] = TOKEN
        assert not refused(c, AUTH)
        assert c.get("/api/seats").json()["seq"] == 0


def test_detector_must_say_hello_first():
    with fresh() as c:
        with c.websocket_connect("/ws/seats") as v:
            v.receive_json()
            firsts = [json.dumps({"type": "delta", "ts": 1, "changes": {"L1-1": 1}}),   # no hello
                      json.dumps({"type": "status", "state": "live"}),
                      json.dumps({"type": "hello", "v": 1, "room": "another-room"}),
                      json.dumps({"type": "hello", "v": 2, "room": "classroom-1"}),     # other protocol version
                      "not json"]
            for first in firsts:
                with c.websocket_connect("/ws/detector", headers=AUTH) as d:
                    d.send_text(first)
                    reply = d.receive_json()
                    assert reply["type"] == "error" and reply["message"], (first, reply)
                    assert closed_with(d) == 1008, first
            assert c.get("/api/seats").json()["seq"] == 0 and c.get("/health").json()["detector"] == "offline"
            with detector(c) as d:                                     # the viewer heard nothing before this
                d.send_json({"type": "delta", "ts": 7, "changes": {"L1-1": 1}})
                assert v.receive_json() == {"type": "delta", "seq": 1, "ts": 7, "changes": {"L1-1": 1}}


def test_changes_reach_viewers_as_small_packets_in_order():
    with fresh() as c:
        with c.websocket_connect("/ws/seats") as v:
            v.receive_json()
            with detector(c) as d:
                d.send_json({"type": "snapshot", "ts": 1000, "seats": full({"L1-1": 1, "R4-4": 2})})
                d.send_json({"type": "status", "state": "live"})
                # connecting alone announces nothing: first the states, then the detector's own status
                p = v.receive_json()
                assert p == {"type": "delta", "seq": 1, "ts": 1000, "changes": {"L1-1": 1, "R4-4": 2}}, p
                p = v.receive_json()
                assert p["type"] == "status" and p["detector"] == "live", p
                d.send_json({"type": "delta", "ts": 2000, "changes": {"L2-3": 1}})
                p = v.receive_text()
                assert json.loads(p) == {"type": "delta", "seq": 2, "ts": 2000, "changes": {"L2-3": 1}}
                assert len(p) < 80, len(p)                              # one changed seat: well under 100 bytes
                # telling the backend what it already knows sends nothing to viewers
                d.send_json({"type": "delta", "ts": 2500, "changes": {"L2-3": 1}})
                d.send_json({"type": "hb"})
                d.send_json({"type": "delta", "ts": 3000, "changes": {"L2-3": 0, "L1-1": 1}})
                p = v.receive_json()
                assert p == {"type": "delta", "seq": 3, "ts": 3000, "changes": {"L2-3": 0}}, p
                # a viewer joining now starts from the current state and continues without a gap
                with c.websocket_connect("/ws/seats") as late:
                    snap = late.receive_json()
                    assert snap["seq"] == 3 and snap["detector"] == "live" and snap["updated"] == 3000
                    assert snap["seats"]["L1-1"] == 1 and snap["seats"]["R4-4"] == 2 and snap["seats"]["L2-3"] == 0
                    d.send_json({"type": "delta", "ts": 4000, "changes": {"L4-4": 1}})
                    assert late.receive_json()["seq"] == 4 and v.receive_json()["seq"] == 4


def test_bad_packets_are_rejected_and_change_nothing():
    with fresh() as c:
        with detector(c) as d:
            bad = [
                "not json",
                json.dumps([1, 2]),
                json.dumps({"no": "type"}),
                json.dumps({"type": "delta", "changes": {"Z9-9": 1}}),              # unknown seat
                json.dumps({"type": "delta", "changes": {"L1-1": 3}}),              # unknown state
                json.dumps({"type": "delta", "changes": {"L1-1": "1"}}),
                json.dumps({"type": "delta", "changes": {"L1-1": True}}),
                json.dumps({"type": "delta", "changes": {}}),
                json.dumps({"type": "snapshot", "seats": {"L1-1": 1}}),             # a snapshot must be complete
                json.dumps({"type": "status", "state": "on fire"}),
                json.dumps({"type": "hello", "room": "another-room"}),
                json.dumps({"type": "explode"}),
                json.dumps({"type": "delta", "changes": {"L1-1": 1}, "pad": "x" * 70000}),   # too large
            ]
            for raw in bad:
                d.send_text(raw)
                reply = d.receive_json()
                assert reply["type"] == "error" and reply["message"], (raw[:60], reply)
            assert c.get("/api/seats").json()["seq"] == 0
            d.send_json({"type": "delta", "ts": 1, "changes": {"L1-1": 1}})          # still connected and working
            time.sleep(0.2)
            assert c.get("/api/seats").json()["seats"]["L1-1"] == 1


def test_detector_status_and_disconnect_are_announced():
    with fresh() as c:
        with c.websocket_connect("/ws/seats") as v:
            v.receive_json()
            with detector(c, status="starting") as d:
                p = v.receive_json()
                assert p["type"] == "status" and p["detector"] == "starting", p
                d.send_json({"type": "snapshot", "ts": 5, "seats": full({"R1-1": 1})})
                assert v.receive_json()["changes"] == {"R1-1": 1}
                for state in ("live", "live", "camera_lost", "live", "misaligned"):   # the repeat sends nothing
                    d.send_json({"type": "status", "state": state})
                got = [v.receive_json() for _ in range(4)]
                assert [p["detector"] for p in got] == ["live", "camera_lost", "live", "misaligned"], got
                assert c.get("/health").json()["detector"] == "misaligned"
            p = v.receive_json()                                       # detector connection closed
            assert p["type"] == "status" and p["detector"] == "offline"
        snap = c.get("/api/seats").json()
        assert snap["detector"] == "offline" and snap["seats"]["R1-1"] == 1   # last known states are kept


def test_restarted_detector_keeps_the_last_states_until_it_has_its_own():
    with fresh() as c:
        with c.websocket_connect("/ws/seats") as v:
            v.receive_json()
            with detector(c) as d:
                d.send_json({"type": "snapshot", "ts": 10, "seats": full({"L1-1": 1, "L1-2": 2})})
                d.send_json({"type": "status", "state": "live"})
                v.receive_json(), v.receive_json()
            assert v.receive_json()["detector"] == "offline"
            with detector(c, status="starting") as d:                  # restarted: states not settled yet
                assert v.receive_json()["detector"] == "starting"
                snap = c.get("/api/seats").json()
                assert snap["detector"] == "starting" and snap["seats"]["L1-1"] == 1 and snap["seats"]["L1-2"] == 2
                d.send_json({"type": "snapshot", "ts": 20, "seats": full({"L1-1": 1, "L1-2": 2})})
                d.send_json({"type": "status", "state": "live"})
                p = v.receive_json()                                   # same states: no change packet at all
                assert p["type"] == "status" and p["detector"] == "live", p
                assert c.get("/api/seats").json()["seq"] == 1


def test_a_new_detector_connection_replaces_the_old_one():
    with fresh() as c:
        with detector(c, status="live") as first:
            # a connection that fails its hello must not disturb the running detector
            with c.websocket_connect("/ws/detector", headers=AUTH) as bad:
                bad.send_json({"type": "hello", "v": 1, "room": "another-room"})
                assert bad.receive_json()["type"] == "error"
            first.send_json({"type": "delta", "ts": 8, "changes": {"L3-3": 1}})
            time.sleep(0.2)
            assert c.get("/api/seats").json()["seats"]["L3-3"] == 1
            with detector(c) as second:
                second.send_json({"type": "delta", "ts": 9, "changes": {"L3-3": 2}})
                time.sleep(0.2)
                assert c.get("/api/seats").json()["seats"]["L3-3"] == 2
                assert c.get("/health").json()["detector"] == "live"   # status carries over until the new one reports
                assert closed_with(first) == 4000                      # the server closed the old one
                assert c.get("/api/seats").json()["seats"]["L3-3"] == 2
                assert c.get("/health").json()["detector"] == "live"   # the old one going away must not mark it offline


def test_viewer_limit_says_try_again_later():
    with fresh() as c:
        old = backend.MAX_VIEWERS
        backend.MAX_VIEWERS = 1
        try:
            with c.websocket_connect("/ws/seats") as v:
                v.receive_json()
                with c.websocket_connect("/ws/seats") as extra:
                    assert closed_with(extra) == 1013
                v.send_text("ping")
                assert v.receive_json()["type"] == "pong"           # the first viewer is unaffected
        finally:
            backend.MAX_VIEWERS = old


def test_viewers_are_read_only():
    with fresh() as c:
        with c.websocket_connect("/ws/seats") as v:
            v.receive_json()
            v.send_text(json.dumps({"type": "delta", "changes": {"L1-1": 1}}))
            v.send_text("ping")
            assert v.receive_json()["type"] == "pong"
        assert c.get("/api/seats").json()["seq"] == 0


def test_silent_detector_is_dropped():
    with fresh() as c:
        old = backend.DETECTOR_TIMEOUT_S
        backend.DETECTOR_TIMEOUT_S = 0.4
        try:
            with c.websocket_connect("/ws/detector", headers=AUTH) as quiet:   # never says hello
                reply = quiet.receive_json()
                assert reply["type"] == "error" and "hello" in reply["message"], reply
                assert closed_with(quiet) == 1008
            with c.websocket_connect("/ws/seats") as v:
                v.receive_json()
                with detector(c, status="live") as d:
                    assert v.receive_json()["detector"] == "live"
                    d.send_json({"type": "hb"})
                    time.sleep(0.25)
                    d.send_json({"type": "hb"})                        # heartbeats keep it alive
                    time.sleep(0.25)
                    assert c.get("/health").json()["detector"] == "live"
                    p = v.receive_json()                               # now silence for longer than the limit
                    assert p == {"type": "status", "detector": "offline", "ts": p["ts"]}
        finally:
            backend.DETECTOR_TIMEOUT_S = old


def test_packet_sizes():
    with fresh() as c:
        with c.websocket_connect("/ws/seats") as v:
            snap = v.receive_text()
            with detector(c) as d:
                d.send_json({"type": "delta", "ts": 1763341234567, "changes": {"L2-3": 1}})
                one = v.receive_text()
                d.send_json({"type": "snapshot", "ts": 1763341234999, "seats": full({s: 1 for s in backend.hub.seat_ids})})
                many = v.receive_text()
        assert len(snap) < 600 and len(one) < 80 and len(many) < 480, (len(snap), len(one), len(many))
        return f"snapshot {len(snap)} bytes, one seat changed {len(one)} bytes, 31 seats changed at once {len(many)} bytes"


def test_a_detector_for_the_other_room_switches_the_backend():
    """The 3-seat room's detector connects to a backend serving the 4-seat room."""
    os.environ["DETECTOR_TOKEN"] = TOKEN
    backend.hub = backend.Hub(backend.load_layout(), backend.load_known_layouts())
    with TestClient(backend.app) as c:
        assert set(c.get("/health").json()["rooms"]) >= {"classroom-1", "classroom-3seat"}
        with c.websocket_connect("/ws/seats") as v:
            assert v.receive_json()["room"] == "classroom-1"
            with detector(c, "live") as d4:                         # the 4-seat detector, with some states
                d4.send_json({"type": "delta", "changes": {"L2-3": 1}})
                v.receive_json(), v.receive_json()                  # status live, delta
                with c.websocket_connect("/ws/detector", headers=AUTH) as d3:
                    d3.send_json({"type": "hello", "v": 1, "room": "classroom-3seat"})
                    w = d3.receive_json()
                    assert w["type"] == "welcome" and w["room"] == "classroom-3seat" and w["seats"] == 30, w
                    snap = v.receive_json()                         # viewers are told: new room, nothing known yet
                    assert snap["type"] == "snapshot" and snap["room"] == "classroom-3seat", snap
                    assert len(snap["seats"]) == 30 and snap["updated"] is None and snap["detector"] == "offline"
                    assert c.get("/api/layout").json()["seats_per_bench"] == 3
                    assert closed_with(d4) == 4000                 # the old room's detector was replaced
                    d3.send_json({"type": "delta", "changes": {"L5-3": 2}})
                    d3.send_json({"type": "delta", "changes": {"L2-4": 1}})   # a seat only the 4-seat room has
                    assert d3.receive_json()["type"] == "error"
                    delta = v.receive_json()
                    assert delta["type"] == "delta" and delta["changes"] == {"L5-3": 2} and delta["seq"] == snap["seq"] + 1
        with c.websocket_connect("/ws/detector", headers=AUTH) as bad:  # unknown rooms are still refused
            bad.send_json({"type": "hello", "v": 1, "room": "another-room"})
            assert bad.receive_json()["type"] == "error" and closed_with(bad) == 1008
        assert backend.hub.room == "classroom-3seat"


def main():
    import threading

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
        t.join(20)
        if t.is_alive():                 # a packet that never came: report it instead of hanging
            failed += 1
            print(f"HANG {name}: still waiting for a packet after 20 s", flush=True)
        elif "error" in box:
            failed += 1
            print(f"FAIL {name}: {box['error']}", flush=True)
        else:
            print(f"PASS {name}" + (f"  ({box['note']})" if box.get("note") else ""), flush=True)
    print(f"{len(tests) - failed}/{len(tests)} passed", flush=True)
    os._exit(1 if failed else 0)


if __name__ == "__main__":
    main()
