"""Seat backend: takes seat states from ONE detector and fans them out to any number of viewers.

It never handles video. It holds the current state of every seat in memory and
speaks a small JSON protocol over WebSockets (full description: PROTOCOL.md).

    detector  --ws /ws/detector (token)-->  backend  --ws /ws/seats-->  viewers
                                               |
                                 GET /api/layout   GET /api/seats   GET /health

Run locally from the repo root (PowerShell), the same way the server starts it:
    $env:DETECTOR_TOKEN = "choose-a-long-secret"
    venv\\Scripts\\python.exe main.py

Environment:
    DETECTOR_TOKEN   required. The detector must send it; without it nothing can write.
    PORT             default 8000 (Railway sets it).
    HOST             default 0.0.0.0 (all network interfaces).
    LAYOUT_PATH      optional. Default config/layout.json: the room served at start.
                     Every config/layout_*.json next to it is known too; a detector
                     that says hello for one of those rooms switches the backend to it.
    MAX_VIEWERS      optional. Default 500.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import time
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

PROTOCOL_VERSION = 1
STATES = {0: "VACANT", 1: "OCCUPIED", 2: "ITEM"}
DETECTOR_STATES = ("starting", "live", "camera_lost", "misaligned")   # what a connected detector may report
DETECTOR_TIMEOUT_S = 12.0       # no packet (not even a heartbeat) for this long = detector gone
VIEWER_QUEUE = 64               # packets a slow viewer may fall behind before it is dropped
MAX_PACKET = 64 * 1024          # longest packet that is read (a full snapshot is about 600 bytes)
WS_MAX_SIZE = 1024 * 1024       # the server closes any connection that sends a bigger message

ROOT = Path(__file__).resolve().parents[1]
LAYOUT_PATH = Path(os.environ.get("LAYOUT_PATH") or ROOT / "config" / "layout.json")
MAX_VIEWERS = int(os.environ.get("MAX_VIEWERS", "500"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("seat-backend")
_background: set = set()        # keeps fire-and-forget tasks alive until they finish


def now_ms() -> int:
    return int(time.time() * 1000)


def _parse(raw: str) -> tuple[dict | None, str | None]:
    if len(raw) > MAX_PACKET:
        return None, "packet too large"
    try:
        msg = json.loads(raw)
    except ValueError:
        return None, "not JSON"
    if not isinstance(msg, dict) or not isinstance(msg.get("type"), str):
        return None, "not a JSON object with a 'type'"
    return msg, None


class Hub:
    """Current seat states plus the connected viewers. Everything runs on the event loop."""

    def __init__(self, layout: dict, known: dict | None = None):
        self.known = dict(known or {})  # room id -> layout: every room a detector may switch to
        self.known.setdefault(layout["room"]["id"], layout)
        self.seq = 0                    # goes up by one with every change packet sent to viewers
        self.detector = "offline"       # offline | starting | live | camera_lost | misaligned
        self._use(layout)
        self.detector_ws: WebSocket | None = None
        self.viewers: dict[WebSocket, asyncio.Queue] = {}
        self.packets_out = 0

    def _use(self, layout: dict) -> None:
        self.layout = layout
        self.room = layout["room"]["id"]
        self.seat_ids = [s["id"] for s in layout["seats"]]
        self.seats = {s: 0 for s in self.seat_ids}
        self.updated_ms = None          # time of the last seat change (None: no detector has sent anything yet)

    def switch_room(self, room: str) -> None:
        """A detector for another known room has connected: serve that room from now on.

        The seats start unknown (updated None) and viewers get a fresh snapshot with the
        new room id, which tells them to fetch /api/layout again.
        """
        log.info("switching room: %s -> %s", self.room, room)
        self._use(self.known[room])
        self.detector = "offline"
        self.seq += 1
        self.broadcast(self.snapshot())

    # ---- packets ---------------------------------------------------------------
    def snapshot(self) -> dict:
        return {"type": "snapshot", "v": PROTOCOL_VERSION, "room": self.room, "seq": self.seq, "ts": now_ms(),
                "updated": self.updated_ms, "detector": self.detector, "seats": dict(self.seats)}

    def broadcast(self, packet: dict) -> None:
        text = json.dumps(packet, separators=(",", ":"))
        for ws, queue in list(self.viewers.items()):
            try:
                queue.put_nowait(text)
                self.packets_out += 1
            except asyncio.QueueFull:           # this viewer cannot keep up: let it reconnect
                self.viewers.pop(ws, None)
                _spawn(_close_quietly(ws, 1013, "too slow, reconnect"))

    # ---- updates from the detector ----------------------------------------------
    def _clean(self, seats) -> tuple[dict | None, str | None]:
        if not isinstance(seats, dict) or not seats:
            return None, "seats must be a non-empty object"
        out = {}
        for sid, code in seats.items():
            if sid not in self.seats:
                return None, f"unknown seat {sid!r}"
            if code not in (0, 1, 2) or isinstance(code, bool):
                return None, f"bad state {code!r} for seat {sid} (use 0, 1 or 2)"
            out[sid] = code
        return out, None

    def apply(self, seats: dict, ts) -> dict:
        """Store new states; tell the viewers only what really changed."""
        changed = {s: c for s, c in seats.items() if self.seats[s] != c}
        if changed:
            self.seats.update(changed)
            self.seq += 1
            ts = ts if isinstance(ts, int) and not isinstance(ts, bool) else now_ms()
            self.updated_ms = ts
            self.broadcast({"type": "delta", "seq": self.seq, "ts": ts, "changes": changed})
        return changed

    def set_detector(self, state: str) -> None:
        if state != self.detector:
            self.detector = state
            log.info("detector: %s", state)
            self.broadcast({"type": "status", "detector": state, "ts": now_ms()})

    def hello_error(self, msg: dict, any_known_room: bool = False) -> str | None:
        if msg.get("v", PROTOCOL_VERSION) != PROTOCOL_VERSION:
            return f"this backend speaks protocol version {PROTOCOL_VERSION}, the detector {msg.get('v')!r}"
        room = msg.get("room")
        if any_known_room and room in self.known:
            return None
        if room != self.room:
            rooms = ", ".join(repr(r) for r in self.known) if any_known_room else repr(self.room)
            return f"this backend serves room {rooms}, the detector says {room!r}"
        return None

    def check_hello(self, raw: str) -> tuple[str | None, str | None]:
        """The first packet of a detector connection: (error text or None, the room it asks for)."""
        msg, err = _parse(raw)
        if err:
            return err, None
        if msg["type"] != "hello":
            return f"the first packet must be a hello, not {msg['type']!r}", None
        return self.hello_error(msg, any_known_room=True), msg.get("room")

    def handle(self, raw: str) -> str | None:
        """One packet from the detector, after its hello. Returns an error text, or None if it was fine."""
        msg, err = _parse(raw)
        if err:
            return err
        kind = msg["type"]
        if kind == "hb":
            return None
        if kind == "hello":
            return self.hello_error(msg)
        if kind == "status":
            if msg.get("state") not in DETECTOR_STATES:
                return f"state must be one of {DETECTOR_STATES}"
            self.set_detector(msg["state"])
            return None
        if kind in ("snapshot", "delta"):
            seats, err = self._clean(msg.get("seats" if kind == "snapshot" else "changes"))
            if err:
                return err
            if kind == "snapshot" and len(seats) != len(self.seats):
                return f"a snapshot must list all {len(self.seats)} seats"
            self.apply(seats, msg.get("ts"))
            return None
        return f"unknown packet type {kind!r}"


def _spawn(coro) -> None:
    task = asyncio.ensure_future(coro)
    _background.add(task)
    task.add_done_callback(_background.discard)


async def _close_quietly(ws: WebSocket, code: int, reason: str | None = None) -> None:
    try:
        # a close reason may be at most 123 bytes
        await ws.close(code=code, reason=reason.encode()[:120].decode(errors="ignore") if reason else None)
    except Exception:
        pass


async def _send_quietly(ws: WebSocket, packet: dict) -> None:
    try:
        await ws.send_text(json.dumps(packet))
    except Exception:
        pass


def load_layout(path: Path = LAYOUT_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_known_layouts() -> dict:
    """room id -> layout, for config/layout_*.json next to the default layout."""
    out = {}
    for p in sorted(LAYOUT_PATH.parent.glob("layout_*.json")):
        try:
            lay = load_layout(p)
            out[lay["room"]["id"]] = lay
        except (OSError, ValueError, KeyError) as e:
            log.warning("ignoring %s: %s", p.name, e)
    return out


hub = Hub(load_layout(), load_known_layouts())
app = FastAPI(title="Seat occupancy backend", version=str(PROTOCOL_VERSION))
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])
if not os.environ.get("DETECTOR_TOKEN"):
    log.warning("DETECTOR_TOKEN is not set: no detector can connect until it is.")


# ------------------------------------------------------------------------------- HTTP
# async: they run on the event loop next to the WebSockets, never in a thread.
@app.get("/")
@app.get("/health")
async def health():
    return {"status": "ok", "service": "seat-backend", "protocol": PROTOCOL_VERSION, "room": hub.room,
            "rooms": list(hub.known), "seats": len(hub.seat_ids), "detector": hub.detector, "viewers": len(hub.viewers), "seq": hub.seq,
            "token_configured": bool(os.environ.get("DETECTOR_TOKEN"))}


@app.get("/api/layout")
async def layout():
    """The room: seat ids, benches, rows. Fetch it again whenever a snapshot names another room."""
    return hub.layout


@app.get("/api/seats")
async def seats():
    """The same snapshot a viewer gets on connecting, for clients that cannot use WebSockets."""
    return hub.snapshot()


# ------------------------------------------------------------------------------- viewers
async def _viewer_writer(ws: WebSocket, queue: asyncio.Queue) -> None:
    try:
        while True:
            await ws.send_text(await queue.get())
    except Exception:
        pass


@app.websocket("/ws/seats")
async def viewer(ws: WebSocket):
    await ws.accept()
    if len(hub.viewers) >= MAX_VIEWERS:                 # accepted first, so the client sees "try again later"
        await _close_quietly(ws, 1013, "too many viewers, try again later")
        return
    queue: asyncio.Queue = asyncio.Queue(maxsize=VIEWER_QUEUE)
    # Snapshot first, then register for changes, with no await in between: a viewer can
    # neither miss a change nor get one twice.
    queue.put_nowait(json.dumps(hub.snapshot(), separators=(",", ":")))
    hub.viewers[ws] = queue
    writer = asyncio.ensure_future(_viewer_writer(ws, queue))
    try:
        while True:
            text = await ws.receive_text()          # viewers are read-only; "ping" is the one thing answered
            if text == "ping" and not queue.full():
                queue.put_nowait(json.dumps({"type": "pong", "ts": now_ms()}))
    except WebSocketDisconnect:
        pass
    except Exception:
        await _close_quietly(ws, 1003)
    finally:
        hub.viewers.pop(ws, None)
        writer.cancel()


# ------------------------------------------------------------------------------- detector
def _token_ok(ws: WebSocket) -> bool:
    expected = os.environ.get("DETECTOR_TOKEN", "")
    header = ws.headers.get("authorization", "")
    given = header[7:].strip() if header[:7].lower() == "bearer " else ""
    return bool(expected) and bool(given) and hmac.compare_digest(given.encode(), expected.encode())


@app.websocket("/ws/detector")
async def detector(ws: WebSocket):
    if not _token_ok(ws):
        await ws.close(code=1008)                   # refused before the WebSocket opens (HTTP 403)
        return
    await ws.accept()
    # The first packet must be a hello for this room. Until then this connection
    # changes nothing, not even a detector that is already connected.
    room = None
    try:
        error, room = hub.check_hello(await asyncio.wait_for(ws.receive_text(), timeout=DETECTOR_TIMEOUT_S))
    except asyncio.TimeoutError:
        error = f"no hello within {DETECTOR_TIMEOUT_S:g} s"
    except Exception:                               # gone (or sent binary) before saying hello
        await _close_quietly(ws, 1008)
        return
    if error:
        log.warning("detector refused: %s", error)
        await _send_quietly(ws, {"type": "error", "message": error})
        await _close_quietly(ws, 1008, error)
        return
    previous, hub.detector_ws = hub.detector_ws, ws
    if previous is not None:                        # e.g. the detector reconnected over a dead link
        await _close_quietly(previous, 4000, "replaced by a newer detector connection")
    log.info("detector connected")
    if room != hub.room:                            # a detector for the other room: follow it
        hub.switch_room(room)
    # The detector's status stays what it was until the detector reports one (right
    # after its snapshot), so viewers never see "live" before the states are right.
    await ws.send_text(json.dumps({"type": "welcome", "v": PROTOCOL_VERSION, "room": hub.room,
                                   "seats": len(hub.seat_ids), "seq": hub.seq}))
    try:
        while True:
            raw = await asyncio.wait_for(ws.receive_text(), timeout=DETECTOR_TIMEOUT_S)
            if hub.detector_ws is not ws:           # replaced by a newer connection: may not write any more
                break
            error = hub.handle(raw)
            if error:
                await ws.send_text(json.dumps({"type": "error", "message": error}))
    except asyncio.TimeoutError:
        log.warning("detector sent nothing for %g s: dropping the connection", DETECTOR_TIMEOUT_S)
        await _close_quietly(ws, 1001, "no packet for too long")
    except WebSocketDisconnect:
        pass
    except Exception as e:
        log.warning("detector connection error: %s", e)
        await _close_quietly(ws, 1003)
    finally:
        if hub.detector_ws is ws:
            hub.detector_ws = None
            log.info("detector disconnected")
            hub.set_detector("offline")


def serve() -> None:
    """Start the server (this is what `python main.py` in the repo root runs, also on Railway)."""
    import uvicorn

    uvicorn.run(app, host=os.environ.get("HOST", "0.0.0.0"), port=int(os.environ.get("PORT", "8000")),
                ws_per_message_deflate=False, ws_max_size=WS_MAX_SIZE)


if __name__ == "__main__":
    serve()
