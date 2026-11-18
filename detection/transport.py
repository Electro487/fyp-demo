"""Sends seat states from the detector to the backend.

One persistent WebSocket, kept open by its own thread:

  * the detector loop only drops a packet into a queue (never waits on the network),
  * on connecting it says hello (room and protocol version) and waits for the
    backend's welcome; a refusal is logged with the backend's reason,
  * after connecting, and after every reconnect, the full state of all seats is sent
    first, then the detector's status, so nothing is lost while the link was down,
  * between changes a small heartbeat goes out every few seconds, so the backend
    notices quickly if the detector dies,
  * the connection is authenticated with a token (header "Authorization: Bearer ...").

The token is read from the environment variable DETECTOR_TOKEN, or from a file named
.env in the project folder containing a line  DETECTOR_TOKEN=...  (not committed).
Packet format: see PROTOCOL.md.
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_VERSION = 1
STATUSES = ("starting", "live", "camera_lost", "misaligned")


def read_token(env_file: Path | None = None) -> str:
    token = os.environ.get("DETECTOR_TOKEN", "").strip()
    if token:
        return token
    p = env_file or ROOT / ".env"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("DETECTOR_TOKEN") and "=" in line:
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def ws_base(address: str) -> str:
    """A backend address in any usual form -> 'wss://host' or 'ws://host:port'.

    Accepts https://host, wss://host, ws://localhost:8000/, .../ws/detector, .../ws/seats,
    or a bare host name (taken as wss://, i.e. a deployed backend).
    """
    u = address.strip().rstrip("/")
    if u.startswith("https://"):
        u = "wss://" + u[len("https://"):]
    elif u.startswith("http://"):
        u = "ws://" + u[len("http://"):]
    elif not u.startswith(("ws://", "wss://")):
        u = "wss://" + u
    for tail in ("/ws/detector", "/ws/seats"):
        if u.endswith(tail):
            u = u[:-len(tail)]
    return u


def detector_url(address: str) -> str:
    return ws_base(address) + "/ws/detector"


class Refused(ConnectionError):
    """The backend answered the hello with an error (wrong room or protocol version)."""


class Publisher:
    def __init__(self, url: str, token: str, room: str, log=print, heartbeat_s: float = 3.0,
                 status: str = "live"):
        self.url, self.token, self.room, self.log = url, token, room, log
        self.heartbeat_s = heartbeat_s
        self._state: dict | None = None          # latest full state {seat: code}
        self._state_ts = 0
        self._status = status if status in STATUSES else "live"
        self._queue: queue.Queue = queue.Queue(maxsize=1000)
        self._lock = threading.Lock()
        self._stop = False
        self.connected = False
        self.sent = 0                            # packets sent
        self.connects = 0
        self.last_error = ""
        self._thread = threading.Thread(target=self._run, name="publisher", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------ called by the detector loop
    def set_snapshot(self, codes: dict, ts_ms: int) -> None:
        """The full state of all seats. Call once, when the states can be trusted."""
        with self._lock:
            self._state, self._state_ts = dict(codes), int(ts_ms)
            self._put({"type": "snapshot", "ts": int(ts_ms), "seats": dict(codes)})

    def send_changes(self, changes: dict, ts_ms: int) -> None:
        """Seats that changed: {seat_id: 0 | 1 | 2}."""
        with self._lock:
            if self._state is None:
                self._state = {}
            self._state.update(changes)
            self._state_ts = int(ts_ms)
            self._put({"type": "delta", "ts": int(ts_ms), "changes": dict(changes)})

    def set_status(self, status: str) -> None:
        """'starting', 'live', 'camera_lost' or 'misaligned'. Sent only when it changes."""
        if status not in STATUSES:
            return
        with self._lock:
            if status == self._status:
                return
            self._status = status
            self._put({"type": "status", "state": status})

    def _put(self, packet: dict) -> None:
        # Called with the lock held. While the link is down nothing is queued: the full
        # state sent on (re)connect carries everything. The lock makes sure a change is
        # either inside that full state or queued after it, never lost in between.
        if not self.connected:
            return
        try:
            self._queue.put_nowait(packet)
        except queue.Full:
            pass

    def close(self) -> None:
        """Send what is still queued, then close the connection."""
        self._stop = True
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=3.0)

    def wait_connected(self, timeout: float = 5.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end and not self.connected:
            time.sleep(0.02)
        return self.connected

    # ------------------------------------------------------------------ sender thread
    def _run(self) -> None:
        from websockets.sync.client import connect

        backoff, failures = 0.5, 0
        while not self._stop:
            try:
                with connect(self.url, additional_headers={"Authorization": f"Bearer {self.token}"},
                             open_timeout=6, close_timeout=2, compression=None, max_size=65536) as ws:
                    ws.send(json.dumps({"type": "hello", "v": PROTOCOL_VERSION, "room": self.room}))
                    reply = json.loads(ws.recv(timeout=6))
                    if reply.get("type") != "welcome":
                        raise Refused(reply.get("message") or f"unexpected answer {reply.get('type')!r}")
                    with self._lock:
                        while True:           # drop anything queued for the old connection
                            try:
                                self._queue.get_nowait()
                            except queue.Empty:
                                break
                        state, ts, status = (dict(self._state) if self._state else None), self._state_ts, self._status
                        self.connected = True  # from here on, changes are queued behind the full state
                    if state:
                        ws.send(json.dumps({"type": "snapshot", "ts": ts, "seats": state}, separators=(",", ":")))
                    ws.send(json.dumps({"type": "status", "state": status}))
                    self.connects += 1
                    backoff, failures = 0.5, 0
                    self.log(f"[backend] connected to {self.url}")
                    self._pump(ws)
            except Exception as e:
                self.last_error = f"{type(e).__name__}: {e}"
                failures += 1
                if failures in (1, 10) or failures % 60 == 0:
                    self.log(f"[backend] not connected ({self._explain(e)}). Seat detection continues; retrying.")
            self.connected = False
            if self._stop:
                return
            time.sleep(backoff)
            backoff = min(backoff * 2, 5.0)

    def _pump(self, ws) -> None:
        while True:            # runs until close(): everything queued before it is still sent
            try:
                packet = self._queue.get(timeout=0.2 if self._stop else self.heartbeat_s)
            except queue.Empty:
                if self._stop:
                    return
                packet = {"type": "hb"}
            if packet is None:
                return
            ws.send(json.dumps(packet, separators=(",", ":")))
            self.sent += 1
            try:                              # show what the backend complains about, if anything
                reply = ws.recv(timeout=0)
                msg = json.loads(reply)
                if msg.get("type") == "error":
                    self.log(f"[backend] rejected a packet: {msg.get('message')}")
            except TimeoutError:
                pass
            except ValueError:
                pass

    @staticmethod
    def _explain(e: Exception) -> str:
        if isinstance(e, Refused):
            return f"the backend refused this detector: {e}"
        text = str(e)
        if "403" in text:
            return "the backend refused the token: DETECTOR_TOKEN here and on the backend must be the same"
        if "404" in text:
            return "the backend address answers 'not found': is the backend deployed and the URL right?"
        return text or type(e).__name__


def make_publisher(settings: dict, layout, log=print) -> Publisher | None:
    """Build the sender from config/settings.json ('backend' section). None if not configured.

    It starts with the status 'starting': the detector reports 'live' once its seat
    states have settled, so viewers never see half-built states as live.
    """
    cfg = settings.get("backend", {})
    address = (cfg.get("ws_url") or "").strip()
    if not address:
        log("[backend] no backend address in config/settings.json (backend.ws_url): seat states stay local")
        return None
    token = read_token()
    if not token:
        log("[backend] DETECTOR_TOKEN is not set (environment or .env file): the backend will refuse the connection")
    return Publisher(detector_url(address), token, layout.room["id"], log, cfg.get("heartbeat_s", 3.0),
                     status="starting")
