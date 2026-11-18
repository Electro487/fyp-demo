"""Small helpers shared by the network tools: a local backend process and a viewer."""
from __future__ import annotations

import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LocalBackend:
    """Runs the backend in its own process with the server's start command (python main.py)."""

    def __init__(self, port: int | None = None, token: str | None = None, python: str | None = None,
                 cwd: Path | None = None):
        self.port = port or free_port()
        self.token = token or secrets.token_urlsafe(24)
        self.python = python or sys.executable       # another interpreter + folder = a clean install to test
        self.cwd = Path(cwd or ROOT)
        self.http = f"http://127.0.0.1:{self.port}"
        self.ws = f"ws://127.0.0.1:{self.port}"
        self.proc = None

    def start(self, timeout: float = 20.0):
        env = dict(os.environ, DETECTOR_TOKEN=self.token, PORT=str(self.port), HOST="127.0.0.1")
        env.pop("PYTHONPATH", None)                  # the backend must find everything in its own folder
        self.proc = subprocess.Popen([self.python, "main.py"], cwd=str(self.cwd), env=env,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            try:
                with urllib.request.urlopen(self.http + "/health", timeout=1) as r:
                    if r.status == 200:
                        return self
            except Exception:
                time.sleep(0.1)
        self.stop()
        raise RuntimeError("the local backend did not start")

    def health(self) -> dict:
        with urllib.request.urlopen(self.http + "/health", timeout=3) as r:
            return json.loads(r.read())

    def stop(self):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
            self.proc = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()


class Viewer:
    """A viewer connection in a thread. Keeps the seat states and every packet's arrival time."""

    def __init__(self, ws_base: str, on_packet=None, reconnect: bool = True):
        self.url = ws_base.rstrip("/") + "/ws/seats"
        self.on_packet = on_packet
        self.reconnect = reconnect
        self.seats: dict = {}
        self.detector = None
        self.seq = None
        self.snapshots = 0
        self.gaps = 0                     # change packets whose number did not follow the previous one
        self.deltas = []                  # (arrival wall time, packet dict, size in bytes)
        self.snapshot_bytes = 0
        self.connected = threading.Event()
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        from websockets.sync.client import connect

        while not self._stop:
            try:
                with connect(self.url, compression=None, open_timeout=6, close_timeout=1) as ws:
                    while not self._stop:
                        try:
                            raw = ws.recv(timeout=0.5)
                        except TimeoutError:
                            continue
                        now = time.time()
                        p = json.loads(raw)
                        kind = p.get("type")
                        if kind == "snapshot":
                            self.seats, self.seq, self.detector = dict(p["seats"]), p["seq"], p["detector"]
                            self.snapshots += 1
                            self.snapshot_bytes = len(raw)
                            self.connected.set()
                        elif kind == "delta":
                            if self.seq is not None and p["seq"] != self.seq + 1:
                                self.gaps += 1
                            self.seq = p["seq"]
                            self.seats.update(p["changes"])
                            self.deltas.append((now, p, len(raw)))
                        elif kind == "status":
                            self.detector = p["detector"]
                        if self.on_packet:
                            self.on_packet(now, p, len(raw))
            except Exception:
                pass
            self.connected.clear()
            if not self.reconnect or self._stop:
                return
            time.sleep(0.3)

    def wait_for_ts(self, ts: int, timeout: float = 3.0):
        """Arrival time of the change packet stamped ts, or None."""
        end = time.monotonic() + timeout
        seen = 0
        while time.monotonic() < end:
            for arrived, p, _ in self.deltas[seen:]:
                if p.get("ts") == ts:
                    return arrived
            seen = len(self.deltas)
            time.sleep(0.0005)
        return None

    def close(self):
        self._stop = True
        self._thread.join(timeout=2)
