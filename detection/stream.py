"""Live frame sources that always hand out the NEWEST frame.

A reader thread pulls frames as fast as the camera sends them and keeps only the
latest one, so the detector never works on a stale, queued-up frame. For MJPEG
(phone apps such as IP Webcam: http://PHONE:8080/video) the JPEG is only decoded
when the detector actually asks for it, so frames that are skipped cost almost nothing.

    src = open_source(["http://192.168.1.78:8080/video", 0])   # first one that works
    frame, seq, t_mono, t_wall = src.wait_new(last_seq, timeout=1.0)

Supported: MJPEG over HTTP, snapshot URLs (.../shot.jpg), RTSP and anything else
OpenCV can open, webcam index, video file (played in real time), still image.
"""
from __future__ import annotations

import os
import re
import socket
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_CLEN = re.compile(rb"content-length:\s*(\d+)", re.IGNORECASE)
_SENT = re.compile(rb"x-sent:\s*([0-9.]+)", re.IGNORECASE)   # only the test server sends this


class LatestFrameSource:
    """Base class: one slot holding the newest frame, plus a condition to wait on."""

    kind = "base"

    def __init__(self, name: str):
        self.name = str(name)
        self._cond = threading.Condition()
        self._payload = None          # JPEG bytes or a decoded frame
        self._seq = 0
        self._t_mono = 0.0
        self._t_wall = 0.0
        self._decoded = (0, None)
        self._stop = False
        self._thread: threading.Thread | None = None
        self.connected = False
        self.ended = False            # a video file reached its end
        self.error = ""
        self.frames = 0
        self._sent = (0, None)        # (frame number, sender's send time): test server only
        self._arrivals = deque(maxlen=90)
        self.longest_gap = 0.0        # longest pause between two frames, seconds (after the first second)
        self._first_arrival = None

    # ---- producer side ----------------------------------------------------
    def _note_arrival(self, now=None):
        now = time.monotonic() if now is None else now
        if self._first_arrival is None:
            self._first_arrival = now
        elif self._arrivals and now - self._first_arrival > 1.0:
            self.longest_gap = max(self.longest_gap, now - self._arrivals[-1])
        self._arrivals.append(now)

    @property
    def fps(self) -> float:
        """Frames per second the source is delivering (over the last 90 frames)."""
        a = self._arrivals
        if len(a) < 2 or a[-1] <= a[0]:
            return 0.0
        return (len(a) - 1) / (a[-1] - a[0])

    def sent_for(self, seq: int):
        """Sender's clock time for frame number seq, if the sender stamps frames (test server)."""
        s, sent = self._sent
        return sent if s == seq else None

    def _publish(self, payload, counted: bool = False, sent=None):
        now = time.monotonic()
        if not counted:
            self._note_arrival(now)
        with self._cond:
            self._sent = (self._seq + 1, sent)
            self._payload = payload
            self._seq += 1
            self._t_mono = now
            self._t_wall = time.time()
            self.frames += 1
            self._cond.notify_all()

    def _start(self, target):
        self._thread = threading.Thread(target=target, name=f"stream-{self.kind}", daemon=True)
        self._thread.start()

    # ---- consumer side ----------------------------------------------------
    def latest(self):
        """(frame, seq, t_mono, t_wall); frame is None if nothing arrived yet."""
        with self._cond:
            payload, seq, tm, tw = self._payload, self._seq, self._t_mono, self._t_wall
            cached_seq, cached = self._decoded
        if payload is None:
            return None, 0, 0.0, 0.0
        if cached_seq == seq:
            return cached, seq, tm, tw
        if isinstance(payload, (bytes, bytearray)):
            frame = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        else:
            frame = payload
        with self._cond:
            self._decoded = (seq, frame)
        return frame, seq, tm, tw

    def wait_new(self, last_seq: int = 0, timeout: float = 1.0):
        """Block until a frame newer than last_seq exists (or the timeout passes)."""
        with self._cond:
            self._cond.wait_for(lambda: self._seq > last_seq or self._stop or self.ended, timeout)
            if self._seq <= last_seq:
                return None, last_seq, 0.0, 0.0
        return self.latest()

    def read(self, wait: float = 0.0):
        """OpenCV-style (ok, frame). With wait > 0, waits that long for the first frame."""
        if wait > 0 and self._seq == 0:
            self.wait_new(0, wait)
        frame, *_ = self.latest()
        return frame is not None, frame

    def age(self) -> float:
        """Seconds since the newest frame arrived."""
        return time.monotonic() - self._t_mono if self._seq else float("inf")

    def seq(self) -> int:
        """Number of the newest frame (use with wait_new to ask for a frame newer than now)."""
        return self._seq

    def isOpened(self) -> bool:
        return self._seq > 0

    def release(self):
        self._stop = True
        with self._cond:
            self._cond.notify_all()

    def describe(self) -> str:
        return f"{self.kind} {self.name}"


class MjpegSource(LatestFrameSource):
    """multipart/x-mixed-replace stream of JPEGs over HTTP.

    The reader must always drain the socket faster than the camera fills it, or frames
    queue up in the network buffers and the picture falls seconds behind. So it reads
    in large pieces (few Python calls per frame), keeps the receive buffer small (a
    backlog cannot grow), and only ever keeps the newest complete frame.
    """

    kind = "mjpeg"
    READ_SIZE = 1 << 20
    RECV_BUFFER = 512 * 1024

    def __init__(self, url: str):
        super().__init__(url)
        self.url = url
        self._scan = 0
        self._start(self._run)

    def _tune_socket(self, response):
        try:
            conn = getattr(response.raw, "connection", None) or getattr(response.raw, "_connection", None)
            sock = getattr(conn, "sock", None)
            if sock is not None:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, self.RECV_BUFFER)
        except Exception:
            pass                               # only a tuning step

    def _run(self):
        import requests

        session = requests.Session()
        session.trust_env = False            # a camera on the local network is never behind the system proxy
        backoff = 0.5
        while not self._stop:
            try:
                with session.get(self.url, stream=True, timeout=(4, 8)) as r:
                    r.raise_for_status()
                    self._tune_socket(r)
                    self.connected, self.error, backoff = True, "", 0.5
                    raw = r.raw
                    read1 = getattr(raw, "read1", None)
                    buf = bytearray()
                    self._scan = 0
                    while not self._stop:
                        chunk = read1(self.READ_SIZE) if read1 else raw.read(65536)
                        if not chunk:
                            break
                        buf += chunk
                        self._extract(buf)
            except Exception as e:  # network errors: reconnect
                self.error = f"{type(e).__name__}: {e}"
            self.connected = False
            if self._stop:
                return
            time.sleep(backoff)
            backoff = min(backoff * 2, 5.0)

    def _extract(self, buf: bytearray):
        newest, sent = None, None
        while True:
            soi = buf.find(b"\xff\xd8")
            if soi < 0:
                del buf[:max(0, len(buf) - 512)]     # keep the part headers that may already be here
                self._scan = 0
                break
            head = bytes(buf[max(0, soi - 400):soi])
            m = None
            for m in _CLEN.finditer(head):
                pass
            if m is not None:
                n = int(m.group(1))
                if len(buf) < soi + n:
                    break
                end = soi + n
            else:
                eoi = buf.find(b"\xff\xd9", max(soi + 2, self._scan))
                if eoi < 0:
                    self._scan = max(soi + 2, len(buf) - 1)   # do not rescan what was already searched
                    break
                end = eoi + 2
            ms = _SENT.search(head)
            sent = float(ms.group(1)) if ms else None
            newest = bytes(buf[soi:end])
            del buf[:end]
            self._scan = 0
            self._note_arrival()
        if newest is not None:
            self._publish(newest, counted=True, sent=sent)
        if len(buf) > 30_000_000:
            buf.clear()
            self._scan = 0


class SnapshotSource(LatestFrameSource):
    """Polls a URL that returns one JPEG per request (IP Webcam /shot.jpg)."""

    kind = "snapshot"

    def __init__(self, url: str, interval: float = 0.0):
        super().__init__(url)
        self.url, self.interval = url, interval
        self._start(self._run)

    def _run(self):
        import requests

        session = requests.Session()
        session.trust_env = False
        while not self._stop:
            try:
                r = session.get(self.url, timeout=3)
                if r.status_code == 200 and r.content[:2] == b"\xff\xd8":
                    self.connected, self.error = True, ""
                    self._publish(r.content)
                    if self.interval:
                        time.sleep(self.interval)
                    continue
                self.error = f"HTTP {r.status_code}"
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"
            self.connected = False
            time.sleep(0.5)


class OpenCVSource(LatestFrameSource):
    """RTSP / webcam / anything else OpenCV opens. Keeps reading so the buffer stays empty."""

    kind = "opencv"

    def __init__(self, src):
        super().__init__(src)
        self.src = src
        self._start(self._run)

    def _open(self):
        if isinstance(self.src, str) and self.src.lower().startswith("rtsp"):
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS",
                                  "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0")
        cap = cv2.VideoCapture(self.src)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _run(self):
        backoff = 0.5
        while not self._stop:
            cap = self._open()
            if cap.isOpened():
                self.connected, self.error, backoff = True, "", 0.5
                while not self._stop:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    self._publish(frame)
            else:
                self.error = "cannot open"
            cap.release()
            self.connected = False
            if self._stop:
                return
            time.sleep(backoff)
            backoff = min(backoff * 2, 5.0)


class VideoFileSource(LatestFrameSource):
    """Plays a video file at its real speed, like a live camera (frames can be skipped)."""

    kind = "file"

    def __init__(self, path: str, loop: bool = False, speed: float = 1.0):
        super().__init__(path)
        self.path, self.loop, self.speed = str(path), loop, speed
        self.video_time = 0.0
        self._start(self._run)

    def _run(self):
        while not self._stop:
            cap = cv2.VideoCapture(self.path)
            if not cap.isOpened():
                self.error = "cannot open"
                self.ended = True
                return
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            self.connected = True
            t0, i = time.monotonic(), 0
            while not self._stop:
                ok, frame = cap.read()
                if not ok:
                    break
                due = t0 + i / (fps * self.speed)
                delay = due - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                self.video_time = i / fps
                self._publish(frame)
                i += 1
            cap.release()
            if not self.loop:
                break
        self.connected = False
        self.ended = True
        with self._cond:
            self._cond.notify_all()


class ImageSource(LatestFrameSource):
    """A still picture served as if it were a camera (for tests)."""

    kind = "image"

    def __init__(self, path: str, fps: float = 10.0):
        super().__init__(path)
        self._frame = cv2.imread(str(path))
        if self._frame is None:
            raise FileNotFoundError(path)
        self._interval = 1.0 / fps
        self.connected = True
        self._start(self._run)

    def _run(self):
        while not self._stop:
            self._publish(self._frame)
            time.sleep(self._interval)


def _make(spec) -> LatestFrameSource:
    if isinstance(spec, LatestFrameSource):          # already built (e.g. a looping video file)
        return spec
    if isinstance(spec, int) or (isinstance(spec, str) and spec.isdigit()):
        return OpenCVSource(int(spec))
    s = str(spec)
    low = s.lower()
    if low.startswith(("http://", "https://")):
        path = low.split("?", 1)[0]
        if path.endswith((".jpg", ".jpeg")):
            return SnapshotSource(s)
        if path.count("/") <= 2 or path.endswith("/"):   # bare http://host:port -> IP Webcam default
            s = s.rstrip("/") + "/video"
        if path.endswith((".m3u8", ".mp4", ".sdp")):
            return OpenCVSource(s)
        return MjpegSource(s)
    if low.startswith(("rtsp://", "rtmp://", "udp://", "tcp://")):
        return OpenCVSource(s)
    p = Path(s)
    if p.exists():
        return ImageSource(s) if p.suffix.lower() in IMAGE_EXT else VideoFileSource(s)
    return OpenCVSource(s)


class FailoverSource:
    """Tries several sources in order; moves on when the current one stays silent."""

    def __init__(self, candidates, first_frame_timeout: float = 6.0, failover_after: float = 20.0, log=print):
        self.candidates = list(candidates)
        self.first_frame_timeout = first_frame_timeout
        self.failover_after = failover_after
        self.log = log
        self.index = -1
        self.current: LatestFrameSource | None = None
        self._seq_base = 0
        self._switch(initial=True)

    def _switch(self, initial=False):
        n = len(self.candidates)
        for step in range(1, n + 1):
            i = (self.index + step) % n
            if self.current is not None:
                self._seq_base += self.current._seq
                self.current.release()
                self.current = None
            src = _make(self.candidates[i])
            self.log(f"[stream] trying {src.describe()} ...")
            frame, *_ = src.wait_new(0, self.first_frame_timeout)
            if frame is not None:
                self.index, self.current = i, src
                self.log(f"[stream] using {src.describe()}  ({frame.shape[1]}x{frame.shape[0]})")
                return True
            self.log(f"[stream] no picture from {src.describe()} {('(' + src.error + ')') if src.error else ''}")
            src.release()
        if initial:
            raise ConnectionError("no video source gave a picture: " + ", ".join(map(str, self.candidates)))
        return False

    def wait_new(self, last_seq: int = 0, timeout: float = 1.0):
        if self.current is None or (self.current.age() > self.failover_after and not self.current.ended):
            self.log("[stream] source is silent, looking for another one")
            if not self._switch():
                time.sleep(1.0)
                return None, last_seq, 0.0, 0.0
        frame, seq, tm, tw = self.current.wait_new(max(0, last_seq - self._seq_base), timeout)
        if frame is None:
            return None, last_seq, 0.0, 0.0
        return frame, seq + self._seq_base, tm, tw

    def read(self, wait: float = 0.0):
        return self.current.read(wait) if self.current else (False, None)

    def age(self):
        return self.current.age() if self.current else float("inf")

    def seq(self) -> int:
        return (self.current.seq() + self._seq_base) if self.current else self._seq_base

    @property
    def connected(self):
        return bool(self.current and self.current.connected)

    @property
    def ended(self):
        return bool(self.current and self.current.ended)

    @property
    def fps(self):
        return self.current.fps if self.current else 0.0

    @property
    def longest_gap(self):
        return self.current.longest_gap if self.current else 0.0

    def sent_for(self, seq: int):
        return self.current.sent_for(seq - self._seq_base) if self.current else None

    def describe(self):
        return self.current.describe() if self.current else "no source"

    def isOpened(self):
        return self.current is not None

    def release(self):
        if self.current is not None:
            self.current.release()


def open_source(spec, **kw) -> FailoverSource:
    """spec: one source or a list of sources to try in order."""
    candidates = list(spec) if isinstance(spec, (list, tuple)) else [spec]
    return FailoverSource(candidates, **kw)


def grab_one(spec, timeout: float = 8.0):
    """Return a single frame from a source, then close it."""
    p = Path(str(spec)) if not isinstance(spec, (list, tuple)) else None
    if p is not None and p.exists() and p.suffix.lower() in IMAGE_EXT:
        frame = cv2.imread(str(p))
        if frame is None:
            raise IOError(f"cannot read {p}")
        return frame
    src = open_source(spec, first_frame_timeout=timeout, log=lambda *_: None)
    try:
        ok, frame = src.read(wait=timeout)
        if not ok:
            raise ConnectionError(f"no picture from {spec}")
        return frame
    finally:
        src.release()
