"""Live seat detector: phone stream in, seat states out.

  venv\\Scripts\\python.exe detection\\detector.py                  (phone stream from config/settings.json, with a window)
  venv\\Scripts\\python.exe detection\\detector.py --headless       (no window: least delay, for long runs)
  venv\\Scripts\\python.exe detection\\detector.py --source my_clip.mp4
  venv\\Scripts\\python.exe detection\\detector.py --no-send        (do not connect to the backend)

How it runs:
  * a reader thread pulls frames from the phone and keeps only the newest one,
  * this loop takes the newest frame, finds people and bags, updates the 32 seat states,
  * seat changes are handed to the sender (its own thread, never blocks this loop);
    the first full state is sent only once the states have settled (about 6 s of
    watching), until then the status is "starting",
  * a background check notices if the camera moved and re-fits the seat layout.

Status sent to the backend: starting, live, camera_lost, misaligned (see PROTOCOL.md).

Needs config/calibration.json (make it once with detection\\calibrate_layout.py).
Press Q in the window, or Ctrl+C, to stop.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from detection import draw  # noqa: E402
from detection.align import AutoAligner  # noqa: E402
from detection.engine import Engine  # noqa: E402
from detection.layout import CALIBRATION_PATH, load_calibration  # noqa: E402
from detection.pipeline import SeatPipeline  # noqa: E402
from detection.settings import load_settings  # noqa: E402
from detection.state import STATE_CODE  # noqa: E402
from detection.stream import VideoFileSource, open_source  # noqa: E402
from detection.winperf import keep_fast  # noqa: E402


class Stats:
    """Rolling numbers for the console line and the benchmark."""

    def __init__(self, window: int = 300):
        self.pickup_ms = deque(maxlen=window)    # frame arrived -> loop took it
        self.process_ms = deque(maxlen=window)   # models + seat logic
        self.latency_ms = deque(maxlen=window)   # frame arrived -> seat states updated
        self.times = deque(maxlen=window)
        self.frames = 0
        self.first_t = None
        self.last_t = None
        self.held = 0                            # frames on which the seat states were frozen
        self.all_latency = []
        self.all_pickup = []
        self.transport_ms = []                   # sender's send time -> arrival (test server only)

    def add(self, now, pickup, process, latency, held=False, transport=None):
        self.frames += 1
        self.first_t = now if self.first_t is None else self.first_t
        self.last_t = now
        self.held += bool(held)
        self.times.append(now)
        self.pickup_ms.append(pickup)
        self.process_ms.append(process)
        self.latency_ms.append(latency)
        self.all_latency.append(latency)
        self.all_pickup.append(pickup)
        if transport is not None:
            self.transport_ms.append(transport)

    def fps(self) -> float:
        if len(self.times) < 2:
            return 0.0
        return (len(self.times) - 1) / max(1e-6, self.times[-1] - self.times[0])

    @staticmethod
    def _pct(values, q):
        return float(np.percentile(np.asarray(values), q)) if len(values) else 0.0

    def summary(self) -> dict:
        out = {}
        if self.transport_ms:
            out = {"stream_delay_ms_median": round(self._pct(self.transport_ms, 50), 1),
                   "stream_delay_ms_p95": round(self._pct(self.transport_ms, 95), 1)}
        span = (self.last_t - self.first_t) if self.frames > 1 else 0.0
        return {"frames": self.frames, "frames_held": self.held,
                "processed_fps": round((self.frames - 1) / span, 1) if span > 0 else 0.0, **out,
                "process_ms_median": round(self._pct(self.process_ms, 50), 1),
                "pickup_ms_median": round(self._pct(self.all_pickup, 50), 1),
                "pickup_ms_p95": round(self._pct(self.all_pickup, 95), 1),
                "frame_to_state_ms_median": round(self._pct(self.all_latency, 50), 1),
                "frame_to_state_ms_p95": round(self._pct(self.all_latency, 95), 1),
                "frame_to_state_ms_max": round(max(self.all_latency), 1) if self.all_latency else 0.0}


class Detector:
    def __init__(self, source, calibration, settings: dict | None = None, publisher=None, log=print,
                 max_fps: float | None = None, device=None, engine: Engine | None = None,
                 settle_s: float | None = None):
        # Let the stream reader thread get the interpreter quickly while this thread is
        # busy (default hand-over is 5 ms; the reader needs many small turns per frame).
        sys.setswitchinterval(0.001)
        self.settings = settings or load_settings()
        self.log = log
        self.src = source
        self.publisher = publisher
        self.engine = engine or Engine(device=device, **self.settings["model"])
        self.pipe = SeatPipeline(self.engine, calibration, self.settings, log)
        pipe_cfg = self.settings.get("pipeline", {})
        self.max_fps = pipe_cfg.get("max_fps", 0) if max_fps is None else max_fps
        self.camera_lost_after = pipe_cfg.get("camera_lost_after_s", 3.0)
        # Every seat starts VACANT and needs time to become OCCUPIED (occupy_after_s) or
        # ITEM (item_after_s, checked once per item_every_s). Until that much watching
        # is done, the states are not sent: after a restart the backend would otherwise
        # show every occupied seat as empty for a few seconds.
        if settle_s is None:
            lg = self.settings.get("logic", {})
            settle_s = max(lg.get("occupy_after_s", 2.0), lg.get("item_after_s", 5.0) + lg.get("item_every_s", 1.0))
        self.settle_s = settle_s
        self.watched_s = 0.0                     # seconds of frames whose seat states were not held
        self._t_prev = None
        if publisher is not None:
            publisher.set_status("starting")
        a = self.settings.get("align", {})
        self.auto = None
        if a.get("enabled", True):
            self.auto = AutoAligner(calibration, self._on_realign, check_every_s=a.get("check_every_s", 20.0),
                                    retry_s=a.get("retry_s", 2.0), tolerance=a.get("tolerance", 0.06),
                                    max_shift=a.get("max_shift", 3.0), extra_ignore=a.get("ignore", []),
                                    freeze_when_unsure=a.get("freeze_when_unsure", True), log=log)
        self.stats = Stats()
        self.status = "starting"
        self.last_result = None
        self.last_frame = None
        self.on_changes = None            # optional hook: f(changes, result, frame_wall_time)
        self._seq = 0
        self._last_t = 0.0
        self._sent_snapshot = False
        self.running = True

    # ------------------------------------------------------------------ hooks
    def _on_realign(self, calibration, report):
        self.pipe.set_calibration(calibration)

    def _set_status(self, status: str):
        if status != self.status:
            self.status = status
            self.log(f"[detector] status: {status}")
            if self.publisher is not None:
                self.publisher.set_status(status)

    @property
    def settled(self) -> bool:
        return self.watched_s >= self.settle_s

    def _current_status(self) -> str:
        if self.src.age() > self.camera_lost_after:
            return "camera_lost"
        if self.auto is not None and self.auto.state == "misaligned":
            return "misaligned"
        return "live" if self.settled else "starting"

    # ------------------------------------------------------------------ one frame
    def warmup(self, timeout: float = 10.0) -> bool:
        """Run the models once so the first real frame is not slowed by start-up work."""
        frame, *_ = self.src.wait_new(0, timeout)
        if frame is None:
            return False
        self.pipe._prepare(frame)
        self.engine.persons(frame, self.pipe.roi)
        self.engine.items(frame, self.pipe.roi)
        return True

    def step(self, timeout: float = 1.0):
        """Process the newest frame. Returns the FrameResult, or None if no new frame came."""
        frame = None
        if self.max_fps:
            # There is time to spare, so do not use a frame that has been lying around:
            # sleep until one frame interval before our slot, then take the NEXT frame.
            gap = min(0.05, 1.0 / self.src.fps) if self.src.fps > 1 else 0.0
            wait = self._last_t + 1.0 / self.max_fps - gap - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            if gap:
                frame, seq, t_frame, t_wall = self.src.wait_new(max(self._seq, self.src.seq()), 2.5 * gap)
        if frame is None:
            frame, seq, t_frame, t_wall = self.src.wait_new(self._seq, timeout)
        if frame is None:
            self._set_status(self._current_status())
            return None
        self._seq = seq
        sent = self.src.sent_for(seq) if hasattr(self.src, "sent_for") else None
        t0 = time.monotonic()
        self._last_t = t0
        if self.auto is not None:
            self.auto.probe(frame)
        hold = bool(self.auto is not None and self.auto.uncertain)
        res = self.pipe.process(frame, t_frame, hold=hold)
        if not hold and self._t_prev is not None:  # counted the way the seat states count time
            self.watched_s += min(self.pipe.states.cfg["max_dt_s"], max(0.0, t_frame - self._t_prev))
        self._t_prev = t_frame
        if self.auto is not None and self.auto.due():
            self.auto.submit(frame, [p.box for p in res.persons])
        t1 = time.monotonic()
        self.stats.add(t1, (t0 - t_frame) * 1000, (t1 - t0) * 1000, (t1 - t_frame) * 1000, hold,
                       None if sent is None else (t_wall - sent) * 1000)
        self.last_result, self.last_frame = res, frame
        if self.publisher is not None:             # states first, then the status: "live" arrives with right states
            ts_ms = int(t_wall * 1000)
            if not self._sent_snapshot:
                if self.settled:
                    self.publisher.set_snapshot(self.pipe.states.codes(), ts_ms)
                    self._sent_snapshot = True
            elif res.changes:
                self.publisher.send_changes({s: STATE_CODE[v] for s, v in res.changes}, ts_ms)
        self._set_status(self._current_status())
        if res.changes:
            c = res.counts()
            stamp = time.strftime("%H:%M:%S", time.localtime(t_wall))
            totals = f"(occupied {c['OCCUPIED']}, item {c['ITEM']}, vacant {c['VACANT']})"
            if len(res.changes) <= 4:
                for seat, state in res.changes:
                    self.log(f"[{stamp}] {seat} -> {state}   {totals}")
            else:                                  # e.g. the first seconds after start: one line, not 25
                by_state = {}
                for seat, state in res.changes:
                    by_state.setdefault(state, []).append(seat)
                parts = "; ".join(f"{state}: {' '.join(seats)}" for state, seats in by_state.items())
                self.log(f"[{stamp}] {len(res.changes)} seats changed -> {parts}   {totals}")
            if self.on_changes is not None:
                self.on_changes(res.changes, res, t_wall)
        return res

    # ------------------------------------------------------------------ loop
    def render(self, frame, res):
        vis = draw.draw_layout(frame.copy(), self.pipe.seats, res.states)
        draw.draw_people(vis, res.persons, {i: (info.seat or info.reject or "") for i, info in enumerate(res.infos)})
        draw.draw_items(vis, res.items)
        c = res.counts()
        s = self.stats
        lines = [f"occupied {c['OCCUPIED']}   item {c['ITEM']}   vacant {c['VACANT']}",
                 f"{s.fps():.1f} fps   {np.median(s.process_ms) if s.process_ms else 0:.0f} ms/frame   "
                 f"frame-to-state {np.median(s.latency_ms) if s.latency_ms else 0:.0f} ms   {self.status}"]
        if self.auto is not None and self.auto.uncertain:
            lines.append("camera moved or not matched yet: seat states are held")
        return draw.hud(vis, lines)

    def run(self, seconds: float | None = None, headless: bool = True, close: bool = True):
        win = "Seat detector (Q to quit)"
        if not headless:
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        if not self.stats.frames:
            self.log(f"[detector] source: {self.src.describe()}")
            if not self.warmup():
                self.log("[detector] no picture yet, still waiting ...")
        start = time.monotonic()
        last_line = start
        try:
            while self.running:
                res = self.step()
                now = time.monotonic()
                if seconds is not None and now - start >= seconds:
                    break
                if getattr(self.src, "ended", False) and res is None:
                    self.log("[detector] end of the video file")
                    break
                if not headless:
                    if res is not None:
                        cv2.imshow(win, self.render(self.last_frame, res))
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
                if now - last_line >= 10.0 and self.stats.frames:
                    last_line = now
                    s = self.stats
                    self.log(f"[detector] {s.fps():.1f} fps, {np.median(s.process_ms):.0f} ms per frame, "
                             f"frame-to-state {np.median(s.latency_ms):.0f} ms, stream {self.src.fps:.0f} fps, {self.status}")
        except KeyboardInterrupt:
            self.log("[detector] stopping")
        finally:
            if close:
                self.close()
            if not headless:
                cv2.destroyAllWindows()

    def close(self):
        self.running = False
        self.src.release()
        if self.publisher is not None:
            self.publisher.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="stream URL, webcam index or video file (default: config/settings.json)")
    ap.add_argument("--calibration", default=None, help="default config/calibration.json")
    ap.add_argument("--settings", default=None)
    ap.add_argument("--headless", action="store_true", help="no window")
    ap.add_argument("--no-send", action="store_true", help="do not connect to the backend")
    ap.add_argument("--max-fps", type=float, default=None, help="process at most this many frames per second (0 = no limit)")
    ap.add_argument("--seconds", type=float, default=None, help="stop after this many seconds")
    ap.add_argument("--device", default=None, help="'cpu' or a GPU index")
    ap.add_argument("--loop", action="store_true", help="play a video file over and over (demos with a short clip)")
    args = ap.parse_args()

    st = load_settings(args.settings)
    keep_fast(print)       # a laptop slows background programs down: opt out
    cal_path = Path(args.calibration) if args.calibration else CALIBRATION_PATH
    if not cal_path.exists() and not (ROOT / cal_path).exists():
        sys.exit(f"No calibration at {cal_path}.\nMark the benches first:  venv\\Scripts\\python.exe detection\\calibrate_layout.py")
    cal = load_calibration(cal_path)
    source = args.source if args.source is not None else st["stream"]["urls"]
    if not source:
        sys.exit("No video source. Put the phone's stream URL in config/settings.json (stream.urls) or pass --source.")
    if args.loop:
        if not (isinstance(source, str) and Path(source).is_file()):
            sys.exit("--loop works with a video file only")
        source = VideoFileSource(source, loop=True)
    try:
        src = open_source(source)
    except ConnectionError as e:
        sys.exit(f"{e}\nIs the phone's camera app streaming, and is the phone on the same Wi-Fi?")

    publisher = None
    if not args.no_send:
        from detection.transport import make_publisher

        publisher = make_publisher(st, cal.layout)
    device = args.device if args.device in (None, "cpu") else int(args.device)
    det = Detector(src, cal, st, publisher, max_fps=args.max_fps, device=device)
    det.run(seconds=args.seconds, headless=args.headless)
    print("[detector] summary:", det.stats.summary())


if __name__ == "__main__":
    main()
