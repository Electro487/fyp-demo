"""A stand-in for the phone: serves a video file as an MJPEG stream, like IP Webcam does.

  venv\\Scripts\\python.exe tools\\mjpeg_sim_server.py
  then:  venv\\Scripts\\python.exe detection\\detector.py --source http://localhost:8090/video ^
             --calibration config\\calibration.ai_test.json --no-send

Endpoints:
  /video     multipart MJPEG stream (what the detector reads)
  /shot.jpg  the current frame as one JPEG
  /info      JSON: when playback started (wall clock), frame rates, whether it has ended

The clip starts playing when the first viewer asks for /video, runs in real time and
stops on its last frame (use --loop to repeat). --fps sets how many frames per second
are SENT; a 10 fps clip sent at 30 fps repeats each frame, like a 30 fps camera
looking at a slow scene.
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

import cv2  # noqa: E402

BOUNDARY = b"Ba4oTvQMY8ew04N8dcnM"


class Player:
    """Plays the clip on the wall clock; holds the current frame as JPEG bytes."""

    def __init__(self, video: str, out_fps: float, quality: int = 80, loop: bool = False):
        self.video, self.out_fps, self.quality, self.loop = video, out_fps, quality, loop
        cap = cv2.VideoCapture(video)
        if not cap.isOpened():
            raise FileNotFoundError(video)
        self.video_fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
        self.frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, first = cap.read()
        cap.release()
        self.jpeg = cv2.imencode(".jpg", first, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
        self.seq = 0
        self.t0 = None
        self.ended = False
        self.cond = threading.Condition()
        self._started = False

    def start(self):
        with self.cond:
            if self._started:
                return
            self._started = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            cap = cv2.VideoCapture(self.video)
            self.t0 = time.time()
            start = time.monotonic()
            index = -1
            tick = 0
            while True:
                due = start + tick / self.out_fps
                delay = due - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                want = int((time.monotonic() - start) * self.video_fps)
                if want >= self.frames:
                    break
                frame = None
                while index < want:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    index += 1
                if frame is not None:
                    jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])[1].tobytes()
                else:
                    jpeg = self.jpeg
                with self.cond:
                    self.jpeg = jpeg
                    self.seq += 1
                    self.cond.notify_all()
                tick += 1
            cap.release()
            if not self.loop:
                with self.cond:
                    self.ended = True
                    self.cond.notify_all()
                return

    def info(self) -> dict:
        return {"t0": self.t0, "video_fps": self.video_fps, "out_fps": self.out_fps, "frames": self.frames,
                "duration_s": self.frames / self.video_fps, "started": self.t0 is not None, "ended": self.ended}


def make_handler(player: Player):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/info":
                body = json.dumps(player.info()).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/shot.jpg":
                with player.cond:
                    body = player.jpeg
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/video":
                player.start()
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace;boundary=" + BOUNDARY.decode())
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                last = -1
                try:
                    while True:
                        with player.cond:
                            player.cond.wait_for(lambda: player.seq != last or player.ended, timeout=2.0)
                            if player.seq == last:
                                if player.ended:
                                    break
                                continue
                            last, body = player.seq, player.jpeg
                        self.wfile.write(b"--" + BOUNDARY + b"\r\nContent-Type: image/jpeg\r\nX-Sent: "
                                         + repr(time.time()).encode() + b"\r\nContent-Length: "
                                         + str(len(body)).encode() + b"\r\n\r\n" + body + b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionError, OSError):
                    pass
            else:
                self.send_error(404)

    return Handler


def serve(video: str, port: int = 8090, out_fps: float = 30.0, loop: bool = False, quality: int = 80):
    player = Player(video, out_fps, quality, loop)
    server = ThreadingHTTPServer(("0.0.0.0", port), make_handler(player))
    server.daemon_threads = True
    return server, player


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default=str(ROOT / "results" / "step6_sim" / "sim.mp4"))
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--fps", type=float, default=30.0, help="frames sent per second")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--quality", type=int, default=80)
    args = ap.parse_args()
    try:
        server, player = serve(args.video, args.port, args.fps, args.loop, args.quality)
    except FileNotFoundError:
        sys.exit(f"cannot open {args.video} (make it with tools\\make_sim_sequence.py)")
    print(f"serving {args.video} at http://localhost:{args.port}/video  ({player.video_fps:.0f} fps clip sent at {args.fps:.0f} fps)",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
