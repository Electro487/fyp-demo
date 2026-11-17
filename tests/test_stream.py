"""Checks for the frame sources: MJPEG parsing, failover, file playback.

Run:  venv\\Scripts\\python.exe tests\\test_stream.py
No camera or network is needed (one test starts a tiny local MJPEG server).
"""
from __future__ import annotations

import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from detection.stream import ImageSource, MjpegSource, VideoFileSource, grab_one, open_source  # noqa: E402

DEAD = "http://127.0.0.1:9/video"     # nothing listens on port 9


def jpeg(value: int, size=(64, 48)) -> bytes:
    img = np.full((size[1], size[0], 3), value, np.uint8)
    cv2.putText(img, str(value), (5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255 - value,) * 3, 2)
    return cv2.imencode(".jpg", img)[1].tobytes()


def multipart(frames, with_length=True, sent=None) -> bytes:
    out = b""
    for i, f in enumerate(frames):
        out += b"--frame\r\nContent-Type: image/jpeg\r\n"
        if sent is not None:
            out += b"X-Sent: " + repr(sent + i).encode() + b"\r\n"
        if with_length:
            out += b"Content-Length: " + str(len(f)).encode() + b"\r\n"
        out += b"\r\n" + f + b"\r\n"
    return out


def feed(src, data: bytes, chunk: int):
    """Push bytes through the parser in pieces, as the network would deliver them."""
    buf = bytearray()
    for i in range(0, len(data), chunk):
        buf += data[i:i + chunk]
        src._extract(buf)
    return buf


def brightness(frame) -> int:
    return int(round(float(frame[2:6, 50:60].mean())))


def test_mjpeg_parser_with_and_without_length():
    frames = [jpeg(v) for v in (40, 90, 140, 200)]
    for with_length in (True, False):
        for chunk in (7, 100, 1000, 10 ** 6):
            src = MjpegSource(DEAD)
            try:
                feed(src, multipart(frames, with_length), chunk)
                img, seq, _, _ = src.latest()
                assert img is not None and abs(brightness(img) - 200) <= 3, (with_length, chunk, brightness(img))
                assert src.frames >= 1 and len(src._arrivals) == 4, (with_length, chunk, len(src._arrivals))
            finally:
                src.release()


def test_mjpeg_parser_keeps_only_the_newest_and_survives_junk():
    src = MjpegSource(DEAD)
    try:
        data = b"garbage before" + multipart([jpeg(30)]) + b"\x00\x01junk\xff" + multipart([jpeg(120), jpeg(220)])
        feed(src, data, 10 ** 6)                      # all three arrive in one piece
        img, seq, _, _ = src.latest()
        assert abs(brightness(img) - 220) <= 3
        assert seq == 1, seq                          # one publish: the two older frames were skipped unseen
        half = multipart([jpeg(60)])
        buf = feed(src, half[:len(half) // 2], 10 ** 6)   # an incomplete frame must not be published
        assert src.latest()[1] == 1
        buf += half[len(half) // 2:]
        src._extract(buf)
        assert src.latest()[1] == 2 and abs(brightness(src.latest()[0]) - 60) <= 3
    finally:
        src.release()


def test_sender_time_stays_with_its_frame():
    src = MjpegSource(DEAD)
    try:
        feed(src, multipart([jpeg(50), jpeg(150)], sent=1000.5), 10 ** 6)
        _, seq, _, _ = src.latest()
        assert src.sent_for(seq) == 1001.5 and src.sent_for(seq - 1) is None
    finally:
        src.release()


def test_wait_new_blocks_until_a_frame_comes():
    tmp = ROOT / "results" / "cache"
    tmp.mkdir(parents=True, exist_ok=True)
    path = tmp / "_test_frame.png"
    cv2.imwrite(str(path), np.full((48, 64, 3), 77, np.uint8))
    src = ImageSource(str(path), fps=20)
    try:
        f, seq, tm, tw = src.wait_new(0, 2.0)
        assert f is not None and seq >= 1
        t0 = time.monotonic()
        f2, seq2, _, _ = src.wait_new(seq, 2.0)
        assert seq2 > seq and time.monotonic() - t0 < 0.5
        time.sleep(1.0)
        assert 10 < src.fps < 30, src.fps
        assert src.wait_new(src.seq() + 10 ** 6, 0.1)[0] is None      # nothing that new: times out
    finally:
        src.release()


def test_failover_skips_a_dead_source():
    path = ROOT / "results" / "cache" / "_test_frame.png"
    cv2.imwrite(str(path), np.full((48, 64, 3), 77, np.uint8))
    logs = []
    src = open_source([DEAD, str(path)], first_frame_timeout=1.5, log=logs.append)
    try:
        ok, frame = src.read(wait=2.0)
        assert ok and frame.shape == (48, 64, 3)
        assert "image" in src.describe() and any("no picture" in m for m in logs), logs
    finally:
        src.release()
    try:
        open_source([DEAD], first_frame_timeout=1.0, log=lambda *_: None)
        raise AssertionError("a dead source must raise")
    except ConnectionError:
        pass


def test_video_file_plays_in_real_time():
    path = ROOT / "results" / "cache" / "_test_clip.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (320, 240))
    for i in range(40):                                # 2 seconds at 20 fps
        w.write(np.full((240, 320, 3), 5 * i, np.uint8))
    w.release()
    src = VideoFileSource(str(path))
    try:
        t0 = time.monotonic()
        seq, n = 0, 0
        while True:
            f, seq, _, _ = src.wait_new(seq, 1.0)
            if f is None:
                break
            n += 1
        took = time.monotonic() - t0
        assert src.ended and 30 <= n <= 40 and 1.6 < took < 3.6, (n, took)
    finally:
        src.release()
    assert grab_one(str(path)).shape == (240, 320, 3)


def test_real_http_stream_end_to_end():
    """A tiny MJPEG server on localhost, read through the same code as the phone stream."""
    frames = [jpeg(v, (320, 240)) for v in range(20, 220, 10)]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace;boundary=frame")
            self.end_headers()
            try:
                for f in frames * 3:
                    self.wfile.write(multipart([f]))
                    self.wfile.flush()
                    time.sleep(0.02)
            except OSError:
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    src = open_source(f"http://127.0.0.1:{server.server_address[1]}/video", log=lambda *_: None)
    try:
        seen, seq = set(), 0
        end = time.monotonic() + 3.0
        while time.monotonic() < end and len(seen) < 15:
            f, seq, _, _ = src.wait_new(seq, 0.5)
            if f is not None:
                assert f.shape == (240, 320, 3)
                seen.add(round(brightness(f) / 10))
        assert len(seen) >= 15, sorted(seen)
        assert 20 < src.fps < 80, src.fps
    finally:
        src.release()
        server.shutdown()


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
