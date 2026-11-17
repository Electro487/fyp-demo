"""Record a test clip from the phone stream (the raw picture, nothing drawn on it).

  venv\\Scripts\\python.exe tools\\record_clip.py --seconds 180 --out clips\\class_test1.mp4

Use it for the field test: record the real class from the mounted phone, then run
  venv\\Scripts\\python.exe detection\\detector.py --source clips\\class_test1.mp4
or the test tools on it. Clips are kept out of git (they show people).

The clip is written at a fixed frame rate (--fps, default 15) in real time: if the
stream is slower, frames repeat; if it is faster, the newest frame is taken.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from detection.settings import load_settings  # noqa: E402
from detection.stream import open_source  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", help="stream URL / webcam index (default: config/settings.json)")
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--out", default=None, help="default clips/clip_<date>_<time>.mp4")
    args = ap.parse_args()

    out = Path(args.out) if args.out else ROOT / "clips" / time.strftime("clip_%Y%m%d_%H%M%S.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    src = open_source(args.source if args.source is not None else load_settings()["stream"]["urls"])
    ok, frame = src.read(wait=8.0)
    if not ok:
        sys.exit("no picture from the source")
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
    n = int(args.seconds * args.fps)
    start = time.monotonic()
    started_wall = time.time()
    print(f"recording {args.seconds:.0f} s at {args.fps:.0f} fps, {w}x{h}, from {src.describe()}  (Ctrl+C to stop early)")
    written = 0
    try:
        for i in range(n):
            delay = start + i / args.fps - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            ok, frame = src.read()
            if ok and frame.shape[:2] == (h, w):
                writer.write(frame)
                written += 1
            if i and i % int(args.fps * 10) == 0:
                print(f"  {i / args.fps:.0f} s, stream {src.fps:.0f} fps")
    except KeyboardInterrupt:
        pass
    writer.release()
    src.release()
    out.with_suffix(".json").write_text(json.dumps({
        "source": src.describe(), "fps": args.fps, "frames": written, "size": [w, h],
        "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(started_wall))}, indent=1), encoding="utf-8")
    print(f"saved {out} ({written} frames, {written / args.fps:.0f} s)")


if __name__ == "__main__":
    main()
