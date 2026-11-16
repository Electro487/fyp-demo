"""Run the detector on images, a video file or a stream and save what it saw.

For every frame it saves an annotated picture and one JSON summary. If the image has
hand-checked ground truth (tests/ground_truth.json) it also scores the result.
With --calibration it runs the full seat pipeline and reports the state of each seat.

Examples (run from the repo root):
  venv\\Scripts\\python.exe tools\\run_on_image.py --source images --name step1_baseline ^
        --person-model yolov8n.pt --imgsz 640 --conf 0.4
  venv\\Scripts\\python.exe tools\\run_on_image.py --source images\\aeb6d06a-8bd5-427e-ae50-4d2545d0aa70.png ^
        --calibration config\\calibration.ai_test.json --name seats_ai
  venv\\Scripts\\python.exe tools\\run_on_image.py --source my_clip.mp4 --calibration config\\calibration.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from detection import draw  # noqa: E402
from detection.engine import Engine  # noqa: E402
from detection.evaluate import (GT_SEATS_PATH, load_ground_truth, score_bags, score_people,  # noqa: E402
                                score_seats)

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_sources(source: str):
    p = Path(source)
    if p.is_dir():
        return [f for f in sorted(p.iterdir()) if f.suffix.lower() in IMAGE_EXT], "images"
    if p.is_file() and p.suffix.lower() in IMAGE_EXT:
        return [p], "images"
    return [source], "video"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="image, folder of images, video file or stream URL")
    ap.add_argument("--name", default="run", help="results are written to results/<name>/")
    ap.add_argument("--person-model", default=None, help="weights for people (pose or detection model)")
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--item-model", default=None, help="COCO detection weights used to find bags")
    ap.add_argument("--item-imgsz", type=int, default=None)
    ap.add_argument("--item-conf", type=float, default=None)
    ap.add_argument("--no-items", action="store_true", help="do not run the bag detector")
    ap.add_argument("--calibration", default=None, help="calibration file: enables seat states")
    ap.add_argument("--settings", default=None, help="settings file (default config/settings.json)")
    ap.add_argument("--device", default=None, help="'cpu' or a GPU index. Default: GPU if present")
    ap.add_argument("--every", type=int, default=1, help="video: process every Nth frame")
    ap.add_argument("--max-frames", type=int, default=0, help="video: stop after N processed frames")
    ap.add_argument("--no-images", action="store_true", help="do not save annotated pictures")
    return ap.parse_args()


def build(args):
    """Return (engine, pipeline or None, description dict)."""
    from detection.settings import load_settings

    st = load_settings(args.settings)
    m = st["model"]
    if args.person_model:
        m["person_model"] = args.person_model
    if args.imgsz:
        m["person_imgsz"] = args.imgsz
    if args.conf is not None:
        m["person_conf"] = args.conf
    if args.item_model:
        m["item_model"] = args.item_model
    if args.item_imgsz:
        m["item_imgsz"] = args.item_imgsz
    if args.item_conf is not None:
        m["item_conf"] = args.item_conf
    if args.no_items:
        m["item_model"] = None
    device = args.device
    if device not in (None, "cpu"):
        device = int(device)
    engine = Engine(device=device, **m)
    pipeline = None
    if args.calibration:
        from detection.layout import load_calibration
        from detection.pipeline import SeatPipeline

        pipeline = SeatPipeline(engine, load_calibration(args.calibration), st)
    desc = dict(m)
    desc["device"] = str(engine.device)
    desc["half"] = engine.half
    return engine, pipeline, desc


def main():
    args = parse_args()
    out_dir = ROOT / "results" / args.name
    img_dir = out_dir / "img"
    img_dir.mkdir(parents=True, exist_ok=True)

    engine, pipeline, desc = build(args)
    gt_all = load_ground_truth()
    gt_seats = json.loads(GT_SEATS_PATH.read_text(encoding="utf-8"))["images"] if GT_SEATS_PATH.exists() else {}
    sources, kind = list_sources(args.source)
    summary = {"name": args.name, "source": args.source, "config": desc, "frames": []}

    if kind == "images":
        warm = cv2.imread(str(sources[0]))
        engine.persons(warm)  # first call loads CUDA kernels; keep it out of the timing
        engine.items(warm)
        for path in sources:
            frame = cv2.imread(str(path))
            if frame is None:
                print(f"cannot read {path}")
                continue
            entry = process(frame, path.name, engine, pipeline, gt_all.get(path.name), gt_seats.get(path.name),
                            None if args.no_images else img_dir / (path.stem + ".jpg"), still=True)
            summary["frames"].append(entry)
            print(describe(entry))
    else:
        run_video(args, sources[0], engine, pipeline, img_dir, summary)

    summary["totals"] = totals(summary["frames"])
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("\nTOTALS", json.dumps(summary["totals"]))
    print(f"saved {out_dir}")


def process(frame, name, engine, pipeline, gt, gt_seat, save_to, still=False, t=None):
    vis = None if save_to is None else frame.copy()
    entry = {"image": name}
    if pipeline is not None:
        res = pipeline.settle(frame) if still else pipeline.process(frame, t)
        persons, items = res.persons, res.items
        entry["seats"] = res.states
        entry["ms"] = res.ms
        entry["counts"] = res.counts()
        if vis is not None:
            draw.draw_layout(vis, pipeline.seats, res.states)
        if gt_seat is not None:
            entry["seat_score"] = score_seats(res.states, gt_seat["seats"], pipeline.layout_seats)
    else:
        persons = engine.persons(frame)
        ms_p = engine.last_ms["persons"]
        items = engine.items(frame)
        entry["ms"] = {"persons": round(ms_p, 1), "items": round(engine.last_ms["items"], 1)}
    entry["persons"] = len(persons)
    entry["items"] = [it.to_dict() for it in items]
    people_score = bag_score = None
    if gt is not None:
        people_score = score_people(persons, gt)
        bag_score = score_bags(items, gt) if engine.item_net is not None else None
        entry["people_score"] = {k: v for k, v in people_score.items() if k != "matches"}
        if bag_score:
            entry["bag_score"] = bag_score
    if vis is not None:
        draw.draw_people(vis, persons)
        draw.draw_items(vis, items)
        if gt is not None:
            draw.draw_missed(vis, gt, people_score, bag_score)
        cv2.imwrite(str(save_to), vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return entry


def run_video(args, source, engine, pipeline, img_dir, summary):
    src = int(source) if str(source).isdigit() else str(source)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"cannot open {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer, n, done = None, 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        if (n - 1) % args.every:
            continue
        t = (n - 1) / fps
        vis = frame.copy()
        entry = {"frame": n - 1, "t": round(t, 3)}
        if pipeline is not None:
            res = pipeline.process(frame, t)
            entry.update(seats=res.states, counts=res.counts(), ms=res.ms, changes=res.changes)
            draw.draw_layout(vis, pipeline.seats, res.states)
            persons, items = res.persons, res.items
            c = res.counts()
            draw.hud(vis, [f"t={t:6.1f}s  occupied {c['OCCUPIED']}  item {c['ITEM']}  vacant {c['VACANT']}"])
        else:
            persons = engine.persons(frame)
            items = engine.items(frame)
            entry["ms"] = {"persons": round(engine.last_ms["persons"], 1)}
        entry["persons"] = len(persons)
        summary["frames"].append(entry)
        if not args.no_images:
            draw.draw_people(vis, persons)
            draw.draw_items(vis, items)
            if writer is None:
                h, w = vis.shape[:2]
                writer = cv2.VideoWriter(str(img_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         max(1.0, fps / args.every), (w, h))
            writer.write(vis)
        done += 1
        if args.max_frames and done >= args.max_frames:
            break
    cap.release()
    if writer is not None:
        writer.release()
    print(f"processed {done} frames from {source}")


def describe(e):
    s = f"{e['image'][-34:]:<34} people {e['persons']:>2}"
    if "people_score" in e:
        ps = e["people_score"]
        s += f"  found {ps['found']}/{ps['gt']}  false {len(ps['false'])}"
    if "bag_score" in e:
        bs = e["bag_score"]
        s += f"  bags {bs['found']}/{bs['gt']} false {len(bs['false'])}"
    if "seat_score" in e:
        ss = e["seat_score"]
        s += f"  seats {ss['correct']}/{ss['seats']}"
    ms = e.get("ms", {})
    if ms:
        s += "  ms " + " ".join(f"{k}={v}" for k, v in ms.items())
    return s


def totals(frames):
    t = {"frames": len(frames)}
    ps = [f["people_score"] for f in frames if "people_score" in f]
    if ps:
        t["people_gt"] = sum(p["gt"] for p in ps)
        t["people_found"] = sum(p["found"] for p in ps)
        t["false_people"] = sum(len(p["false"]) for p in ps)
        rows = {}
        for p in ps:
            for k, v in p["per_row"].items():
                a = rows.setdefault(k, {"gt": 0, "found": 0})
                a["gt"] += v["gt"]
                a["found"] += v["found"]
        t["people_per_row"] = rows
    bs = [f["bag_score"] for f in frames if "bag_score" in f]
    if bs:
        t["bags_gt"] = sum(b["gt"] for b in bs)
        t["bags_found"] = sum(b["found"] for b in bs)
        t["false_bags"] = sum(len(b["false"]) for b in bs)
    ss = [f["seat_score"] for f in frames if "seat_score" in f]
    if ss:
        t["seats"] = sum(s["seats"] for s in ss)
        t["seats_correct"] = sum(s["correct"] for s in ss)
    for key in ("persons", "items", "total"):
        vals = [f["ms"][key] for f in frames if key in f.get("ms", {})]
        if vals:
            t[f"ms_{key}_median"] = round(statistics.median(vals), 1)
    return t


if __name__ == "__main__":
    main()
