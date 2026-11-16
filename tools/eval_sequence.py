"""Step 6: run the detector over a clip with known truth and score the timing logic.

Works on the simulated clip from tools/make_sim_sequence.py and on any real clip that
has a truth file in the same format (start states + list of true changes).

It reports
  * how long each true change took to show up (arrive, leave, bag left behind, ...),
  * how often the reported state was right, per row, outside a short grace time after
    each true change (the time the logic is allowed to take),
  * every stretch of time a seat was wrong, and every change that went the wrong way,
  * the same again for the special parts of the clip (walker, stander, dark, after the
    camera bump) and, separately, for the known hard case.

Run:  venv\\Scripts\\python.exe tools\\eval_sequence.py                      (10 fps)
      venv\\Scripts\\python.exe tools\\eval_sequence.py --every 5 --name step6_sim_2fps
      venv\\Scripts\\python.exe tools\\eval_sequence.py --save-video         (watchable result)
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from detection import draw  # noqa: E402
from detection.align import AutoAligner  # noqa: E402
from detection.engine import Engine  # noqa: E402
from detection.layout import load_calibration  # noqa: E402
from detection.pipeline import SeatPipeline  # noqa: E402
from detection.settings import load_settings  # noqa: E402

KIND = {("VACANT", "OCCUPIED"): "person arrives", ("ITEM", "OCCUPIED"): "person arrives (bag was there)",
        ("OCCUPIED", "VACANT"): "person leaves", ("OCCUPIED", "ITEM"): "person leaves, bag stays",
        ("VACANT", "ITEM"): "bag appears", ("ITEM", "VACANT"): "bag removed"}


class Truth:
    def __init__(self, data: dict):
        self.data = data
        self.fps = data["fps"]
        self.duration = data["duration_s"]
        self.timeline = {s: [(0.0, None, v)] for s, v in data["start"].items()}
        for tr in data["transitions"]:
            self.timeline[tr["seat"]].append((tr["t"], tr["from"], tr["to"]))
        self.segments = data.get("segments", [])

    def at(self, seat, t):
        """(state, time of the last change, state before it)."""
        cur = self.timeline[seat][0]
        for e in self.timeline[seat]:
            if e[0] <= t + 1e-9:
                cur = e
            else:
                break
        return cur[2], cur[0], cur[1]

    def segment(self, t):
        names = [s["name"] for s in self.segments if s["from"] <= t < s["to"]]
        if "hard_case_standing_at_seat" in names:
            return "hard case"
        for n in ("walker", "stander", "dark"):
            if n in names:
                return n
        return "after camera bump" if "after_camera_bump" in names else "normal"


def grace_s(logic, row, before, after):
    """Time the logic is allowed to take for this kind of change."""
    every = logic["item_every_s"]
    if after == "OCCUPIED":
        return logic["occupy_after_s"] + 1.0
    vacate = logic["vacate_after_s"] + logic["vacate_extra_per_row_s"] * (row - 1) + 1.0
    if before == "OCCUPIED":
        return vacate
    if after == "ITEM":
        return logic["item_after_s"] + every + 1.0
    return logic["item_clear_s"] + every + 1.0       # ITEM -> VACANT, or the start of the clip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=str(ROOT / "results" / "step6_sim" / "sim.mp4"))
    ap.add_argument("--truth", default=None, help="default: truth.json next to the video")
    ap.add_argument("--calibration", default=str(ROOT / "config" / "calibration.ai_test.json"))
    ap.add_argument("--every", type=int, default=1, help="process every Nth frame (slower machine)")
    ap.add_argument("--name", default="step6_sim")
    ap.add_argument("--no-align", action="store_true", help="switch the camera-moved check off")
    ap.add_argument("--save-video", action="store_true")
    args = ap.parse_args()

    out = ROOT / "results" / args.name
    out.mkdir(parents=True, exist_ok=True)
    truth = Truth(json.loads(Path(args.truth or Path(args.video).with_name("truth.json")).read_text(encoding="utf-8")))
    st = load_settings()
    logic = st["logic"]
    engine = Engine(**st["model"])
    cal = load_calibration(args.calibration)
    pipe = SeatPipeline(engine, cal, st, log=lambda *_: None)
    rows = {s["id"]: s["row"] for s in cal.layout.seats}
    clock = {"t": 0.0}
    align_log = []
    auto = None
    if not args.no_align and st["align"]["enabled"]:
        a = st["align"]
        auto = AutoAligner(cal, lambda c, r: pipe.set_calibration(c), check_every_s=a["check_every_s"],
                           retry_s=a["retry_s"], tolerance=a["tolerance"], max_shift=a["max_shift"],
                           extra_ignore=a["ignore"], freeze_when_unsure=a["freeze_when_unsure"],
                           clock=lambda: clock["t"], log=lambda m: align_log.append((round(clock["t"], 1), m)))

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {args.video}: run tools\\make_sim_sequence.py first")
    fps = cap.get(cv2.CAP_PROP_FPS) or truth.fps
    writer = None
    times, reported, changes, ms, held = [], [], [], [], 0
    i = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if i % args.every:
            continue
        t = i / fps
        clock["t"] = t
        if auto:
            auto.probe(frame)
        hold = bool(auto and auto.uncertain)
        held += hold
        res = pipe.process(frame, t, hold=hold)
        if auto and auto.due():
            auto.submit(frame, [p.box for p in res.persons], block=True)
        times.append(t)
        reported.append(res.states)
        changes += [(t, s, v) for s, v in res.changes]
        ms.append(res.ms["total"])
        if args.save_video:
            vis = draw.draw_layout(frame.copy(), pipe.seats, res.states)
            draw.draw_people(vis, res.persons)
            draw.draw_items(vis, res.items)
            c = res.counts()
            draw.hud(vis, [f"t={t:6.1f}s  occupied {c['OCCUPIED']}  item {c['ITEM']}  vacant {c['VACANT']}"
                           + ("   LAYOUT UNSURE: STATES HELD" if hold else "")])
            if writer is None:
                writer = cv2.VideoWriter(str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps / args.every, (vis.shape[1], vis.shape[0]))
            writer.write(vis)
    cap.release()
    if writer is not None:
        writer.release()

    # ---- A. how long did each true change take ------------------------------------
    delays = []
    for seat, line in truth.timeline.items():
        for k, (te, before, after) in enumerate(line[1:], start=1):
            nxt = line[k + 1][0] if k + 1 < len(line) else truth.duration
            hit = next((t for t, rep in zip(times, reported) if te <= t < nxt and rep[seat] == after), None)
            delays.append({"t": te, "seat": seat, "what": KIND[(before, after)],
                           "delay_s": None if hit is None else round(hit - te, 2), "during": truth.segment(te)})
    by_kind = {}
    for d in delays:
        by_kind.setdefault(d["what"], []).append(d["delay_s"])
    delay_table = {k: {"count": len(v), "missed": sum(x is None for x in v),
                       "median_s": round(statistics.median([x for x in v if x is not None]), 2) if any(x is not None for x in v) else None,
                       "max_s": max([x for x in v if x is not None], default=None)} for k, v in sorted(by_kind.items())}

    # ---- B. how often was the reported state right --------------------------------
    acc, spans, open_span = {}, [], {}
    for t, rep in zip(times, reported):
        seg = truth.segment(t)
        for seat in truth.timeline:
            want, since, before = truth.at(seat, t)
            if before is None:      # no change yet: allow the start-up time
                limit = grace_s(logic, rows[seat], "VACANT", want) if want != "VACANT" else 0.0
            else:
                limit = grace_s(logic, rows[seat], before, want)
            in_grace = t - since < limit
            good = rep[seat] == want
            if not in_grace:
                for key in (seg, "row %d" % rows[seat] if seg != "hard case" else None, "all" if seg != "hard case" else None):
                    if key:
                        a = acc.setdefault(key, [0, 0])
                        a[0] += 1
                        a[1] += good
            bad = (not good) and not in_grace
            cur = open_span.get(seat)
            if bad and cur and cur["reported"] == rep[seat]:
                cur["to"] = t
            else:
                if cur:
                    spans.append(open_span.pop(seat))
                if bad:
                    open_span[seat] = {"seat": seat, "truth": want, "reported": rep[seat], "from": t, "to": t, "during": seg}
    spans += list(open_span.values())
    step = args.every / fps
    for sp in spans:
        sp["seconds"] = round(sp["to"] - sp["from"] + step, 1)
    spans.sort(key=lambda s: -s["seconds"])

    # ---- C. changes that went the wrong way ---------------------------------------
    wrong_changes = [{"t": round(t, 1), "seat": s, "to": v, "truth": truth.at(s, t)[0], "during": truth.segment(t)}
                     for t, s, v in changes if v != truth.at(s, t)[0]
                     and not (t - truth.at(s, t)[1] < grace_s(logic, rows[s], truth.at(s, t)[2] or "VACANT", truth.at(s, t)[0]))]

    fmt = lambda v: {"seat_seconds_checked": round(v[0] * step, 1), "right": round(v[1] / v[0], 4)} if v[0] else None
    main_wrong = [w for w in wrong_changes if w["during"] != "hard case"]
    summary = {
        "name": args.name, "video": Path(args.video).name, "processed_fps": round(fps / args.every, 2),
        "frames_processed": len(times), "ms_per_frame_median": round(statistics.median(ms), 1),
        "logic": logic, "align": None if auto is None else {"state": auto.state, "corrections": auto.corrections,
                                                           "frames_held": held, "log": align_log},
        "true_changes": len(delays), "true_changes_missed": sum(d["delay_s"] is None for d in delays),
        "delay_by_kind": delay_table,
        "accuracy_outside_grace": {k: fmt(v) for k, v in sorted(acc.items())},
        "reported_changes": len(changes),
        "wrong_changes_main": main_wrong,
        "wrong_changes_hard_case": [w for w in wrong_changes if w["during"] == "hard case"],
        "wrong_spans": spans[:25],
        "delays": sorted(delays, key=lambda d: d["t"]),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    print(f"processed {len(times)} frames at {summary['processed_fps']} fps, {summary['ms_per_frame_median']} ms per frame")
    print(f"true changes: {len(delays)}, missed: {summary['true_changes_missed']}")
    for k, v in delay_table.items():
        print(f"  {k:<32} n={v['count']} missed={v['missed']} median {v['median_s']} s, max {v['max_s']} s")
    print("right state outside the grace time:")
    for k, v in summary["accuracy_outside_grace"].items():
        print(f"  {k:<18} {v['right'] * 100:6.2f} %  of {v['seat_seconds_checked']} seat-seconds")
    print(f"changes reported: {len(changes)}; wrong-way changes: {len(main_wrong)} "
          f"(+ {len(summary['wrong_changes_hard_case'])} in the hard case)")
    for w in wrong_changes[:12]:
        print("   wrong change:", w)
    for sp in spans[:8]:
        print("   wrong span:", sp)
    if auto:
        print(f"camera check: {auto.state}, corrections {auto.corrections}, frames held {held}")
        for line in align_log:
            print("   ", line)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
