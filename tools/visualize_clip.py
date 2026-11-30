"""Show every step of the seat pipeline, frame by frame, for a video clip.

For each processed frame it writes one picture with four panels:

  1. Camera frame            the raw picture
  2. Calibration             the seat cells and anchors (where shoulders of a seated
                             person are expected)
  3. Detection (this frame)  people (box, skeleton, shoulder point) and bags found in
                             THIS frame, which seat each person was matched to or why
                             not, and which seats look taken right now
  4. Result (smoothed)       the seat states after the timing logic

plus a strip with a seat map and the reasons in text. It also writes panels.mp4 and
viewer.html (open it in a browser: slider, play, arrow keys).

  venv\\Scripts\\python.exe tools\\visualize_clip.py --video images\\class_vid2.mp4 ^
      --calibration config\\calibration.class_vid2.json --name viz_class_vid2 --no-align --start 1

--every N processes every Nth frame (1 = all frames). --no-align switches the
camera-moved check off (needed for hand-held clips, which it would freeze).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from detection import draw  # noqa: E402
from detection.align import AutoAligner  # noqa: E402
from detection.engine import Engine  # noqa: E402
from detection.layout import load_calibration  # noqa: E402
from detection.pipeline import SeatPipeline  # noqa: E402
from detection.settings import load_settings  # noqa: E402

SKELETON = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]
BG = (32, 32, 32)
WHITE = (255, 255, 255)
GREY = (170, 170, 170)


def title(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(img, text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, WHITE, 1, cv2.LINE_AA)
    return img


def skeleton(img, p):
    if p.kpts is None:
        return
    k = p.kpts
    for a, b in SKELETON:
        if k[a][2] >= 0.35 and k[b][2] >= 0.35:
            cv2.line(img, (int(k[a][0]), int(k[a][1])), (int(k[b][0]), int(k[b][1])), (0, 255, 120), 1, cv2.LINE_AA)
    for x, y, c in k:
        if c >= 0.35:
            cv2.circle(img, (int(x), int(y)), 2, (0, 255, 120), -1)


def detection_panel(frame, seats, res):
    img = frame.copy()
    overlay = img.copy()
    by_id = {s.id: s for s in seats}
    for sid, v in res.present.items():
        if v is True:
            cv2.fillPoly(overlay, [np.int32(by_id[sid].cell)], (0, 220, 255))
        elif v is None:
            cv2.fillPoly(overlay, [np.int32(by_id[sid].cell)], (150, 150, 150))
    if res.item_seats:
        for sid in res.item_seats:
            cv2.fillPoly(overlay, [np.int32(by_id[sid].cell)], (255, 0, 255))
    cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)
    for s in seats:
        cv2.polylines(img, [np.int32(s.cell)], True, (120, 120, 120), 1, cv2.LINE_AA)
    labels = {}
    for i, (p, info) in enumerate(zip(res.persons, res.infos)):
        skeleton(img, p)
        if info.seat and not info.reject:
            labels[i] = f"#{i} -> {info.seat}" + (" (moving)" if info.moving else "")
            # line from the shoulder point to the seat anchor it was matched to
            a = by_id[info.seat].anchor
            cv2.line(img, (int(info.ref[0]), int(info.ref[1])), (int(a[0]), int(a[1])), WHITE, 1, cv2.LINE_AA)
        else:
            labels[i] = f"#{i} no seat"
    draw.draw_people(img, res.persons, labels)
    draw.draw_items(img, res.items)
    return img


def seat_map(layout, states, present, item_seats, w, h):
    """Schematic map: back row at the top, front (camera) at the bottom."""
    img = np.full((h, w, 3), BG, np.uint8)
    cols, rows, per = layout.data["columns"], layout.data["rows"], layout.data["seats_per_bench"]
    pad, gap = 10, 30
    cw = (w - 2 * pad - gap * (len(cols) - 1)) // len(cols)
    sw = (cw - (per - 1) * 4) // per
    rh = (h - 40 - (rows - 1) * 6) // rows
    for ci, col in enumerate(cols):
        x0 = pad + ci * (cw + gap)
        for r in range(rows, 0, -1):
            y0 = 22 + (rows - r) * (rh + 6)
            for pos in range(1, per + 1):
                sid = f"{col}{r}-{pos}"
                x = x0 + (pos - 1) * (sw + 4)
                color = draw.C_STATE.get(states.get(sid, ""), (90, 90, 90))
                cv2.rectangle(img, (x, y0), (x + sw, y0 + rh), color, -1)
                if present.get(sid) is True:
                    cv2.rectangle(img, (x, y0), (x + sw, y0 + rh), (0, 220, 255), 2)
                if item_seats and sid in item_seats:
                    cv2.rectangle(img, (x + 2, y0 + 2), (x + sw - 2, y0 + rh - 2), (255, 0, 255), 2)
                cv2.putText(img, sid, (x + 3, y0 + rh // 2 + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, "back of room", (pad, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, GREY, 1, cv2.LINE_AA)
    cv2.putText(img, "front / camera", (pad, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, GREY, 1, cv2.LINE_AA)
    return img


def text_panel(lines, w, h):
    img = np.full((h, w, 3), BG, np.uint8)
    y = 22
    for text, color in lines:
        if y > h - 6:
            break
        cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        y += 21
    return img


VIEWER = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Pipeline viewer</title>
<style>
:root{--bg:#f4f5f7;--fg:#1b1f24;--muted:#5f6b7a;--panel:#fff;--border:#dde1e6}
@media (prefers-color-scheme:dark){:root{--bg:#111418;--fg:#e8ebef;--muted:#97a2b0;--panel:#1a1f25;--border:#2c333c}}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,sans-serif}
.wrap{max-width:1700px;margin:0 auto;padding:12px 16px}
.bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:8px 0}
input[type=range]{flex:1;min-width:200px}
button{padding:6px 12px;border:1px solid var(--border);background:var(--panel);color:var(--fg);border-radius:6px;cursor:pointer}
img{width:100%;height:auto;border:1px solid var(--border);border-radius:6px;background:#000}
.muted{color:var(--muted);font-size:.9rem}
ul{margin:6px 0;padding-left:18px}
</style></head><body><div class="wrap">
<h2 style="margin:4px 0">Pipeline viewer: __NAME__</h2>
<p class="muted">Each picture: 1 camera frame, 2 calibration, 3 what the AI saw in this frame, 4 seat states after smoothing.
Arrow keys step one frame, space plays/pauses.</p>
<div class="bar"><button id="prev">&#9664;</button><button id="play">Play</button><button id="next">&#9654;</button>
<input id="slider" type="range" min="0" value="0"><span id="lbl" class="muted"></span></div>
<img id="pic" alt="frame">
<h3>Changes</h3><ul id="changes"></ul>
</div><script>
const D=__DATA__;const s=document.getElementById('slider'),pic=document.getElementById('pic'),lbl=document.getElementById('lbl');
s.max=D.frames.length-1;let timer=null;
function show(i){i=Math.max(0,Math.min(D.frames.length-1,i));s.value=i;const f=D.frames[i];pic.src='frames/'+f.file;lbl.textContent=`frame ${i+1}/${D.frames.length}  t=${f.t.toFixed(1)} s`;}
s.oninput=()=>show(+s.value);document.getElementById('prev').onclick=()=>show(+s.value-1);document.getElementById('next').onclick=()=>show(+s.value+1);
function play(){if(timer){clearInterval(timer);timer=null;document.getElementById('play').textContent='Play';return}
document.getElementById('play').textContent='Pause';timer=setInterval(()=>{if(+s.value>=D.frames.length-1){play();return}show(+s.value+1)},1000/D.fps)}
document.getElementById('play').onclick=play;
document.addEventListener('keydown',e=>{if(e.key==='ArrowLeft')show(+s.value-1);else if(e.key==='ArrowRight')show(+s.value+1);else if(e.key===' '){e.preventDefault();play()}});
const ul=document.getElementById('changes');D.changes.forEach(c=>{const li=document.createElement('li');li.innerHTML=`<a href="#" data-i="${c.i}">t=${c.t.toFixed(1)} s</a>: ${c.seat} &rarr; ${c.state}`;ul.append(li)});
if(!D.changes.length)ul.innerHTML='<li>none</li>';
ul.onclick=e=>{if(e.target.dataset.i){e.preventDefault();show(+e.target.dataset.i)}};show(0);
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--name", required=True, help="output folder results/<name>")
    ap.add_argument("--every", type=int, default=1, help="process every Nth frame (1 = all)")
    ap.add_argument("--start", type=float, default=0.0, help="skip the first seconds")
    ap.add_argument("--no-align", action="store_true", help="camera-moved check off (hand-held clips)")
    ap.add_argument("--scale", type=float, default=1.5, help="panel size relative to the video")
    args = ap.parse_args()

    out = ROOT / "results" / args.name
    (out / "frames").mkdir(parents=True, exist_ok=True)
    st = load_settings()
    engine = Engine(**st["model"])
    cal = load_calibration(args.calibration)
    pipe = SeatPipeline(engine, cal, st, log=lambda *_: None)
    clock = {"t": 0.0}
    auto = None
    if not args.no_align and st["align"]["enabled"]:
        a = st["align"]
        auto = AutoAligner(cal, lambda c, r: pipe.set_calibration(c), check_every_s=a["check_every_s"],
                           retry_s=a["retry_s"], tolerance=a["tolerance"], max_shift=a["max_shift"],
                           extra_ignore=a["ignore"], freeze_when_unsure=a["freeze_when_unsure"],
                           clock=lambda: clock["t"], log=lambda m: print(f"[align {clock['t']:.1f}s] {m}"))

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    writer, frames, changes, recent = None, [], [], []
    i = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        t = i / fps
        if t < args.start or i % args.every:
            continue
        clock["t"] = t
        hold = False
        if auto:
            auto.probe(frame)
            hold = bool(auto.uncertain)
        res = pipe.process(frame, t, hold=hold)
        if auto and auto.due():
            auto.submit(frame, [p.box for p in res.persons], block=True)
        n = len(frames)
        for sid, v in res.changes:
            changes.append({"i": n, "t": round(t, 2), "seat": sid, "state": v})
            recent.append((t, f"t={t:5.1f}s  {sid} -> {v}"))

        # ---- the four panels
        p1 = title(frame.copy(), f"1. Camera frame   t={t:.1f}s")
        p2 = title(draw.draw_layout(frame.copy(), pipe.seats), "2. Calibration (seat cells + shoulder anchors)")
        p3 = title(detection_panel(frame, pipe.seats, res),
                   f"3. Detection in this frame: {len(res.persons)} people, {len(res.items)} bags"
                   + ("" if res.item_seats is not None else " (bag model not run)"))
        p4 = draw.draw_layout(frame.copy(), pipe.seats, res.states)
        draw.draw_people(p4, res.persons)
        c = res.counts()
        p4 = title(p4, f"4. Result: occupied {c['OCCUPIED']}  bag {c['ITEM']}  free {c['VACANT']}"
                   + ("   HELD (camera unsure)" if hold else ""))
        h, w = frame.shape[:2]
        pw, ph = int(w * args.scale), int(h * args.scale)
        p1, p2, p3, p4 = (cv2.resize(p, (pw, ph), interpolation=cv2.INTER_CUBIC) for p in (p1, p2, p3, p4))
        grid = np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])])

        # ---- bottom strip: seat map + reasons
        sh = 260
        smap = seat_map(cal.layout, res.states, res.present, res.item_seats, pw, sh)
        lines = [("People in this frame:", WHITE)]
        for k, info in enumerate(res.infos):
            if info.seat and not info.reject:
                d = f"{info.dist:.2f}" if info.dist is not None else "?"
                lines.append((f"  #{k}: matched to {info.seat}  (distance {d} seat widths)"
                              + ("  moving, not counted yet" if info.moving else ""), (0, 220, 255)))
            else:
                lines.append((f"  #{k}: no seat  ({info.reject or 'too far from every seat'})", GREY))
        if res.item_seats:
            lines.append((f"Bags on: {', '.join(res.item_seats)}", (255, 0, 255)))
        lines.append(("Changes so far:", WHITE))
        lines += [(txt, (120, 220, 120)) for _, txt in recent[-5:]] or [("  none yet", GREY)]
        strip = np.hstack([smap, text_panel(lines, pw, sh)])
        legend = text_panel([("Panel 3: yellow seat = a person sits there in THIS frame, grey = view blocked or person moving, "
                              "magenta = bag.  Panel 4 / map: green free, red occupied, orange bag.", GREY)], 2 * pw, 30)
        sheet = np.vstack([grid, strip, legend])

        name = f"frame_{n:05d}.jpg"
        cv2.imwrite(str(out / "frames" / name), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        frames.append({"file": name, "t": round(t, 3)})
        if writer is None:
            writer = cv2.VideoWriter(str(out / "panels.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps / args.every, (sheet.shape[1], sheet.shape[0]))
        writer.write(sheet)
        if n % 50 == 0:
            print(f"frame {n}  t={t:.1f}s")
    cap.release()
    if writer is not None:
        writer.release()

    data = {"fps": fps / args.every, "frames": frames, "changes": changes}
    (out / "summary.json").write_text(json.dumps({"video": args.video, "calibration": args.calibration,
                                                  "changes": changes, "frames": len(frames)}, indent=1))
    (out / "viewer.html").write_text(VIEWER.replace("__NAME__", Path(args.video).name)
                                     .replace("__DATA__", json.dumps(data)), encoding="utf-8")
    size = sum(f.stat().st_size for f in (out / "frames").iterdir()) / 1e6
    print(f"{len(frames)} frames ({size:.0f} MB) -> {out}")
    print(f"open {out / 'viewer.html'} in a browser, or watch {out / 'panels.mp4'}")


if __name__ == "__main__":
    main()
