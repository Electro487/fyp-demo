"""Runtime settings: defaults here, overrides in config/settings.json.

Only the keys you want to change need to be in the JSON file.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETTINGS_PATH = ROOT / "config" / "settings.json"

DEFAULTS = {
    # Passed straight to detection.engine.Engine.
    "model": {
        # Chosen in step 3 (results/step3_models*): finds 275/275 people on the test
        # variants and 300/300 on the stress set, about 40 ms per frame on the RTX 5050.
        "person_model": "yolo26l-pose.pt",
        "person_model_cpu": "yolo26s-pose.pt",   # used automatically when there is no GPU (about 0.3 s per frame)
        "person_imgsz": 1280,                    # 640 misses the back row, 960 loses it when the picture is soft
        "person_conf": 0.20,
        # Bag detector, chosen in step 5 (results/step5_bag_models): 22/22 small bags in the
        # test variants and the real bag in 6/6 photos at this threshold, no false bags.
        "item_model": "yolo26l.pt",
        "item_model_cpu": "yolo26s.pt",          # without a GPU (the large one takes about 0.8 s per check there)
        "item_imgsz": 1280,
        "item_conf": 0.15,                       # bags score low: at 0.25 three of 22 are lost
        "item_classes": ["backpack", "handbag", "suitcase"],
    },
    "pipeline": {
        "crop": True,                            # run the models on the seat area only (faster, slightly sharper)
        "crop_pad": [0.7, 1.3, 0.7, 0.35],       # left, top, right, bottom margin in seat widths
        "max_fps": 10,                           # frames processed per second (0 = as fast as possible)
        "camera_lost_after_s": 3.0,              # no frame for this long = status "camera_lost"
    },
    # Person-to-seat matching (detection/assign.py). Distances are in seat widths.
    "assign": {
        "gate": 0.6,
        "max_size_ratio": 1.25,
        "max_below_desk": 1.6,
        "max_speed": 0.6,               # body widths per second; 0.35 hid a fidgeting, half-hidden back-row student on a real clip
    },
    # Timing of the seat states (detection/state.py). All in seconds.
    "logic": {
        "occupy_after_s": 2.0,           # a person must be seen this long before the seat turns OCCUPIED
        "vacate_after_s": 4.0,           # nobody seen this long before it stops being OCCUPIED (front row)
        "vacate_extra_per_row_s": 0.5,   # added per row further back
        "item_after_s": 5.0,             # a bag must be seen this long before the seat can turn ITEM
        "item_clear_s": 5.0,
        "item_every_s": 1.0,             # how often the bag detector runs (bags do not move)
    },
    # Camera-moved check while the detector runs (detection/align.py: AutoAligner).
    "align": {
        "enabled": True,
        "check_every_s": 20.0,           # full check this often (slow drift)
        "retry_s": 2.0,                  # a correction needs two checks this far apart to agree
        "tolerance": 0.06,               # seat widths: below this the layout counts as fitting
        "max_shift": 3.0,                # seat widths: above this it does not correct, it warns
        "freeze_when_unsure": True,      # hold all seat states while the layout cannot be trusted
        "ignore": [],                    # [x1, y1, x2, y2] in 0..1: regions to leave out (e.g. a clock overlay)
    },
    # Video sources, tried in order. A phone running IP Webcam: http://PHONE_IP:8080/video
    # An integer is a local webcam (0 = laptop camera), used as the last fallback.
    "stream": {
        "urls": [],
    },
    # Where the seat states are sent (detection/transport.py, packets in PROTOCOL.md).
    # The token is NOT kept here: it comes from DETECTOR_TOKEN or the .env file.
    "backend": {
        "ws_url": "",                    # e.g. wss://your-app.up.railway.app (empty = keep the states local)
        "heartbeat_s": 3.0,              # "still here" packet when nothing changed for this long
    },
}


def _merge(base: dict, extra: dict) -> dict:
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load_settings(path=None) -> dict:
    st = copy.deepcopy(DEFAULTS)
    p = Path(path) if path else SETTINGS_PATH
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            _merge(st, json.load(f))
    elif path:
        raise FileNotFoundError(p)
    return st
