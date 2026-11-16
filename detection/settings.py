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
        "item_model": "yolo11m.pt",
        "item_imgsz": 1280,
        "item_conf": 0.25,
        "item_classes": ["backpack", "handbag", "suitcase"],
    },
    "pipeline": {
        "crop": True,                            # run the models on the seat area only (faster, slightly sharper)
        "crop_pad": [0.7, 1.3, 0.7, 0.35],       # left, top, right, bottom margin in seat widths
    },
    # Video sources, tried in order. A phone running IP Webcam: http://PHONE_IP:8080/video
    # An integer is a local webcam (0 = laptop camera), used as the last fallback.
    "stream": {
        "urls": [],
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
