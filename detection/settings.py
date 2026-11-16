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
        "person_model": "yolo11m-pose.pt",
        "person_imgsz": 1280,
        "person_conf": 0.25,
        "item_model": "yolo11m.pt",
        "item_imgsz": 1280,
        "item_conf": 0.25,
        "item_classes": ["backpack", "handbag", "suitcase"],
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
