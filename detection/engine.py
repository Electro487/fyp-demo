"""Model wrappers.

Engine.persons(frame) -> list[Person]   (pose model: box + 17 keypoints)
Engine.items(frame)   -> list[Item]     (COCO detector, bag classes only)

Both accept an optional region of interest (x1, y1, x2, y2 in pixels). The frame is
cropped to it before inference, which gives small back-row people more pixels and
makes inference faster. All returned coordinates are full-frame pixels.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# COCO classes that count as "a bag left on a seat".
BAG_CLASSES = ("backpack", "handbag", "suitcase")

# COCO keypoint indices used by the pipeline.
KP_NOSE, KP_LEYE, KP_REYE, KP_LEAR, KP_REAR = 0, 1, 2, 3, 4
KP_LSHOULDER, KP_RSHOULDER = 5, 6
KP_LHIP, KP_RHIP, KP_LKNEE, KP_RKNEE, KP_LANKLE, KP_RANKLE = 11, 12, 13, 14, 15, 16


@dataclass
class Person:
    box: np.ndarray                 # x1, y1, x2, y2 (full-frame px)
    conf: float
    kpts: np.ndarray | None = None  # (17, 3): x, y, confidence. None for box-only models
    extra: dict = field(default_factory=dict)

    def to_dict(self):
        d = {"box": [round(float(v), 1) for v in self.box], "conf": round(float(self.conf), 3)}
        if self.kpts is not None:
            d["kpts"] = [[round(float(x), 1), round(float(y), 1), round(float(c), 2)] for x, y, c in self.kpts]
        d.update(self.extra)
        return d


@dataclass
class Item:
    box: np.ndarray
    conf: float
    name: str
    extra: dict = field(default_factory=dict)

    def to_dict(self):
        d = {"box": [round(float(v), 1) for v in self.box], "conf": round(float(self.conf), 3), "name": self.name}
        d.update(self.extra)
        return d


def resolve_weights(name: str) -> str:
    """Weights live in <repo>/models. Bare names are downloaded there on first use."""
    p = Path(name)
    if p.is_absolute() or p.exists():
        return str(p)
    if (ROOT / p).exists():
        return str(ROOT / p)
    if len(p.parts) == 1:
        (ROOT / "models").mkdir(exist_ok=True)
        return str(ROOT / "models" / p.name)
    return str(ROOT / p)


def default_device():
    import torch

    return 0 if torch.cuda.is_available() else "cpu"


def clip_roi(roi, w, h):
    if roi is None:
        return None
    x1, y1, x2, y2 = roi
    x1 = int(max(0, min(w - 2, round(x1))))
    y1 = int(max(0, min(h - 2, round(y1))))
    x2 = int(max(x1 + 2, min(w, round(x2))))
    y2 = int(max(y1 + 2, min(h, round(y2))))
    if x1 == 0 and y1 == 0 and x2 == w and y2 == h:
        return None
    return x1, y1, x2, y2


class Engine:
    """Loads the models once and runs them on frames."""

    def __init__(
        self,
        person_model: str = "yolo26l-pose.pt",
        person_imgsz: int = 1280,
        person_conf: float = 0.20,
        person_model_cpu: str | None = None,
        item_model: str | None = None,
        item_model_cpu: str | None = None,
        item_imgsz: int = 1280,
        item_conf: float = 0.25,
        item_classes=BAG_CLASSES,
        device=None,
        half: bool | None = None,
        iou: float = 0.6,
    ):
        from ultralytics import YOLO

        self.device = default_device() if device is None else device
        self.half = (self.device != "cpu") if half is None else half
        self.iou = iou
        self.person_imgsz, self.person_conf = int(person_imgsz), float(person_conf)
        self.item_imgsz, self.item_conf = int(item_imgsz), float(item_conf)
        self.item_classes = tuple(item_classes)

        # FP16 on the GPU. Newer ultralytics calls this "quantize=16", older "half=True".
        self._precision = {}
        if self.half:
            from ultralytics.cfg import DEFAULT_CFG_DICT

            self._precision = {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}

        if self.device == "cpu" and person_model_cpu and person_model_cpu != person_model:
            print(f"[engine] no GPU: using the smaller model {person_model_cpu} instead of {person_model}")
            person_model = person_model_cpu
        if self.device == "cpu" and item_model and item_model_cpu:
            item_model = item_model_cpu
        self.person_model = person_model
        self.item_model = item_model
        self.person_net = YOLO(resolve_weights(person_model))
        self.is_pose = self.person_net.task == "pose"
        self.item_net = YOLO(resolve_weights(item_model)) if item_model else None
        self._item_ids = None
        self.last_ms = {"persons": 0.0, "items": 0.0}

    # ------------------------------------------------------------------ helpers
    def _run(self, net, frame, roi, imgsz, conf, classes=None):
        h, w = frame.shape[:2]
        roi = clip_roi(roi, w, h)
        crop = frame if roi is None else frame[roi[1]:roi[3], roi[0]:roi[2]]
        res = net.predict(
            crop, imgsz=imgsz, conf=conf, iou=self.iou, device=self.device,
            classes=classes, verbose=False, **self._precision,
        )[0]
        off = np.array([0.0, 0.0] if roi is None else [roi[0], roi[1]], dtype=np.float32)
        return res, off

    # ------------------------------------------------------------------ people
    def persons(self, frame, roi=None) -> list[Person]:
        t0 = time.perf_counter()
        classes = None if self.is_pose else [0]
        res, off = self._run(self.person_net, frame, roi, self.person_imgsz, self.person_conf, classes)
        out = []
        if res.boxes is not None and len(res.boxes):
            boxes = res.boxes.xyxy.float().cpu().numpy()
            confs = res.boxes.conf.float().cpu().numpy()
            kpts = None
            if self.is_pose and res.keypoints is not None:
                kpts = res.keypoints.data.float().cpu().numpy().copy()
                kpts[:, :, 0] += off[0]
                kpts[:, :, 1] += off[1]
            boxes[:, [0, 2]] += off[0]
            boxes[:, [1, 3]] += off[1]
            for i in range(len(boxes)):
                out.append(Person(boxes[i], float(confs[i]), None if kpts is None else kpts[i]))
        self.last_ms["persons"] = (time.perf_counter() - t0) * 1000
        return out

    # ------------------------------------------------------------------ bags
    def items(self, frame, roi=None) -> list[Item]:
        if self.item_net is None:
            return []
        t0 = time.perf_counter()
        if self._item_ids is None:
            names = self.item_net.names
            self._item_ids = [i for i, n in names.items() if n in self.item_classes]
        res, off = self._run(self.item_net, frame, roi, self.item_imgsz, self.item_conf, self._item_ids)
        out = []
        if res.boxes is not None and len(res.boxes):
            boxes = res.boxes.xyxy.float().cpu().numpy()
            confs = res.boxes.conf.float().cpu().numpy()
            cls = res.boxes.cls.cpu().numpy().astype(int)
            boxes[:, [0, 2]] += off[0]
            boxes[:, [1, 3]] += off[1]
            for i in range(len(boxes)):
                out.append(Item(boxes[i], float(confs[i]), self.item_net.names[int(cls[i])]))
        out = merge_same_object(out)
        self.last_ms["items"] = (time.perf_counter() - t0) * 1000
        return out


def box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def merge_same_object(items: list[Item], iou_thr: float = 0.6) -> list[Item]:
    """The detector often reports one bag twice (backpack + handbag). Keep the best."""
    keep: list[Item] = []
    for it in sorted(items, key=lambda x: -x.conf):
        if all(box_iou(it.box, k.box) < iou_thr for k in keep):
            keep.append(it)
    return keep
