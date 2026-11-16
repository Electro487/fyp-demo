"""Build test pictures with chosen people and bags present, from the one AI class photo.

There is only one picture of a full class. To test empty seats next to taken ones,
people coming and going, and bags left behind, this module cuts every person and bag
out of that picture (segmentation masks), paints the room empty behind them
(inpainting), and can then put any subset back:

    scene = Scene()
    img = scene.compose(present={0, 1, 5}, bags={"A"})     # only these people / bags
    truth = scene.truth(present={0, 1, 5}, bags={"A"})      # the true state of all 32 seats

The emptied areas are blurry, not a real empty room. That is fine for checking that
empty seats stay empty and for testing the timing logic; it is not a substitute for
real footage.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from detection.engine import box_iou, resolve_weights  # noqa: E402

AI_NAME = "aeb6d06a-8bd5-427e-ae50-4d2545d0aa70.png"
CACHE = ROOT / "results" / "cache"
SEG_MODEL = "yolo11x-seg.pt"


class Scene:
    def __init__(self, rebuild: bool = False):
        self.base = cv2.imread(str(ROOT / "images" / AI_NAME))
        if self.base is None:
            raise FileNotFoundError("images/" + AI_NAME)
        self.h, self.w = self.base.shape[:2]
        gt = json.loads((ROOT / "tests" / "ground_truth.json").read_text())["images"][AI_NAME]
        gts = json.loads((ROOT / "tests" / "ground_truth_seats.json").read_text())["images"][AI_NAME]
        self.persons = gt["persons"]
        self.bags = gt["bags"]
        self.person_seat = {int(k): v for k, v in gts["person_seat"].items()}
        self.bag_seat = dict(gts["bag_seat"])
        self.all_seats = list(gts["seats"].keys())
        self.person_ids = [p["id"] for p in self.persons]
        self.bag_ids = [b["id"] for b in self.bags]
        CACHE.mkdir(parents=True, exist_ok=True)
        mask_file, empty_file = CACHE / "ai_masks.npz", CACHE / "ai_empty.png"
        if rebuild or not mask_file.exists() or not empty_file.exists():
            self._build(mask_file, empty_file)
        data = np.load(mask_file)
        self.person_mask = {i: data[f"p{i}"].astype(bool) for i in self.person_ids}
        self.bag_mask = {b: data[f"b{b}"].astype(bool) for b in self.bag_ids}
        self.empty = cv2.imread(str(empty_file))

    # ------------------------------------------------------------------ build once
    def _build(self, mask_file, empty_file):
        from ultralytics import YOLO

        net = YOLO(resolve_weights(SEG_MODEL))
        res = net.predict(self.base, imgsz=1920, conf=0.2, retina_masks=True, verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy()
        cls = [res.names[int(c)] for c in res.boxes.cls.cpu().numpy()]
        masks = res.masks.data.cpu().numpy() > 0.5
        out, used = {}, set()

        def best(box, wanted):
            cand = [(box_iou(box, boxes[i]), i) for i in range(len(boxes)) if cls[i] in wanted and i not in used]
            return max(cand) if cand else (0.0, None)

        fallback = 0
        for p in self.persons:
            iou, i = best(p["box"], ("person",))
            m = np.zeros((self.h, self.w), bool)
            if i is not None and iou >= 0.5:
                used.add(i)
                m = masks[i].copy()
            else:
                fallback += 1
            x1, y1, x2, y2 = [int(round(v)) for v in p["box"]]
            if m.sum() < 0.3 * (x2 - x1) * (y2 - y1):      # no usable mask: take the box
                m[y1:y2, x1:x2] = True
            out[f"p{p['id']}"] = m
        for b in self.bags:
            iou, i = best(b["box"], ("backpack", "handbag", "suitcase"))
            m = np.zeros((self.h, self.w), bool)
            if i is not None and iou >= 0.4:
                used.add(i)
                m = masks[i].copy()
            x1, y1, x2, y2 = [int(round(v)) for v in b["box"]]
            m[y1:y2, x1:x2] |= True if m.sum() == 0 else False
            out[f"b{b['id']}"] = m
        np.savez_compressed(mask_file, **out)
        union = np.zeros((self.h, self.w), np.uint8)
        for m in out.values():
            union[m] = 255
        union = cv2.dilate(union, np.ones((19, 19), np.uint8))
        empty = cv2.inpaint(self.base, union, 6, cv2.INPAINT_TELEA)
        # soften the smear so it does not look like an object with sharp edges
        soft = cv2.GaussianBlur(empty, (0, 0), 3)
        empty[union > 0] = soft[union > 0]
        cv2.imwrite(str(empty_file), empty)
        print(f"[scene] built masks ({fallback} people fell back to their box) and the emptied room")

    # ------------------------------------------------------------------ compose
    def compose(self, present=None, bags=None, extra=None) -> np.ndarray:
        """Picture with only `present` people and `bags` in it (None = all of them).

        extra: optional list of (sprite_bgr, sprite_mask, x, y) pasted on top with their
        top-left corner at (x, y), e.g. a person walking in the aisle.
        """
        present = set(self.person_ids) if present is None else set(present)
        bags = set(self.bag_ids) if bags is None else set(bags)
        img = self.empty.copy()
        keep = np.zeros((self.h, self.w), np.uint8)
        for i in present:
            keep[self.person_mask[i]] = 255
        for b in bags:
            keep[self.bag_mask[b]] = 255
        keep = cv2.dilate(keep, np.ones((5, 5), np.uint8)) > 0
        img[keep] = self.base[keep]
        for sprite, mask, x, y in extra or []:
            paste(img, sprite, mask, x, y)
        return img

    def truth(self, present=None, bags=None) -> dict:
        present = set(self.person_ids) if present is None else set(present)
        bags = set(self.bag_ids) if bags is None else set(bags)
        t = {s: "VACANT" for s in self.all_seats}
        for b in bags:
            t[self.bag_seat[b]] = "ITEM"
        for i in present:
            t[self.person_seat[i]] = "OCCUPIED"
        return t

    def bag_sprite(self, bag_id: str):
        """(sprite, mask) cut-out of one of the bags, to paste on another desk."""
        m = self.bag_mask[bag_id]
        ys, xs = np.nonzero(m)
        y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        return self.base[y1:y2, x1:x2].copy(), m[y1:y2, x1:x2].copy()


def paste(img, sprite, mask, x, y):
    """Paste sprite (with boolean mask) onto img, top-left at (x, y); clipped to the picture."""
    h, w = img.shape[:2]
    sh, sw = sprite.shape[:2]
    x, y = int(round(x)), int(round(y))
    x1, y1, x2, y2 = max(0, x), max(0, y), min(w, x + sw), min(h, y + sh)
    if x1 >= x2 or y1 >= y2:
        return img
    sub = mask[y1 - y:y2 - y, x1 - x:x2 - x]
    img[y1:y2, x1:x2][sub] = sprite[y1 - y:y2 - y, x1 - x:x2 - x][sub]
    return img


def standing_person_sprite(height_px: int, index: int = 0):
    """A standing person cut out of the ultralytics sample photo, scaled to height_px."""
    from ultralytics import YOLO
    from ultralytics.utils import ASSETS

    cache = CACHE / f"walker{index}.npz"
    if not cache.exists():
        img = cv2.imread(str(ASSETS / "bus.jpg"))
        res = YOLO(resolve_weights(SEG_MODEL)).predict(img, imgsz=1280, conf=0.4, retina_masks=True, verbose=False)[0]
        # whole people only: skip anyone cut off by the picture edge (too narrow for their height)
        people = [(float((b[3] - b[1])), i) for i, (b, c) in enumerate(zip(res.boxes.xyxy.cpu().numpy(),
                                                                         res.boxes.cls.cpu().numpy()))
                  if int(c) == 0 and (b[2] - b[0]) >= 0.28 * (b[3] - b[1])]
        people.sort(reverse=True)
        i = people[index][1]
        x1, y1, x2, y2 = [int(v) for v in res.boxes.xyxy[i].cpu().numpy()]
        m = (res.masks.data[i].cpu().numpy() > 0.5)[y1:y2, x1:x2]
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, sprite=img[y1:y2, x1:x2], mask=m)
    d = np.load(cache)
    sprite, mask = d["sprite"], d["mask"]
    f = height_px / sprite.shape[0]
    sprite = cv2.resize(sprite, None, fx=f, fy=f, interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)
    mask = cv2.resize(mask.astype(np.uint8), (sprite.shape[1], sprite.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    return sprite, mask


if __name__ == "__main__":
    s = Scene(rebuild="--rebuild" in sys.argv)
    out = ROOT / "results" / "cache"
    cv2.imwrite(str(out / "preview_empty.jpg"), s.empty)
    half = set(s.person_ids[::2])
    cv2.imwrite(str(out / "preview_half.jpg"), s.compose(present=half, bags={"A"}))
    print("people:", len(s.person_ids), "bags:", s.bag_ids, "-> previews in", out)
