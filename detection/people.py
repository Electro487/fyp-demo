"""Where is a person? One reference point per detected person.

Students sit behind desks facing a high camera, so the lower body is hidden and the
bottom of the box lands on the desk. The shoulders are the part that stays visible,
so the reference point is the shoulder midpoint. When the shoulders are not
confident, it is estimated from the head keypoints or, last, from the box.
"""
from __future__ import annotations

import numpy as np

from detection.engine import (KP_LEAR, KP_LEYE, KP_LSHOULDER, KP_NOSE, KP_REAR, KP_REYE,
                              KP_RSHOULDER, Person)

HEAD_KPS = (KP_NOSE, KP_LEYE, KP_REYE, KP_LEAR, KP_REAR)

# For a seated person the box runs from the top of the head to the hands on the
# desk; the shoulders sit about this far down the box (measured on the test image).
BOX_SHOULDER_FRACTION = 0.42


def reference_point(p: Person, min_kp_conf: float = 0.35):
    """Return ((x, y), kind) with kind in {"shoulders", "one_shoulder", "head", "box"}."""
    x1, y1, x2, y2 = p.box
    if p.kpts is not None:
        ls, rs = p.kpts[KP_LSHOULDER], p.kpts[KP_RSHOULDER]
        ok_l, ok_r = ls[2] >= min_kp_conf, rs[2] >= min_kp_conf
        if ok_l and ok_r:
            return ((ls[0] + rs[0]) / 2.0, (ls[1] + rs[1]) / 2.0), "shoulders"
        head = [p.kpts[i] for i in HEAD_KPS if p.kpts[i][2] >= min_kp_conf]
        if (ok_l or ok_r) and head:
            # One shoulder is hidden: take its height, and the head for the centre line.
            s = ls if ok_l else rs
            hx = float(np.mean([k[0] for k in head]))
            return (hx, float(s[1])), "one_shoulder"
        if head:
            hx = float(np.mean([k[0] for k in head]))
            hy = float(np.mean([k[1] for k in head]))
            return (hx, hy + 0.45 * (x2 - x1)), "head"
    return ((x1 + x2) / 2.0, y1 + BOX_SHOULDER_FRACTION * (y2 - y1)), "box"


def shoulder_width(p: Person, min_kp_conf: float = 0.35):
    """Apparent shoulder width in pixels, or None if not both shoulders are visible."""
    if p.kpts is None:
        return None
    ls, rs = p.kpts[KP_LSHOULDER], p.kpts[KP_RSHOULDER]
    if ls[2] < min_kp_conf or rs[2] < min_kp_conf:
        return None
    return float(np.hypot(ls[0] - rs[0], ls[1] - rs[1]))
