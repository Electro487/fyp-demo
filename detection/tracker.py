"""A small person tracker: just enough to know who is moving.

It links each detected person to the same person in the previous frame (nearest
shoulder point, Hungarian matching) and keeps a smoothed speed. The seat logic uses
the speed to tell someone walking past from someone sitting still. No extra
dependency (the tracker shipped with ultralytics needs the 'lap' package).
"""
from __future__ import annotations

import math

import numpy as np

from detection.hungarian import linear_sum_assignment


class _Track:
    __slots__ = ("id", "pos", "vel", "t", "size", "hits")

    def __init__(self, tid, pos, t, size):
        self.id, self.pos, self.vel, self.t, self.size, self.hits = tid, np.array(pos, float), np.zeros(2), t, size, 1


class Tracker:
    def __init__(self, max_age_s: float = 1.0, gate: float = 1.2, smooth_s: float = 0.5):
        self.max_age_s, self.gate, self.smooth_s = max_age_s, gate, smooth_s
        self.tracks: list[_Track] = []
        self._next_id = 1

    def update(self, refs, sizes, t: float):
        """refs: shoulder points, sizes: body width in px, t: seconds.

        Returns (track ids, speeds) aligned with refs. Speed is in body widths per second.
        """
        self.tracks = [k for k in self.tracks if t - k.t <= self.max_age_s]
        n = len(refs)
        ids, speeds = [None] * n, [0.0] * n
        matched = {}
        if n and self.tracks:
            R = np.array(refs, dtype=float)
            T = np.array([k.pos for k in self.tracks], dtype=float)
            S = np.maximum(np.array(sizes, dtype=float), 1.0)
            d = np.linalg.norm(R[:, None, :] - T[None, :, :], axis=2) / S[:, None]
            cost = np.where(d <= self.gate, d, 1e6)
            rows, cols = linear_sum_assignment(cost)
            matched = {int(r): int(c) for r, c in zip(rows, cols) if cost[r, c] < 1e5}
        for i in range(n):
            pos = np.array(refs[i], dtype=float)
            if i in matched:
                k = self.tracks[matched[i]]
                dt = max(1e-3, t - k.t)
                a = 1.0 - math.exp(-dt / self.smooth_s)
                k.vel = (1 - a) * k.vel + a * (pos - k.pos) / dt
                k.pos, k.t, k.size, k.hits = pos, t, float(sizes[i]), k.hits + 1
            else:
                k = _Track(self._next_id, pos, t, float(sizes[i]))
                self._next_id += 1
                self.tracks.append(k)
            ids[i] = k.id
            speeds[i] = float(np.linalg.norm(k.vel) / max(1.0, k.size))
        return ids, speeds
