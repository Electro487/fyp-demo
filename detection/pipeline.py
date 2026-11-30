"""One frame in, seat states out.

    engine (pose + bag models)  ->  people, bags
    assign                      ->  who is on which seat, which seats have a bag
    tracker                     ->  who is moving (walking past)
    state                       ->  VACANT / OCCUPIED / ITEM per seat, smoothed over time

Use process(frame, t) for video and streams, settle(frame) for a single still picture.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from detection.assign import assign_items, assign_people, blocked_seats
from detection.engine import Engine
from detection.layout import Calibration
from detection.people import merge_same_person
from detection.settings import load_settings
from detection.state import SeatStates
from detection.tracker import Tracker


@dataclass
class FrameResult:
    t: float
    persons: list
    infos: list                  # PersonInfo per person (seat, distance, why rejected)
    items: list                  # bags found in this frame ([] if the bag model did not run)
    present: dict                # seat -> True / False / None (view blocked or person moving)
    item_seats: dict | None      # seat -> confidence, or None if the bag model did not run
    states: dict                 # seat -> "VACANT" | "OCCUPIED" | "ITEM"
    changes: list                # [(seat, new state)] caused by this frame
    ms: dict = field(default_factory=dict)

    def counts(self) -> dict:
        out = {"VACANT": 0, "OCCUPIED": 0, "ITEM": 0}
        for v in self.states.values():
            out[v] += 1
        return out


class SeatPipeline:
    def __init__(self, engine: Engine, calibration: Calibration, settings: dict | None = None, log=print):
        self.engine = engine
        self.cal = calibration
        self.settings = settings or load_settings()
        self.log = log
        self.layout = calibration.layout
        self.layout_seats = self.layout.seats
        rows = {s["id"]: s["row"] for s in self.layout_seats}
        self.states = SeatStates(self.layout.seat_ids, rows, self.settings.get("logic"))
        self.tracker = Tracker()
        self.seats = []
        self.roi = None
        self._size = None
        self._last_item_t = None
        self._warned = False

    # ------------------------------------------------------------------ setup
    def set_calibration(self, calibration: Calibration):
        """Swap the calibration (after a camera re-alignment). Seat states are kept."""
        self.cal = calibration
        self._size = None

    def _prepare(self, frame):
        h, w = frame.shape[:2]
        if self._size == (w, h):
            return
        self._size = (w, h)
        self.seats = self.cal.seats(w, h)
        pipe = self.settings.get("pipeline", {})
        self.roi = self.cal.roi(w, h, tuple(pipe.get("crop_pad", (0.7, 1.3, 0.7, 0.35)))) if pipe.get("crop", True) else None
        if not self._warned:
            self._warned = True
            for msg in self.cal.warnings(w, h):
                self.log(f"[calibration] WARNING: {msg}")

    # ------------------------------------------------------------------ one frame
    def _observe(self, frame, t, run_items: bool, use_motion: bool):
        self._prepare(frame)
        t0 = time.perf_counter()
        persons = merge_same_person(self.engine.persons(frame, self.roi))
        t1 = time.perf_counter()
        speeds = tracks = None
        if use_motion:
            from detection.people import reference_point

            refs = [reference_point(p)[0] for p in persons]
            sizes = [float(p.box[2] - p.box[0]) for p in persons]
            tracks, speeds = self.tracker.update(refs, sizes, t)
        infos = assign_people(persons, self.seats, self.settings.get("assign"), speeds, tracks)
        present = {s.id: False for s in self.seats}
        for info in infos:
            if info.seat:
                present[info.seat] = None if info.moving else True
        for sid in blocked_seats(persons, infos, self.seats):
            if present[sid] is False:
                present[sid] = None
        t2 = time.perf_counter()
        items, item_seats = [], None
        if run_items and self.engine.item_net is not None:
            items = self.engine.items(frame, self.roi)
            item_seats = assign_items(items, self.seats, persons, infos)
            self._last_item_t = t
        t3 = time.perf_counter()
        ms = {"persons": round((t1 - t0) * 1000, 1), "logic": round((t2 - t1) * 1000, 1),
              "items": round((t3 - t2) * 1000, 1), "total": round((t3 - t0) * 1000, 1)}
        return persons, infos, items, present, item_seats, ms

    def process(self, frame, t: float | None = None, hold: bool = False) -> FrameResult:
        """Video / stream: feed frames in time order. t is in seconds (default: the clock).

        hold=True: the seat layout cannot be trusted right now (camera just moved).
        People are still detected, but no seat state changes on this frame.
        """
        t = time.monotonic() if t is None else float(t)
        every = self.settings.get("logic", {}).get("item_every_s", 1.0)
        run_items = (self._last_item_t is None or t - self._last_item_t >= every) and not hold
        persons, infos, items, present, item_seats, ms = self._observe(frame, t, run_items, use_motion=True)
        item_obs = None if item_seats is None else {s: True for s in item_seats}
        if hold:
            present, item_obs = {s: None for s in present}, None
        changes = self.states.update(t, present, item_obs)
        return FrameResult(t, persons, infos, items, present, item_seats, self.states.snapshot(), changes, ms)

    def settle(self, frame) -> FrameResult:
        """A single still picture: what is seen is taken as the state straight away."""
        persons, infos, items, present, item_seats, ms = self._observe(frame, 0.0, True, use_motion=False)
        item_obs = None if item_seats is None else {s: True for s in item_seats}
        before = self.states.snapshot()
        states = self.states.settle(present, item_obs)
        changes = [(s, v) for s, v in states.items() if before[s] != v]
        return FrameResult(0.0, persons, infos, items, present, item_seats, states, changes, ms)
