"""Seat states over time: VACANT, OCCUPIED, ITEM.

Per seat there are two "buckets", one for a person and one for a bag. Each processed
frame pours in (seen) or drains (not seen); a frame where the seat's view is blocked
changes nothing. A bucket has to fill completely to switch on and empty completely to
switch off, so short glitches in either direction never flip a seat:

    person seen for   occupy_after_s  in a row  ->  OCCUPIED
    nobody seen for   vacate_after_s  in a row  ->  no longer OCCUPIED
    bag seen for      item_after_s              ->  bag flag on   (ITEM if nobody sits there)
    no bag seen for   item_clear_s              ->  bag flag off

Everything is in seconds, not frames, so it behaves the same at 5 fps and at 30 fps.
"""
from __future__ import annotations

VACANT, OCCUPIED, ITEM = "VACANT", "OCCUPIED", "ITEM"
STATE_CODE = {VACANT: 0, OCCUPIED: 1, ITEM: 2}
CODE_STATE = {v: k for k, v in STATE_CODE.items()}

DEFAULTS = {
    "occupy_after_s": 2.0,
    "vacate_after_s": 4.0,
    "vacate_extra_per_row_s": 0.5,   # back rows are missed more often: give them longer
    "item_after_s": 5.0,
    "item_clear_s": 5.0,
    "max_dt_s": 0.5,                 # a stalled stream must not count as a long observation
}


class _Bucket:
    __slots__ = ("level", "on", "t")

    def __init__(self):
        self.level, self.on, self.t = 0.0, False, None

    def feed(self, t: float, seen, rise_s: float, fall_s: float, max_dt: float) -> None:
        dt = 0.0 if self.t is None else max(0.0, min(max_dt, t - self.t))
        self.t = t
        if seen is None:           # view blocked: keep what we believed
            return
        if seen:
            self.level = min(1.0, self.level + (dt / rise_s if rise_s > 0 else 1.0))
            if self.level >= 1.0:
                self.on = True
        else:
            self.level = max(0.0, self.level - (dt / fall_s if fall_s > 0 else 1.0))
            if self.level <= 0.0:
                self.on = False


class SeatStates:
    def __init__(self, seat_ids: list[str], rows: dict | None = None, cfg: dict | None = None):
        self.cfg = {**DEFAULTS, **(cfg or {})}
        self.seat_ids = list(seat_ids)
        self.rows = rows or {}
        self.person = {s: _Bucket() for s in self.seat_ids}
        self.item = {s: _Bucket() for s in self.seat_ids}
        self.states = {s: VACANT for s in self.seat_ids}
        self.changed_at = {s: None for s in self.seat_ids}

    def _state(self, sid: str) -> str:
        if self.person[sid].on:
            return OCCUPIED
        return ITEM if self.item[sid].on else VACANT

    def update(self, t: float, present: dict, items: dict | None = None) -> list:
        """Feed one frame.

        present: {seat_id: True / False / None(blocked)} for every seat.
        items:   {seat_id: True / False} or None if the bag detector did not run this frame.
        Returns the list of changes [(seat_id, new_state), ...].
        """
        c = self.cfg
        changes = []
        for sid in self.seat_ids:
            vacate = c["vacate_after_s"] + c["vacate_extra_per_row_s"] * max(0, self.rows.get(sid, 1) - 1)
            self.person[sid].feed(t, present.get(sid, False), c["occupy_after_s"], vacate, c["max_dt_s"])
            if items is not None:
                self.item[sid].feed(t, bool(items.get(sid, False)), c["item_after_s"], c["item_clear_s"],
                                    max(c["max_dt_s"], 2.5))
            new = self._state(sid)
            if new != self.states[sid]:
                self.states[sid] = new
                self.changed_at[sid] = t
                changes.append((sid, new))
        return changes

    def settle(self, present: dict, items: dict | None = None) -> dict:
        """One still picture: take what is seen as the state, no waiting."""
        for sid in self.seat_ids:
            p, it = self.person[sid], self.item[sid]
            seen = bool(present.get(sid, False))   # blocked counts as not seen: a still has no history
            p.on, p.level = seen, 1.0 if seen else 0.0
            if items is not None:
                it.on = bool(items.get(sid, False))
                it.level = 1.0 if it.on else 0.0
            self.states[sid] = self._state(sid)
        return dict(self.states)

    def snapshot(self) -> dict:
        return dict(self.states)

    def codes(self) -> dict:
        return {s: STATE_CODE[v] for s, v in self.states.items()}
