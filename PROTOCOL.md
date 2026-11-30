# Seat protocol, version 1

How seat states travel from the detector to the backend and on to viewers (a seat-map
page, the terminal viewer, anything else). No video is ever sent, only seat states.

```
detector ──WebSocket /ws/detector (token)──> backend ──WebSocket /ws/seats──> viewers
                                               │
                         HTTP: GET /health   GET /api/layout   GET /api/seats
```

Code: `backend/main.py` (backend), `detection/transport.py` (detector side),
`tools/_net.py` (`Viewer`, a reference viewer). Tests: `tests/test_backend.py`,
`tests/test_transport.py`.

All packets are JSON text messages. Times (`ts`, `updated`) are milliseconds since
1970-01-01 UTC.

## Seats and states

- 32 seats. Ids look like `L2-3`: column `L`/`R` (left/right half of the picture), row
  `1`–`4` (1 = front, nearest the camera), position `1`–`4` along the bench from
  picture-left to picture-right.
- The full list, with benches and rows, comes from `GET /api/layout`
  (the file `config/layout.json`). Draw the seat map from it; do not hard-code ids.
- State codes:

  | code | name       | meaning                         |
  |------|------------|---------------------------------|
  | 0    | `VACANT`   | nobody there, no bag            |
  | 1    | `OCCUPIED` | a person sits there             |
  | 2    | `ITEM`     | a bag is there, nobody sits     |

## Two rooms

The backend knows every room in `config/layout.json` (the 4-seat room, `classroom-1`,
served at start) and `config/layout_*.json` (`classroom-3seat`: 2 x 5 benches, 3 seats
each). A calibration names its room, and the detector says that room in its hello. When
a detector for the other known room connects, the backend switches to it: every viewer
gets a new snapshot with the new `room`, all seats unknown (`updated: null`), status
`offline` until the detector reports. **A viewer that sees a snapshot for a room other
than the layout it drew must fetch `GET /api/layout` again and redraw.** Unknown rooms
are still refused.

## Detector status

Every snapshot has a `detector` field, and `status` packets announce changes.

| value         | meaning                                                                 | seat states are |
|---------------|-------------------------------------------------------------------------|-----------------|
| `offline`     | no detector connected                                                   | last known (none yet if `updated` is `null`) |
| `starting`    | detector connected, still watching before its states can be trusted (about 6 s) | last known |
| `live`        | detector running normally                                               | current |
| `camera_lost` | the detector gets no picture from the phone (for 3 s or more)           | frozen at last known |
| `misaligned`  | the camera moved too far, or the picture no longer matches the calibration | frozen at last known |

A page should show seats as current only when the status is `live`, and as
"last known" otherwise. `updated: null` means the backend has never received any
state (it was just started): show every seat as unknown, not as vacant.

## Viewers: `/ws/seats`

No login. Viewers can only read.

**1. Snapshot.** The first packet after connecting:

```json
{"type": "snapshot", "v": 1, "room": "classroom-1", "seq": 41, "ts": 1763341234567,
 "updated": 1763341230000, "detector": "live",
 "seats": {"L1-1": 1, "L1-2": 0, "L1-3": 2, "...": 0}}
```

`seats` has all 32 seats. `updated` is the time of the last seat change. `ts` is when
the backend sent this packet.

**2. Deltas.** Then one packet per change, with only the seats that changed:

```json
{"type": "delta", "seq": 42, "ts": 1763341235012, "changes": {"L2-3": 1}}
```

`ts` is when the detector saw the change (the detector computer's clock). `seq`
goes up by exactly one per delta.

**3. Status.** When the detector's status changes:

```json
{"type": "status", "detector": "camera_lost", "ts": 1763341240000}
```

**4. Ping.** Send the text `ping` and get `{"type": "pong", "ts": ...}`. Anything else
a viewer sends is ignored.

Rules for a viewer:

1. Apply the snapshot, then every delta in order.
2. Take the snapshot's `seq` as the starting point every time you get a snapshot
   (it starts again from 0 when the backend restarts).
3. If a delta's `seq` is not the previous one plus 1, reconnect to get a fresh
   snapshot. The backend never skips a number on one connection: a viewer that cannot
   keep up is disconnected instead (close code 1013).
4. When the connection drops, reconnect after a short wait (for example 1 s, then
   longer up to 10 s) and start again from the new snapshot.
5. Ignore packet types and fields you do not know (see Versioning).

Sizes: snapshot about 410 bytes, one changed seat about 65 bytes.

## HTTP

| request           | answer |
|-------------------|--------|
| `GET /health` (also `GET /`) | `{"status": "ok", "service": "seat-backend", "protocol": 1, "room": "classroom-1", "seats": 32, "detector": "live", "viewers": 3, "seq": 41, "token_configured": true}` |
| `GET /api/layout` | the content of `config/layout.json` |
| `GET /api/seats`  | the same object as the WebSocket snapshot, for clients that cannot use WebSockets (polling it is slower than the WebSocket) |

Any web page may call these (CORS allows GET from any origin).

## Detector: `/ws/detector`

Only one detector writes at a time, and it needs the token.

**Login.** Send the header `Authorization: Bearer <token>` when opening the WebSocket.
The token is `DETECTOR_TOKEN`, set on the backend and on the detector computer
(environment variable or the `.env` file). A missing or wrong token is refused before
the WebSocket opens (HTTP 403). If the backend has no `DETECTOR_TOKEN` set, no
detector can connect at all.

**On every connect and reconnect**, in this order:

1. Detector sends hello. It must be the first packet, within 12 s:
   ```json
   {"type": "hello", "v": 1, "room": "classroom-1"}
   ```
2. Backend answers with welcome:
   ```json
   {"type": "welcome", "v": 1, "room": "classroom-1", "seats": 32, "seq": 41}
   ```
   or with `{"type": "error", "message": "..."}` and closes the connection (code 1008)
   if the room or the version is wrong or no hello came. A refused connection changes
   nothing, not even a detector that is already connected.
3. Detector sends its full state, all 32 seats, if it has trusted states (a detector
   that is still `starting` has none yet and sends this later, when it has):
   ```json
   {"type": "snapshot", "ts": 1763341234567, "seats": {"L1-1": 1, "...": 0}}
   ```
4. Detector sends its status:
   ```json
   {"type": "status", "state": "starting"}
   ```
   `state` is one of `starting`, `live`, `camera_lost`, `misaligned`.

**After that, any time:**

- changes: `{"type": "delta", "ts": 1763341235012, "changes": {"L2-3": 1}}`
- status: `{"type": "status", "state": "live"}`
- heartbeat: `{"type": "hb"}`. The detector must send something at least every
  12 s. Ours sends a heartbeat after 3 s without any other packet.

What the backend does with it:

- It answers only bad packets: `{"type": "error", "message": "..."}`. The bad packet
  is ignored and the connection stays open.
- It forwards only real changes. Sending a seat's current state again changes nothing
  and sends nothing to viewers. A detector snapshot reaches viewers as one delta with
  just the seats that differ, or as nothing if none differ.
- The detector status stays what it was until the detector sends a status packet. The
  backend never reports `live` on its own.
- A new connection that has passed its hello replaces the old one (the old one is
  closed with code 4000). This is what happens when the detector reconnects over a
  link that died without the backend noticing.
- No packet for 12 s: the backend closes the connection (1001) and reports `offline`.
  The seat states are kept as last known.

Why the detector waits before sending its states: a newly started detector has every
seat at `VACANT` and needs 2 s of watching to see a person and 5 s to see a bag. If it
sent its states at once, viewers would see every occupied seat go empty for a few
seconds after each restart (measured: 27 seats wrong for up to 6 s,
`results/step8_restart/summary.json`). So it reports `starting` and sends its first
snapshot after 6 s of watching (`occupy_after_s`, and `item_after_s` + `item_every_s`,
in `detection/settings.py`).

## Close codes

| code | who      | meaning |
|------|----------|---------|
| 1008 | detector | hello refused (wrong room, other protocol version, no hello within 12 s). A wrong token is refused earlier, as HTTP 403 |
| 4000 | detector | replaced by a newer detector connection |
| 1001 | detector | no packet for 12 s |
| 1013 | viewer   | too many viewers (500), or this viewer fell 64 packets behind: reconnect later |
| 1003 | both     | sent something that is not text |
| 1009 | both     | sent a message bigger than 1 MB |

## Versioning

`v` is 1. A change that would break existing clients raises it, and the backend
refuses a detector that speaks another version. New packet types and new fields can be
added without raising it, which is why clients must ignore what they do not know.

## Timing

- Detector to viewer through a backend on the same computer: median 1.5 ms, worst
  6.8 ms (`results/step8_latency/local.json`). Through Railway, add the network trip
  to the server and back; measure it with `tools/measure_latency.py --url ...`.
- From something happening in the room to a viewer, almost all the delay is the seat
  logic's deliberate waiting, which stops seats from flickering: a person arriving
  about 2 s, a person leaving 4.5–5.5 s, a bag about 5 s
  (`results/step8_e2e/summary.json`).

## Tools

- `tools/viewer_client.py --url wss://HOST`: a viewer in the terminal (seat map + every change).
- `tools/fake_detector.py --url wss://HOST`: sends made-up changes, for building a page without the camera.
- `tools/measure_latency.py --url wss://HOST` (or `--local`): delay detector → viewer.
