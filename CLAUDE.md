# Seat occupancy FYP — instructions for every session

**Start here:** read `PROGRESS.md` top to bottom before doing anything. It has the
current status, the next action, and a dated log of everything done so far.

## Rules

1. **Keep `PROGRESS.md` up to date after every change**, in the same session and
   before the final reply: what was built or changed, why, the test numbers, what is
   NOT tested, and the new "Current status / Next action". A new chat must be able to
   continue from that file alone. If commands, files or addresses change, update them
   there too (and in `DEPLOY.md` / `PROTOCOL.md` if those are affected).
2. **Never `git commit` or `git push` on your own.** Leave changes uncommitted and say
   at the end what is ready to commit and the command to run. Only commit/push when
   the user asks in that message.
3. Python: always `venv\Scripts\python.exe` from the repo root. Tests are plain
   scripts (`venv\Scripts\python.exe tests\test_backend.py`), not pytest.
4. Never commit `.env` (detector token), `images/`, `clips/` or camera pictures.

## Where things are (short)

- Detector (laptop): `detection/detector.py`; calibration tool `detection/calibrate_layout.py`.
- Backend (Render, `https://fyp-demo-70f8.onrender.com`): `backend/main.py`, `Dockerfile`.
- Website (Vercel, `https://fyp-demo-five.vercel.app`): `frontend/` (Vite, plain JS).
  `index.html` + `src/intro.js` = 3D scroll intro of the college building (three.js);
  `live.html` + `src/main.js` = live 2D seat map. The full website plan (intro -> inside
  3D room -> login -> admin -> history) is in `PROGRESS.md`, section "Website plan".
  Browser test: `tools/test_intro_page.mjs`.
- Rooms: `config/layout.json` (4 seats per bench) and `config/layout_3seat.json`.
- Packet format: `PROTOCOL.md`. Deploying: `DEPLOY.md`.
