# Deploying the backend

## Current: Render (since 2026-11-28; Railway expired)

- Service `https://fyp-demo-70f8.onrender.com`: Render → New → Web Service → this GitHub
  repo, branch `feature/32-seats`, **Language: Docker** (uses the `Dockerfile`, leave the
  build and start commands empty), Health Check Path `/health`, environment variable
  `DETECTOR_TOKEN` = the same value as in the local `.env`. Do not set `PORT`.
- Every push to that branch redeploys. The website (`frontend/`, Vercel,
  `https://fyp-demo-five.vercel.app`) also deploys on push and points at Render by default.
- Check: `curl.exe https://fyp-demo-70f8.onrender.com/health` → `"status":"ok"`,
  `"token_configured":true`, `"rooms"` lists both rooms. Latency:
  `venv\Scripts\python.exe tools\measure_latency.py --url wss://fyp-demo-70f8.onrender.com`
  (only while the real detector is off).
- Free plan: sleeps after ~15 min without traffic; open `/health` a minute before a demo.
- The detector reads the address from `config/settings.json` (`backend.ws_url`).

The Railway notes below are kept for reference; the steps 1, 5 and 6 (token, tests,
troubleshooting table) apply to Render the same way.

## Old: Railway

Only the backend goes to Railway: a small web server that relays seat states. The
detector (camera, models) keeps running on the laptop in the classroom and connects
to it. What gets built is the `Dockerfile` (Python 3.14, the exact package versions in
`requirements.txt`, start command `python main.py`); `railway.json` tells Railway to
use it and to check `GET /health` before switching to a new deployment.

The service so far: project "ideal-amazement", address
`https://fyp-demo-production-5c42.up.railway.app`. Its last deployments (September and
October 2026) all failed right after a successful build. They started the server with
`uvicorn ... --port $PORT`; the new setup reads the port inside Python and pins the
Python version, which removes the likely causes. If it still fails, step 6 says where
to look.

## 1. Choose a token (once)

```powershell
venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))"
```

Put it in a file named `.env` in the project folder (it is in `.gitignore`, never
committed), one line:

```
DETECTOR_TOKEN=paste-the-token-here
```

## 2. Give Railway the same token

Railway dashboard → project → the service → **Variables** → **New Variable**:
`DETECTOR_TOKEN` = the same token. Do not set `PORT`; Railway sets it.

## 3. Let Railway see this branch

The 32-seat work is on branch `feature/32-seats`; the service deployed `main` before.
Either:

- **Deploy the branch:** service → **Settings** → **Source** → branch
  `feature/32-seats`, then push it:
  `git push origin feature/32-seats`
- **or merge first:** merge `feature/32-seats` into `main` and push `main`.

Every push to that branch deploys again.

## 4. Check the address

Service → **Settings** → **Networking**: there must be a public domain. If it is not
`fyp-demo-production-5c42.up.railway.app` any more (or you click **Generate Domain**),
put the new one in `config/settings.json`:

```json
"backend": { "ws_url": "wss://NEW-NAME.up.railway.app/ws/detector" }
```

## 5. Watch the deployment, then test it

Service → **Deployments** → the newest one. **Build Logs** should end with the image
being pushed; **Deploy Logs** should show `Uvicorn running on http://0.0.0.0:...` and
the healthcheck succeeding.

From the laptop:

```powershell
# 1. Is it up, and does it have the token?  Expect "status":"ok" and "token_configured":true
curl.exe https://fyp-demo-production-5c42.up.railway.app/health

# 2. Delay from this laptop through Railway and back (saved in results\step8_latency\remote.json)
venv\Scripts\python.exe tools\measure_latency.py --url wss://fyp-demo-production-5c42.up.railway.app

# 3. Watch it in the terminal (window 1), feed it made-up changes (window 2)
venv\Scripts\python.exe tools\viewer_client.py --url wss://fyp-demo-production-5c42.up.railway.app
venv\Scripts\python.exe tools\fake_detector.py --url wss://fyp-demo-production-5c42.up.railway.app --seconds 30
```

Run the checks in 2 and 3 only while the real detector is NOT running. Only one
detector can write at a time; a test tool would push the real detector off (and the
real detector would push it back a moment later, over and over), and viewers would
see made-up states until the real detector has reconnected.

Then start the real detector as usual (`venv\Scripts\python.exe detection\detector.py`).
It reads the address from `config/settings.json` and the token from `.env`. Its log
says `[backend] connected to wss://...` when it is through.

## 6. If something fails

| what you see | where | what it means |
|---|---|---|
| build fails at `pip install` | Build Logs | a package version cannot be installed: the error names it |
| `Healthcheck failed` | Deploy Logs | the server did not answer `/health` within 60 s: look above it for a Python error (traceback) |
| `DETECTOR_TOKEN is not set` | Deploy Logs | step 2 is missing. The server runs, but no detector can connect |
| `404 Application not found` on the address | browser | no deployment is running for that domain: check Deployments, and the plan/credits on the account |
| detector log: `the backend refused the token` | laptop | the token in `.env` and on Railway differ |
| detector log: `the backend address answers 'not found'` | laptop | wrong address in `config/settings.json`, or the backend is not deployed |
| detector log: `the backend refused this detector: this backend serves room ...` | laptop | `config/layout.json` differs between the laptop and the deployed branch |

The same build can be checked on the laptop without Railway or Docker:
`venv\Scripts\python.exe tools\check_deploy.py` (copies the files the Dockerfile copies
into an empty folder, installs `requirements.txt` into a clean Python environment,
starts `python main.py` and tests it).
