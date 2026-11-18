"""Step 8: rehearse the Railway deployment on this computer, without Docker.

Does what the Dockerfile does: copies the same files (the Dockerfile's COPY lines,
as git would ship them: no ignored files) into an empty folder, makes a clean Python
environment, installs requirements.txt into it, and starts the backend with the same
command (python main.py, with PORT set). Then checks it from outside over real
sockets: /health, /api/layout, a viewer, a detector with a wrong token, and 200
changes to 3 viewers through the detector's real sender.

It proves that the file list and the package list are complete and that the start
command works. It cannot prove anything about Docker itself, Linux or Railway's network.

Run:  venv\\Scripts\\python.exe tools\\check_deploy.py          (needs internet for pip)
Out:  results/step8_deploy_check/summary.json
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import measure_latency  # noqa: E402
from _net import LocalBackend, Viewer  # noqa: E402

from detection.layout import load_layout  # noqa: E402
from detection.transport import Publisher, detector_url  # noqa: E402


def shipped_files(src: str) -> list[str]:
    """Files under src that a commit would contain (tracked + new, minus ignored)."""
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", src],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    return [f for f in out if (ROOT / f).is_file()]


def copy_like_dockerfile(app: Path) -> list[str]:
    copied = []
    for line in (ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts or parts[0].upper() != "COPY":
            continue
        *sources, dest = parts[1:]
        for src in sources:
            files = shipped_files(src)
            if not files:
                raise FileNotFoundError(f"Dockerfile copies {src}, but git would ship nothing there")
            is_dir = (ROOT / src).is_dir()
            for f in files:
                if is_dir:            # COPY dir/ dest/ copies the folder's contents into dest
                    target = app / dest / Path(f).relative_to(src.rstrip("/"))
                elif dest in (".", "./") or dest.endswith("/"):
                    target = app / dest / Path(f).name
                else:
                    target = app / dest
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / f, target)
                copied.append(str(target.relative_to(app)).replace("\\", "/"))
    return copied


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.loads(r.read())


def main():
    out = ROOT / "results" / "step8_deploy_check"
    out.mkdir(parents=True, exist_ok=True)
    summary = {"checks": {}}
    checks = summary["checks"]
    with tempfile.TemporaryDirectory(prefix="seat-deploy-", ignore_cleanup_errors=True) as tmp:
        app, env_dir = Path(tmp) / "app", Path(tmp) / "env"
        summary["copied"] = copy_like_dockerfile(app)
        print("copied like the Dockerfile:", ", ".join(summary["copied"]))
        subprocess.run([sys.executable, "-m", "venv", str(env_dir)], check=True)
        py = env_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
        t0 = time.monotonic()
        pip = subprocess.run([str(py), "-m", "pip", "install", "--no-cache-dir", "--disable-pip-version-check",
                              "-r", "requirements.txt"], cwd=app, capture_output=True, text=True)
        summary["pip_seconds"] = round(time.monotonic() - t0, 1)
        if pip.returncode != 0:
            summary["pip_error"] = pip.stdout[-3000:] + pip.stderr[-3000:]
            (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
            sys.exit("pip install failed:\n" + summary["pip_error"])
        summary["python"] = subprocess.run([str(py), "-c", "import sys; print(sys.version.split()[0])"],
                                           capture_output=True, text=True).stdout.strip()
        summary["installed"] = subprocess.run([str(py), "-m", "pip", "freeze", "--disable-pip-version-check"],
                                              capture_output=True, text=True).stdout.split()
        print(f"clean environment: Python {summary['python']}, pip install took {summary['pip_seconds']} s")

        layout = load_layout()
        backend = LocalBackend(python=str(py), cwd=app)
        t0 = time.monotonic()
        backend.start()
        summary["start_seconds"] = round(time.monotonic() - t0, 1)
        try:
            h = get_json(backend.http + "/health")
            checks["health"] = h["status"] == "ok" and h["seats"] == 32 and h["token_configured"] and h["detector"] == "offline"
            lay = get_json(backend.http + "/api/layout")
            checks["layout_from_config"] = [s["id"] for s in lay["seats"]] == layout.seat_ids
            v = Viewer(backend.ws)
            checks["viewer_gets_snapshot"] = v.connected.wait(5) and len(v.seats) == 32
            v.close()
            logs = []
            bad = Publisher(detector_url(backend.ws), "wrong-token", layout.room["id"], log=logs.append)
            checks["wrong_token_refused"] = not bad.wait_connected(2)
            bad.close()
            checks["wrong_token_explained"] = any("refused the token" in m for m in logs)
            res = measure_latency.run(backend.ws, backend.token, viewers_n=3, changes_n=200, gap=0.02)
            viewers, pub, state, _ = res.pop("_objects")
            for x in viewers:
                x.close()
            pub.close()
            checks["changes_delivered_in_order"] = (res["lost"] == 0 and res["gaps_in_numbering"] == 0
                                                    and res["all_viewers_have_the_right_final_state"])
            summary["latency_ms"] = res["latency_ms"]
            checks["detector_offline_after_close"] = get_json(backend.http + "/health")["detector"] == "offline"
        finally:
            backend.stop()

    summary["all_passed"] = all(checks.values())
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'} {name}")
    print(f"server started in {summary['start_seconds']} s; detector -> viewer median "
          f"{summary['latency_ms']['median']} ms, worst {summary['latency_ms']['max']} ms")
    print(f"{sum(checks.values())}/{len(checks)} passed; saved {out / 'summary.json'}")
    sys.exit(0 if summary["all_passed"] else 1)


if __name__ == "__main__":
    main()
