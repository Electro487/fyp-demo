"""Start the seat backend: `python main.py` from the repo root.

Reads PORT (default 8000) and HOST (default 0.0.0.0) from the environment, so the
start command needs no shell to expand $PORT. Railway runs exactly this (railway.json,
Procfile). `uvicorn main:app` also works, because `app` is imported here.
"""
from backend.main import app, serve  # noqa: F401

if __name__ == "__main__":
    serve()
