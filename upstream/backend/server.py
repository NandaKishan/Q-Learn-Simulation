from pathlib import Path
import json
import subprocess
import sys

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware


ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results"
FRONTEND = ROOT / "frontend"

METRICS = RESULTS / "ui_hamiltonian_metrics.json"

app = FastAPI(
    title="Q-LEARN"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


process = None


@app.get("/")
def root():

    return FileResponse(
        FRONTEND / "index.html"
    )


@app.get("/api/hl/status")
def hl_status():

    if not METRICS.exists():

        return {
            "status": "idle",
            "iteration": 0,
            "total": 3000,
            "history": []
        }

    try:

        return json.loads(
            METRICS.read_text()
        )

    except Exception:

        return {
            "status": "loading",
            "history": []
        }


@app.post("/api/hl/start")
def hl_start():

    global process

    if (
        process is not None
        and process.poll() is None
    ):

        return {
            "status": "already_running"
        }

    METRICS.write_text(
        json.dumps({
            "status": "starting",
            "iteration": 0,
            "total": 3000,
            "history": []
        })
    )

    process = subprocess.Popen(
        [
            sys.executable,
            str(
                ROOT /
                "backend" /
                "ui_hamiltonian_trainer.py"
            )
        ],
        cwd=str(ROOT)
    )

    return {
        "status": "started"
    }


@app.get("/api/health")
def health():

    return {
        "status": "ok"
    }