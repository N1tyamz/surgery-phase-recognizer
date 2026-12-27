"""FastAPI backend server wrapping the Surgery Phase Recognizer PyTorch pipeline.

Serves:
- REST API under ``/api/*`` for health, config YAML, artifacts, background CLI jobs,
  and single-video multipart inference.
- Built React Liquid Glass frontend from ``webapp/dist`` (when built).

Run from repo root:
    python webapp/server.py
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import yaml
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"
DATA_DIR = REPO_ROOT / "data" / "cholec80"
CHECKPOINT_DIR = REPO_ROOT / "checkpoints"
OUTPUT_DIR = REPO_ROOT / "outputs"
UPLOAD_DIR = OUTPUT_DIR / "uploads"
DIST_DIR = Path(__file__).resolve().parent / "dist"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Surgery Phase Recognizer API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ManagedJob:
    def __init__(self, job_type: str, command: List[str]) -> None:
        self.id = str(uuid.uuid4())[:8]
        self.type = job_type
        self.command = command
        self.status = "running"
        self.started_at = time.time()
        self.finished_at: Optional[float] = None
        self.exit_code: Optional[int] = None
        self.logs: Deque[str] = deque(maxlen=400)
        self.proc: Optional[subprocess.Popen[str]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "command": self.command,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "exit_code": self.exit_code,
            "logs": list(self.logs),
        }


JOBS: Dict[str, ManagedJob] = {}
JOBS_LOCK = threading.Lock()


def _detect_torch() -> Dict[str, Any]:
    try:
        import torch

        cuda = bool(torch.cuda.is_available())
        mps = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
        dev = "cuda" if cuda else "mps" if mps else "cpu"
        return {"torch_available": True, "cuda_available": cuda, "mps_available": mps, "device": dev}
    except Exception:
        return {"torch_available": False, "cuda_available": False, "mps_available": False, "device": "cpu"}


def _launch_job(job_type: str, command: List[str]) -> ManagedJob:
    job = ManagedJob(job_type, command)
    with JOBS_LOCK:
        JOBS[job.id] = job

    def _runner() -> None:
        try:
            proc = subprocess.Popen(
                command,
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            job.proc = proc
            if proc.stdout is not None:
                for line in proc.stdout:
                    job.logs.append(line.rstrip("\n"))
            code = proc.wait()
            job.exit_code = code
            if job.status != "canceled":
                job.status = "completed" if code == 0 else "failed"
        except Exception as exc:
            job.logs.append(f"ERROR: {exc}")
            job.status = "failed"
            job.exit_code = -1
        finally:
            job.finished_at = time.time()

    threading.Thread(target=_runner, daemon=True).start()
    return job


def _parse_csv_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            parsed: Dict[str, Any] = {}
            for k, v in row.items():
                if v is None or v == "":
                    continue
                try:
                    num = float(v)
                    parsed[k] = int(num) if num.is_integer() and "." not in v else num
                except ValueError:
                    parsed[k] = v
            rows.append(parsed)
    return rows


@app.get("/api/health")
def health() -> Dict[str, Any]:
    torch_info = _detect_torch()
    videos_dir = DATA_DIR / "videos"
    frames_dir = DATA_DIR / "frames"
    videos_count = len([p for p in videos_dir.glob("*.mp4")]) if videos_dir.is_dir() else 0
    frames_count = len(list(frames_dir.glob("video*/*.jpg"))) if frames_dir.is_dir() else 0
    checkpoints = sorted(p.name for p in CHECKPOINT_DIR.iterdir() if p.is_file()) if CHECKPOINT_DIR.is_dir() else []
    outputs = sorted(p.name for p in OUTPUT_DIR.iterdir() if p.is_file()) if OUTPUT_DIR.is_dir() else []

    return {
        "status": "online",
        **torch_info,
        "ffmpeg_available": shutil.which("ffmpeg") is not None,
        "dataset_exists": videos_dir.is_dir(),
        "videos_count": videos_count,
        "frames_count": frames_count,
        "checkpoints": checkpoints,
        "outputs": outputs,
        "has_train_history": (OUTPUT_DIR / "train_history.csv").is_file(),
        "has_eval_metrics": (OUTPUT_DIR / "eval_metrics.json").is_file(),
    }


@app.get("/api/config")
def get_config() -> Dict[str, Any]:
    if not CONFIG_PATH.is_file():
        raise HTTPException(status_code=404, detail="configs/config.yaml not found")
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@app.put("/api/config")
def update_config(payload: Dict[str, Any]) -> Dict[str, Any]:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)
    return {"saved": True}


@app.get("/api/artifacts")
def get_artifacts() -> Dict[str, Any]:
    history_path = OUTPUT_DIR / "train_history.csv"
    metrics_path = OUTPUT_DIR / "eval_metrics.json"
    plots = sorted(p.name for p in OUTPUT_DIR.glob("*.png")) if OUTPUT_DIR.is_dir() else []

    return {
        "train_history": _parse_csv_rows(history_path) if history_path.is_file() else None,
        "eval_metrics": json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else None,
        "plots": plots,
    }


@app.get("/api/jobs")
def list_jobs() -> List[Dict[str, Any]]:
    with JOBS_LOCK:
        items = sorted(JOBS.values(), key=lambda j: j.started_at, reverse=True)
        return [j.to_dict() for j in items]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> Dict[str, Any]:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job.to_dict()


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> Dict[str, Any]:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    job.status = "canceled"
    if job.proc and job.proc.poll() is None:
        job.proc.terminate()
    job.finished_at = time.time()
    return job.to_dict()


@app.post("/api/jobs/extract")
def start_extract(payload: Dict[str, Any]) -> Dict[str, Any]:
    backend = str(payload.get("backend", "opencv"))
    if backend not in {"opencv", "ffmpeg"}:
        raise HTTPException(status_code=400, detail="backend must be opencv or ffmpeg")
    cmd = [
        sys.executable, "src/extract_frames.py",
        "--video_dir", str(DATA_DIR / "videos"),
        "--out_dir", str(DATA_DIR / "frames"),
        "--fps", str(int(payload.get("fps", 1))),
        "--backend", backend,
    ]
    resize = int(payload.get("resize_short_side", 0))
    if resize > 0:
        cmd.extend(["--resize_short_side", str(resize)])
    if payload.get("skip_existing", True):
        cmd.append("--skip_existing")
    return _launch_job("extract", cmd).to_dict()


@app.post("/api/jobs/train")
def start_train(payload: Dict[str, Any]) -> Dict[str, Any]:
    cmd = [
        sys.executable, "src/train.py",
        "--config", str(CONFIG_PATH),
        "--backbone", str(payload.get("backbone", "resnet50")),
        "--epochs", str(int(payload.get("epochs", 20))),
        "--batch_size", str(int(payload.get("batch_size", 32))),
        "--lr", str(float(payload.get("lr", 0.0001))),
        "--val_split_ratio", str(float(payload.get("val_split_ratio", 0.2))),
    ]
    if payload.get("fit_hmm", False):
        cmd.append("--fit_hmm")
    return _launch_job("train", cmd).to_dict()


@app.post("/api/jobs/train_temporal")
def start_train_temporal(payload: Dict[str, Any]) -> Dict[str, Any]:
    cmd = [
        sys.executable, "src/train_temporal.py",
        "--config", str(CONFIG_PATH),
        "--checkpoint", str(payload.get("checkpoint", "checkpoints/best_endonet.pt")),
        "--epochs", str(int(payload.get("epochs", 25))),
        "--batch_size", str(int(payload.get("batch_size", 4))),
    ]
    if payload.get("recompute_features", False):
        cmd.append("--recompute_features")
    if payload.get("fit_hmm", False):
        cmd.append("--fit_hmm")
    return _launch_job("train_temporal", cmd).to_dict()


@app.post("/api/jobs/evaluate")
def start_evaluate(payload: Dict[str, Any]) -> Dict[str, Any]:
    cmd = [
        sys.executable, "src/evaluate.py",
        "--config", str(CONFIG_PATH),
        "--checkpoint", str(payload.get("checkpoint", "checkpoints/best_endonet.pt")),
    ]
    if payload.get("hmm_path"):
        cmd.extend(["--hmm_path", str(payload["hmm_path"])])
    if payload.get("temporal_checkpoint"):
        cmd.extend(["--temporal_checkpoint", str(payload["temporal_checkpoint"])])
    return _launch_job("evaluate", cmd).to_dict()


@app.post("/api/infer")
async def infer_video(
    video: UploadFile = File(...),
    use_hmm: bool = Form(True),
    use_bilstm: bool = Form(True),
    export_video: bool = Form(True),
    tool_threshold: float = Form(0.5),
) -> Dict[str, Any]:
    ckpt = CHECKPOINT_DIR / "best_endonet.pt"
    if not ckpt.is_file():
        raise HTTPException(status_code=400, detail="checkpoints/best_endonet.pt not found")

    run_id = uuid.uuid4().hex[:8]
    safe_suffix = Path(video.filename or "input.mp4").suffix.lower() or ".mp4"
    in_path = UPLOAD_DIR / f"upload_{run_id}{safe_suffix}"
    out_csv = OUTPUT_DIR / f"infer_{run_id}.csv"
    out_plot = OUTPUT_DIR / f"infer_{run_id}.png"
    out_vid = OUTPUT_DIR / f"infer_{run_id}.mp4"

    content = await video.read()
    in_path.write_bytes(content)

    cmd = [
        sys.executable, "src/inference.py",
        "--video", str(in_path),
        "--checkpoint", str(ckpt),
        "--config", str(CONFIG_PATH),
        "--out_csv", str(out_csv),
        "--out_plot", str(out_plot),
        "--tool_threshold", str(tool_threshold),
    ]
    if export_video:
        cmd.extend(["--out_video", str(out_vid)])
    hmm_path = CHECKPOINT_DIR / "phase_hmm.npz"
    if use_hmm and hmm_path.is_file():
        cmd.extend(["--hmm_path", str(hmm_path)])
    bilstm_path = CHECKPOINT_DIR / "best_bilstm.pt"
    if use_bilstm and bilstm_path.is_file():
        cmd.extend(["--temporal_checkpoint", str(bilstm_path)])

    res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    if res.returncode != 0:
        raise HTTPException(status_code=500, detail=res.stderr or res.stdout or "Inference failed")

    return {
        "mode": "live",
        "rows": _parse_csv_rows(out_csv),
        "csv_url": f"/api/outputs/{out_csv.name}",
        "plot_url": f"/api/outputs/{out_plot.name}" if out_plot.is_file() else None,
        "video_url": f"/api/outputs/{out_vid.name}" if out_vid.is_file() else None,
    }


@app.get("/api/outputs/{filename}")
def serve_output(filename: str) -> FileResponse:
    # Strict path traversal prevention
    safe_name = Path(filename).name
    target = (OUTPUT_DIR / safe_name).resolve()
    if target.parent != OUTPUT_DIR.resolve() or not target.is_file():
        raise HTTPException(status_code=404, detail="Output file not found")
    return FileResponse(str(target))


if DIST_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=str(DIST_DIR / "assets")), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = (DIST_DIR / full_path).resolve()
        if full_path and candidate.is_file() and str(candidate).startswith(str(DIST_DIR.resolve())):
            return FileResponse(str(candidate))
        return FileResponse(str(DIST_DIR / "index.html"))


if __name__ == "__main__":
    import os
    import uvicorn

    port = int(os.environ.get("PORT", "8080"))
    uvicorn.run(app, host="0.0.0.0", port=port)
