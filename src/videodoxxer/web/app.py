"""FastAPI backend for VideoDoxxer Web UI."""

from __future__ import annotations

import shutil
import threading
import uuid
from pathlib import Path
from typing import Any, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from videodoxxer.audio.doppler import detect_doppler_events, straight_line_doppler_freq
from videodoxxer.audio.extract import (
    download_video_audio,
    extract_audio_to_wav,
    extract_media_metadata,
    load_audio,
)
from videodoxxer.audio.spectrogram import SpectrogramData, compute_spectrogram
from videodoxxer.config import get_uploads_dir
from videodoxxer.search.engine import run_geolocation_search
from videodoxxer.search.models import DopplerEvent, SearchConfig

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="VideoDoxxer", version="0.1.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# In-memory session & job store (single-node local / Oracle Cloud / Colab)
_SESSIONS: dict[str, dict[str, Any]] = {}
_JOBS: dict[str, dict[str, Any]] = {}
_LOCK = threading.Lock()


class CurvePreviewRequest(BaseModel):
    t_cpa_sec: float
    f0_hz: float
    speed_mps: float
    slant_range_m: float
    t_start_sec: float
    t_end_sec: float


class StartSearchRequest(BaseModel):
    session_id: str
    events: list[DopplerEvent]
    config: SearchConfig


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def health():
    return {"status": "ok", "version": "0.1.0"}


def _downsample_spectrogram_for_ui(spec: SpectrogramData, max_t: int = 420, max_f: int = 180) -> dict:
    """Downsample whitened spectrogram to a compact JSON grid for HTML5 Canvas rendering."""
    W = spec.whitened_db
    F, T = W.shape
    t_step = max(1, T // max_t)
    f_step = max(1, F // max_f)
    W_sub = W[::f_step, ::t_step]
    t_sub = spec.times_sec[::t_step]
    f_sub = spec.freqs_hz[::f_step]

    # Normalize to [0, 255] uint8-friendly integers
    vmin, vmax = -2.0, 10.0
    norm = np.clip((W_sub - vmin) / (vmax - vmin), 0.0, 1.0)
    return {
        "times": [round(float(x), 2) for x in t_sub],
        "freqs": [round(float(x), 1) for x in f_sub],
        "z": np.round(norm * 255.0).astype(int).tolist(),
        "duration_sec": round(float(spec.times_sec[-1]), 2) if len(spec.times_sec) else 0.0,
    }


@app.post("/api/ingest")
async def ingest_media(
    file: Optional[UploadFile] = File(None),
    url: Optional[str] = Form(None),
    min_snr: float = Form(2.5),
):
    """Upload any video/audio file or pass a URL, extract audio + metadata, and detect Doppler events."""
    if file is None and not url:
        raise HTTPException(status_code=400, detail="Provide either a file upload or a video URL.")

    session_id = uuid.uuid4().hex[:12]
    up_dir = get_uploads_dir() / session_id
    up_dir.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, Any] = {}

    try:
        if file is not None:
            safe_name = Path(file.filename or "upload.bin").name
            raw_path = up_dir / safe_name
            with open(raw_path, "wb") as out_f:
                shutil.copyfileobj(file.file, out_f)
            metadata = extract_media_metadata(raw_path)
            wav_path = extract_audio_to_wav(raw_path, up_dir / "audio.4000hz.wav")
        else:
            wav_path = download_video_audio(url.strip(), up_dir)  # type: ignore[union-attr]

        samples, sr = load_audio(wav_path)
        spec = compute_spectrogram(samples, sample_rate=sr)
        events = detect_doppler_events(spec, min_snr_db=min_snr)
        ui_spec = _downsample_spectrogram_for_ui(spec)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    with _LOCK:
        _SESSIONS[session_id] = {
            "spec": spec,
            "wav_path": wav_path,
            "metadata": metadata,
        }

    return {
        "session_id": session_id,
        "events": [e.model_dump() for e in events],
        "spectrogram": ui_spec,
        "metadata": metadata,
    }


@app.post("/api/curve-preview")
def curve_preview(req: CurvePreviewRequest):
    """Return modeled Doppler (t, f) points for interactive slider overlay."""
    t_arr = np.linspace(req.t_start_sec, req.t_end_sec, 60)
    f_arr = straight_line_doppler_freq(
        t_arr, req.t_cpa_sec, req.f0_hz, req.speed_mps, req.slant_range_m
    )
    return {
        "points": [{"t": round(float(t), 2), "f": round(float(f), 2)} for t, f in zip(t_arr, f_arr)]
    }


@app.post("/api/search")
def start_search(req: StartSearchRequest):
    """Launch global or regional geolocation search as a background job."""
    with _LOCK:
        sess = _SESSIONS.get(req.session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Session not found. Re-upload media first.")

    job_id = uuid.uuid4().hex[:12]
    with _LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "status": "running",
            "logs": ["Starting geolocation search..."],
            "result": None,
            "error": None,
        }

    def _worker():
        def log_cb(msg: str):
            with _LOCK:
                _JOBS[job_id]["logs"].append(msg)

        try:
            res = run_geolocation_search(
                spec=sess["spec"],
                events=req.events,
                config=req.config,
                progress_cb=log_cb,
            )
            with _LOCK:
                _JOBS[job_id]["result"] = res.model_dump()
                _JOBS[job_id]["status"] = "completed"
                _JOBS[job_id]["logs"].append("Search completed.")
        except Exception as exc:
            with _LOCK:
                _JOBS[job_id]["status"] = "failed"
                _JOBS[job_id]["error"] = str(exc)
                _JOBS[job_id]["logs"].append(f"Error: {exc}")

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    with _LOCK:
        job = _JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job
