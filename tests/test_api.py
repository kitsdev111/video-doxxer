from pathlib import Path
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from videodoxxer.web.app import app

client = TestClient(app)


def test_health_and_index():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    r2 = client.get("/")
    assert r2.status_code == 200
    assert "VideoDoxxer" in r2.text


def test_curve_preview_and_ingest(tmp_path: Path):
    r = client.post(
        "/api/curve-preview",
        json={
            "t_cpa_sec": 30.0,
            "f0_hz": 120.0,
            "speed_mps": 100.0,
            "slant_range_m": 2000.0,
            "t_start_sec": 10.0,
            "t_end_sec": 50.0,
        },
    )
    assert r.status_code == 200
    pts = r.json()["points"]
    assert len(pts) == 60
    assert pts[0]["f"] > pts[-1]["f"]

    # Create tiny WAV file and test /api/ingest
    wav_path = tmp_path / "clip.wav"
    sr = 4000
    t = np.arange(0, 12.0, 1.0 / sr)
    sig = 0.1 * np.sin(2 * np.pi * 100.0 * t).astype(np.float32)
    sf.write(str(wav_path), sig, sr)

    with open(wav_path, "rb") as f:
        res = client.post("/api/ingest", files={"file": ("clip.wav", f, "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    assert "session_id" in body
    assert "spectrogram" in body
