import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from videodoxxer.audio.extract import extract_media_metadata, get_ffmpeg_executable
from videodoxxer.web.app import app

client = TestClient(app)


def test_extract_video_metadata_and_upload_mkv(tmp_path: Path):
    wav_path = tmp_path / "tone.wav"
    sr = 4000
    t = np.arange(0, 5.0, 1.0 / sr)
    sig = 0.1 * np.sin(2 * np.pi * 120.0 * t).astype(np.float32)
    sf.write(str(wav_path), sig, sr)

    mkv_path = tmp_path / "sample_video.mkv"
    ffmpeg = get_ffmpeg_executable()
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=64x64:d=5",
        "-i",
        str(wav_path),
        "-metadata",
        "creation_time=2026-11-02T14:23:11Z",
        "-c:v",
        "mpeg4",
        "-c:a",
        "aac",
        "-shortest",
        str(mkv_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    meta = extract_media_metadata(mkv_path)
    assert meta["date_utc"] == "2026-11-02"
    assert meta["time_utc"] == "14:23:11"
    assert meta["time_window_utc"] == ["14:03:11", "14:43:11"]

    with open(mkv_path, "rb") as f:
        res = client.post("/api/ingest", files={"file": ("sample_video.mkv", f, "video/x-matroska")})
    assert res.status_code == 200
    body = res.json()
    assert body["metadata"]["date_utc"] == "2026-11-02"
    assert body["metadata"]["creation_time_utc"] == "2026-11-02T14:23:11Z"
