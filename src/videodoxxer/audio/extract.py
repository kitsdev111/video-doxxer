"""Cross-platform audio extraction from video/audio files and URLs."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf


def get_ffmpeg_executable() -> str:
    """Return path to ffmpeg binary (system PATH first, then imageio-ffmpeg)."""
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        return sys_ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            "ffmpeg not found on PATH and imageio-ffmpeg fallback failed. "
            "Install ffmpeg or run `pip install imageio-ffmpeg`."
        ) from exc


def extract_audio_to_wav(
    input_path: Path,
    output_wav: Optional[Path] = None,
    sample_rate: int = 4000,
) -> Path:
    """Extract mono PCM WAV at `sample_rate` Hz (4000 Hz covers up to 2000 Hz Nyquist)."""
    input_path = Path(input_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input media not found: {input_path}")

    if output_wav is None:
        output_wav = input_path.with_suffix(f".{sample_rate}hz.wav")

    # Fast path for already-mono WAV at matching rate
    if input_path.suffix.lower() == ".wav":
        try:
            info = sf.info(str(input_path))
            if info.samplerate == sample_rate and info.channels == 1:
                if input_path != output_wav:
                    shutil.copy2(input_path, output_wav)
                return output_wav
        except Exception:
            pass

    ffmpeg = get_ffmpeg_executable()
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-acodec",
        "pcm_s16le",
        str(output_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {proc.stderr[-500:]}")
    return output_wav


def download_video_audio(url: str, output_dir: Path, sample_rate: int = 4000) -> Path:
    """Download audio from a web video URL using yt-dlp (if installed) and convert to WAV."""
    try:
        import yt_dlp  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "yt-dlp is required for URL downloads. Install with: pip install 'videodoxxer[ytdlp]'"
        ) from exc

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg_executable()
    out_tmpl = str(output_dir / "%(id)s.%(ext)s")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": out_tmpl,
        "ffmpeg_location": str(Path(ffmpeg).parent),
        "quiet": True,
        "no_warnings": True,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
            }
        ],
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        vid_id = info.get("id", "downloaded")
        raw_wav = output_dir / f"{vid_id}.wav"
        if not raw_wav.exists():
            # Fallback search
            candidates = list(output_dir.glob(f"{vid_id}.*"))
            if not candidates:
                raise RuntimeError("yt-dlp did not produce an output file.")
            raw_wav = candidates[0]

    target_wav = output_dir / f"{vid_id}.{sample_rate}hz.wav"
    return extract_audio_to_wav(raw_wav, target_wav, sample_rate=sample_rate)


def load_audio(wav_path: Path) -> tuple[np.ndarray, int]:
    """Load mono float32 audio samples and sample rate."""
    data, sr = sf.read(str(wav_path), dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    return data, int(sr)


def extract_media_metadata(input_path: Path) -> dict:
    """Extract recording date/time (UTC) from video/audio container metadata via ffmpeg."""
    import re
    from datetime import datetime, timedelta, timezone

    input_path = Path(input_path)
    if not input_path.exists():
        return {}

    ffmpeg = get_ffmpeg_executable()
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(input_path)],
        capture_output=True,
        text=True,
    )
    stderr = proc.stderr or ""

    # Look for creation_time, com.apple.quicktime.creationdate, or date tags
    patterns = [
        r"creation_time\s*:\s*([0-9T:\-\.\+Z ]+)",
        r"com\.apple\.quicktime\.creationdate\s*:\s*([0-9T:\-\.\+Z ]+)",
        r"date\s*:\s*([0-9T:\-\.\+Z ]+)",
    ]
    raw_ts: Optional[str] = None
    for pat in patterns:
        m = re.search(pat, stderr, flags=re.IGNORECASE)
        if m:
            raw_ts = m.group(1).strip()
            break

    if not raw_ts:
        return {}

    # Parse ISO-8601 variants (e.g. 2026-11-02T14:23:11.000000Z or 2026-11-02 14:23:11+01:00)
    cleaned = raw_ts.replace(" ", "T")
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return {"raw_creation_time": raw_ts}

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)

    win_start = (dt - timedelta(minutes=20)).strftime("%H:%M:%S")
    win_end = (dt + timedelta(minutes=20)).strftime("%H:%M:%S")
    return {
        "raw_creation_time": raw_ts,
        "creation_time_utc": dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "date_utc": dt.strftime("%Y-%m-%d"),
        "time_utc": dt.strftime("%H:%M:%S"),
        "time_window_utc": [win_start, win_end],
    }

