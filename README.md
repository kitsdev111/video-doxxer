# VideoDoxxer

Global passive acoustic aircraft Doppler geolocation tool (**Web UI + CLI**) using **100% free public data** (no paid APIs).

Based on the OSINT technique demonstrated in [*I discovered a sound that leaks your exact location (and it's everywhere)*](https://www.youtube.com/watch?v=UytYrhYLOKI):
1. Extracts low-frequency audio (30–650 Hz) and suppresses steady hums (50/60 Hz mains, HVAC).
2. Detects propeller aircraft Doppler S-curves (`f0`, speed `v`, slant range `d`, CPA time `t_CPA`) via Viterbi ridge tracing + nonlinear least squares.
3. Searches **global** historical ADS-B flight tracks ([adsb.lol `globe_history`](https://www.adsb.lol/docs/open-data/historical), ODbL 1.0) using DuckDB/Parquet corridor-intersection pruning (or an optional region/time filter).
4. Scores 3D emission-time acoustic curves using **global** elevation ([AWS Open Data Mapzen Terrarium DEM](https://registry.opendata.aws/terrain-tiles/)), **global** wind/temperature aloft ([Open-Meteo Archive](https://open-meteo.com/)), and the **silence constraint**.
5. Displays ranked candidates and a fine heatmap on **OpenStreetMap** (Leaflet).

---

## Installation (Linux & Windows)

Requires Python 3.10+. `imageio-ffmpeg` bundles `ffmpeg` automatically if you don't have it installed on PATH.

```bash
git clone https://github.com/kitsdev111/video-doxxer.git
cd video-doxxer
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -e ".[ytdlp,dev]"
```

## Quickstart: Web UI

```bash
videodoxxer serve --host 0.0.0.0 --port 8000
```
Open `http://localhost:8000` in your browser.

## Quickstart: CLI

```bash
# 1. Detect aircraft Doppler curves in a video/audio file or URL
videodoxxer detect sample.mp4 --out events.json

# 2. Run Global Search (entire world, date-only)
videodoxxer search sample.mp4 --date 2026-11-01 --out result.json

# 3. Optional: Narrow by region (--bbox) and/or UTC time window for faster results
videodoxxer search sample.mp4 --date 2026-11-01 \
  --bbox 47.2,18.7,47.8,19.4 \
  --time-window 13:00:00,15:00:00
```

## Docker / Oracle Cloud Deployment

```bash
docker build -t videodoxxer .
docker run -d -p 8000:8000 -v $(pwd)/data:/app/data videodoxxer
```

## Google Colab Quickstart

```python
!git clone https://github.com/kitsdev111/video-doxxer.git
%cd video-doxxer
!pip install -q -e ".[ytdlp]"
!videodoxxer search /content/video.mp4 --date 2026-11-01
```
To use the Web UI from Colab, start `videodoxxer serve --port 8000 &` and expose port 8000 with `google.colab.output.serve_kernel_port_as_window(8000)` or `cloudflared`.
