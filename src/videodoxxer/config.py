"""Cross-platform configuration and directory management."""

from __future__ import annotations

import os
from pathlib import Path


def get_data_dir() -> Path:
    """Return the root data/cache directory (works on Linux, Windows, and Colab)."""
    env_dir = os.environ.get("VIDEODOXXER_DATA_DIR")
    if env_dir:
        base = Path(env_dir).expanduser().resolve()
    else:
        base = Path.cwd() / "data"
    base.mkdir(parents=True, exist_ok=True)
    return base


def get_adsb_cache_dir() -> Path:
    p = get_data_dir() / "adsb"
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_dem_cache_dir() -> Path:
    p = get_data_dir() / "dem"
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_uploads_dir() -> Path:
    p = get_data_dir() / "uploads"
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_jobs_dir() -> Path:
    p = get_data_dir() / "jobs"
    p.mkdir(parents=True, exist_ok=True)
    return p


SPEED_OF_SOUND_STD = 343.2  # m/s at 20 C, sea level
EARTH_RADIUS_M = 6_371_000.0
