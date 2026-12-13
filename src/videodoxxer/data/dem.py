"""Global free Digital Elevation Model (DEM) via AWS Open Data Mapzen Terrarium tiles."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import httpx
import numpy as np
from PIL import Image

from videodoxxer.config import get_dem_cache_dir

TERRARIUM_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"


def latlon_to_tile(lat: float, lon: float, zoom: int = 11) -> tuple[int, int]:
    """Convert WGS84 (lat, lon) to slippy-map tile indices (x, y) at `zoom`."""
    lat_rad = math.radians(max(-85.0511, min(85.0511, lat)))
    n = 1 << zoom
    x = int((lon + 180.0) / 360.0 * n) % n
    y = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    y = max(0, min(n - 1, y))
    return x, y


def latlon_to_tile_pixel(lat: float, lon: float, zoom: int = 11) -> tuple[int, int, float, float]:
    """Return (tile_x, tile_y, px_x, px_y) in [0, 256) within the tile."""
    lat_rad = math.radians(max(-85.0511, min(85.0511, lat)))
    n = 1 << zoom
    xf = ((lon + 180.0) / 360.0 * n)
    yf = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    tx = int(math.floor(xf)) % n
    ty = max(0, min(n - 1, int(math.floor(yf))))
    px = (xf - math.floor(xf)) * 256.0
    py = (yf - math.floor(yf)) * 256.0
    return tx, ty, px, py


def decode_terrarium_rgb(rgb: np.ndarray) -> np.ndarray:
    """Decode Mapzen Terrarium RGB array (..., 3) into elevation in meters."""
    r = rgb[..., 0].astype(np.float64)
    g = rgb[..., 1].astype(np.float64)
    b = rgb[..., 2].astype(np.float64)
    return (r * 256.0 + g + b / 256.0) - 32768.0


class GlobalDEM:
    """Cached global DEM reader backed by AWS Terrarium PNG tiles (no API key required)."""

    def __init__(self, zoom: int = 11, cache_dir: Optional[Path] = None, offline: bool = False):
        self.zoom = zoom
        self.cache_dir = cache_dir or get_dem_cache_dir()
        self.offline = offline
        self._mem_cache: dict[tuple[int, int, int], np.ndarray] = {}

    def _get_tile(self, z: int, x: int, y: int) -> Optional[np.ndarray]:
        key = (z, x, y)
        if key in self._mem_cache:
            return self._mem_cache[key]

        tile_path = self.cache_dir / f"{z}_{x}_{y}.png"
        if not tile_path.exists():
            if self.offline:
                return None
            url = TERRARIUM_URL.format(z=z, x=x, y=y)
            try:
                with httpx.Client(timeout=15.0) as client:
                    resp = client.get(url)
                    if resp.status_code != 200:
                        return None
                    tile_path.write_bytes(resp.content)
            except Exception:
                return None

        try:
            img = Image.open(tile_path).convert("RGB")
            elev = decode_terrarium_rgb(np.asarray(img))
            self._mem_cache[key] = elev
            return elev
        except Exception:
            return None

    def get_elevation_m(self, lat: float, lon: float) -> float:
        """Query ground elevation (meters above sea level) at a single (lat, lon)."""
        tx, ty, px, py = latlon_to_tile_pixel(lat, lon, self.zoom)
        tile = self._get_tile(self.zoom, tx, ty)
        if tile is None:
            return 0.0
        ix = min(255, max(0, int(round(px))))
        iy = min(255, max(0, int(round(py))))
        return float(max(-500.0, tile[iy, ix]))

    def get_elevations_batch(self, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        """Vectorized elevation lookup for arrays of (lat, lon)."""
        out = np.zeros(len(lats), dtype=np.float64)
        for i, (la, lo) in enumerate(zip(lats, lons)):
            out[i] = self.get_elevation_m(float(la), float(lo))
        return out
