"""Free global atmospheric wind & temperature lookup via Open-Meteo (no API key)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import httpx

from videodoxxer.config import SPEED_OF_SOUND_STD


@dataclass
class AtmosphericState:
    temp_c: float = 15.0
    wind_speed_mps: float = 0.0
    wind_from_deg: float = 0.0  # meteorological convention (direction wind blows FROM)

    @property
    def speed_of_sound_mps(self) -> float:
        """c = 331.3 * sqrt(1 + T_C / 273.15)."""
        return 331.3 * math.sqrt(max(0.1, 1.0 + self.temp_c / 273.15))

    @property
    def wind_vector_en(self) -> tuple[float, float]:
        """Return (u_east, v_north) velocity of the air mass in m/s."""
        # Wind blowing FROM `wind_from_deg` moves TOWARD `wind_from_deg + 180`
        to_rad = math.radians(self.wind_from_deg + 180.0)
        u_east = self.wind_speed_mps * math.sin(to_rad)
        v_north = self.wind_speed_mps * math.cos(to_rad)
        return u_east, v_north


def fetch_atmospheric_state(
    lat: float,
    lon: float,
    date_utc: str,
    hour_utc: Optional[int] = None,
) -> AtmosphericState:
    """Fetch free historical temperature & 100m/850hPa wind from Open-Meteo Archive API."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": round(lat, 3),
        "longitude": round(lon, 3),
        "start_date": date_utc,
        "end_date": date_utc,
        "hourly": "temperature_2m,wind_speed_100m,wind_direction_100m",
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(url, params=params)
            if resp.status_code != 200:
                return AtmosphericState()
            data = resp.json()
        hourly = data.get("hourly", {})
        temps = hourly.get("temperature_2m", [])
        ws = hourly.get("wind_speed_100m", [])
        wd = hourly.get("wind_direction_100m", [])
        if not temps:
            return AtmosphericState()
        idx = hour_utc if (hour_utc is not None and 0 <= hour_utc < len(temps)) else 12
        t_val = temps[idx] if temps[idx] is not None else 15.0
        w_val = ws[idx] if (idx < len(ws) and ws[idx] is not None) else 0.0
        d_val = wd[idx] if (idx < len(wd) and wd[idx] is not None) else 0.0
        return AtmosphericState(temp_c=float(t_val), wind_speed_mps=float(w_val), wind_from_deg=float(d_val))
    except Exception:
        return AtmosphericState()
