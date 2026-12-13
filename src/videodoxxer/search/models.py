"""Data models for Doppler events, search configuration, and geolocation results."""

from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


class DopplerEvent(BaseModel):
    """A single detected aircraft Doppler flyover curve in the recording."""

    id: str = Field(..., description="Unique event identifier, e.g. E1")
    t_cpa_sec: float = Field(..., description="Time of closest point of approach in audio (seconds from start)")
    f0_hz: float = Field(..., gt=10.0, lt=2000.0, description="Rest fundamental frequency (Hz)")
    speed_mps: float = Field(..., gt=15.0, lt=350.0, description="Estimated aircraft ground speed (m/s)")
    slant_range_m: float = Field(..., gt=50.0, lt=30000.0, description="Estimated CPA slant distance (m)")
    t_start_sec: float = Field(..., description="Visible curve start time in audio (seconds)")
    t_end_sec: float = Field(..., description="Visible curve end time in audio (seconds)")
    confidence: float = Field(0.5, ge=0.0, le=1.0, description="Detection confidence [0, 1]")
    harmonics: list[int] = Field(default_factory=lambda: [1], description="Detected harmonic multipliers")
    snr_db: float = Field(0.0, description="Estimated ridge SNR in dB")


class BoundingBox(BaseModel):
    """Geographic bounding box in WGS84 degrees."""

    min_lat: float = Field(..., ge=-90.0, le=90.0)
    max_lat: float = Field(..., ge=-90.0, le=90.0)
    min_lon: float = Field(..., ge=-180.0, le=180.0)
    max_lon: float = Field(..., ge=-180.0, le=180.0)


class SearchConfig(BaseModel):
    """Configuration for global or bounded ADS-B Doppler geolocation search."""

    date_utc: str = Field(..., description="Recording date in YYYY-MM-DD (UTC)")
    bbox: Optional[BoundingBox] = Field(
        None,
        description="Optional region filter. If None, searches the entire world via corridor intersection.",
    )
    time_window_utc: Optional[tuple[str, str]] = Field(
        None,
        description="Optional UTC time window (HH:MM:SS, HH:MM:SS) for recording start time.",
    )
    speed_tol_frac: float = Field(0.25, ge=0.02, le=0.5, description="Relative speed tolerance")
    range_tol_frac: float = Field(0.60, ge=0.05, le=0.9, description="Relative slant range tolerance")
    f0_tol_frac: float = Field(0.08, ge=0.01, le=0.25, description="Allowed f0 shift during scoring")
    dt_tol_sec: float = Field(8.0, ge=1.0, le=30.0, description="Allowed inter-event delta-t tolerance (s)")
    coarse_grid_m: float = Field(400.0, ge=100.0, le=2000.0, description="Coarse corridor grid step (m)")
    fine_grid_m: float = Field(50.0, ge=15.0, le=200.0, description="Fine heatmap grid step (m)")
    use_dem: bool = Field(True, description="Use global AWS Terrarium DEM elevation")
    use_weather: bool = Field(True, description="Use free Open-Meteo wind/temp aloft correction")
    apply_silence_rule: bool = Field(True, description="Penalize candidates where loud prop planes were silent")
    prop_only: bool = Field(True, description="Filter ADS-B tracks to propeller/turboprop aircraft")
    max_candidates: int = Field(25, ge=1, le=200)


class CandidateLocation(BaseModel):
    """A ranked geolocation hypothesis."""

    rank: int
    lat: float
    lon: float
    ground_elev_m: float
    score: float
    matched_flights: list[str]
    matched_types: list[str]
    estimated_start_utc: str
    clock_offset_sec: float
    silence_penalty: float = 0.0
    residual_hz: float = 0.0
    details: dict = Field(default_factory=dict)


class HeatmapPoint(BaseModel):
    lat: float
    lon: float
    score: float


class SearchResult(BaseModel):
    date_utc: str
    global_mode: bool
    candidates: list[CandidateLocation]
    heatmap: list[HeatmapPoint] = Field(default_factory=list)
    stats: dict = Field(default_factory=dict)
