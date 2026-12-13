"""3D acoustic forward model: ENU projection, emission-time delay, and Doppler curves."""

from __future__ import annotations

import math
import numpy as np

from videodoxxer.config import EARTH_RADIUS_M, SPEED_OF_SOUND_STD
from videodoxxer.data.adsb import FlightSegment
from videodoxxer.data.weather import AtmosphericState


def latlon_to_enu_m(
    lats: np.ndarray | float,
    lons: np.ndarray | float,
    lat0: float,
    lon0: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert WGS84 (lat, lon) to local East-North meters relative to (lat0, lon0)."""
    cos_lat0 = math.cos(math.radians(lat0))
    m_per_deg_lat = (math.pi / 180.0) * EARTH_RADIUS_M
    m_per_deg_lon = m_per_deg_lat * cos_lat0
    east = (np.asarray(lons, dtype=np.float64) - lon0) * m_per_deg_lon
    north = (np.asarray(lats, dtype=np.float64) - lat0) * m_per_deg_lat
    return east, north


def enu_m_to_latlon(
    east: np.ndarray | float,
    north: np.ndarray | float,
    lat0: float,
    lon0: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert local East-North meters back to WGS84 (lat, lon)."""
    cos_lat0 = math.cos(math.radians(lat0))
    m_per_deg_lat = (math.pi / 180.0) * EARTH_RADIUS_M
    m_per_deg_lon = m_per_deg_lat * cos_lat0
    lats = lat0 + np.asarray(north, dtype=np.float64) / m_per_deg_lat
    lons = lon0 + np.asarray(east, dtype=np.float64) / m_per_deg_lon
    return lats, lons


def compute_segment_cpa_for_grid(
    seg: FlightSegment,
    grid_lats: np.ndarray,
    grid_lons: np.ndarray,
    grid_elevs_m: np.ndarray,
    c: float = SPEED_OF_SOUND_STD,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each grid point (M,), compute (t_cpa_rx_sec, min_slant_range_m, speed_at_cpa_mps).

    Vectorized across grid points M and segment points N (with 1-second interpolation).
    """
    # Resample segment to ~1 s resolution around its track for accurate CPA
    t_dense = np.arange(seg.t_start, seg.t_end + 0.5, 1.0)
    if len(t_dense) < 2:
        t_dense = seg.times
    lat0 = float(np.mean(seg.lats))
    lon0 = float(np.mean(seg.lons))

    ac_e, ac_n = latlon_to_enu_m(
        np.interp(t_dense, seg.times, seg.lats),
        np.interp(t_dense, seg.times, seg.lons),
        lat0,
        lon0,
    )
    ac_z = np.interp(t_dense, seg.times, seg.alts_m)
    ac_gs = np.interp(t_dense, seg.times, seg.gs_mps)

    ge, gn = latlon_to_enu_m(grid_lats, grid_lons, lat0, lon0)
    gz = np.asarray(grid_elevs_m, dtype=np.float64)

    # Distances: (M, N)
    de = ac_e[None, :] - ge[:, None]
    dn = ac_n[None, :] - gn[:, None]
    dz = ac_z[None, :] - gz[:, None]
    R = np.sqrt(de * de + dn * dn + dz * dz)

    idx_min = np.argmin(R, axis=1)
    m_idx = np.arange(len(grid_lats))
    min_R = R[m_idx, idx_min]
    t_cpa_emit = t_dense[idx_min]
    t_cpa_rx = t_cpa_emit + min_R / c
    speed_cpa = ac_gs[idx_min]
    return t_cpa_rx, min_R, speed_cpa


def model_doppler_curve_from_segment(
    seg: FlightSegment,
    obs_lat: float,
    obs_lon: float,
    obs_elev_m: float,
    t_cpa_rx_abs: float,
    f0_hz: float,
    window_half_sec: float = 20.0,
    dt_step: float = 0.5,
    atmo: AtmosphericState | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Model the exact observed Doppler curve (t_rx_abs, f_obs_hz) for a FlightSegment
    at an observer location (obs_lat, obs_lon, obs_elev_m), accounting for:
      - 3D aircraft trajectory + ground elevation
      - Acoustic propagation delay tau -> t_rx = tau + R(tau) / c_eff
      - Wind advection if `atmo` is provided
    """
    c = atmo.speed_of_sound_mps if atmo else SPEED_OF_SOUND_STD
    u_wind, v_wind = atmo.wind_vector_en if atmo else (0.0, 0.0)

    t_lo = max(seg.t_start, t_cpa_rx_abs - window_half_sec - 40.0)
    t_hi = min(seg.t_end, t_cpa_rx_abs + window_half_sec + 10.0)
    if t_hi - t_lo < 4.0:
        return np.array([]), np.array([])

    tau = np.arange(t_lo, t_hi + dt_step * 0.5, dt_step)
    ac_lats = np.interp(tau, seg.times, seg.lats)
    ac_lons = np.interp(tau, seg.times, seg.lons)
    ac_alts = np.interp(tau, seg.times, seg.alts_m)

    ac_e, ac_n = latlon_to_enu_m(ac_lats, ac_lons, obs_lat, obs_lon)
    ac_z = ac_alts - obs_elev_m

    # Aircraft 3D velocity in ENU (finite difference on interpolated trajectory)
    ve = np.gradient(ac_e, tau)
    vn = np.gradient(ac_n, tau)
    vz = np.gradient(ac_z, tau)

    R = np.sqrt(ac_e * ac_e + ac_n * ac_n + ac_z * ac_z)
    R = np.maximum(R, 10.0)

    # Unit vector from observer to aircraft
    ue = ac_e / R
    un = ac_n / R
    uz = ac_z / R

    # Effective speed of sound along ray (observer <- aircraft = -u)
    wind_along_ray = -(u_wind * ue + v_wind * un)
    c_eff = np.maximum(250.0, c + wind_along_ray)

    t_rx_emit = tau + R / c_eff
    v_rad = ve * ue + vn * un + vz * uz  # positive = moving away from observer
    f_emit = f0_hz * c_eff / np.maximum(50.0, c_eff + v_rad)

    # Resample onto uniform t_rx grid around t_cpa_rx_abs
    t_rx_grid = np.arange(
        t_cpa_rx_abs - window_half_sec,
        t_cpa_rx_abs + window_half_sec + dt_step * 0.5,
        dt_step,
    )
    # t_rx_emit is monotonically increasing for subsonic aircraft
    order = np.argsort(t_rx_emit)
    t_rx_sorted = t_rx_emit[order]
    f_sorted = f_emit[order]

    valid = (t_rx_grid >= t_rx_sorted[0]) & (t_rx_grid <= t_rx_sorted[-1])
    if not np.any(valid):
        return np.array([]), np.array([])
    t_out = t_rx_grid[valid]
    f_out = np.interp(t_out, t_rx_sorted, f_sorted)
    return t_out, f_out
