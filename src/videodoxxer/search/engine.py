"""Global corridor-intersection coarse-to-fine geolocation search engine."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from videodoxxer.audio.spectrogram import SpectrogramData, sample_spectrogram_along_curve
from videodoxxer.config import EARTH_RADIUS_M, SPEED_OF_SOUND_STD
from videodoxxer.data.adsb import FlightSegment, ensure_adsb_parquet, query_segments_duckdb
from videodoxxer.data.dem import GlobalDEM
from videodoxxer.data.weather import AtmosphericState, fetch_atmospheric_state
from videodoxxer.search.models import (
    BoundingBox,
    CandidateLocation,
    DopplerEvent,
    HeatmapPoint,
    SearchConfig,
    SearchResult,
)
from videodoxxer.search.physics import (
    compute_segment_cpa_for_grid,
    enu_m_to_latlon,
    latlon_to_enu_m,
    model_doppler_curve_from_segment,
)


def _format_utc_time(date_utc: str, sec_of_day: float) -> str:
    base = datetime.strptime(date_utc, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    dt = base + timedelta(seconds=float(sec_of_day))
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_hhmmss(s: str) -> float:
    parts = [int(p) for p in s.strip().split(":")]
    while len(parts) < 3:
        parts.append(0)
    return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]


def _make_grid_in_bbox(
    min_lat: float,
    max_lat: float,
    min_lon: float,
    max_lon: float,
    step_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    lat0 = 0.5 * (min_lat + max_lat)
    lon0 = 0.5 * (min_lon + max_lon)
    e0, n0 = latlon_to_enu_m(min_lat, min_lon, lat0, lon0)
    e1, n1 = latlon_to_enu_m(max_lat, max_lon, lat0, lon0)
    es = np.arange(float(e0), float(e1) + step_m * 0.5, step_m)
    ns = np.arange(float(n0), float(n1) + step_m * 0.5, step_m)
    if len(es) == 0 or len(ns) == 0:
        return np.array([lat0]), np.array([lon0])
    EE, NN = np.meshgrid(es, ns)
    lats, lons = enu_m_to_latlon(EE.ravel(), NN.ravel(), lat0, lon0)
    return lats, lons


def _score_candidate_against_spectrogram(
    spec: SpectrogramData,
    segments: list[FlightSegment],
    events: list[DopplerEvent],
    lat: float,
    lon: float,
    elev_m: float,
    t_cpa_rx_abs_list: list[float],
    f0_tol_frac: float,
    atmo: AtmosphericState | None,
) -> tuple[float, float, list[float]]:
    """Optimize a single shared clock shift and per-event f0 against the spectrogram."""
    # Clock offset relative to event[0]'s audio time:
    # t_abs_audio_0 = t_cpa_rx_abs_list[0] - events[0].t_cpa_sec
    base_audio_start = t_cpa_rx_abs_list[0] - events[0].t_cpa_sec

    best_total_score = -1e9
    best_shift = 0.0
    best_f0s = [e.f0_hz for e in events]

    # Sweep small clock alignment shifts (-4s to +4s)
    for shift in (-3.0, -1.5, 0.0, 1.5, 3.0):
        audio_start_abs = base_audio_start + shift
        ev_scores: list[float] = []
        ev_f0s: list[float] = []
        for seg, ev, t_cpa_abs in zip(segments, events, t_cpa_rx_abs_list):
            t_rx_abs, f_unit = model_doppler_curve_from_segment(
                seg=seg,
                obs_lat=lat,
                obs_lon=lon,
                obs_elev_m=elev_m,
                t_cpa_rx_abs=t_cpa_abs,
                f0_hz=1.0,
                window_half_sec=max(14.0, 0.5 * (ev.t_end_sec - ev.t_start_sec)),
                atmo=atmo,
            )
            if len(t_rx_abs) < 5:
                ev_scores.append(-10.0)
                ev_f0s.append(ev.f0_hz)
                continue

            t_audio = t_rx_abs - audio_start_abs
            # Sweep f0 within +-f0_tol_frac
            best_f0_score = -1e9
            best_f0 = ev.f0_hz
            for scale in np.linspace(1.0 - f0_tol_frac, 1.0 + f0_tol_frac, 9):
                f0_try = ev.f0_hz * float(scale)
                sc = sample_spectrogram_along_curve(
                    spec, t_audio, f_unit * f0_try, harmonics=tuple(ev.harmonics)
                )
                if sc > best_f0_score:
                    best_f0_score = sc
                    best_f0 = f0_try
            ev_scores.append(best_f0_score)
            ev_f0s.append(best_f0)

        mean_score = float(np.mean(ev_scores))
        if mean_score > best_total_score:
            best_total_score = mean_score
            best_shift = shift
            best_f0s = ev_f0s

    return best_total_score, best_shift, best_f0s


def _compute_silence_penalty(
    all_prop_segments: list[FlightSegment],
    matched_ids: set[str],
    lat: float,
    lon: float,
    elev_m: float,
    audio_start_abs: float,
    audio_dur_sec: float,
    events: list[DopplerEvent],
    min_matched_range_m: float,
) -> float:
    """Penalize candidates where another propeller aircraft flew closer during a quiet window."""
    audio_end_abs = audio_start_abs + audio_dur_sec
    penalty = 0.0
    lat_arr = np.array([lat])
    lon_arr = np.array([lon])
    elev_arr = np.array([elev_m])

    for seg in all_prop_segments:
        if seg.segment_id in matched_ids:
            continue
        if seg.t_end < audio_start_abs or seg.t_start > audio_end_abs:
            continue
        # Quick bounding box check (~15 km)
        if (
            lat < seg.min_lat - 0.15
            or lat > seg.max_lat + 0.15
            or lon < seg.min_lon - 0.2
            or lon > seg.max_lon + 0.2
        ):
            continue
        t_cpa_rx, min_R, _ = compute_segment_cpa_for_grid(seg, lat_arr, lon_arr, elev_arr)
        t_audio_cpa = float(t_cpa_rx[0]) - audio_start_abs
        r_m = float(min_R[0])
        if 15.0 <= t_audio_cpa <= (audio_dur_sec - 15.0) and r_m < min_matched_range_m * 0.85:
            # Check if it's far from any detected event time
            if all(abs(t_audio_cpa - ev.t_cpa_sec) > 25.0 for ev in events):
                penalty += 2.0
    return penalty


def run_geolocation_search(
    spec: SpectrogramData,
    events: list[DopplerEvent],
    config: SearchConfig,
    parquet_path: Optional[Path] = None,
    dem: Optional[GlobalDEM] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> SearchResult:
    """Run global or bounded ADS-B Doppler geolocation search."""
    if not events:
        raise ValueError("At least one DopplerEvent is required to run search.")

    if parquet_path is None:
        parquet_path = ensure_adsb_parquet(
            config.date_utc,
            bbox=config.bbox,
            prop_only=config.prop_only,
            progress_cb=progress_cb,
        )

    if dem is None:
        dem = GlobalDEM(zoom=11, offline=False)

    t_min_sec = None
    t_max_sec = None
    if config.time_window_utc is not None:
        t_min_sec = _parse_hhmmss(config.time_window_utc[0]) - 600.0
        t_max_sec = _parse_hhmmss(config.time_window_utc[1]) + 3600.0

    # Sort events by SNR/confidence; use top 2 events for corridor pair intersection
    sorted_evs = sorted(events, key=lambda e: e.snr_db, reverse=True)
    primary_evs = sorted(sorted_evs[:2], key=lambda e: e.t_cpa_sec)
    ev1 = primary_evs[0]

    if progress_cb:
        progress_cb(f"Querying ADS-B segments for {ev1.id} (v={ev1.speed_mps:.1f} m/s)...")

    segs1 = query_segments_duckdb(
        parquet_path,
        speed_min_mps=ev1.speed_mps * (1.0 - config.speed_tol_frac),
        speed_max_mps=ev1.speed_mps * (1.0 + config.speed_tol_frac),
        bbox=config.bbox,
        t_min_sec=t_min_sec,
        t_max_sec=t_max_sec,
        prop_only=config.prop_only,
    )

    audio_dur_sec = float(spec.times_sec[-1] - spec.times_sec[0]) if len(spec.times_sec) > 1 else 60.0
    pair_candidates: list[dict] = []

    if len(primary_evs) >= 2:
        ev2 = primary_evs[1]
        dt_obs = ev2.t_cpa_sec - ev1.t_cpa_sec
        if progress_cb:
            progress_cb(
                f"Querying ADS-B segments for {ev2.id} (dt={dt_obs:.1f}s), "
                f"intersecting {len(segs1)} global corridors..."
            )
        segs2 = query_segments_duckdb(
            parquet_path,
            speed_min_mps=ev2.speed_mps * (1.0 - config.speed_tol_frac),
            speed_max_mps=ev2.speed_mps * (1.0 + config.speed_tol_frac),
            bbox=config.bbox,
            t_min_sec=t_min_sec,
            t_max_sec=t_max_sec,
            prop_only=config.prop_only,
        )

        # Corridor pair pruning: spatial overlap + time-offset overlap
        pad1_deg = max(0.08, (ev1.slant_range_m * (1.0 + config.range_tol_frac)) / 111320.0)
        pad2_deg = max(0.08, (ev2.slant_range_m * (1.0 + config.range_tol_frac)) / 111320.0)

        pairs: list[tuple[FlightSegment, FlightSegment, BoundingBox]] = []
        for s1 in segs1:
            t1_shifted_lo = s1.t_start + dt_obs - config.dt_tol_sec - 30.0
            t1_shifted_hi = s1.t_end + dt_obs + config.dt_tol_sec + 30.0
            for s2 in segs2:
                if s1.icao == s2.icao and abs(s1.t_start - s2.t_start) < 5.0:
                    continue
                if s2.t_end < t1_shifted_lo or s2.t_start > t1_shifted_hi:
                    continue
                # Bounding box intersection
                ilat_min = max(s1.min_lat - pad1_deg, s2.min_lat - pad2_deg)
                ilat_max = min(s1.max_lat + pad1_deg, s2.max_lat + pad2_deg)
                if ilat_min >= ilat_max:
                    continue
                lon_scale = 1.0 / max(0.2, math.cos(math.radians(0.5 * (ilat_min + ilat_max))))
                ilon_min = max(s1.min_lon - pad1_deg * lon_scale, s2.min_lon - pad2_deg * lon_scale)
                ilon_max = min(s1.max_lon + pad1_deg * lon_scale, s2.max_lon + pad2_deg * lon_scale)
                if ilon_min >= ilon_max:
                    continue
                if config.bbox is not None:
                    ilat_min = max(ilat_min, config.bbox.min_lat)
                    ilat_max = min(ilat_max, config.bbox.max_lat)
                    ilon_min = max(ilon_min, config.bbox.min_lon)
                    ilon_max = min(ilon_max, config.bbox.max_lon)
                    if ilat_min >= ilat_max or ilon_min >= ilon_max:
                        continue
                pairs.append(
                    (
                        s1,
                        s2,
                        BoundingBox(
                            min_lat=ilat_min,
                            max_lat=ilat_max,
                            min_lon=ilon_min,
                            max_lon=ilon_max,
                        ),
                    )
                )

        if progress_cb:
            progress_cb(f"Found {len(pairs)} compatible flight-corridor pairs. Running coarse grid...")

        r1_lo = ev1.slant_range_m * (1.0 - config.range_tol_frac)
        r1_hi = ev1.slant_range_m * (1.0 + config.range_tol_frac)
        r2_lo = ev2.slant_range_m * (1.0 - config.range_tol_frac)
        r2_hi = ev2.slant_range_m * (1.0 + config.range_tol_frac)

        for s1, s2, ibox in pairs:
            glats, glons = _make_grid_in_bbox(
                ibox.min_lat, ibox.max_lat, ibox.min_lon, ibox.max_lon, config.coarse_grid_m
            )
            if len(glats) == 0:
                continue
            elevs_zero = np.zeros_like(glats)
            t1_rx, r1, _ = compute_segment_cpa_for_grid(s1, glats, glons, elevs_zero)
            mask1 = (r1 >= r1_lo) & (r1 <= r1_hi)
            if not np.any(mask1):
                continue

            t2_rx, r2, _ = compute_segment_cpa_for_grid(
                s2, glats[mask1], glons[mask1], elevs_zero[mask1]
            )
            dt_mod = t2_rx - t1_rx[mask1]
            mask2 = (
                (r2 >= r2_lo)
                & (r2 <= r2_hi)
                & (np.abs(dt_mod - dt_obs) <= config.dt_tol_sec)
            )
            if not np.any(mask2):
                continue

            surv_lats = glats[mask1][mask2]
            surv_lons = glons[mask1][mask2]
            surv_t1 = t1_rx[mask1][mask2]
            surv_t2 = t2_rx[mask2]
            n_surv = len(surv_lats)
            if n_surv <= 40:
                top_idx = np.arange(n_surv)
            else:
                top_idx = np.linspace(0, n_surv - 1, 40, dtype=int)
            for idx in top_idx:
                pair_candidates.append(
                    {
                        "segs": [s1, s2],
                        "evs": [ev1, ev2],
                        "lat": float(surv_lats[idx]),
                        "lon": float(surv_lons[idx]),
                        "t_cpa_rx": [float(surv_t1[idx]), float(surv_t2[idx])],
                        "min_r": float(min(r1[mask1][mask2][idx], r2[mask2][idx])),
                    }
                )
    else:
        # Single-event mode
        if progress_cb:
            progress_cb(f"Single-event mode: evaluating {len(segs1)} corridors...")
        r1_lo = ev1.slant_range_m * (1.0 - config.range_tol_frac)
        r1_hi = ev1.slant_range_m * (1.0 + config.range_tol_frac)
        pad1_deg = max(0.08, r1_hi / 111320.0)
        for s1 in segs1[:150]:
            b_min_lat = max(-85.0, s1.min_lat - pad1_deg)
            b_max_lat = min(85.0, s1.max_lat + pad1_deg)
            b_min_lon = max(-180.0, s1.min_lon - pad1_deg)
            b_max_lon = min(180.0, s1.max_lon + pad1_deg)
            if config.bbox is not None:
                b_min_lat = max(b_min_lat, config.bbox.min_lat)
                b_max_lat = min(b_max_lat, config.bbox.max_lat)
                b_min_lon = max(b_min_lon, config.bbox.min_lon)
                b_max_lon = min(b_max_lon, config.bbox.max_lon)
                if b_min_lat >= b_max_lat or b_min_lon >= b_max_lon:
                    continue
            glats, glons = _make_grid_in_bbox(
                b_min_lat, b_max_lat, b_min_lon, b_max_lon, config.coarse_grid_m
            )
            elevs_zero = np.zeros_like(glats)
            t1_rx, r1, _ = compute_segment_cpa_for_grid(s1, glats, glons, elevs_zero)
            mask1 = (r1 >= r1_lo) & (r1 <= r1_hi)
            if not np.any(mask1):
                continue
            surv_err = np.abs(r1[mask1] - ev1.slant_range_m)
            top_idx = np.argsort(surv_err)[:2]
            for idx in top_idx:
                pair_candidates.append(
                    {
                        "segs": [s1],
                        "evs": [ev1],
                        "lat": float(glats[mask1][idx]),
                        "lon": float(glons[mask1][idx]),
                        "t_cpa_rx": [float(t1_rx[mask1][idx])],
                        "min_r": float(r1[mask1][idx]),
                    }
                )

    if progress_cb:
        progress_cb(f"Scoring {len(pair_candidates)} surviving 3D candidates against spectrogram...")

    # Query all prop segments for silence rule if enabled
    all_prop_segs: list[FlightSegment] = []
    if config.apply_silence_rule and pair_candidates:
        all_prop_segs = query_segments_duckdb(
            parquet_path,
            speed_min_mps=20.0,
            speed_max_mps=260.0,
            bbox=config.bbox,
            t_min_sec=t_min_sec,
            t_max_sec=t_max_sec,
            prop_only=True,
        )

    scored: list[CandidateLocation] = []
    atmo_cache: dict[tuple[int, int, int], AtmosphericState] = {}

    for cand in pair_candidates:
        lat = cand["lat"]
        lon = cand["lon"]
        elev_m = dem.get_elevation_m(lat, lon) if config.use_dem else 0.0

        atmo: AtmosphericState | None = None
        if config.use_weather:
            hr = int((cand["t_cpa_rx"][0] // 3600) % 24)
            key = (int(round(lat)), int(round(lon)), hr)
            if key not in atmo_cache:
                atmo_cache[key] = fetch_atmospheric_state(lat, lon, config.date_utc, hr)
            atmo = atmo_cache[key]

        # Recompute exact CPA with ground elevation
        c_sound = atmo.speed_of_sound_mps if atmo else SPEED_OF_SOUND_STD
        t_cpa_exact: list[float] = []
        for s in cand["segs"]:
            t_rx, _, _ = compute_segment_cpa_for_grid(
                s, np.array([lat]), np.array([lon]), np.array([elev_m]), c=c_sound
            )
            t_cpa_exact.append(float(t_rx[0]))

        spec_score, shift, f0s = _score_candidate_against_spectrogram(
            spec=spec,
            segments=cand["segs"],
            events=cand["evs"],
            lat=lat,
            lon=lon,
            elev_m=elev_m,
            t_cpa_rx_abs_list=t_cpa_exact,
            f0_tol_frac=config.f0_tol_frac,
            atmo=atmo,
        )

        audio_start_abs = t_cpa_exact[0] - cand["evs"][0].t_cpa_sec + shift
        sil_pen = 0.0
        if config.apply_silence_rule and all_prop_segs:
            sil_pen = _compute_silence_penalty(
                all_prop_segs,
                {s.segment_id for s in cand["segs"]},
                lat,
                lon,
                elev_m,
                audio_start_abs,
                audio_dur_sec,
                events,
                cand["min_r"],
            )

        final_score = spec_score - sil_pen
        scored.append(
            CandidateLocation(
                rank=0,
                lat=round(lat, 6),
                lon=round(lon, 6),
                ground_elev_m=round(elev_m, 1),
                score=round(final_score, 3),
                matched_flights=[f"{s.callsign or s.icao}" for s in cand["segs"]],
                matched_types=[s.type_code or s.category for s in cand["segs"]],
                estimated_start_utc=_format_utc_time(config.date_utc, audio_start_abs),
                clock_offset_sec=round(shift, 2),
                silence_penalty=round(sil_pen, 2),
                details={
                    "f0_fitted_hz": [round(f, 2) for f in f0s],
                    "segment_ids": [s.segment_id for s in cand["segs"]],
                },
            )
        )

    scored.sort(key=lambda c: c.score, reverse=True)
    top_candidates = scored[: config.max_candidates]
    for i, c in enumerate(top_candidates, start=1):
        c.rank = i

    # Build fine heatmap around Rank #1
    heatmap: list[HeatmapPoint] = []
    if top_candidates:
        best = top_candidates[0]
        pad_deg = 0.015  # ~1.6 km radius
        hlats, hlons = _make_grid_in_bbox(
            best.lat - pad_deg,
            best.lat + pad_deg,
            best.lon - pad_deg,
            best.lon + pad_deg,
            config.fine_grid_m * 2.0,
        )
        # Reconstruct matching segments from top candidate
        seg_map = {s.segment_id: s for cand in pair_candidates for s in cand["segs"]}
        best_segs = [seg_map[sid] for sid in best.details.get("segment_ids", []) if sid in seg_map]
        if best_segs:
            best_evs = primary_evs[: len(best_segs)]
            for hlat, hlon in zip(hlats[::2], hlons[::2]):  # sub-sample for fast UI rendering
                helev = dem.get_elevation_m(float(hlat), float(hlon)) if config.use_dem else 0.0
                t_cpa_h = [
                    float(
                        compute_segment_cpa_for_grid(
                            s, np.array([hlat]), np.array([hlon]), np.array([helev])
                        )[0][0]
                    )
                    for s in best_segs
                ]
                sc_h, _, _ = _score_candidate_against_spectrogram(
                    spec, best_segs, best_evs, float(hlat), float(hlon), helev, t_cpa_h, config.f0_tol_frac, None
                )
                heatmap.append(HeatmapPoint(lat=round(float(hlat), 6), lon=round(float(hlon), 6), score=round(sc_h, 3)))

    return SearchResult(
        date_utc=config.date_utc,
        global_mode=config.bbox is None,
        candidates=top_candidates,
        heatmap=heatmap,
        stats={
            "segs_event1": len(segs1),
            "candidates_evaluated": len(pair_candidates),
        },
    )
