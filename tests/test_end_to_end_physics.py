from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from videodoxxer.audio.doppler import detect_doppler_events
from videodoxxer.audio.spectrogram import compute_spectrogram
from videodoxxer.data.adsb import FlightSegment
from videodoxxer.data.dem import GlobalDEM
from videodoxxer.search.engine import run_geolocation_search
from videodoxxer.search.models import SearchConfig
from videodoxxer.search.physics import enu_m_to_latlon, model_doppler_curve_from_segment


def _make_straight_segment(
    seg_id: str,
    icao: str,
    type_code: str,
    lat0: float,
    lon0: float,
    start_e: float,
    start_n: float,
    ve: float,
    vn: float,
    alt_m: float,
    t0: float,
    duration: float = 120.0,
) -> FlightSegment:
    times = np.arange(t0, t0 + duration + 1.0, 2.0)
    es = start_e + ve * (times - t0)
    ns = start_n + vn * (times - t0)
    lats, lons = enu_m_to_latlon(es, ns, lat0, lon0)
    alts = np.full_like(times, alt_m)
    gs = np.full_like(times, float(np.hypot(ve, vn)))
    trks = np.full_like(times, float(np.degrees(np.arctan2(ve, vn)) % 360.0))
    return FlightSegment(
        segment_id=seg_id,
        icao=icao,
        callsign=seg_id,
        type_code=type_code,
        category="turboprop",
        is_prop=True,
        t_start=float(times[0]),
        t_end=float(times[-1]),
        min_lat=float(np.min(lats)),
        max_lat=float(np.max(lats)),
        min_lon=float(np.min(lons)),
        max_lon=float(np.max(lons)),
        mean_gs_mps=float(gs[0]),
        times=times,
        lats=lats,
        lons=lons,
        alts_m=alts,
        gs_mps=gs,
        tracks_deg=trks,
    )


def _write_segments_parquet(segs: list[FlightSegment], path: Path) -> None:
    table = pa.table(
        {
            "segment_id": [s.segment_id for s in segs],
            "icao": [s.icao for s in segs],
            "callsign": [s.callsign for s in segs],
            "type_code": [s.type_code for s in segs],
            "category": [s.category for s in segs],
            "is_prop": [s.is_prop for s in segs],
            "t_start": [s.t_start for s in segs],
            "t_end": [s.t_end for s in segs],
            "min_lat": [s.min_lat for s in segs],
            "max_lat": [s.max_lat for s in segs],
            "min_lon": [s.min_lon for s in segs],
            "max_lon": [s.max_lon for s in segs],
            "mean_gs_mps": [s.mean_gs_mps for s in segs],
            "times": [s.times.tolist() for s in segs],
            "lats": [s.lats.tolist() for s in segs],
            "lons": [s.lons.tolist() for s in segs],
            "alts_m": [s.alts_m.tolist() for s in segs],
            "gs_mps": [s.gs_mps.tolist() for s in segs],
            "tracks_deg": [s.tracks_deg.tolist() for s in segs],
        }
    )
    pq.write_table(table, path)


def test_global_corridor_geolocation_end_to_end(tmp_path: Path):
    # Secret true microphone location (Budapest)
    true_lat, true_lon, true_elev = 47.4979, 19.0402, 0.0
    audio_start_abs = 36000.0  # 10:00:00 UTC

    # Flight 1 passes ~1.5 km East at t_emit = 36025s, heading North at 110 m/s
    s1 = _make_straight_segment(
        "PROP1", "470001", "PC12", true_lat, true_lon,
        start_e=1500.0, start_n=-4400.0, ve=0.0, vn=110.0, alt_m=1200.0, t0=35985.0
    )
    # Flight 2 passes ~1.2 km North at t_emit = 36075s, heading East at 90 m/s
    s2 = _make_straight_segment(
        "PROP2", "470002", "C172", true_lat, true_lon,
        start_e=-3600.0, start_n=1200.0, ve=90.0, vn=0.0, alt_m=900.0, t0=36035.0
    )
    # Decoy flight far away in France
    decoy = _make_straight_segment(
        "DECOY", "390001", "PC12", 48.8566, 2.3522,
        start_e=0.0, start_n=-4000.0, ve=0.0, vn=110.0, alt_m=1200.0, t0=35985.0
    )

    pq_path = tmp_path / "test_adsb.parquet"
    _write_segments_parquet([s1, s2, decoy], pq_path)

    # Synthesize exact acoustic recording at true location
    sr = 4000
    dur = 120.0
    t_audio = np.arange(0, dur, 1.0 / sr)
    rng = np.random.default_rng(7)
    sig = 0.03 * rng.standard_normal(len(t_audio))

    for seg, t_cpa_guess, f0 in [(s1, 36030.6, 120.0), (s2, 36079.5, 145.0)]:
        t_rx_abs, f_obs = model_doppler_curve_from_segment(
            seg, true_lat, true_lon, true_elev, t_cpa_guess, f0_hz=f0, window_half_sec=28.0, dt_step=0.25
        )
        t_rel = t_rx_abs - audio_start_abs
        f_interp = np.interp(t_audio, t_rel, f_obs, left=f_obs[0], right=f_obs[-1])
        env = np.exp(-0.5 * ((t_audio - (t_cpa_guess - audio_start_abs)) / 14.0) ** 2)
        phase = 2 * np.pi * np.cumsum(f_interp) / sr
        sig += 0.3 * env * (np.sin(phase) + 0.4 * np.sin(2 * phase))

    spec = compute_spectrogram(sig.astype(np.float32), sample_rate=sr)
    events = detect_doppler_events(spec, min_snr_db=2.0)
    assert len(events) >= 2

    cfg = SearchConfig(
        date_utc="2026-11-01",
        bbox=None,  # GLOBAL MODE!
        use_dem=False,
        use_weather=False,
        apply_silence_rule=True,
        coarse_grid_m=300.0,
    )
    res = run_geolocation_search(
        spec, events[:2], cfg, parquet_path=pq_path, dem=GlobalDEM(offline=True)
    )

    assert res.global_mode is True
    assert len(res.candidates) >= 1
    best = res.candidates[0]
    # Should recover Budapest within < 600 m
    dist_m = np.hypot(
        (best.lat - true_lat) * 111320.0,
        (best.lon - true_lon) * 111320.0 * np.cos(np.radians(true_lat)),
    )
    assert dist_m < 600.0, f"Expected < 600m error, got {dist_m:.1f}m at ({best.lat}, {best.lon})"
