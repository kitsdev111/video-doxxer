import numpy as np
from videodoxxer.audio.doppler import detect_doppler_events, straight_line_doppler_freq
from videodoxxer.audio.spectrogram import compute_spectrogram


def test_detect_two_synthetic_prop_flybys():
    sr = 4000
    dur = 90.0
    t = np.arange(0, dur, 1.0 / sr)
    rng = np.random.default_rng(42)

    # Background noise + steady 60 Hz hum
    sig = 0.05 * rng.standard_normal(len(t)) + 0.08 * np.sin(2 * np.pi * 60.0 * t)

    # Flyby 1: t_cpa=25s, f0=115 Hz, v=110 m/s, d=2200 m
    f1 = straight_line_doppler_freq(t, t_cpa_rx=25.0, f0=115.0, speed_mps=110.0, slant_range_m=2200.0)
    phase1 = 2 * np.pi * np.cumsum(f1) / sr
    env1 = np.exp(-0.5 * ((t - 25.0) / 14.0) ** 2)
    sig += 0.25 * env1 * (np.sin(phase1) + 0.5 * np.sin(2 * phase1))

    # Flyby 2: t_cpa=65s, f0=142 Hz, v=85 m/s, d=1400 m
    f2 = straight_line_doppler_freq(t, t_cpa_rx=65.0, f0=142.0, speed_mps=85.0, slant_range_m=1400.0)
    phase2 = 2 * np.pi * np.cumsum(f2) / sr
    env2 = np.exp(-0.5 * ((t - 65.0) / 12.0) ** 2)
    sig += 0.25 * env2 * (np.sin(phase2) + 0.5 * np.sin(2 * phase2))

    spec = compute_spectrogram(sig.astype(np.float32), sample_rate=sr)
    events = detect_doppler_events(spec, min_snr_db=2.2)

    assert len(events) >= 2
    t_cpas = [e.t_cpa_sec for e in events]
    assert any(abs(tc - 25.0) < 4.0 for tc in t_cpas)
    assert any(abs(tc - 65.0) < 4.0 for tc in t_cpas)
