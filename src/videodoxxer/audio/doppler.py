"""Straight-line flyby Doppler physics & automatic spectrogram ridge detector."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from videodoxxer.config import SPEED_OF_SOUND_STD
from videodoxxer.audio.spectrogram import SpectrogramData, sample_spectrogram_along_curve
from videodoxxer.search.models import DopplerEvent


def straight_line_doppler_freq(
    t_rx: np.ndarray,
    t_cpa_rx: float,
    f0: float,
    speed_mps: float,
    slant_range_m: float,
    c: float = SPEED_OF_SOUND_STD,
) -> np.ndarray:
    """Compute observed frequency f(t_rx) for a constant-velocity straight-line flyover.

    Uses exact retarded/emission time relationship:
      Let tau = t_emit - t_cpa_emit, where at tau=0, distance R(0) = d (slant_range_m).
      R(tau) = sqrt(d^2 + (v * tau)^2)
      t_rx(tau) = t_cpa_rx + (tau + (R(tau) - d) / c)
      v_rad(tau) = v^2 * tau / R(tau)   (positive = receding)
      f(tau) = f0 / (1 + v_rad(tau) / c)
    We invert t_rx(tau) numerically via 3 Newton steps (fast, exact).
    """
    dt_rx = t_rx - t_cpa_rx
    # Initial guess ignoring propagation difference
    tau = dt_rx.copy()
    v2 = speed_mps * speed_mps
    d2 = slant_range_m * slant_range_m
    for _ in range(4):
        R = np.sqrt(d2 + v2 * tau * tau)
        f_tau = tau + (R - slant_range_m) / c - dt_rx
        df_tau = 1.0 + (v2 * tau) / (c * R)
        tau = tau - f_tau / np.maximum(df_tau, 1e-6)

    R = np.sqrt(d2 + v2 * tau * tau)
    v_rad = (v2 * tau) / R
    # Relativistic/acoustic Doppler for moving source, stationary receiver:
    # f_obs = f0 * c / (c + v_rad)
    return f0 * c / (c + v_rad)


def _viterbi_ridge(
    sub_db: np.ndarray,
    freqs: np.ndarray,
    max_step_bins: int = 5,
    jump_penalty: float = 0.25,
) -> tuple[np.ndarray, float]:
    """Trace a monotonically non-increasing frequency ridge through a spectrogram patch."""
    F, T = sub_db.shape
    dp = np.full((F, T), -1e9, dtype=np.float64)
    back = np.zeros((F, T), dtype=np.int32)
    dp[:, 0] = sub_db[:, 0]

    for t in range(1, T):
        for f in range(F):
            # Doppler flyover frequency is falling (f_prev >= f_curr)
            f_hi = min(F - 1, f + max_step_bins)
            best_val = -1e9
            best_prev = f
            for fp in range(f, f_hi + 1):
                pen = 0.0 if fp == f else jump_penalty * (fp - f)
                val = dp[fp, t - 1] - pen
                if val > best_val:
                    best_val = val
                    best_prev = fp
            dp[f, t] = best_val + sub_db[f, t]
            back[f, t] = best_prev

    end_f = int(np.argmax(dp[:, -1]))
    path = np.zeros(T, dtype=np.int32)
    path[-1] = end_f
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[path[t], t]

    mean_snr = float(np.mean(sub_db[path, np.arange(T)]))
    frame_snr = sub_db[path, np.arange(T)]
    return freqs[path], mean_snr, frame_snr


def fit_straight_line_flyby(
    times: np.ndarray,
    freqs: np.ndarray,
    init_f0: float,
    init_t_cpa: float,
    init_v: float = 95.0,
    init_d: float = 2500.0,
    weights: np.ndarray | None = None,
) -> tuple[float, float, float, float, float]:
    """Fit (t_cpa_rx, f0, speed_mps, slant_range_m) to a traced frequency ridge."""
    x0 = np.array([init_t_cpa, init_f0, init_v, init_d], dtype=np.float64)
    lb = np.array([times[0] - 20.0, max(25.0, init_f0 * 0.7), 25.0, 150.0])
    ub = np.array([times[-1] + 20.0, min(800.0, init_f0 * 1.3), 260.0, 20000.0])
    x0 = np.clip(x0, lb + 1e-3, ub - 1e-3)

    w = np.ones_like(freqs) if weights is None else np.sqrt(np.maximum(0.05, weights))

    def resid(p: np.ndarray) -> np.ndarray:
        pred = straight_line_doppler_freq(times, p[0], p[1], p[2], p[3])
        return w * (pred - freqs)

    res = least_squares(resid, x0, bounds=(lb, ub), loss="soft_l1", f_scale=1.0, max_nfev=80)
    raw_err = straight_line_doppler_freq(times, res.x[0], res.x[1], res.x[2], res.x[3]) - freqs
    rms = float(np.sqrt(np.average(raw_err ** 2, weights=w ** 2)))
    return float(res.x[0]), float(res.x[1]), float(res.x[2]), float(res.x[3]), rms


def detect_doppler_events(
    spec: SpectrogramData,
    f_min: float = 45.0,
    f_max: float = 450.0,
    window_sec: float = 48.0,
    step_sec: float = 8.0,
    min_snr_db: float = 2.5,
    max_events: int = 8,
) -> list[DopplerEvent]:
    """Automatically detect aircraft Doppler flyby curves in a whitened spectrogram."""
    times = spec.times_sec
    freqs = spec.freqs_hz
    if len(times) < 10:
        return []

    dt = times[1] - times[0]
    df = freqs[1] - freqs[0]
    win_frames = max(12, int(round(window_sec / dt)))
    step_frames = max(4, int(round(step_sec / dt)))

    f_mask = (freqs >= f_min) & (freqs <= f_max)
    f_sub = freqs[f_mask]
    W = spec.whitened_db[f_mask, :]

    # Coarse matched-filter sweep using synthetic template slopes
    # For each (t_center, f0_center), test a few representative (v, d) templates
    templates = [
        (75.0, 1200.0),
        (110.0, 2500.0),
        (140.0, 5000.0),
        (180.0, 8000.0),
    ]

    candidates: list[dict] = []
    T = W.shape[1]
    t_starts = list(range(0, max(1, T - win_frames + 1), step_frames))
    if not t_starts:
        t_starts = [0]

    # Step every ~3 Hz in frequency to find peaks quickly
    f_step = max(1, int(round(3.0 / df)))
    for ts in t_starts:
        te = min(T, ts + win_frames)
        t_patch = times[ts:te]
        t_mid = float(0.5 * (t_patch[0] + t_patch[-1]))
        patch = W[:, ts:te]

        # Find top local maxima in the patch to seed ridge tracing
        col_max = np.max(patch, axis=1)
        peak_indices = np.argsort(col_max)[::-1][:12]

        for fi in peak_indices:
            if col_max[fi] < min_snr_db:
                continue
            f_center = float(f_sub[fi])
            # Extract narrow frequency band around f_center (+-25% for Doppler shift)
            band_lo = max(f_min, f_center * 0.78)
            band_hi = min(f_max, f_center * 1.22)
            b_mask = (f_sub >= band_lo) & (f_sub <= band_hi)
            if np.sum(b_mask) < 5:
                continue

            sub_patch = patch[b_mask, :]
            sub_freqs = f_sub[b_mask]
            ridge_f, mean_snr, frame_snr = _viterbi_ridge(sub_patch, sub_freqs)
            if mean_snr < min_snr_db:
                continue

            # Require a meaningful negative Doppler drop (at least 1.5 Hz total drop)
            drop_hz = float(np.median(ridge_f[:4]) - np.median(ridge_f[-4:]))
            if drop_hz < 1.5:
                continue

            t_cpa, f0_fit, v_fit, d_fit, rms = fit_straight_line_flyby(
                t_patch, ridge_f, f_center, t_mid, weights=frame_snr
            )
            if rms > 3.5:
                continue
            # Reject edge-extrapolated tail fits where CPA is outside the centered window
            if t_cpa < t_patch[0] + 4.0 or t_cpa > t_patch[-1] - 4.0:
                continue
            if d_fit > 18000.0 or v_fit > 245.0:
                continue

            # Symmetric re-fit centered on t_cpa to avoid asymmetric-window speed bias
            eval_t = t_patch
            sym_lo = int(np.searchsorted(times, t_cpa - 0.5 * window_sec))
            sym_hi = int(np.searchsorted(times, t_cpa + 0.5 * window_sec))
            if sym_hi - sym_lo >= 16:
                sym_patch = W[b_mask, sym_lo:sym_hi]
                sym_t = times[sym_lo:sym_hi]
                sym_ridge, _, sym_snr = _viterbi_ridge(sym_patch, sub_freqs)
                t_cpa2, f0_2, v_2, d_2, rms2 = fit_straight_line_flyby(
                    sym_t, sym_ridge, f0_fit, t_cpa, init_v=v_fit, init_d=d_fit, weights=sym_snr
                )
                if rms2 <= 3.5 and d_2 <= 18000.0 and v_2 <= 245.0:
                    t_cpa, f0_fit, v_fit, d_fit, rms = t_cpa2, f0_2, v_2, d_2, rms2
                    eval_t = sym_t

            # Score full curve with harmonics
            t_eval = np.linspace(eval_t[0], eval_t[-1], len(eval_t))
            f_eval = straight_line_doppler_freq(t_eval, t_cpa, f0_fit, v_fit, d_fit)
            full_snr = sample_spectrogram_along_curve(spec, t_eval, f_eval, harmonics=(1, 2))
            if full_snr < min_snr_db:
                continue

            # Prefer detections whose CPA is well-centered in the patch
            center_bonus = 1.0 - abs(t_cpa - t_mid) / max(1.0, 0.5 * window_sec)
            candidates.append(
                {
                    "t_cpa": t_cpa,
                    "f0": f0_fit,
                    "v": v_fit,
                    "d": d_fit,
                    "t_start": float(t_patch[0]),
                    "t_end": float(t_patch[-1]),
                    "snr": full_snr,
                    "rank_score": full_snr + 1.5 * center_bonus,
                    "rms": rms,
                }
            )

    # Non-maximum suppression: merge candidates close in (t_cpa, f0) or overlapping windows
    candidates.sort(key=lambda c: c["rank_score"], reverse=True)
    kept: list[dict] = []
    for c in candidates:
        duplicate = False
        for k in kept:
            f_close = (
                abs(c["f0"] - k["f0"]) <= max(12.0, 0.18 * k["f0"])
                or abs(c["f0"] - 2 * k["f0"]) <= 15.0
                or abs(2 * c["f0"] - k["f0"]) <= 15.0
            )
            if abs(c["t_cpa"] - k["t_cpa"]) < 24.0 and f_close:
                duplicate = True
                break
        if not duplicate:
            kept.append(c)
        if len(kept) >= max_events:
            break

    # Sort chronologically
    kept.sort(key=lambda c: c["t_cpa"])
    events: list[DopplerEvent] = []
    for i, c in enumerate(kept, start=1):
        conf = float(np.clip((c["snr"] - min_snr_db) / 8.0 + 0.35, 0.1, 0.99))
        events.append(
            DopplerEvent(
                id=f"E{i}",
                t_cpa_sec=round(c["t_cpa"], 2),
                f0_hz=round(c["f0"], 2),
                speed_mps=round(c["v"], 2),
                slant_range_m=round(c["d"], 1),
                t_start_sec=round(c["t_start"], 2),
                t_end_sec=round(c["t_end"], 2),
                confidence=round(conf, 3),
                harmonics=[1, 2],
                snr_db=round(c["snr"], 2),
            )
        )
    return events
