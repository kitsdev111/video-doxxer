"""High-resolution low-frequency spectrogram & steady-tone suppression."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.signal import stft
from scipy.ndimage import median_filter


@dataclass
class SpectrogramData:
    times_sec: np.ndarray       # shape (T,)
    freqs_hz: np.ndarray        # shape (F,)
    power_db: np.ndarray        # shape (F, T) raw log power
    whitened_db: np.ndarray     # shape (F, T) steady-tone & broadband-normalized SNR map
    sample_rate: int
    n_fft: int
    hop_length: int


def compute_spectrogram(
    samples: np.ndarray,
    sample_rate: int = 4000,
    f_min: float = 30.0,
    f_max: float = 650.0,
    n_fft: int = 8192,
    hop_length: int = 1000,
) -> SpectrogramData:
    """Compute a fine-frequency STFT spectrogram and suppress steady hums.

    At sample_rate=4000 Hz, n_fft=8192 gives df = 0.488 Hz/bin (2.048 s window),
    hop_length=1000 gives dt = 0.25 s/frame — ideal for resolving 0.3-3 Hz/s propeller Doppler sweeps.
    """
    if len(samples) < n_fft:
        # Pad short clips
        samples = np.pad(samples, (0, n_fft - len(samples)))

    freqs, times, Zxx = stft(
        samples,
        fs=sample_rate,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        boundary="zeros",
        padded=True,
    )

    mask = (freqs >= f_min) & (freqs <= f_max)
    freqs_sub = freqs[mask]
    mag2 = np.abs(Zxx[mask, :]) ** 2
    power_db = 10.0 * np.log10(np.maximum(mag2, 1e-18))

    # 1. Remove steady-state tones (e.g. 50/60 Hz mains hum, HVAC, electronics)
    #    using a running temporal median per frequency bin (~45 s window)
    win_t = max(15, int(round(45.0 / max(times[1] - times[0], 0.1))) | 1)
    if win_t > power_db.shape[1]:
        win_t = max(3, power_db.shape[1] | 1)
    temporal_bg = median_filter(power_db, size=(1, win_t), mode="nearest")
    detoned = power_db - temporal_bg

    # 2. Normalize broadband noise per time frame (e.g. wind gusts, speech bursts)
    #    using a running frequency median (~25 Hz window)
    df = freqs_sub[1] - freqs_sub[0] if len(freqs_sub) > 1 else 1.0
    win_f = max(5, int(round(25.0 / df)) | 1)
    spectral_bg = median_filter(detoned, size=(win_f, 1), mode="nearest")
    whitened_db = detoned - spectral_bg

    return SpectrogramData(
        times_sec=times.astype(np.float64),
        freqs_hz=freqs_sub.astype(np.float64),
        power_db=power_db.astype(np.float32),
        whitened_db=whitened_db.astype(np.float32),
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
    )


def sample_spectrogram_along_curve(
    spec: SpectrogramData,
    t_curve: np.ndarray,
    f_curve: np.ndarray,
    harmonics: tuple[int, ...] = (1, 2),
) -> float:
    """Compute mean whitened SNR (dB) along a modeled Doppler curve and its harmonics."""
    if len(t_curve) == 0:
        return -10.0

    t0 = spec.times_sec[0]
    dt = spec.times_sec[1] - spec.times_sec[0] if len(spec.times_sec) > 1 else 0.25
    f0 = spec.freqs_hz[0]
    df = spec.freqs_hz[1] - spec.freqs_hz[0] if len(spec.freqs_hz) > 1 else 0.5

    t_idx = np.round((t_curve - t0) / dt).astype(int)
    valid_t = (t_idx >= 0) & (t_idx < len(spec.times_sec))
    if not np.any(valid_t):
        return -10.0

    t_idx = t_idx[valid_t]
    f_base = f_curve[valid_t]

    total_score = 0.0
    total_weight = 0.0
    for h in harmonics:
        f_h = f_base * h
        f_idx = np.round((f_h - f0) / df).astype(int)
        in_band = (f_idx >= 1) & (f_idx < len(spec.freqs_hz) - 1)
        if not np.any(in_band):
            continue
        # Peak in +-1 bin window to tolerate slight STFT discretization
        vals = np.maximum.reduce([
            spec.whitened_db[f_idx[in_band] - 1, t_idx[in_band]],
            spec.whitened_db[f_idx[in_band], t_idx[in_band]],
            spec.whitened_db[f_idx[in_band] + 1, t_idx[in_band]],
        ])
        weight = 1.0 / h
        total_score += weight * float(np.mean(vals))
        total_weight += weight

    if total_weight == 0.0:
        return -10.0
    return total_score / total_weight
