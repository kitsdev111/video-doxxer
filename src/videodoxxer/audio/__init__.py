"""Audio extraction, spectrogram, and Doppler detection."""

from videodoxxer.audio.extract import extract_audio_to_wav, download_video_audio, load_audio
from videodoxxer.audio.spectrogram import SpectrogramData, compute_spectrogram, sample_spectrogram_along_curve
from videodoxxer.audio.doppler import straight_line_doppler_freq, detect_doppler_events, fit_straight_line_flyby

__all__ = [
    "extract_audio_to_wav",
    "download_video_audio",
    "load_audio",
    "SpectrogramData",
    "compute_spectrogram",
    "sample_spectrogram_along_curve",
    "straight_line_doppler_freq",
    "detect_doppler_events",
    "fit_straight_line_flyby",
]
