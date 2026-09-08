"""Preprocess single-channel EEG for EXG1ch models."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, resample_poly


def bandpass(x: np.ndarray, sfreq: float, l_freq: float = 0.5, h_freq: float = 29.5) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if len(x) < 16:
        return x.astype(np.float32)
    nyq = sfreq / 2.0
    low, high = max(l_freq / nyq, 1e-5), min(h_freq / nyq, 0.99)
    if low >= high:
        return x.astype(np.float32)
    b, a = butter(4, [low, high], btype="band")
    return filtfilt(b, a, x).astype(np.float32)


def zscore(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    return ((x - x.mean()) / (x.std() + eps)).astype(np.float32)


def resample_to(x: np.ndarray, sfreq_in: float, sfreq_out: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if abs(sfreq_in - sfreq_out) < 1e-6:
        return x
    # rational approx via up/down integers
    up = int(round(sfreq_out))
    down = int(round(sfreq_in))
    g = np.gcd(up, down)
    return resample_poly(x, up // g, down // g).astype(np.float32)


def prep_window(
    x: np.ndarray,
    sfreq_in: float,
    *,
    sfreq_out: float = 256.0,
    n_times: int | None = None,
    bandpass_hz: tuple[float, float] = (0.5, 29.5),
    do_zscore: bool = True,
) -> np.ndarray:
    """Resample, bandpass, z-score, pad/trim to n_times."""
    y = resample_to(x, sfreq_in, sfreq_out)
    y = bandpass(y, sfreq_out, bandpass_hz[0], bandpass_hz[1])
    if do_zscore:
        y = zscore(y)
    if n_times is not None:
        if len(y) > n_times:
            y = y[:n_times]
        elif len(y) < n_times:
            y = np.pad(y, (0, n_times - len(y)))
    return y.astype(np.float32)
