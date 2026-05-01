"""
Extract blink features from frontal EEG channels (Fp1, Fp2).
Uses peak detection on the EOG artifacts embedded in the raw signal.
"""
import numpy as np
from scipy.signal import find_peaks


def compute_blink_features(frontal_data: np.ndarray, sfreq: float,
                            peak_height_uv: float = 50.0,
                            peak_distance_s: float = 0.1,
                            blink_window_s: float = 0.3) -> np.ndarray:
    """
    Args:
        frontal_data: shape (n_frontal_channels, n_times) in μV
        sfreq: sampling frequency in Hz
        peak_height_uv: minimum peak amplitude threshold
        peak_distance_s: minimum inter-blink interval in seconds
        blink_window_s: window half-width around peak for duration calc

    Returns:
        [blink_rate_per_min, mean_amplitude_uv, mean_duration_s]
    """
    signal = np.mean(frontal_data, axis=0)  # average frontal channels
    duration_s = len(signal) / sfreq

    distance_samples = int(peak_distance_s * sfreq)
    peaks, props = find_peaks(signal, height=peak_height_uv,
                              distance=distance_samples)

    blink_rate = (len(peaks) / duration_s) * 60  # per minute

    if len(peaks) == 0:
        return np.array([blink_rate, 0.0, 0.0])

    amplitudes = props["peak_heights"]

    win = int(blink_window_s * sfreq)
    durations = []
    half_max = amplitudes / 2
    for i, pk in enumerate(peaks):
        left = max(0, pk - win)
        right = min(len(signal) - 1, pk + win)
        seg = signal[left:right]
        above = np.where(seg >= half_max[i])[0]
        if len(above) >= 2:
            durations.append((above[-1] - above[0]) / sfreq)

    mean_dur = np.mean(durations) if durations else 0.0
    return np.array([blink_rate, np.mean(amplitudes), mean_dur])
