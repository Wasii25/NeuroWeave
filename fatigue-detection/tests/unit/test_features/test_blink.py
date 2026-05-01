import numpy as np
from feature_extractor import compute_blink_features


def test_blink_no_peaks():
    data = np.random.randn(2, 512) * 5  # low amplitude, no blinks
    result = compute_blink_features(data, sfreq=256.0)
    assert result.shape == (3,)
    assert result[0] == 0.0  # no blinks detected


def test_blink_synthetic():
    sfreq = 256
    data = np.zeros((1, sfreq * 2))
    # insert two obvious blinks
    data[0, 100] = 80.0
    data[0, 400] = 90.0
    result = compute_blink_features(data, sfreq=sfreq)
    assert result[0] > 0   # blink rate > 0
    assert result[1] > 0   # amplitude > 0
