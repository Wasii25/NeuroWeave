"""
Per-epoch entropy features.
Returns dict with MSE (per scale), FuzzyEn, PermEn averaged across non-frontal channels.
"""
import numpy as np
import antropy as ant
from mne import Epochs


def _mse(signal: np.ndarray, scales: int = 5) -> list[float]:
    """Multiscale Sample Entropy across coarse-graining scales."""
    results = []
    for s in range(1, scales + 1):
        coarse = signal[: len(signal) - len(signal) % s].reshape(-1, s).mean(axis=1)
        results.append(ant.sample_entropy(coarse))
    return results


def compute_entropy_features(epoch_data: np.ndarray,
                              mse_scales: int = 5) -> np.ndarray:
    """
    Args:
        epoch_data: shape (n_channels, n_times)
        mse_scales: number of MSE scales

    Returns:
        1-D feature vector: [MSE_s1..MSE_sN, FuzzyEn, PermEn]
    """
    mse_vals = np.zeros(mse_scales)
    fuzzy_vals = []
    perm_vals = []

    for ch in epoch_data:
        mse_ch = _mse(ch, scales=mse_scales)
        mse_vals += np.array(mse_ch)
        fuzzy_vals.append(ant.app_entropy(ch))  # antropy uses ApEn/FuzzyEn
        perm_vals.append(ant.perm_entropy(ch, normalize=True))

    n = epoch_data.shape[0]
    return np.concatenate([
        mse_vals / n,
        [np.mean(fuzzy_vals)],
        [np.mean(perm_vals)],
    ])
