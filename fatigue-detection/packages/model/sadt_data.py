"""
Load and preprocess Cui SADT dataset.mat for EEGNet training.
EEGsample: (N, 30, 384) @ 128 Hz — alert(0) / drowsy(1)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

# Neuroscan-30 order used by Cao SADT / Cui figshare release
CH30 = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "FT7", "FC3", "FCz", "FC4", "FT8",
    "T3", "C3", "Cz", "C4", "T4",
    "TP7", "CP3", "CPz", "CP4", "TP8",
    "T5", "P3", "Pz", "P4", "T6",
    "O1", "Oz", "O2",
]

SFREQ = 128
N_TIMES = 384
N_CHANNELS = 30


def load_dataset_mat(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import scipy.io as sio

    path = Path(path)
    d = sio.loadmat(str(path), squeeze_me=True, struct_as_record=False)
    eeg = np.asarray(d["EEGsample"], dtype=np.float32)  # (N, 30, 384)
    y = np.asarray(d["substate"], dtype=np.int64)
    sub = np.asarray(d["subindex"], dtype=np.int64)
    if eeg.ndim != 3 or eeg.shape[1:] != (N_CHANNELS, N_TIMES):
        raise ValueError(f"Unexpected EEGsample shape {eeg.shape}, expected (N, 30, 384)")
    return eeg, y, sub


def bandpass_epoch(epoch: np.ndarray, sfreq: float = SFREQ,
                   l_freq: float = 0.5, h_freq: float = 40.0) -> np.ndarray:
    """epoch: (n_channels, n_times)"""
    nyq = sfreq / 2.0
    low, high = l_freq / nyq, min(h_freq / nyq, 0.99)
    b, a = butter(4, [low, high], btype="band")
    out = np.empty_like(epoch)
    for i in range(epoch.shape[0]):
        out[i] = filtfilt(b, a, epoch[i])
    return out


def zscore_epoch(epoch: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Per-channel z-score within a single window."""
    mean = epoch.mean(axis=1, keepdims=True)
    std = epoch.std(axis=1, keepdims=True) + eps
    return (epoch - mean) / std


def preprocess_epoch(epoch: np.ndarray, bandpass: bool = True) -> np.ndarray:
    x = epoch.astype(np.float32)
    if bandpass:
        x = bandpass_epoch(x)
    x = zscore_epoch(x)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def preprocess_all(eeg: np.ndarray, bandpass: bool = True) -> np.ndarray:
    """eeg: (N, C, T) -> same shape, float32"""
    out = np.empty_like(eeg, dtype=np.float32)
    for i in range(len(eeg)):
        out[i] = preprocess_epoch(eeg[i], bandpass=bandpass)
    return out


def _cov(epoch: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """epoch (C, T) -> covariance (C, C)"""
    x = epoch - epoch.mean(axis=1, keepdims=True)
    c = (x @ x.T) / max(x.shape[1], 1)
    return c + eps * np.eye(c.shape[0], dtype=np.float32)


def _matrix_power(mat: np.ndarray, power: float) -> np.ndarray:
    w, v = np.linalg.eigh(mat.astype(np.float64))
    w = np.clip(w, 1e-12, None)
    return (v * np.power(w, power)) @ v.T


def euclidean_align(X: np.ndarray, sub: np.ndarray) -> np.ndarray:
    """
    Per-subject Euclidean Alignment (He & Wu, 2020).
    Whiten each trial by subject mean covariance^{-1/2}.
    X: (N, C, T), sub: (N,)
    """
    out = np.empty_like(X, dtype=np.float32)
    for s in np.unique(sub):
        idx = np.where(sub == s)[0]
        covs = [_cov(X[i]) for i in idx]
        rbar = np.mean(np.stack(covs, axis=0), axis=0)
        rinv = _matrix_power(rbar, -0.5).astype(np.float32)
        for i in idx:
            out[i] = rinv @ X[i]
    return out
