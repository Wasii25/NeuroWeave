"""Fit a StandardScaler on training features, persist and apply it."""
from __future__ import annotations
import numpy as np
import pickle
from pathlib import Path


def fit_scaler(features: np.ndarray, save_path: str | Path | None = None):
    mean = features.mean(axis=0)
    std = features.std(axis=0) + 1e-8
    scaler = {"mean": mean, "std": std}
    if save_path:
        with open(save_path, "wb") as f:
            pickle.dump(scaler, f)
    return scaler


def apply_scaler(features: np.ndarray, scaler: dict) -> np.ndarray:
    return (features - scaler["mean"]) / scaler["std"]


def load_scaler(path: str | Path) -> dict:
    path = Path(path)
    npz = path.with_suffix(".npz")
    if npz.exists():
        data = np.load(npz)
        return {"mean": data["mean"], "std": data["std"]}
    with open(path, "rb") as f:
        return pickle.load(f)
