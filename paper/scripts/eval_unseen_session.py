#!/usr/bin/env python3
"""
Generate a NEW session with the SAME protocol as generate_dataset.py
but a different RNG seed, then evaluate lstm_retrained.pt.
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import antropy as ant
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[2] / "fatigue-detection"
OUT = Path(__file__).resolve().parents[1] / "eval_outputs" / "unseen_session"
sys.path.insert(0, str(ROOT / "packages"))
from model.lstm import FatigueLSTM  # noqa: E402

CLASSES = ["Alert", "EarlyFatigue", "SevereFatigue"]
SEED = 99
DURATION_S = 900  # 15 min unseen session


def load_generator_module():
    """Load generate_dataset.py and rebind its RNG to a new seed."""
    path = ROOT / "scripts" / "generate_dataset.py"
    # Avoid executing the script's main block: load source and exec helpers only
    src = path.read_text(encoding="utf-8")
    # Strip the build/save section (from "print(\"Generating" onward)
    cut = src.find('print("Generating synthetic EEG session')
    helper_src = src[:cut] if cut > 0 else src
    # Override seed and duration before exec
    helper_src = helper_src.replace(
        "RNG         = np.random.default_rng(42)",
        f"RNG         = np.random.default_rng({SEED})",
    )
    helper_src = helper_src.replace(
        "DURATION_S  = 1800         # 30 minutes",
        f"DURATION_S  = {DURATION_S}         # unseen session minutes",
    )
    ns: dict = {}
    exec(compile(helper_src, str(path), "exec"), ns, ns)
    # Recompute derived constants after DURATION override
    ns["N_SAMPLES"] = int(ns["SFREQ"] * ns["DURATION_S"])
    ns["PHASE_LEN"] = ns["DURATION_S"] // 3
    return ns


def generate_unseen(ns):
    SFREQ = ns["SFREQ"]
    EPOCH_S = ns["EPOCH_S"]
    OVERLAP_S = ns["OVERLAP_S"]
    CHANNELS = ns["CHANNELS"]
    make_phase = ns["make_phase"]
    phase_n = ns["PHASE_LEN"] * SFREQ
    parts = [make_phase(phase_n, p) for p in range(3)]
    signal = np.vstack(parts)
    win = int(EPOCH_S * SFREQ)
    step = int((EPOCH_S - OVERLAP_S) * SFREQ)
    starts = list(range(0, len(signal) - win + 1, step))
    bounds = [phase_n, 2 * phase_n]
    labels = []
    for s in starts:
        mid = s + win // 2
        labels.append(0 if mid < bounds[0] else 1 if mid < bounds[1] else 2)
    epochs = np.stack([signal[s : s + win].T for s in starts]).astype(np.float32)
    return epochs, np.asarray(labels, dtype=np.int64), signal, CHANNELS, SFREQ


def compute_entropy_features(epoch_data: np.ndarray, mse_scales: int = 5) -> np.ndarray:
    mse_vals = np.zeros(mse_scales)
    fuzzy_vals, perm_vals = [], []
    for ch in epoch_data:
        for s in range(1, mse_scales + 1):
            coarse = ch[: len(ch) - len(ch) % s].reshape(-1, s).mean(axis=1)
            mse_vals[s - 1] += ant.sample_entropy(coarse)
        fuzzy_vals.append(ant.app_entropy(ch))
        perm_vals.append(ant.perm_entropy(ch, normalize=True))
    n = epoch_data.shape[0]
    return np.concatenate([mse_vals / n, [np.mean(fuzzy_vals)], [np.mean(perm_vals)]])


def compute_blink_features(frontal: np.ndarray, sfreq: float) -> np.ndarray:
    from scipy.signal import find_peaks

    signal = frontal.mean(axis=0)
    peaks, props = find_peaks(signal, height=50.0, distance=int(0.1 * sfreq))
    dur_s = len(signal) / sfreq
    rate = (len(peaks) / dur_s) * 60
    if len(peaks) == 0:
        return np.array([rate, 0.0, 0.0])
    amps = props["peak_heights"]
    win = int(0.3 * sfreq)
    durs = []
    for p, hm in zip(peaks, amps / 2):
        lo, hi = max(0, p - win), min(len(signal), p + win)
        seg = signal[lo:hi]
        above = np.where(seg >= hm)[0]
        durs.append((above[-1] - above[0]) / sfreq if len(above) else 0.0)
    return np.array([rate, float(np.mean(amps)), float(np.mean(durs))])


def extract_features(epochs: np.ndarray, sfreq: float) -> np.ndarray:
    frontal_idx = [0, 1]
    non_frontal = [i for i in range(10) if i not in frontal_idx]
    feats = []
    t0 = time.perf_counter()
    for i, ep in enumerate(epochs):
        ent = compute_entropy_features(ep[non_frontal])
        blink = compute_blink_features(ep[frontal_idx], sfreq)
        feats.append(np.concatenate([ent, blink]))
        if (i + 1) % 50 == 0 or i + 1 == len(epochs):
            rate = (i + 1) / max(time.perf_counter() - t0, 1e-6)
            print(f"  features {i+1}/{len(epochs)} ({rate:.1f} ep/s)")
    return np.asarray(feats, dtype=np.float32)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Loading official generator with seed={SEED}, duration={DURATION_S}s")
    ns = load_generator_module()
    epochs, labels, signal, channels, sfreq = generate_unseen(ns)
    print(f"Epochs {epochs.shape} counts={np.bincount(labels)}")

    feat_path = ROOT / "data" / "features" / "unseen_features.npy"
    print("Extracting features ...")
    features = extract_features(epochs, sfreq)
    np.save(feat_path, features)
    np.save(ROOT / "data" / "labels" / "unseen_labels.npy", labels)
    pd.DataFrame(signal, columns=channels).to_csv(
        ROOT / "data" / "raw" / "unseen_session.csv", index=False
    )

    sc = np.load(ROOT / "packages" / "model" / "artifacts" / "scaler.npz")
    feats_n = (features - sc["mean"]) / sc["std"]
    seq_len = 10
    X = np.stack([feats_n[i : i + seq_len] for i in range(len(feats_n) - seq_len + 1)]).astype(
        np.float32
    )
    y = labels[seq_len - 1 :]

    weights = ROOT / "packages" / "model" / "artifacts" / "lstm_retrained.pt"
    model = FatigueLSTM(10, 64, 2, 3, 0.0)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(X, dtype=torch.float32))[0].argmax(1).numpy()

    acc = accuracy_score(y, pred)
    report = classification_report(y, pred, target_names=CLASSES, digits=3, zero_division=0)
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    summary = (
        f"UNSEEN session (same protocol, new seed={SEED})\n"
        f"duration_s={DURATION_S} weights={weights.name}\n"
        f"sequences={len(y)} accuracy={acc:.4f}\n\n{report}\nCM:\n{cm}\n"
    )
    print(summary)
    (OUT / "summary.txt").write_text(summary, encoding="utf-8")
    pd.DataFrame(
        {"y_true": [CLASSES[i] for i in y], "y_pred": [CLASSES[i] for i in pred]}
    ).to_csv(OUT / "predictions.csv", index=False)


if __name__ == "__main__":
    main()
