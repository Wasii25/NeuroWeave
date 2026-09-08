#!/usr/bin/env python3
"""
Evaluate NeuroWeave BiLSTM on dataset.mat (Cui et al. SADT driver drowsiness).

Schema:
  EEGsample  (N, 30, 384)  — 3 s @ 128 Hz, 30 channels
  substate   (N,)          — 0=alert, 1=drowsy
  subindex   (N,)          — subject 1..11

Adaptation for NeuroWeave (trained on 10 ch @ 256 Hz, 2 s):
  - pick Fp1,Fp2,F3,F4,C3,C4,P3,P4,O1,O2 from standard Neuroscan-30 order
  - resample 128 Hz -> 256 Hz, take first 2 s (512 samples)
  - extract entropy+blink features at 256 Hz
  - infer with zero-padded seq_len windows (same as FastAPI path)
  - map Alert->alert; EarlyFatigue|SevereFatigue->drowsy for binary accuracy
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import antropy as ant
import numpy as np
import scipy.io as sio
import torch
from scipy.signal import resample
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

ROOT = Path(__file__).resolve().parents[2]
FD = ROOT / "fatigue-detection"
OUT = ROOT / "paper" / "eval_outputs" / "dataset_mat"
sys.path.insert(0, str(FD / "packages"))
from model.lstm import FatigueLSTM  # noqa: E402

# Standard 30-channel Neuroscan order used in Cao SADT / Cui figshare release
CH30 = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "FT7", "FC3", "FCz", "FC4", "FT8",
    "T3", "C3", "Cz", "C4", "T4",
    "TP7", "CP3", "CPz", "CP4", "TP8",
    "T5", "P3", "Pz", "P4", "T6",
    "O1", "Oz", "O2",
]
NEED = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2"]
CH_IDX = [CH30.index(c) for c in NEED]
FRONTAL = [0, 1]  # Fp1, Fp2 in selected 10
NON_FRONTAL = [i for i in range(10) if i not in FRONTAL]

SFREQ_SRC = 128
SFREQ_DST = 256
EPOCH_S = 2.0
SEQ_LEN = 10
CLASSES3 = ["Alert", "EarlyFatigue", "SevereFatigue"]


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


def adapt_epoch(ep30: np.ndarray) -> np.ndarray:
    """(30, 384) @128Hz -> (10, 512) @256Hz first 2 seconds."""
    ep10 = ep30[CH_IDX]  # (10, 384)
    n_dst = int(round(ep10.shape[1] * SFREQ_DST / SFREQ_SRC))  # 768
    ep_rs = np.stack([resample(ch, n_dst) for ch in ep10])  # (10, 768)
    n_keep = int(EPOCH_S * SFREQ_DST)  # 512
    return ep_rs[:, :n_keep].astype(np.float32)


def extract_all(eeg: np.ndarray, cache: Path) -> np.ndarray:
    if cache.exists():
        feats = np.load(cache)
        print(f"Loaded cached features {cache} {feats.shape}")
        return feats
    feats = []
    t0 = time.perf_counter()
    n = len(eeg)
    for i, ep in enumerate(eeg):
        win = adapt_epoch(ep)
        ent = compute_entropy_features(win[NON_FRONTAL])
        blink = compute_blink_features(win[FRONTAL], SFREQ_DST)
        feats.append(np.concatenate([ent, blink]))
        if (i + 1) % 50 == 0 or i + 1 == n:
            rate = (i + 1) / max(time.perf_counter() - t0, 1e-6)
            eta = (n - i - 1) / rate / 60
            print(f"  features {i+1}/{n} ({rate:.1f} ep/s, ETA {eta:.1f} min)")
    arr = np.asarray(feats, dtype=np.float32)
    # replace non-finite
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, arr)
    print(f"Saved {cache}")
    return arr


def predict(features: np.ndarray, scaler: dict, weights: Path) -> np.ndarray:
    feats_n = (features - scaler["mean"]) / scaler["std"]
    model = FatigueLSTM(10, 64, 2, 3, 0.0)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(len(feats_n)):
            seq = np.zeros((SEQ_LEN, feats_n.shape[1]), dtype=np.float32)
            seq[-1] = feats_n[i]
            logits, _ = model(torch.tensor(seq).unsqueeze(0))
            preds.append(int(logits.argmax(1).item()))
    return np.asarray(preds, dtype=np.int64)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mat_path = ROOT / "dataset.mat"
    print(f"Loading {mat_path} ...")
    d = sio.loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
    eeg, y_bin, sub = d["EEGsample"], d["substate"].astype(np.int64), d["subindex"]
    print(f"EEG {eeg.shape}  alert/drowsy {np.bincount(y_bin)}  subjects {len(np.unique(sub))}")

    cache = FD / "data" / "features" / "dataset_mat_features.npy"
    features = extract_all(eeg, cache)

    sc = np.load(FD / "packages" / "model" / "artifacts" / "scaler.npz")
    scaler = {"mean": sc["mean"], "std": sc["std"]}
    weights = FD / "packages" / "model" / "artifacts" / "lstm_retrained.pt"
    if not weights.exists():
        weights = FD / "packages" / "model" / "artifacts" / "lstm_best.pt"

    print(f"Running inference with {weights.name} ...")
    pred3 = predict(features, scaler, weights)
    # Binary map: any fatigue stage -> drowsy
    pred_bin = (pred3 > 0).astype(np.int64)

    acc = accuracy_score(y_bin, pred_bin)
    f1 = f1_score(y_bin, pred_bin, average="macro", zero_division=0)
    cm_bin = confusion_matrix(y_bin, pred_bin, labels=[0, 1])
    cm3 = confusion_matrix(y_bin, pred3, labels=[0, 1, 2])  # vs mapped? better show pred dist

    # per-subject binary accuracy
    sub_rows = []
    for s in np.unique(sub):
        m = sub == s
        a = accuracy_score(y_bin[m], pred_bin[m])
        sub_rows.append((int(s), int(m.sum()), float(a)))

    lines = []
    lines.append("dataset.mat evaluation (Cui SADT driver drowsiness)")
    lines.append(f"weights={weights.name}")
    lines.append(f"N={len(y_bin)}  binary Acc={acc:.4f}  macro-F1={f1:.4f}")
    lines.append("")
    lines.append("Label map: Alert->alert(0); EarlyFatigue|SevereFatigue->drowsy(1)")
    lines.append(classification_report(
        y_bin, pred_bin, target_names=["alert", "drowsy"], digits=3, zero_division=0
    ))
    lines.append(f"Binary CM [rows=true alert/drowsy, cols=pred]:\n{cm_bin}")
    lines.append("")
    lines.append(f"3-class prediction counts: { {CLASSES3[i]: int((pred3==i).sum()) for i in range(3)} }")
    lines.append(f"True label vs 3-class pred CM (rows=true 0/1, cols=Alert/Early/Severe):\n{confusion_matrix(y_bin, pred3, labels=[0,1,2])}")
    lines.append("")
    lines.append("Per-subject binary accuracy:")
    for s, n, a in sub_rows:
        lines.append(f"  subject {s:2d}: n={n:4d}  acc={a:.3f}")
    lines.append(f"Mean subject acc: {np.mean([a for _,_,a in sub_rows]):.3f}")
    text = "\n".join(lines) + "\n"
    print(text)
    (OUT / "summary.txt").write_text(text, encoding="utf-8")
    np.save(OUT / "y_true_bin.npy", y_bin)
    np.save(OUT / "y_pred_bin.npy", pred_bin)
    np.save(OUT / "y_pred_3class.npy", pred3)


if __name__ == "__main__":
    main()
