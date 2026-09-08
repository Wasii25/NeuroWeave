#!/usr/bin/env python3
"""
Retrain BiLSTM on dataset.mat features and evaluate on held-out subjects.

Labels (binary): 0=alert -> Alert, 1=drowsy -> EarlyFatigue
(SevereFatigue unused; class weight near-zero so it is not forced.)
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
FD = ROOT / "fatigue-detection"
OUT = ROOT / "paper" / "eval_outputs" / "dataset_mat"
sys.path.insert(0, str(FD / "packages"))
from model.lstm import FatigueLSTM  # noqa: E402

SEQ_LEN = 10
SEED = 42
# Hold out subjects for unseen evaluation
TEST_SUBJECTS = {10, 11}
CLASSES = ["Alert", "EarlyFatigue", "SevereFatigue"]


def build_padded_sequences(features: np.ndarray) -> np.ndarray:
    """API-style: zeros with feature in last timestep (event samples are not continuous)."""
    n, f = features.shape
    X = np.zeros((n, SEQ_LEN, f), dtype=np.float32)
    X[:, -1, :] = features
    return X


def train_eval():
    import scipy.io as sio

    feats = np.load(FD / "data" / "features" / "dataset_mat_features.npy")
    d = sio.loadmat(str(ROOT / "dataset.mat"), squeeze_me=True)
    y_bin = d["substate"].astype(np.int64)
    sub = d["subindex"].astype(np.int64)
    # Map binary -> 3-class codes used by NeuroWeave
    y = y_bin.copy()  # 0=Alert, 1=EarlyFatigue

    test_mask = np.isin(sub, list(TEST_SUBJECTS))
    train_mask = ~test_mask

    scaler = {
        "mean": feats[train_mask].mean(axis=0),
        "std": feats[train_mask].std(axis=0) + 1e-8,
    }
    feats_n = (feats - scaler["mean"]) / scaler["std"]
    X = build_padded_sequences(feats_n)

    Xtr, ytr = X[train_mask], y[train_mask]
    Xte, yte = X[test_mask], y[test_mask]
    print(f"Train n={len(ytr)} counts={np.bincount(ytr, minlength=3)}")
    print(f"Test  n={len(yte)} counts={np.bincount(yte, minlength=3)} subjects={TEST_SUBJECTS}")

    # class weights: emphasize both used classes; crush unused SevereFatigue
    counts = np.bincount(ytr, minlength=3).astype(np.float64)
    counts[2] = max(counts[2], 1.0)
    weights = (counts.sum() / (3.0 * np.maximum(counts, 1.0))).astype(np.float32)
    weights[2] = 0.05
    print("weights", weights)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = FatigueLSTM(10, 64, 2, 3, 0.3)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(weights))
    dl = DataLoader(
        TensorDataset(torch.tensor(Xtr), torch.tensor(ytr)),
        batch_size=64,
        shuffle=True,
    )

    # small val from train
    n_val = max(64, int(0.15 * len(Xtr)))
    idx = np.random.permutation(len(Xtr))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    Xv, yv = Xtr[val_idx], ytr[val_idx]
    Xtr2, ytr2 = Xtr[tr_idx], ytr[tr_idx]
    dl = DataLoader(
        TensorDataset(torch.tensor(Xtr2), torch.tensor(ytr2)),
        batch_size=64,
        shuffle=True,
    )

    art = FD / "packages" / "model" / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    save_path = art / "lstm_dataset_mat.pt"
    best_acc, patience, bad = -1.0, 10, 0

    for epoch in range(40):
        model.train()
        for xb, yb in dl:
            opt.zero_grad()
            loss = crit(model(xb)[0], yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = model(torch.tensor(Xv))[0].argmax(1).numpy()
        vacc = accuracy_score(yv, pv)
        print(f"Epoch {epoch+1:02d} val_acc={vacc:.3f}")
        if vacc > best_acc + 1e-4:
            best_acc = vacc
            torch.save(model.state_dict(), save_path)
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print("Early stop")
                break

    model.load_state_dict(torch.load(save_path, map_location="cpu"))
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(Xte))[0].argmax(1).numpy()

    # binary view
    acc = accuracy_score(yte, pred)
    # If model predicts SevereFatigue (2), count as drowsy for binary
    pred_bin = (pred > 0).astype(np.int64)
    y_bin_te = (yte > 0).astype(np.int64)
    acc_bin = accuracy_score(y_bin_te, pred_bin)
    f1 = f1_score(y_bin_te, pred_bin, average="macro", zero_division=0)

    report = classification_report(
        y_bin_te, pred_bin, target_names=["alert", "drowsy"], digits=3, zero_division=0
    )
    cm = confusion_matrix(y_bin_te, pred_bin, labels=[0, 1])
    text = (
        f"Retrained on dataset.mat; test subjects {sorted(TEST_SUBJECTS)}\n"
        f"weights={save_path.name}\n"
        f"Test n={len(yte)}  binary Acc={acc_bin:.4f}  macro-F1={f1:.4f}\n"
        f"(3-class argmax Acc vs mapped labels={acc:.4f})\n\n"
        f"{report}\nCM:\n{cm}\n"
        f"pred class counts={ {CLASSES[i]: int((pred==i).sum()) for i in range(3)} }\n"
    )
    print(text)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "retrained_summary.txt").write_text(text, encoding="utf-8")

    # persist scaler for this dataset
    np.savez(art / "scaler_dataset_mat.npz", mean=scaler["mean"], std=scaler["std"])
    with open(art / "scaler_dataset_mat.pkl", "wb") as f:
        pickle.dump(scaler, f)
    return acc_bin


if __name__ == "__main__":
    acc = train_eval()
    if acc < 0.80:
        raise SystemExit(f"Held-out subject accuracy {acc:.3f} < 0.80")
