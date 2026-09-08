#!/usr/bin/env python3
"""
Retrain BiLSTM on the 30-minute session with a leakage-aware split.

Why: lstm_best.pt was trained on sample_features.npy (120 epochs), whose
blink/entropy scale differs from synthetic_session.csv. On that session the
old model never predicted EarlyFatigue.

Split: within each fatigue phase, take early epochs for train, middle for
val, late for test, with a seq_len gap so overlapping windows do not leak.
Scaler is fit on train epochs only. Loss is class-weighted CrossEntropy.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "packages"))
from model.lstm import FatigueLSTM  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["Alert", "EarlyFatigue", "SevereFatigue"]
SEQ_LEN = 10
SEED = 42


def phase_ranges(labels: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous runs of the same label (Alert → Early → Severe)."""
    ranges = []
    start = 0
    cur = int(labels[0])
    for i in range(1, len(labels)):
        if int(labels[i]) != cur:
            ranges.append((start, i))
            start = i
            cur = int(labels[i])
    ranges.append((start, len(labels)))
    return ranges


def region_split(n: int, seq_len: int) -> dict[str, tuple[int, int]]:
    """Relative [start, end) epoch indices inside one phase, with gaps."""
    train_end = int(0.70 * n)
    gap = seq_len
    val_start = min(n, train_end + gap)
    val_end = min(n, val_start + max(seq_len, int(0.12 * n)))
    test_start = min(n, val_end + gap)
    return {
        "train": (0, train_end),
        "val": (val_start, val_end),
        "test": (test_start, n),
    }


def sequence_indices(phase_start: int, rel: tuple[int, int], seq_len: int) -> list[int]:
    """Sequence start indices fully contained in a phase sub-region."""
    abs_lo = phase_start + rel[0]
    abs_hi = phase_start + rel[1]
    # last epoch of sequence is start + seq_len - 1
    starts = []
    for s in range(abs_lo, abs_hi - seq_len + 1):
        starts.append(s)
    return starts


def build_xy(features: np.ndarray, labels: np.ndarray, starts: list[int], seq_len: int):
    X = np.stack([features[s : s + seq_len] for s in starts]).astype(np.float32)
    y = np.array([labels[s + seq_len - 1] for s in starts], dtype=np.int64)
    return X, y


def train_model(X_train, y_train, X_val, y_val, cfg, save_path: Path) -> FatigueLSTM:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    counts = np.bincount(y_train, minlength=3).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = (counts.sum() / (3.0 * counts)).astype(np.float32)
    # Extra emphasis on EarlyFatigue (class 1), the failing class
    weights[1] *= 1.35
    print("class weights:", {CLASSES[i]: float(weights[i]) for i in range(3)})

    model = FatigueLSTM(
        input_size=X_train.shape[-1],
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        output_size=cfg["output_size"],
        dropout=cfg["dropout"],
    )
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights))

    train_dl = DataLoader(
        TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
        batch_size=cfg["batch_size"],
        shuffle=True,
    )
    val_dl = DataLoader(
        TensorDataset(torch.tensor(X_val), torch.tensor(y_val)),
        batch_size=cfg["batch_size"],
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    best_acc = -1.0
    patience = 0

    for epoch in range(cfg["epochs"]):
        model.train()
        for xb, yb in train_dl:
            opt.zero_grad()
            logits, _ = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            opt.step()

        model.eval()
        val_loss = 0.0
        preds, trues = [], []
        with torch.no_grad():
            for xb, yb in val_dl:
                logits, _ = model(xb)
                val_loss += criterion(logits, yb).item()
                preds.append(logits.argmax(1).cpu().numpy())
                trues.append(yb.cpu().numpy())
        val_loss /= max(len(val_dl), 1)
        yv = np.concatenate(trues)
        pv = np.concatenate(preds)
        vacc = accuracy_score(yv, pv)
        print(f"Epoch {epoch+1:03d} | val_loss={val_loss:.4f} | val_acc={vacc:.3f}")

        # Prefer higher val accuracy; tie-break on lower loss
        improved = vacc > best_acc + 1e-4 or (abs(vacc - best_acc) < 1e-4 and val_loss < best_val)
        if improved:
            best_acc = vacc
            best_val = val_loss
            torch.save(model.state_dict(), save_path)
            patience = 0
            if vacc >= 0.999:
                print("Val accuracy saturated; stopping.")
                break
        else:
            patience += 1
            if patience >= cfg["patience"]:
                print(f"Early stopping at epoch {epoch+1}")
                break

    model.load_state_dict(torch.load(save_path, map_location="cpu"))
    print(f"Best model saved -> {save_path}  (val_acc={best_acc:.3f})")
    return model


def evaluate(model: FatigueLSTM, X: np.ndarray, y: np.ndarray, split: str) -> dict:
    model.eval()
    with torch.no_grad():
        logits, _ = model(torch.tensor(X, dtype=torch.float32))
        pred = logits.argmax(1).numpy()
    acc = accuracy_score(y, pred)
    print(f"\n=== {split}  n={len(y)}  acc={acc:.4f} ===")
    print(classification_report(y, pred, target_names=CLASSES, digits=3, zero_division=0))
    print("confusion matrix:\n", confusion_matrix(y, pred, labels=[0, 1, 2]))
    return {"acc": acc, "y_true": y, "y_pred": pred}


def main():
    import yaml

    with open(ROOT / "config" / "config.yaml") as f:
        full = yaml.safe_load(f)
    cfg = {**full["training"], **full["model"]}

    features = np.load(ROOT / "data" / "features" / "synthetic_features.npy")
    labels = np.load(ROOT / "data" / "labels" / "synthetic_labels.npy")
    assert len(features) == len(labels)

    starts = {"train": [], "val": [], "test": []}
    train_epoch_idx = []
    print("Phase splits (epoch indices):")
    for ps, pe in phase_ranges(labels):
        n = pe - ps
        rel = region_split(n, SEQ_LEN)
        print(f"  {CLASSES[int(labels[ps])]} [{ps},{pe}) -> {rel}")
        for split in ("train", "val", "test"):
            starts[split].extend(sequence_indices(ps, rel[split], SEQ_LEN))
        lo, hi = rel["train"]
        train_epoch_idx.extend(range(ps + lo, ps + hi))

    scaler = {
        "mean": features[train_epoch_idx].mean(axis=0),
        "std": features[train_epoch_idx].std(axis=0) + 1e-8,
    }
    feats_n = (features - scaler["mean"]) / scaler["std"]

    Xy = {k: build_xy(feats_n, labels, starts[k], SEQ_LEN) for k in starts}
    for k, (X, y) in Xy.items():
        print(f"{k}: {X.shape}  counts={ {CLASSES[i]: int((y==i).sum()) for i in range(3)} }")

    art = ROOT / "packages" / "model" / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    with open(art / "scaler.pkl", "wb") as f:
        pickle.dump({"mean": scaler["mean"], "std": scaler["std"]}, f)
    np.savez(art / "scaler.npz", mean=scaler["mean"], std=scaler["std"])

    weights_path = art / "lstm_retrained.pt"
    if weights_path.exists():
        try:
            weights_path.unlink()
        except OSError:
            weights_path = art / "lstm_retrained_v2.pt"
    model = train_model(Xy["train"][0], Xy["train"][1], Xy["val"][0], Xy["val"][1], cfg, weights_path)

    test = evaluate(model, Xy["test"][0], Xy["test"][1], "TEST")
    evaluate(model, Xy["val"][0], Xy["val"][1], "VAL")

    out = ROOT.parent / "paper" / "eval_outputs" / "retrained_test"
    out.mkdir(parents=True, exist_ok=True)
    report = classification_report(
        test["y_true"], test["y_pred"], target_names=CLASSES, digits=4, zero_division=0
    )
    (out / "summary.txt").write_text(
        f"Retrained on 30-min session (leakage-aware split)\n"
        f"Test accuracy: {test['acc']:.4f}\n\n{report}\n",
        encoding="utf-8",
    )
    np.save(out / "y_true.npy", test["y_true"])
    np.save(out / "y_pred.npy", test["y_pred"])
    print(f"Wrote {out / 'summary.txt'}")
    if test["acc"] < 0.80:
        raise SystemExit(f"Test accuracy {test['acc']:.3f} is below 0.80")


if __name__ == "__main__":
    main()
