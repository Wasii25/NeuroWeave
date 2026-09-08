#!/usr/bin/env python3
"""
Evaluate lstm_best.pt on the unused 30-minute session
(synthetic_session.csv + synthetic_labels.npy).

Pipeline: CSV → epochs → entropy+blink features → sequences → BiLSTM.
Caches features to data/features/synthetic_features.npy for reuse.
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[2] / "fatigue-detection"
OUT = Path(__file__).resolve().parents[1] / "eval_outputs" / "holdout_30min"
sys.path.insert(0, str(ROOT / "packages"))

import importlib.util  # noqa: E402


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


# Load feature helpers without package __init__ (avoids unused mne import)
_blink = _load_module(
    "blink_detector",
    ROOT / "packages" / "feature_extractor" / "blink_detector.py",
)
compute_blink_features = _blink.compute_blink_features

# entropy.py imports mne unused — load a local copy of the functions via antropy
import antropy as ant  # noqa: E402


def compute_entropy_features(epoch_data: np.ndarray, mse_scales: int = 5) -> np.ndarray:
    mse_vals = np.zeros(mse_scales)
    fuzzy_vals = []
    perm_vals = []
    for ch in epoch_data:
        for s in range(1, mse_scales + 1):
            coarse = ch[: len(ch) - len(ch) % s].reshape(-1, s).mean(axis=1)
            mse_vals[s - 1] += ant.sample_entropy(coarse)
        fuzzy_vals.append(ant.app_entropy(ch))
        perm_vals.append(ant.perm_entropy(ch, normalize=True))
    n = epoch_data.shape[0]
    return np.concatenate([mse_vals / n, [np.mean(fuzzy_vals)], [np.mean(perm_vals)]])


from model.lstm import FatigueLSTM  # noqa: E402

CLASSES = ["Alert", "EarlyFatigue", "SevereFatigue"]


def load_cfg() -> dict:
    with open(ROOT / "config" / "config.yaml") as f:
        return yaml.safe_load(f)


def build_sequences(features: np.ndarray, seq_len: int) -> np.ndarray:
    n = len(features)
    if n < seq_len:
        raise ValueError(f"Need >= {seq_len} epochs, got {n}")
    return np.stack(
        [features[i : i + seq_len] for i in range(n - seq_len + 1)]
    ).astype(np.float32)


def epoch_csv(csv_path: Path, cfg: dict) -> np.ndarray:
    """Return epochs shaped (n_epochs, n_channels, n_times)."""
    sfreq = cfg["eeg"]["sfreq"]
    win = int(cfg["eeg"]["epoch_length_s"] * sfreq)
    step = int((cfg["eeg"]["epoch_length_s"] - cfg["eeg"]["epoch_overlap_s"]) * sfreq)
    channels = cfg["eeg"]["channels_all"]

    print(f"Loading {csv_path} ...")
    df = pd.read_csv(csv_path)
    # drop time index column if present
    cols = [c for c in channels if c in df.columns]
    if len(cols) != len(channels):
        raise ValueError(f"Expected channels {channels}, found {list(df.columns)}")
    data = df[cols].to_numpy(dtype=np.float64)  # (n_samples, n_ch)
    n_samples = data.shape[0]
    starts = list(range(0, n_samples - win + 1, step))
    epochs = np.stack([data[s : s + win].T for s in starts]).astype(np.float32)
    print(f"Epochs: {epochs.shape}  (from {n_samples} samples)")
    return epochs


def extract_features(epochs: np.ndarray, cfg: dict, cache_path: Path) -> np.ndarray:
    if cache_path.exists():
        feats = np.load(cache_path)
        print(f"Loaded cached features {cache_path}  shape={feats.shape}")
        return feats

    ch_names = cfg["eeg"]["channels_all"]
    frontal_idx = [i for i, c in enumerate(ch_names) if c in cfg["eeg"]["frontal_ch"]]
    non_frontal = [i for i in range(len(ch_names)) if i not in frontal_idx]
    ent_scales = cfg["entropy"]["mse_scales"]
    blink_cfg = cfg["blink"]
    sfreq = cfg["eeg"]["sfreq"]

    features = []
    t0 = time.perf_counter()
    n = len(epochs)
    for i, epoch in enumerate(epochs):
        ent = compute_entropy_features(epoch[non_frontal], mse_scales=ent_scales)
        blink = compute_blink_features(
            epoch[frontal_idx],
            sfreq=sfreq,
            peak_height_uv=blink_cfg["peak_height_uv"],
            peak_distance_s=blink_cfg["peak_distance_s"],
            blink_window_s=blink_cfg["blink_window_s"],
        )
        features.append(np.concatenate([ent, blink]))
        if (i + 1) % 50 == 0 or i + 1 == n:
            elapsed = time.perf_counter() - t0
            rate = (i + 1) / elapsed
            eta = (n - i - 1) / rate if rate > 0 else 0
            print(f"  features {i+1}/{n}  ({rate:.1f} ep/s, ETA {eta/60:.1f} min)")

    feats = np.asarray(features, dtype=np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, feats)
    print(f"Saved features -> {cache_path}  shape={feats.shape}")
    return feats


def train_scaler_from_sample() -> dict:
    """Scaler from the original training sample features (Path-A set)."""
    sample = np.load(ROOT / "data" / "features" / "sample_features.npy")
    return {"mean": sample.mean(axis=0), "std": sample.std(axis=0) + 1e-8}


def evaluate(cfg: dict, features: np.ndarray, labels: np.ndarray, scaler: dict):
    feats_n = (features - scaler["mean"]) / scaler["std"]
    seq_len = cfg["model"]["seq_len"]
    X = build_sequences(feats_n, seq_len)
    y = labels[seq_len - 1 :]
    assert len(X) == len(y), (len(X), len(y))

    model = FatigueLSTM(
        input_size=X.shape[-1],
        hidden_size=cfg["model"]["hidden_size"],
        num_layers=cfg["model"]["num_layers"],
        output_size=cfg["model"]["output_size"],
        dropout=0.0,
    )
    state = torch.load(
        ROOT / "packages" / "model" / "artifacts" / "lstm_best.pt",
        map_location="cpu",
    )
    model.load_state_dict(state)
    model.eval()

    with torch.no_grad():
        logits, _ = model(torch.tensor(X, dtype=torch.float32))
        probs = torch.softmax(logits, dim=1).numpy()
        preds = probs.argmax(axis=1)

    acc = accuracy_score(y, preds)
    report = classification_report(y, preds, target_names=CLASSES, digits=3)
    cm = confusion_matrix(y, preds, labels=[0, 1, 2])
    return {
        "y_true": y,
        "y_pred": preds,
        "probs": probs,
        "acc": acc,
        "report": report,
        "cm": cm,
        "n_seq": len(y),
    }


def save_outputs(res: dict):
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "y_true": [CLASSES[i] for i in res["y_true"]],
            "y_pred": [CLASSES[i] for i in res["y_pred"]],
        }
    ).to_csv(OUT / "predictions.csv", index=False)

    report_dict = classification_report(
        res["y_true"],
        res["y_pred"],
        target_names=CLASSES,
        output_dict=True,
        digits=4,
    )
    rows = []
    for name in CLASSES + ["macro avg", "weighted avg"]:
        r = report_dict[name]
        rows.append(
            {
                "class": name,
                "precision": r["precision"],
                "recall": r["recall"],
                "f1_score": r["f1-score"],
                "support": int(r["support"]),
            }
        )
    pd.DataFrame(rows).to_csv(OUT / "classification_report.csv", index=False)

    cm = res["cm"]
    fig, ax = plt.subplots(figsize=(3.4, 2.9), dpi=300)
    im = ax.imshow(cm, cmap="Greys")
    ax.set_xticks(range(3), CLASSES, rotation=30, ha="right")
    ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    thresh = cm.max() / 2.0 if cm.max() else 0.5
    for i in range(3):
        for j in range(3):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig_path = OUT / "confusion_matrix.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    summary = (
        f"Holdout 30-min session evaluation\n"
        f"Sequences: {res['n_seq']}\n"
        f"Accuracy: {res['acc']:.4f}\n\n"
        f"{res['report']}\n"
    )
    (OUT / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"Wrote outputs -> {OUT}")


def main():
    cfg = load_cfg()
    labels = np.load(ROOT / "data" / "labels" / "synthetic_labels.npy")
    cache = ROOT / "data" / "features" / "synthetic_features.npy"

    if cache.exists():
        features = np.load(cache)
        print(f"Using cached features {features.shape}")
    else:
        epochs = epoch_csv(ROOT / "data" / "raw" / "synthetic_session.csv", cfg)
        if len(epochs) != len(labels):
            print(
                f"WARNING: epoch count {len(epochs)} != label count {len(labels)}; "
                f"truncating to min"
            )
            n = min(len(epochs), len(labels))
            epochs, labels = epochs[:n], labels[:n]
        features = extract_features(epochs, cfg, cache)

    n = min(len(features), len(labels))
    features, labels = features[:n], labels[:n]
    print(f"Feature/label lengths: {len(features)} / {len(labels)}")
    print(f"Label counts: { {CLASSES[i]: int((labels==i).sum()) for i in range(3)} }")

    scaler = train_scaler_from_sample()
    print("Using scaler fitted on sample_features.npy (training distribution)")

    res = evaluate(cfg, features, labels, scaler)
    save_outputs(res)


if __name__ == "__main__":
    main()
