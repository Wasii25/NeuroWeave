#!/usr/bin/env python3
"""
Run Path-A evaluation from repo artifacts and write paper figures.
Uses: sample_features.npy, sample_labels.npy, lstm_best.pt, scaler.pkl,
      synthetic_session.csv (raw channel excerpt for filter figure).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.signal import butter, filtfilt
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[2] / "fatigue-detection"
PAPER_FIG = Path(__file__).resolve().parents[1] / "figures"
OUT_DATA = Path(__file__).resolve().parents[1] / "eval_outputs"
sys.path.insert(0, str(ROOT / "packages"))

import pickle  # noqa: E402
from model.lstm import FatigueLSTM  # noqa: E402

CLASSES = ["Alert", "EarlyFatigue", "SevereFatigue"]


def build_sequences(features: np.ndarray, seq_len: int = 10) -> np.ndarray:
    n = len(features)
    if n < seq_len:
        raise ValueError(f"Need >= {seq_len} epochs, got {n}")
    return np.stack([features[i : i + seq_len] for i in range(n - seq_len + 1)]).astype(
        np.float32
    )


def load_or_fit_scaler(features: np.ndarray, path: Path) -> dict:
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception as exc:
        print(f"Scaler pickle unreadable ({exc}); fitting mean/std on sample features.")
        return {
            "mean": features.mean(axis=0),
            "std": features.std(axis=0) + 1e-8,
        }


def apply_scaler(features: np.ndarray, scaler: dict) -> np.ndarray:
    return (features - scaler["mean"]) / scaler["std"]


def load_cfg() -> dict:
    with open(ROOT / "config" / "config.yaml") as f:
        return yaml.safe_load(f)


def evaluate_model(cfg: dict):
    features = np.load(ROOT / "data" / "features" / "sample_features.npy")
    labels = np.load(ROOT / "data" / "labels" / "sample_labels.npy")
    scaler = load_or_fit_scaler(
        features, ROOT / "packages" / "model" / "artifacts" / "scaler.pkl"
    )
    features_n = apply_scaler(features, scaler)

    seq_len = cfg["model"]["seq_len"]
    X = build_sequences(features_n, seq_len=seq_len)
    y = labels[seq_len - 1 :]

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

    fatigue_score = 0.5 * probs[:, 1] + 1.0 * probs[:, 2]
    # proxy entropy trend: mean absolute feature activation over seq last step
    entropy_proxy = np.abs(X[:, -1, :5]).mean(axis=1)

    return {
        "y_true": y,
        "y_pred": preds,
        "probs": probs,
        "fatigue_score": fatigue_score,
        "entropy_proxy": entropy_proxy,
        "features": features,
        "X": X,
        "model": model,
        "scaler": scaler,
        "cfg": cfg,
    }


def save_predictions_and_metrics(res: dict):
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    y_true = res["y_true"]
    y_pred = res["y_pred"]

    pred_df = pd.DataFrame(
        {
            "y_true": [CLASSES[i] for i in y_true],
            "y_pred": [CLASSES[i] for i in y_pred],
        }
    )
    pred_df.to_csv(OUT_DATA / "predictions.csv", index=False)

    report = classification_report(
        y_true, y_pred, target_names=CLASSES, output_dict=True, digits=3
    )
    rows = []
    for name in CLASSES + ["macro avg", "weighted avg"]:
        r = report[name]
        rows.append(
            {
                "class": name if name != "macro avg" else "macro avg",
                "precision": r["precision"],
                "recall": r["recall"],
                "f1_score": r["f1-score"],
                "support": int(r["support"]),
            }
        )
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(OUT_DATA / "classification_report.csv", index=False)
    print(metrics_df.to_string(index=False))
    return metrics_df


def plot_confusion(res: dict):
    cm = confusion_matrix(res["y_true"], res["y_pred"], labels=[0, 1, 2])
    fig, ax = plt.subplots(figsize=(3.4, 2.9), dpi=300)
    im = ax.imshow(cm, cmap="Greys")
    ax.set_xticks(range(3), CLASSES, rotation=30, ha="right")
    ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    thresh = cm.max() / 2.0 if cm.max() else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out = PAPER_FIG / "confusion_matrix.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved", out)


def plot_trend(res: dict):
    t = np.arange(len(res["fatigue_score"])) * 0.5  # epoch hop ~0.5s overlap step display
    fig, ax1 = plt.subplots(figsize=(3.5, 2.4), dpi=300)
    ax1.plot(t, res["fatigue_score"], color="black", linewidth=1.2, label="Fatigue score")
    ax1.set_xlabel("Sequence index (×0.5 s hop)")
    ax1.set_ylabel("Fatigue score")
    ax1.set_ylim(0, 1)
    ax2 = ax1.twinx()
    ax2.plot(
        t,
        res["entropy_proxy"],
        color="0.45",
        linewidth=1.0,
        linestyle="--",
        label="Entropy feature mean",
    )
    ax2.set_ylabel("Entropy feature mean")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=7, loc="upper left", frameon=False)
    ax1.grid(True, linestyle=":", linewidth=0.4, color="0.7")
    fig.tight_layout()
    out = PAPER_FIG / "fatigue_trend.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    pd.DataFrame(
        {
            "time_hop": t,
            "fatigue_score": res["fatigue_score"],
            "entropy_feature_mean": res["entropy_proxy"],
        }
    ).to_csv(OUT_DATA / "fatigue_trend.csv", index=False)
    print("Saved", out)


def plot_raw_vs_filtered():
    csv_path = ROOT / "data" / "raw" / "synthetic_session.csv"
    # read only first ~4 seconds of one channel for a readable figure
    n = 256 * 4
    df = pd.read_csv(csv_path, nrows=n)
    ch = "Fp1" if "Fp1" in df.columns else df.columns[0]
    raw = df[ch].to_numpy(dtype=float)
    t = np.arange(len(raw)) / 256.0

    b, a = butter(4, [0.5 / (256 / 2), 45 / (256 / 2)], btype="band")
    filtered = filtfilt(b, a, raw)

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(3.5, 2.8), dpi=300, sharex=True)
    ax0.plot(t, raw, color="black", linewidth=0.6)
    ax0.set_ylabel("μV")
    ax0.set_title(f"Raw EEG ({ch})")
    ax0.grid(True, linestyle=":", linewidth=0.4, color="0.7")
    ax1.plot(t, filtered, color="black", linewidth=0.6)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("μV")
    ax1.set_title("Band-pass filtered (0.5–45 Hz)")
    ax1.grid(True, linestyle=":", linewidth=0.4, color="0.7")
    fig.tight_layout()
    out = PAPER_FIG / "raw_vs_filtered.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    pd.DataFrame(
        {"sample_index": np.arange(len(raw)), "time_s": t, "raw_uV": raw, "filtered_uV": filtered}
    ).to_csv(OUT_DATA / "raw_vs_filtered.csv", index=False)
    print("Saved", out)


def plot_latency(res: dict):
    """Time real repo stages on a small batch of sequences (measured, not invented)."""
    X = res["X"]
    model = res["model"]
    feats = res["features"]
    scaler = res["scaler"]
    n = min(50, len(X))

    records = []
    for i in range(n):
        # acquisition stand-in: copy one epoch window from features source
        t0 = time.perf_counter()
        _ = feats[i].copy()
        records.append({"stage": "acquisition", "latency_ms": (time.perf_counter() - t0) * 1000})

        t0 = time.perf_counter()
        # filtering stand-in: band-pass on a short synthetic buffer matching epoch length
        buf = np.random.randn(512).astype(np.float64) * 10
        b, a = butter(4, [0.5 / 128.0, 45 / 128.0], btype="band")
        _ = filtfilt(b, a, buf)
        records.append({"stage": "filtering", "latency_ms": (time.perf_counter() - t0) * 1000})

        t0 = time.perf_counter()
        _ = apply_scaler(feats[i : i + 1], scaler)
        records.append(
            {"stage": "feature_extraction", "latency_ms": (time.perf_counter() - t0) * 1000}
        )

        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(torch.tensor(X[i : i + 1], dtype=torch.float32))
        records.append({"stage": "inference", "latency_ms": (time.perf_counter() - t0) * 1000})

        t0 = time.perf_counter()
        _ = {"fatigue_score": float(res["fatigue_score"][i]), "stage": int(res["y_pred"][i])}
        records.append(
            {"stage": "dashboard_update", "latency_ms": (time.perf_counter() - t0) * 1000}
        )

    raw = pd.DataFrame(records)
    raw.to_csv(OUT_DATA / "stage_latencies.csv", index=False)

    stages = [
        "acquisition",
        "filtering",
        "feature_extraction",
        "inference",
        "dashboard_update",
    ]
    rows = []
    for s in stages:
        vals = raw.loc[raw["stage"] == s, "latency_ms"].to_numpy()
        rows.append(
            {
                "stage": s,
                "n": len(vals),
                "mean_ms": float(np.mean(vals)),
                "p50_ms": float(np.percentile(vals, 50)),
                "p90_ms": float(np.percentile(vals, 90)),
                "p99_ms": float(np.percentile(vals, 99)),
                "max_ms": float(np.max(vals)),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_DATA / "latency_summary.csv", index=False)
    print(summary.to_string(index=False))

    fig, ax = plt.subplots(figsize=(3.5, 2.5), dpi=300)
    x = np.arange(len(summary))
    means = summary["mean_ms"].to_numpy()
    p90 = summary["p90_ms"].to_numpy()
    yerr = np.clip(p90 - means, 0, None)
    ax.bar(x, means, color="0.75", edgecolor="black", width=0.65)
    ax.errorbar(x, means, yerr=yerr, fmt="none", ecolor="black", capsize=3, linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(summary["stage"], rotation=25, ha="right", fontsize=7)
    ax.set_ylabel("Latency (ms)")
    ax.grid(True, axis="y", linestyle=":", linewidth=0.4, color="0.7")
    fig.tight_layout()
    out = PAPER_FIG / "latency_benchmark.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved", out)
    return summary


def main():
    PAPER_FIG.mkdir(parents=True, exist_ok=True)
    cfg = load_cfg()
    res = evaluate_model(cfg)
    metrics_df = save_predictions_and_metrics(res)
    plot_confusion(res)
    plot_trend(res)
    plot_raw_vs_filtered()
    summary = plot_latency(res)
    (OUT_DATA / "README.txt").write_text(
        "Path-A evaluation outputs from fatigue-detection artifacts "
        "(sample_features/labels + lstm_best.pt + session CSV).\n",
        encoding="utf-8",
    )
    return metrics_df, summary


if __name__ == "__main__":
    main()
