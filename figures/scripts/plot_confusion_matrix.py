#!/usr/bin/env python3
"""
plot_confusion_matrix.py
------------------------
Plot a labeled 4-class confusion matrix heatmap for NeuroWeave.

Input CSV schema (columns required):
  y_true,y_pred
  focused,focused
  ...

Classes (fixed order): focused, relaxed, drowsy, sleep-onset

Usage:
  python plot_confusion_matrix.py --input path/to/predictions.csv --output figures/confusion_matrix.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

CLASSES = ["focused", "relaxed", "drowsy", "sleep-onset"]


def load_predictions(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path, comment="#")
    required = {"y_true", "y_pred"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")

    y_true = df["y_true"].astype(str).str.strip().str.lower().to_numpy()
    y_pred = df["y_pred"].astype(str).str.strip().str.lower().to_numpy()

    unknown = set(y_true) | set(y_pred)
    unknown -= set(CLASSES)
    if unknown:
        raise ValueError(
            f"Unknown class label(s): {sorted(unknown)}. "
            f"Expected one of {CLASSES}."
        )
    return y_true, y_pred


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, output: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=300)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Greys",
        cbar=True,
        square=True,
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        linewidths=0.5,
        linecolor="black",
        ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("NeuroWeave Confusion Matrix")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "-i", type=Path, required=True, help="Predictions CSV")
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("figures/confusion_matrix.png"),
        help="Output PNG path",
    )
    args = parser.parse_args()
    y_true, y_pred = load_predictions(args.input)
    plot_confusion(y_true, y_pred, args.output)


if __name__ == "__main__":
    main()
