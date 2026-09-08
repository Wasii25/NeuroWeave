#!/usr/bin/env python3
"""
plot_focus_trend.py
-------------------
Plot focus-score trend with shaded alert zones matching dashboard logic:
  red   : score < 40
  yellow: 40 <= score < 70
  green : score >= 70

Input CSV schema:
  timestamp,focus_score
  2026-01-01T10:00:00.000,72.5
  ...

Usage:
  python plot_focus_trend.py --input path/to/focus_trend.csv --output figures/focus_trend.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


LOW_THRESHOLD = 40.0
HIGH_THRESHOLD = 70.0


def load_focus(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, comment="#")
    required = {"timestamp", "focus_score"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")
    if ((df["focus_score"] < 0) | (df["focus_score"] > 100)).any():
        raise ValueError("focus_score values must be in [0, 100].")
    return df


def plot_focus_trend(df: pd.DataFrame, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 3.8), dpi=300)

    # Threshold zones (dashboard alert logic)
    ax.axhspan(0, LOW_THRESHOLD, color="#f4cccc", alpha=0.55, label="Alert (<40)")
    ax.axhspan(LOW_THRESHOLD, HIGH_THRESHOLD, color="#fff2cc", alpha=0.55, label="Caution (40–70)")
    ax.axhspan(HIGH_THRESHOLD, 100, color="#d9ead3", alpha=0.55, label="Focused (≥70)")

    ax.plot(df["timestamp"], df["focus_score"], color="black", linewidth=1.4, label="Focus score")
    ax.axhline(LOW_THRESHOLD, color="0.3", linestyle="--", linewidth=0.8)
    ax.axhline(HIGH_THRESHOLD, color="0.3", linestyle="--", linewidth=0.8)

    ax.set_ylim(0, 100)
    ax.set_xlabel("Time")
    ax.set_ylabel("Focus score (0–100)")
    ax.set_title("Focus Score Trend with Alert Zones")
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=8)
    ax.grid(True, linestyle=":", linewidth=0.5, color="0.7")
    fig.autofmt_xdate()
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "-i", type=Path, required=True)
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("figures/focus_trend.png"),
    )
    args = parser.parse_args()
    df = load_focus(args.input)
    plot_focus_trend(df, args.output)


if __name__ == "__main__":
    main()
