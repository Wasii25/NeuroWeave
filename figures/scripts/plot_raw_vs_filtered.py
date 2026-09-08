#!/usr/bin/env python3
"""
plot_raw_vs_filtered.py
-----------------------
Stacked before/after comparison of one EEG channel (raw vs. band-pass filtered).

Input CSV schema (aligned sample index):
  sample_index,raw_uV,filtered_uV
  0,12.3,3.1
  ...

Optional column:
  time_s  — if present, used as x-axis; otherwise sample_index is used.

Usage:
  python plot_raw_vs_filtered.py --input path/to/raw_vs_filtered.csv --output figures/raw_vs_filtered.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def load_signals(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, comment="#")
    required = {"sample_index", "raw_uV", "filtered_uV"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")
    return df.sort_values("sample_index")


def plot_raw_vs_filtered(df: pd.DataFrame, output: Path) -> None:
    x = df["time_s"] if "time_s" in df.columns else df["sample_index"]
    xlabel = "Time (s)" if "time_s" in df.columns else "Sample index"

    fig, (ax0, ax1) = plt.subplots(
        2, 1, figsize=(8.0, 4.8), dpi=300, sharex=True, gridspec_kw={"hspace": 0.25}
    )

    ax0.plot(x, df["raw_uV"], color="black", linewidth=0.8)
    ax0.set_ylabel("Amplitude (μV)")
    ax0.set_title("Raw EEG (single channel)")
    ax0.grid(True, linestyle=":", linewidth=0.5, color="0.7")

    ax1.plot(x, df["filtered_uV"], color="black", linewidth=0.8)
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel("Amplitude (μV)")
    ax1.set_title("Band-pass filtered EEG")
    ax1.grid(True, linestyle=":", linewidth=0.5, color="0.7")

    fig.suptitle("Artifact Suppression: Raw vs. Filtered", y=0.98)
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
        default=Path("figures/raw_vs_filtered.png"),
    )
    args = parser.parse_args()
    df = load_signals(args.input)
    plot_raw_vs_filtered(df, args.output)


if __name__ == "__main__":
    main()
