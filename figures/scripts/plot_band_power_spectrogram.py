#!/usr/bin/env python3
"""
plot_band_power_spectrogram.py
------------------------------
Plot theta / alpha / beta band-power time series with focus-score overlay
on a secondary y-axis.

Input CSV schema:
  timestamp,theta_power,alpha_power,beta_power,focus_score
  2026-01-01T10:00:00.000,1.23,0.87,0.45,72.5
  ...

Usage:
  python plot_band_power_spectrogram.py --input path/to/band_power.csv --output figures/band_power.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


REQUIRED = {"timestamp", "theta_power", "alpha_power", "beta_power", "focus_score"}


def load_band_power(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, comment="#")
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")
    return df


def plot_band_power(df: pd.DataFrame, output: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(8.0, 4.2), dpi=300)

    ax1.plot(df["timestamp"], df["theta_power"], label="θ (theta)", color="0.15", linewidth=1.2)
    ax1.plot(df["timestamp"], df["alpha_power"], label="α (alpha)", color="0.40", linewidth=1.2)
    ax1.plot(df["timestamp"], df["beta_power"], label="β (beta)", color="0.65", linewidth=1.2)
    ax1.set_xlabel("Time")
    ax1.set_ylabel("Band power (a.u.)")
    ax1.legend(loc="upper left", frameon=False)

    ax2 = ax1.twinx()
    ax2.plot(
        df["timestamp"],
        df["focus_score"],
        label="Focus score",
        color="0.0",
        linewidth=1.6,
        linestyle="--",
    )
    ax2.set_ylabel("Focus score (0–100)")
    ax2.set_ylim(0, 100)

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=False)

    ax1.set_title("Band Power vs. Focus Score")
    ax1.grid(True, linestyle=":", linewidth=0.5, color="0.7")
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
        default=Path("figures/band_power.png"),
    )
    args = parser.parse_args()
    df = load_band_power(args.input)
    plot_band_power(df, args.output)


if __name__ == "__main__":
    main()
