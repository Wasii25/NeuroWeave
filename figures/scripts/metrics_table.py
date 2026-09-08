#!/usr/bin/env python3
"""
metrics_table.py
----------------
Format a classification-report style CSV as:
  1) Markdown table (stdout and optional .md file)
  2) Matplotlib table image (PNG) for IEEE report inclusion

Input CSV schema (one row per class + optional macro/weighted averages):
  class,precision,recall,f1_score,support
  focused,0.91,0.88,0.89,120
  relaxed,0.85,0.87,0.86,110
  drowsy,0.80,0.79,0.79,95
  sleep-onset,0.83,0.81,0.82,75
  macro avg,0.85,0.84,0.84,400
  weighted avg,0.86,0.85,0.85,400

Usage:
  python metrics_table.py --input path/to/classification_report.csv \\
      --md-out figures/metrics_table.md \\
      --png-out figures/metrics_table.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REQUIRED = {"class", "precision", "recall", "f1_score", "support"}


def load_report(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, comment="#")
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")
    df = df.dropna(how="all", subset=["precision", "recall", "f1_score", "support"])
    if df.empty or df[["precision", "recall", "f1_score", "support"]].isna().any().any():
        raise ValueError(
            "classification_report.csv still contains empty placeholder values. "
            "Replace them with metrics from your evaluation run before plotting."
        )
    return df


def to_markdown(df: pd.DataFrame) -> str:
    # Format numeric columns for report readability
    out = df.copy()
    for col in ("precision", "recall", "f1_score"):
        out[col] = out[col].map(lambda v: f"{float(v):.3f}")
    out["support"] = out["support"].map(lambda v: f"{int(v)}")
    headers = ["class", "precision", "recall", "f1_score", "support"]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in out.iterrows():
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    return "\n".join(lines) + "\n"


def to_png_table(df: pd.DataFrame, output: Path) -> None:
    display = df.copy()
    for col in ("precision", "recall", "f1_score"):
        display[col] = display[col].map(lambda v: f"{float(v):.3f}")
    display["support"] = display["support"].map(lambda v: f"{int(v)}")

    col_labels = ["Class", "Precision", "Recall", "F1-score", "Support"]
    cell_text = display[["class", "precision", "recall", "f1_score", "support"]].values.tolist()

    n_rows = len(cell_text)
    fig_h = max(1.8, 0.45 * n_rows + 1.0)
    fig, ax = plt.subplots(figsize=(7.2, fig_h), dpi=300)
    ax.axis("off")
    table = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.35)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("black")
        cell.set_linewidth(0.6)
        if row == 0:
            cell.set_facecolor("0.85")
            cell.set_text_props(weight="bold")
        else:
            cell.set_facecolor("white")

    ax.set_title("Classification Metrics", pad=12)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved PNG: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "-i", type=Path, required=True)
    parser.add_argument("--md-out", type=Path, default=Path("figures/metrics_table.md"))
    parser.add_argument("--png-out", type=Path, default=Path("figures/metrics_table.png"))
    args = parser.parse_args()

    df = load_report(args.input)
    md = to_markdown(df)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(md, encoding="utf-8")
    print(md)
    print(f"Saved Markdown: {args.md_out}")
    to_png_table(df, args.png_out)


if __name__ == "__main__":
    main()
