#!/usr/bin/env python3
"""
latency_benchmark.py
--------------------
Load-test style timing of NeuroWeave pipeline stages over N packets.

Modes
-----
1) Replay timings from a CSV of measured stage latencies (recommended for
   report figures built from real instrumentation):

   stage,latency_ms
   acquisition,2.1
   filtering,3.4
   ...

   Or long-form with one row per packet/stage:
   packet_id,stage,latency_ms
   0,acquisition,2.1
   0,filtering,3.4
   ...

2) Live stub timing (--live): runs placeholder callables that you should
   replace with imports of your real pipeline functions. No fabricated
   latencies are invented; if --live is used without wiring real callables,
   the script exits with an error.

Outputs
-------
  - CSV table: mean / p50 / p90 / p99 / max per stage
  - Bar chart PNG of mean latency with P90 error whiskers (mean→p90)

Usage:
  python latency_benchmark.py --input path/to/stage_latencies.csv \\
      --table-out figures/latency_summary.csv \\
      --plot-out figures/latency_benchmark.png
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STAGES = [
    "acquisition",
    "filtering",
    "feature_extraction",
    "inference",
    "dashboard_update",
]


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Expect columns: stage, latency_ms."""
    if "stage" not in df.columns or "latency_ms" not in df.columns:
        raise ValueError("Latency CSV must contain columns: stage, latency_ms")

    rows = []
    for stage in STAGES:
        vals = df.loc[df["stage"] == stage, "latency_ms"].astype(float).to_numpy()
        if vals.size == 0:
            raise ValueError(f"No latency rows found for stage '{stage}'.")
        rows.append(
            {
                "stage": stage,
                "n": int(vals.size),
                "mean_ms": float(np.mean(vals)),
                "p50_ms": float(np.percentile(vals, 50)),
                "p90_ms": float(np.percentile(vals, 90)),
                "p99_ms": float(np.percentile(vals, 99)),
                "max_ms": float(np.max(vals)),
            }
        )
    return pd.DataFrame(rows)


def plot_summary(summary: pd.DataFrame, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=300)
    x = np.arange(len(summary))
    means = summary["mean_ms"].to_numpy()
    p90 = summary["p90_ms"].to_numpy()
    # Whisker from mean up to p90 (non-negative)
    yerr = np.clip(p90 - means, 0, None)

    ax.bar(x, means, color="0.75", edgecolor="black", linewidth=1.0, width=0.65)
    ax.errorbar(x, means, yerr=yerr, fmt="none", ecolor="black", capsize=3, linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(summary["stage"].tolist(), rotation=20, ha="right")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Pipeline Stage Latency (mean; whisker → P90)")
    ax.grid(True, axis="y", linestyle=":", linewidth=0.5, color="0.7")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved plot: {output}")


def run_live(n_packets: int, callables: dict[str, Callable[[], None]]) -> pd.DataFrame:
    """Time user-provided stage callables. Do not invent numbers."""
    missing = [s for s in STAGES if s not in callables]
    if missing:
        raise RuntimeError(
            "Live mode requires real stage callables for: "
            + ", ".join(missing)
            + ". Wire them in get_stage_callables() before using --live."
        )
    records = []
    for packet_id in range(n_packets):
        for stage in STAGES:
            t0 = time.perf_counter()
            callables[stage]()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            records.append({"packet_id": packet_id, "stage": stage, "latency_ms": dt_ms})
    return pd.DataFrame(records)


def get_stage_callables() -> dict[str, Callable[[], None]]:
    """
    Replace each stub with imports of your real pipeline functions, e.g.:

        from apps.api.inference import FatigueInferenceEngine
        ...
        return {
            "acquisition": lambda: acq.read_packet(),
            "filtering": lambda: filt.apply(window),
            ...
        }

    Returning an empty dict keeps --live disabled until you wire real code.
    """
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        help="CSV of measured stage latencies (stage,latency_ms[,packet_id])",
    )
    parser.add_argument("--live", action="store_true", help="Time wired stage callables")
    parser.add_argument("--n-packets", type=int, default=100, help="Packets for --live")
    parser.add_argument(
        "--table-out",
        type=Path,
        default=Path("figures/latency_summary.csv"),
    )
    parser.add_argument(
        "--plot-out",
        type=Path,
        default=Path("figures/latency_benchmark.png"),
    )
    parser.add_argument(
        "--raw-out",
        type=Path,
        default=None,
        help="Optional path to write raw per-packet timings from --live",
    )
    args = parser.parse_args()

    if args.live:
        raw = run_live(args.n_packets, get_stage_callables())
        if args.raw_out:
            args.raw_out.parent.mkdir(parents=True, exist_ok=True)
            raw.to_csv(args.raw_out, index=False)
            print(f"Saved raw: {args.raw_out}")
    elif args.input:
        raw = pd.read_csv(args.input, comment="#")
    else:
        raise SystemExit("Provide --input CSV of measured latencies, or use --live with wired callables.")

    summary = summarize(raw)
    args.table_out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.table_out, index=False)
    print(f"Saved table: {args.table_out}")
    print(summary.to_string(index=False))
    plot_summary(summary, args.plot_out)


if __name__ == "__main__":
    main()
