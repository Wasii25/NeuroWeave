#!/usr/bin/env python3
"""Render IEEE-style Algorithm 1 PNG for NeuroWeave."""
from pathlib import Path

import matplotlib.pyplot as plt

ARROW = "\u2190"
NEQ = "\u2260"
VERT = "\u2016"

lines = [
    "procedure REALTIMEFATIGUEDETECT(eegStream, sfreq, model, scaler)",
    f"    window {ARROW} empty buffer of length 2 s                  {{epoch length}}",
    f"    seq {ARROW} empty sequence of length T = 10                {{LSTM context}}",
    f"    baseline {ARROW} loadCalibrationStats()                     {{session scaler}}",
    "    loop",
    f"        packet {ARROW} readValidatedPacket(eegStream)           {{sync / CRC}}",
    f"        window {ARROW} appendAndSlide(window, packet)",
    "        if window is full then",
    f"            x {ARROW} bandPassFilter(window, 0.5, 45)           {{Hz}}",
    f"            e {ARROW} entropyFeatures(x_nonFrontal)             {{MSE, FuzzyEn, PermEn}}",
    f"            b {ARROW} blinkFeatures(x_Fp1Fp2)                   {{rate, amp, dur}}",
    f"            f {ARROW} applyScaler([e {VERT} b], scaler)",
    f"            seq {ARROW} appendAndSlide(seq, f)",
    "            if |seq| = T then",
    f"                p {ARROW} softmax(BiLSTM(seq, model))           {{3-class probs}}",
    f"                stage {ARROW} argmax_k p_k                      {{Alert / Early / Severe}}",
    f"                score {ARROW} 0.5 p_1 + 1.0 p_2                 {{fatigue score}}",
    "                updateDashboard(stage, score, e, b)",
    f"                if stage {NEQ} Alert then",
    "                    raiseAlert(stage, score)",
    "                end if",
    "            end if",
    "        end if",
    "    end loop",
    "end procedure",
]


def main() -> None:
    n = len(lines)
    row_h = 0.38
    fig_h = 0.55 + n * row_h + 0.45
    fig_w = 7.6
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    ax.set_xlim(0, fig_w)
    ax.set_ylim(0, fig_h)
    ax.axis("off")

    y_top = fig_h - 0.15
    ax.plot([0.25, fig_w - 0.25], [y_top - 0.05, y_top - 0.05], "k", lw=1.2)
    ax.text(
        fig_w / 2,
        y_top + 0.12,
        "Algorithm 1  Real-Time EEG Fatigue Detection",
        ha="center",
        va="center",
        fontsize=12,
        fontfamily="serif",
        fontweight="bold",
    )
    ax.plot([0.25, fig_w - 0.25], [y_top - 0.28, y_top - 0.28], "k", lw=1.2)

    y = y_top - 0.52
    for i, line in enumerate(lines):
        ax.text(
            0.55,
            y,
            f"{i}:",
            ha="right",
            va="center",
            fontsize=9,
            fontfamily="serif",
            color="0.25",
        )
        ax.text(0.70, y, line, ha="left", va="center", fontsize=9, fontfamily="serif")
        y -= row_h

    ax.plot([0.25, fig_w - 0.25], [y + row_h * 0.4, y + row_h * 0.4], "k", lw=1.2)

    out = Path(__file__).resolve().parents[1] / "figures" / "algorithm.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white", pad_inches=0.12)
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
