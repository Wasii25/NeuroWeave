"""
generate_dataset.py
-------------------
Generates a realistic synthetic EEG dataset that mimics a 30-minute
driver fatigue session.

What it simulates
-----------------
- 10 channels: Fp1, Fp2, F3, F4, C3, C4, P3, P4, O1, O2
- Three fatigue phases (each ~10 min):
    Phase 0  Alert        → high-frequency (beta/gamma dominant), low amplitude,
                            rare blinks, high signal complexity
    Phase 1  EarlyFatigue → alpha increase, complexity dropping, more blinks
    Phase 2  SevereFatigue→ theta surge on frontal, large slow eye movements,
                            very low complexity, frequent heavy blinks
- Outputs
    data/raw/synthetic_session.csv      — raw EEG, shape (n_samples, n_channels)
    data/labels/synthetic_labels.npy    — per-epoch integer labels (0/1/2)
    data/labels/synthetic_meta.json     — metadata (sfreq, channels, n_epochs, etc.)
"""

import numpy as np
import pandas as pd
import json
from pathlib import Path

# ── config ────────────────────────────────────────────────────────
SFREQ       = 256          # Hz
DURATION_S  = 1800         # 30 minutes
EPOCH_S     = 2.0
OVERLAP_S   = 0.5
CHANNELS    = ["Fp1","Fp2","F3","F4","C3","C4","P3","P4","O1","O2"]
FRONTAL_IDX = [0, 1]       # Fp1, Fp2

N_SAMPLES   = int(SFREQ * DURATION_S)
PHASE_LEN   = DURATION_S // 3   # 600 s each

RNG         = np.random.default_rng(42)

# ── helpers ────────────────────────────────────────────────────────

def band_signal(n, freqs, amps, sfreq=SFREQ, noise_std=1.0):
    """Sum of sinusoids at given frequencies + Gaussian noise."""
    t = np.arange(n) / sfreq
    s = np.zeros(n)
    for f, a in zip(freqs, amps):
        phase = RNG.uniform(0, 2 * np.pi)
        s += a * np.sin(2 * np.pi * f * t + phase)
    s += RNG.normal(0, noise_std, n)
    return s


def add_blinks(signal, sfreq, rate_per_min, amplitude_uv, duration_s=0.15):
    """Inject synthetic eye-blink artifacts as Gaussian pulses."""
    sig = signal.copy()
    n = len(sig)
    interval_s  = 60.0 / rate_per_min
    interval_n  = int(interval_s * sfreq)
    half_w      = int(duration_s / 2 * sfreq)
    t_blink     = np.arange(-half_w, half_w)
    # Gaussian pulse
    pulse = amplitude_uv * np.exp(-0.5 * (t_blink / (half_w / 3)) ** 2)

    pos = interval_n // 2
    while pos < n:
        jitter = int(RNG.normal(0, interval_n * 0.15))
        centre = pos + jitter
        start = max(0, centre - half_w)
        end   = min(n, centre + half_w)
        p_start = start - (centre - half_w)
        sig[start:end] += pulse[p_start:p_start + (end - start)]
        pos += interval_n
    return sig


def make_phase(n_samples, phase: int) -> np.ndarray:
    """
    Generate (n_samples, n_channels) EEG for a given fatigue phase.
    phase: 0=Alert, 1=EarlyFatigue, 2=SevereFatigue
    """
    data = np.zeros((len(CHANNELS), n_samples))

    if phase == 0:
        # Alert: beta (13-30 Hz) dominant, low alpha, low theta
        for i, ch in enumerate(CHANNELS):
            beta   = band_signal(n_samples, [18, 22, 25], [8, 6, 5], noise_std=2.0)
            alpha  = band_signal(n_samples, [10, 11],     [3, 2],    noise_std=0.5)
            theta  = band_signal(n_samples, [5, 6],       [1, 1],    noise_std=0.3)
            data[i] = beta + alpha + theta

        # frontal: rare, low-amplitude blinks
        for fi in FRONTAL_IDX:
            data[fi] = add_blinks(data[fi], SFREQ,
                                  rate_per_min=10, amplitude_uv=60)

    elif phase == 1:
        # Early fatigue: alpha rises, beta fades, blinks increase
        for i, ch in enumerate(CHANNELS):
            beta   = band_signal(n_samples, [18, 22],     [4, 3],    noise_std=2.5)
            alpha  = band_signal(n_samples, [9, 10, 11],  [8, 7, 6], noise_std=1.0)
            theta  = band_signal(n_samples, [5, 6, 7],    [3, 3, 2], noise_std=0.5)
            data[i] = beta + alpha + theta

        for fi in FRONTAL_IDX:
            data[fi] = add_blinks(data[fi], SFREQ,
                                  rate_per_min=20, amplitude_uv=80)

    else:
        # Severe fatigue: theta dominant on frontal, slow waves everywhere
        for i, ch in enumerate(CHANNELS):
            delta  = band_signal(n_samples, [1, 2],       [5, 4],    noise_std=3.0)
            theta  = band_signal(n_samples, [4, 5, 6],    [10, 9, 8],noise_std=2.0)
            alpha  = band_signal(n_samples, [8, 9],       [5, 4],    noise_std=1.0)
            beta   = band_signal(n_samples, [15, 18],     [1, 1],    noise_std=2.5)
            data[i] = delta + theta + alpha + beta

        # Frontal: heavy, slow blinks (large amplitude, long duration)
        for fi in FRONTAL_IDX:
            data[fi] = add_blinks(data[fi], SFREQ,
                                  rate_per_min=30, amplitude_uv=110,
                                  duration_s=0.25)

    return data.T  # → (n_samples, n_channels)


# ── build full session ─────────────────────────────────────────────
print("Generating synthetic EEG session …")
phase_n = PHASE_LEN * SFREQ
parts = [make_phase(phase_n, p) for p in range(3)]
full_signal = np.vstack(parts)              # (N_SAMPLES, n_channels)

# ── label epochs ──────────────────────────────────────────────────
step   = int((EPOCH_S - OVERLAP_S) * SFREQ)
win    = int(EPOCH_S * SFREQ)
starts = list(range(0, N_SAMPLES - win + 1, step))
n_epochs = len(starts)

labels = []
phase_boundaries = [phase_n, 2 * phase_n]
for s in starts:
    mid = s + win // 2
    if mid < phase_boundaries[0]:
        labels.append(0)
    elif mid < phase_boundaries[1]:
        labels.append(1)
    else:
        labels.append(2)

labels = np.array(labels, dtype=np.int64)
label_counts = {0: int((labels==0).sum()), 1: int((labels==1).sum()),
                2: int((labels==2).sum())}
print(f"  Epochs per class: {label_counts}")

# ── save ──────────────────────────────────────────────────────────
out_raw    = Path("data/raw")
out_labels = Path("data/labels")
out_raw.mkdir(parents=True, exist_ok=True)
out_labels.mkdir(parents=True, exist_ok=True)

# CSV: index=time_seconds, columns=channel names
t_index = np.arange(N_SAMPLES) / SFREQ
df = pd.DataFrame(full_signal, columns=CHANNELS, index=t_index)
df.index.name = "time_s"
csv_path = out_raw / "synthetic_session.csv"
df.to_csv(csv_path)
print(f"  Raw CSV  → {csv_path}  ({full_signal.shape})")

# Labels
lbl_path = out_labels / "synthetic_labels.npy"
np.save(lbl_path, labels)
print(f"  Labels   → {lbl_path}  ({labels.shape})")

# Metadata
meta = {
    "sfreq":          SFREQ,
    "duration_s":     DURATION_S,
    "channels":       CHANNELS,
    "frontal_ch":     ["Fp1", "Fp2"],
    "n_samples":      N_SAMPLES,
    "n_epochs":       n_epochs,
    "epoch_length_s": EPOCH_S,
    "epoch_overlap_s": OVERLAP_S,
    "label_map":      {"0": "Alert", "1": "EarlyFatigue", "2": "SevereFatigue"},
    "label_counts":   label_counts,
    "note": "Synthetic data — 30 min session, 3 fatigue phases, 10 EEG channels"
}
meta_path = out_labels / "synthetic_meta.json"
with open(meta_path, "w") as f:
    json.dump(meta, f, indent=2)
print(f"  Metadata → {meta_path}")
print("\nDone. Drop these files into your monorepo's data/ directory.")
print("Then run the pipeline as described in the README.")
