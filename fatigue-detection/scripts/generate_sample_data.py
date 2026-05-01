"""
Generates synthetic EEG-like data for testing the fatigue pipeline.

Simulates 3 fatigue stages with realistic signal differences:
  Alert       -> higher entropy, lower blink rate
  EarlyFatigue -> medium entropy, moderate blink rate
  SevereFatigue -> lower entropy, high blink rate + large blink amplitude
"""

import numpy as np
from pathlib import Path

SFREQ      = 256       # Hz
EPOCH_S    = 2         # seconds per epoch
N_EPOCHS   = 120       # 40 per class
N_CH       = 10        # matches config channels_all
FRONTAL_IX = [0, 1]    # Fp1, Fp2
CH_NAMES   = ["Fp1","Fp2","F3","F4","C3","C4","P3","P4","O1","O2"]
SAMPLES    = SFREQ * EPOCH_S  # 512 samples per epoch

rng = np.random.default_rng(42)

def sine_mix(freqs, amps, n, sfreq):
    t = np.linspace(0, n / sfreq, n)
    return sum(a * np.sin(2 * np.pi * f * t) for f, a in zip(freqs, amps))

def make_epoch(stage: int) -> np.ndarray:
    """Returns (n_ch, n_times) in μV."""
    epoch = np.zeros((N_CH, SAMPLES))

    if stage == 0:   # Alert — alpha ~10 Hz dominant, moderate complexity
        base_freqs = [8, 10, 12, 20, 30]
        base_amps  = [3,  6,  3,  2,  1]
        noise_std  = 4.0
        blink_prob = 0.08
        blink_amp  = rng.uniform(55, 75)
    elif stage == 1: # Early fatigue — theta increase, alpha slows
        base_freqs = [4, 6, 8, 10, 15]
        base_amps  = [5, 4, 5,  3,  1]
        noise_std  = 5.5
        blink_prob = 0.25
        blink_amp  = rng.uniform(65, 90)
    else:            # Severe fatigue — delta/theta dominant, low complexity
        base_freqs = [1, 2, 4, 6, 8]
        base_amps  = [6, 5, 6, 3, 1]
        noise_std  = 6.5
        blink_prob = 0.55
        blink_amp  = rng.uniform(80, 120)

    for ch in range(N_CH):
        phase_jitter = rng.uniform(-np.pi, np.pi, len(base_freqs))
        signal = sum(
            a * np.sin(2 * np.pi * f * np.linspace(0, EPOCH_S, SAMPLES) + p)
            for f, a, p in zip(base_freqs, base_amps, phase_jitter)
        )
        signal += rng.normal(0, noise_std, SAMPLES)
        epoch[ch] = signal

    # inject blink artifact into frontal channels (Fp1, Fp2)
    if rng.random() < blink_prob:
        peak_pos = rng.integers(50, SAMPLES - 50)
        blink_shape = blink_amp * np.exp(
            -0.5 * ((np.arange(SAMPLES) - peak_pos) / (0.04 * SFREQ)) ** 2
        )
        for fi in FRONTAL_IX:
            epoch[fi] += blink_shape

    return epoch.astype(np.float32)

# ── build dataset ──────────────────────────────────────────────────
epochs_per_class = N_EPOCHS // 3
all_epochs = []
all_labels = []

for stage in range(3):
    for _ in range(epochs_per_class):
        all_epochs.append(make_epoch(stage))
        all_labels.append(stage)

# shuffle
idx = rng.permutation(len(all_epochs))
all_epochs = np.array(all_epochs)[idx]
all_labels = np.array(all_labels, dtype=np.int64)[idx]

# ── save ───────────────────────────────────────────────────────────
Path("fatigue-detection/data/processed").mkdir(parents=True, exist_ok=True)
Path("fatigue-detection/data/labels").mkdir(parents=True, exist_ok=True)

np.save("fatigue-detection/data/processed/sample_epochs.npy",  all_epochs)
np.save("fatigue-detection/data/labels/sample_labels.npy",     all_labels)

print(f"epochs shape : {all_epochs.shape}")   # (120, 10, 512)
print(f"labels shape : {all_labels.shape}")   # (120,)
print(f"label counts : { {i: int((all_labels==i).sum()) for i in range(3)} }")
print()
print("Files saved:")
print("  fatigue-detection/data/processed/sample_epochs.npy")
print("  fatigue-detection/data/labels/sample_labels.npy")
