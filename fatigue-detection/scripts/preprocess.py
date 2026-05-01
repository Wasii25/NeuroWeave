"""
scripts/preprocess.py
Usage: python scripts/preprocess.py --input data/raw/session1.edf
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "packages"))
import argparse, yaml, pickle
from pathlib import Path
import numpy as np

from eeg_preprocessor import load_raw, bandpass, split_epochs, reject_artifacts

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out-dir", default="data/processed")
    args = ap.parse_args()

    with open("config/config.yaml") as f:
        cfg = yaml.safe_load(f)["eeg"]

    raw  = load_raw(args.input, sfreq=cfg["sfreq"])
    raw  = bandpass(raw, *cfg["bandpass"])
    raw.pick_channels([ch for ch in cfg["channels_all"] if ch in raw.ch_names])
    epochs = split_epochs(raw, cfg["epoch_length_s"], cfg["epoch_overlap_s"])
    epochs = reject_artifacts(epochs)

    out = Path(args.out_dir) / (Path(args.input).stem + "_epochs.npy")
    out.parent.mkdir(exist_ok=True)
    np.save(out, epochs.get_data(units="uV"))  # (n_epochs, n_ch, n_times)
    print(f"Saved {len(epochs)} epochs → {out}")

if __name__ == "__main__":
    main()
