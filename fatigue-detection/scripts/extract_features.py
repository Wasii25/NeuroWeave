"""
scripts/extract_features.py
Usage: python scripts/extract_features.py --input data/processed/session1_epochs.npy
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "packages"))
import argparse, yaml, pickle
from pathlib import Path
import numpy as np
from feature_extractor import (compute_entropy_features, compute_blink_features,
                                fit_scaler)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out-dir", default="data/features")
    ap.add_argument("--fit-scaler", action="store_true",
                    help="Fit and save a new scaler (training only)")
    args = ap.parse_args()

    with open("config/config.yaml") as f:
        cfg = yaml.safe_load(f)

    eeg_cfg  = cfg["eeg"]
    ent_cfg  = cfg["entropy"]
    blink_cfg = cfg["blink"]

    all_epochs = np.load(args.input)  # (n_epochs, n_ch, n_times)
    ch_names = eeg_cfg["channels_all"]
    frontal_idx = [i for i, c in enumerate(ch_names) if c in eeg_cfg["frontal_ch"]]
    non_frontal = [i for i in range(len(ch_names)) if i not in frontal_idx]

    features = []
    for epoch in all_epochs:
        ent = compute_entropy_features(epoch[non_frontal], ent_cfg["mse_scales"])
        blink = compute_blink_features(
            epoch[frontal_idx], sfreq=eeg_cfg["sfreq"],
            peak_height_uv=blink_cfg["peak_height_uv"],
            peak_distance_s=blink_cfg["peak_distance_s"],
            blink_window_s=blink_cfg["blink_window_s"],
        )
        features.append(np.concatenate([ent, blink]))

    features = np.array(features, dtype=np.float32)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)
    stem = Path(args.input).stem.replace("_epochs", "")
    np.save(out_dir / f"{stem}_features.npy", features)
    print(f"Features shape: {features.shape} → {out_dir}/{stem}_features.npy")

    if args.fit_scaler:
        scaler_path = "packages/model/artifacts/scaler.pkl"
        Path(scaler_path).parent.mkdir(exist_ok=True)
        fit_scaler(features, save_path=scaler_path)
        print(f"Scaler saved → {scaler_path}")

if __name__ == "__main__":
    main()
