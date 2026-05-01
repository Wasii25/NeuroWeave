"""
scripts/train_model.py
Usage: python scripts/train_model.py --features data/features/session1_features.npy \
                                      --labels   data/labels/session1_labels.npy
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "packages"))
import argparse, yaml
import numpy as np

from feature_extractor import build_sequences, apply_scaler, load_scaler
from model import train

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--labels",   required=True)
    args = ap.parse_args()

    with open("config/config.yaml") as f:
        cfg = yaml.safe_load(f)

    features = np.load(args.features)
    labels   = np.load(args.labels)

    scaler = load_scaler("packages/model/artifacts/scaler.pkl")
    features = apply_scaler(features, scaler)

    seq_len = cfg["model"]["seq_len"]
    X = build_sequences(features, seq_len=seq_len)
    y = labels[seq_len - 1:]   # align labels to last epoch in each sequence

    train(X, y, {**cfg["training"], **cfg["model"]})

if __name__ == "__main__":
    main()
