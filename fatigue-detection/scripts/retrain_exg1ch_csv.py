#!/usr/bin/env python
"""
Fine-tune / retrain the 1-ch EXG model on your own labeled BioAmp CSV recordings.

CSV format (header required):
  sample,label
  12.3,0
  ...
or wide windows:
  y,s0,s1,...,sN

label: 0=alert, 1=drowsy

Usage:
  python scripts/retrain_exg1ch_csv.py --csv path/to/recording.csv --sfreq 256
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages"))

from exg1ch.model import build_model  # noqa: E402
from exg1ch.preprocess import prep_window  # noqa: E402


def load_csv_windows(path: Path, sfreq: float, window_s: float, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    n_times = int(round(sfreq * window_s))
    bp = tuple(cfg.get("bandpass", [0.5, 29.5]))

    if "label" in cols or "y" in cols:
        ycol = cols.get("label") or cols.get("y")
        # long format: consecutive samples with label changing per window, or one label column + sample
        if "sample" in cols or "value" in cols or "eeg" in cols:
            scol = cols.get("sample") or cols.get("value") or cols.get("eeg")
            samples = df[scol].to_numpy(dtype=np.float32)
            labels = df[ycol].to_numpy(dtype=np.int64)
            # split into non-overlapping windows where label is constant
            xs, ys = [], []
            i = 0
            while i + n_times <= len(samples):
                lab = int(np.round(np.median(labels[i : i + n_times])))
                w = prep_window(samples[i : i + n_times], sfreq, sfreq_out=sfreq, n_times=n_times, bandpass_hz=bp)
                xs.append(w)
                ys.append(lab)
                i += n_times
            if not xs:
                raise ValueError("CSV too short for one window")
            return np.stack(xs), np.asarray(ys, dtype=np.int64)

    # wide: y + s0..sN
    ycol = cols.get("y") or cols.get("label")
    if ycol is None:
        raise ValueError("Need label/y column")
    feat_cols = [c for c in df.columns if c != df[ycol].name and pd.api.types.is_numeric_dtype(df[c])]
    X = df[feat_cols].to_numpy(dtype=np.float32)
    y = df[ycol].to_numpy(dtype=np.int64)
    xs = []
    for row in X:
        xs.append(prep_window(row, sfreq, sfreq_out=sfreq, n_times=n_times, bandpass_hz=bp))
    return np.stack(xs), y.clip(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config" / "exg1ch.yaml"))
    ap.add_argument("--csv", required=True)
    ap.add_argument("--sfreq", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=None, help="Override weights path")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    sfreq = float(args.sfreq or cfg.get("sfreq", 256))
    window_s = float(cfg.get("window_s", 3.0))
    X, y = load_csv_windows(Path(args.csv), sfreq, window_s, cfg)
    print(f"Loaded {len(X)} windows from {args.csv}  class_balance={np.bincount(y, minlength=2).tolist()}")

    # start from existing weights if present
    art = Path(cfg.get("paths", {}).get("artifacts_dir", ROOT / "packages/model/artifacts"))
    if not art.is_absolute():
        art = ROOT / art
    base = art / "exg1ch_best.pt"
    meta_path = art / "exg1ch_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    mtype = meta.get("deploy_torch_model") or meta.get("architecture") or "cnn_bilstm"
    cfg.setdefault("model", {})["type"] = mtype

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    if base.is_file():
        state = torch.load(base, map_location="cpu")
        sd = state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state
        model.load_state_dict(sd, strict=False)
        print(f"Warm-started from {base}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    crit = nn.CrossEntropyLoss()
    Xtr = torch.tensor(X[:, None], dtype=torch.float32)
    ytr = torch.tensor(y, dtype=torch.long)
    n = len(Xtr)
    batch = 32
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, batch):
            idx = perm[i : i + batch]
            opt.zero_grad()
            loss = crit(model(Xtr[idx].to(device)), ytr[idx].to(device))
            loss.backward()
            opt.step()
            total += float(loss.item())
        model.eval()
        with torch.no_grad():
            pred = model(Xtr.to(device)).argmax(1).cpu().numpy()
        acc = float((pred == y).mean())
        print(f"epoch {ep+1}/{args.epochs} loss={total:.4f} train_acc={acc:.4f}")

    out = Path(args.out) if args.out else base
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_type": mtype,
            "sfreq": sfreq,
            "window_s": window_s,
            "n_times": int(round(sfreq * window_s)),
            "finetuned_from_csv": str(Path(args.csv).resolve()),
        },
        out,
    )
    meta.update({
        "deploy_torch_model": mtype,
        "architecture": mtype,
        "finetuned_csv": str(Path(args.csv).resolve()),
        "dataset": "exg_pill_user_csv",
        "note": "Fine-tuned on user EXG Pill CSV; still separate from SADT InterpretableCNN.",
    })
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {out} and updated {meta_path}")


if __name__ == "__main__":
    main()
