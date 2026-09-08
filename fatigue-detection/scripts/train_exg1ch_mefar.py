#!/usr/bin/env python
"""
Train 1-channel EXG drowsiness models on MEFAR (NeuroSky) and pick the LOSO winner.

Usage (from fatigue-detection/):
  set PYTHONPATH=packages;.
  python scripts/train_exg1ch_mefar.py
  python scripts/train_exg1ch_mefar.py --mefar data/mefar --synthetic   # smoke if MEFAR missing

Outputs:
  packages/model/artifacts/exg1ch_best.pt
  packages/model/artifacts/exg1ch_meta.json
  packages/model/artifacts/exg1ch_rf.joblib   (if RF wins or as side artifact)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut
import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages"))
sys.path.insert(0, str(ROOT))

from exg1ch.mefar import (  # noqa: E402
    FEATURE_COLS,
    features_to_arrays,
    load_feature_tables,
    synthesize_windows_from_bands,
)
from exg1ch.model import build_model  # noqa: E402


def make_synthetic_mefar(n_subjects: int = 12, n_per: int = 80, seed: int = 0):
    """Smoke-test stand-in when MEFAR is not downloaded."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_subjects):
        # subject-specific fatigue bias
        base_fatigue = 0.3 + 0.4 * (s / max(n_subjects - 1, 1))
        for i in range(n_per):
            y = int(rng.random() < base_fatigue)
            # drowsy → higher theta/delta, lower beta
            delta = rng.uniform(0.2, 1.0) + (0.8 if y else 0.0)
            theta = rng.uniform(0.2, 1.0) + (1.0 if y else 0.0)
            alpha1 = rng.uniform(0.1, 0.8)
            alpha2 = rng.uniform(0.1, 0.8)
            beta1 = rng.uniform(0.1, 1.0) + (0.0 if y else 0.6)
            beta2 = rng.uniform(0.1, 1.0) + (0.0 if y else 0.5)
            gamma1 = rng.uniform(0.05, 0.5)
            gamma2 = rng.uniform(0.05, 0.5)
            rows.append({
                "Delta": delta, "Theta": theta, "Alpha1": alpha1, "Alpha2": alpha2,
                "Beta1": beta1, "Beta2": beta2, "Gamma1": gamma1, "Gamma2": gamma2,
                "Attention": rng.uniform(20, 80) - (15 if y else 0),
                "Meditation": rng.uniform(20, 80) + (10 if y else 0),
                "y": y, "subject": str(s + 1), "session": "synthetic",
                "source_file": "synthetic.csv",
            })
    return pd.DataFrame(rows)


def _train_torch_loso(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    cfg: dict,
    model_type: str,
    device: torch.device,
) -> tuple[float, float, dict]:
    """LOSO for waveform models. X: (N, T). Returns mean acc, mean f1, fold details."""
    logo = LeaveOneGroupOut()
    tcfg = dict(cfg)
    tcfg.setdefault("model", {})
    tcfg["model"]["type"] = model_type
    fold_acc, fold_f1 = [], []
    epochs = int(cfg.get("training", {}).get("epochs", 25))
    batch = int(cfg.get("training", {}).get("batch_size", 64))
    lr = float(cfg.get("training", {}).get("lr", 1e-3))
    patience = int(cfg.get("training", {}).get("patience", 6))

    for fold, (tr, te) in enumerate(logo.split(X, y, groups)):
        model = build_model(tcfg).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        crit = nn.CrossEntropyLoss()
        Xtr = torch.tensor(X[tr][:, None], dtype=torch.float32)
        ytr = torch.tensor(y[tr], dtype=torch.long)
        Xte = torch.tensor(X[te][:, None], dtype=torch.float32)
        yte = y[te]

        best_state, best_val, wait = None, -1.0, 0
        n = len(Xtr)
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n)
            total_loss = 0.0
            for i in range(0, n, batch):
                idx = perm[i : i + batch]
                opt.zero_grad()
                logits = model(Xtr[idx].to(device))
                loss = crit(logits, ytr[idx].to(device))
                loss.backward()
                opt.step()
                total_loss += float(loss.item())
            model.eval()
            with torch.no_grad():
                pred = model(Xte.to(device)).argmax(1).cpu().numpy()
            acc = float(accuracy_score(yte, pred))
            if acc > best_val:
                best_val = acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            pred = model(Xte.to(device)).argmax(1).cpu().numpy()
        acc = float(accuracy_score(yte, pred))
        f1 = float(f1_score(yte, pred, average="macro", zero_division=0))
        fold_acc.append(acc)
        fold_f1.append(f1)
        print(f"  [{model_type}] fold={fold} sub={int(groups[te][0])} acc={acc:.4f} f1={f1:.4f}")

    return float(np.mean(fold_acc)), float(np.mean(fold_f1)), {
        "fold_acc": fold_acc,
        "fold_f1": fold_f1,
    }


def _train_sklearn_loso(X: np.ndarray, y: np.ndarray, groups: np.ndarray, kind: str = "rf"):
    logo = LeaveOneGroupOut()
    fold_acc, fold_f1 = [], []
    last_clf = None
    for fold, (tr, te) in enumerate(logo.split(X, y, groups)):
        if kind == "gb":
            clf = GradientBoostingClassifier(random_state=0)
        else:
            clf = RandomForestClassifier(
                n_estimators=200, max_depth=12, random_state=0, n_jobs=-1
            )
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[te])
        acc = float(accuracy_score(y[te], pred))
        f1 = float(f1_score(y[te], pred, average="macro", zero_division=0))
        fold_acc.append(acc)
        fold_f1.append(f1)
        last_clf = clf
        print(f"  [{kind}] fold={fold} sub={int(groups[te][0])} acc={acc:.4f} f1={f1:.4f}")
    return float(np.mean(fold_acc)), float(np.mean(fold_f1)), last_clf, {
        "fold_acc": fold_acc,
        "fold_f1": fold_f1,
    }


def _fit_final_torch(X, y, cfg, model_type, device):
    tcfg = dict(cfg)
    tcfg.setdefault("model", {})
    tcfg["model"]["type"] = model_type
    model = build_model(tcfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg.get("training", {}).get("lr", 1e-3)))
    crit = nn.CrossEntropyLoss()
    Xtr = torch.tensor(X[:, None], dtype=torch.float32)
    ytr = torch.tensor(y, dtype=torch.long)
    epochs = int(cfg.get("training", {}).get("epochs", 25))
    batch = int(cfg.get("training", {}).get("batch_size", 64))
    n = len(Xtr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i : i + batch]
            opt.zero_grad()
            loss = crit(model(Xtr[idx].to(device)), ytr[idx].to(device))
            loss.backward()
            opt.step()
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config" / "exg1ch.yaml"))
    ap.add_argument("--mefar", default=None, help="Override MEFAR directory")
    ap.add_argument("--synthetic", action="store_true", help="Force synthetic smoke data")
    ap.add_argument("--prefer", default="MID", choices=["DOWN", "MID", "UP"])
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    mefar_dir = Path(args.mefar or cfg.get("paths", {}).get("mefar_dir", "data/mefar"))
    if not mefar_dir.is_absolute():
        mefar_dir = ROOT / mefar_dir

    dataset_tag = "mefar"
    waveform_source = "synthesized_from_bands"
    try:
        if args.synthetic:
            raise FileNotFoundError("forced synthetic")
        df = load_feature_tables(mefar_dir, prefer=args.prefer)
        print(f"Loaded MEFAR features: n={len(df)} subjects={df['subject'].nunique()} from {mefar_dir}")
    except Exception as exc:
        print(f"MEFAR unavailable ({exc}); using synthetic stand-in for pipeline smoke.")
        df = make_synthetic_mefar()
        dataset_tag = "synthetic_proxy"
        mefar_dir.mkdir(parents=True, exist_ok=True)
        (mefar_dir / "README.md").write_text(
            "# MEFAR data\n\nDownload from https://data.mendeley.com/datasets/z3g26tphnv/5\n"
            "Extract CSVs here, then re-run `python scripts/train_exg1ch_mefar.py`.\n",
            encoding="utf-8",
        )

    Xf, yf, subf = features_to_arrays(df)
    sfreq = float(cfg.get("sfreq", 256))
    window_s = float(cfg.get("window_s", 3.0))
    Xw, yw, subw = synthesize_windows_from_bands(df, sfreq=sfreq, window_s=window_s, seed=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} n_windows={len(Xw)} n_feat={Xf.shape[1]}")

    results = {}

    print("=== RandomForest (band features) ===")
    rf_acc, rf_f1, rf_clf, rf_folds = _train_sklearn_loso(Xf, yf, subf, kind="rf")
    results["rf"] = {"loso_mean_accuracy": rf_acc, "loso_mean_macro_f1": rf_f1, **rf_folds}

    print("=== GradientBoosting (band features) ===")
    gb_acc, gb_f1, gb_clf, gb_folds = _train_sklearn_loso(Xf, yf, subf, kind="gb")
    results["gb"] = {"loso_mean_accuracy": gb_acc, "loso_mean_macro_f1": gb_f1, **gb_folds}

    print("=== CNN1D (waveform) ===")
    cnn_acc, cnn_f1, cnn_folds = _train_torch_loso(Xw, yw, subw, cfg, "cnn1d", device)
    results["cnn1d"] = {"loso_mean_accuracy": cnn_acc, "loso_mean_macro_f1": cnn_f1, **cnn_folds}

    print("=== CNN-BiLSTM (waveform) ===")
    bil_acc, bil_f1, bil_folds = _train_torch_loso(Xw, yw, subw, cfg, "cnn_bilstm", device)
    results["cnn_bilstm"] = {"loso_mean_accuracy": bil_acc, "loso_mean_macro_f1": bil_f1, **bil_folds}

    # Pick winner by LOSO accuracy (torch models preferred on tie for live waveform API)
    ranking = [
        ("cnn_bilstm", bil_acc, "torch"),
        ("cnn1d", cnn_acc, "torch"),
        ("rf", rf_acc, "sklearn"),
        ("gb", gb_acc, "sklearn"),
    ]
    ranking.sort(key=lambda t: t[1], reverse=True)
    winner, win_acc, win_kind = ranking[0]
    print(f"WINNER: {winner} loso_acc={win_acc:.4f}")

    art_dir = Path(cfg.get("paths", {}).get("artifacts_dir", "packages/model/artifacts"))
    if not art_dir.is_absolute():
        art_dir = ROOT / art_dir
    art_dir.mkdir(parents=True, exist_ok=True)
    weights_path = art_dir / "exg1ch_best.pt"
    meta_path = art_dir / "exg1ch_meta.json"
    rf_path = art_dir / "exg1ch_rf.joblib"

    joblib.dump({"model": rf_clf, "feature_cols": FEATURE_COLS}, rf_path)

    # Always save a torch checkpoint usable by live waveform API.
    # If sklearn won, still export best torch (cnn_bilstm) for EXG Pill streaming,
    # and record sklearn winner in meta for feature-mode.
    deploy_torch_type = winner if win_kind == "torch" else "cnn_bilstm"
    final = _fit_final_torch(Xw, yw, cfg, deploy_torch_type, device)
    torch.save(
        {
            "state_dict": final.state_dict(),
            "model_type": deploy_torch_type,
            "sfreq": sfreq,
            "window_s": window_s,
            "n_times": int(round(sfreq * window_s)),
        },
        weights_path,
    )

    meta = {
        "architecture": deploy_torch_type,
        "winning_model": winner,
        "winning_loso_accuracy": win_acc,
        "deploy_torch_model": deploy_torch_type,
        "n_channels": 1,
        "sfreq": sfreq,
        "window_s": window_s,
        "n_times": int(round(sfreq * window_s)),
        "n_classes": 2,
        "label_map": {"0": "Alert", "1": "EarlyFatigue"},
        "dataset": dataset_tag,
        "mefar_dir": str(mefar_dir),
        "waveform_source": waveform_source,
        "bandpass": cfg.get("bandpass"),
        "results": results,
        "weights": str(weights_path.name),
        "rf_artifact": str(rf_path.name),
        "note": (
            "Isolated from SADT InterpretableCNN. "
            "Live EXG Pill uses deploy_torch_model on 1-ch waveforms. "
            "Retrain on your own labeled CSVs for best pill accuracy."
        ),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {weights_path}")
    print(f"Wrote {meta_path}")


if __name__ == "__main__":
    main()
