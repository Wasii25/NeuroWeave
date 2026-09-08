#!/usr/bin/env python3
"""
Fast evaluation of archive/*.cnt (Normal vs Fatigue) + data-quality report.

Methods (all measured, no fabricated numbers):
  - Band-power features + LogReg / SVM / RF  (fast stand-in for entropy+blink)
  - Cui Oz CompactCNN (paper protocol)
  - EEGNet 30-ch

Also flags broken CNT duration headers and recovers them via fixed header size.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import butter, filtfilt, resample_poly, welch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "packages"))

from model.compact_cnn import CuiCompactCNN  # noqa: E402
from model.eegnet import EEGNet  # noqa: E402
from model.sadt_data import CH30  # noqa: E402

warnings.filterwarnings("ignore")

HDR_BYTES = 250245
SFREQ_SRC = 1000.0
SFREQ_DST = 128.0
WIN_S = 3.0
N_TIMES = int(SFREQ_DST * WIN_S)
SEED = 42
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}

_CH_ALIAS = {
    "FP1": "Fp1", "FP2": "Fp2", "FZ": "Fz", "FCZ": "FCz",
    "CZ": "Cz", "CPZ": "CPz", "PZ": "Pz", "OZ": "Oz",
}


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_ch_name(name: str) -> str:
    u = name.strip().upper()
    return _CH_ALIAS.get(u, name if name in CH30 else (u[0] + u[1:] if len(u) > 1 else u))


def find_cnt(archive: Path, subject: int, kind: str) -> Path:
    name = "Normal state.cnt" if kind == "normal" else "Fatigue state.cnt"
    hits = list((archive / str(subject)).rglob(name))
    if not hits:
        raise FileNotFoundError(f"missing {subject}/{name}")
    return hits[0]


def load_cnt(path: Path) -> tuple[np.ndarray, list[str], float, dict]:
    """Return data (C,T), ch_names, sfreq, quality meta."""
    import mne

    raw = mne.io.read_raw_cnt(str(path), preload=False, data_format="int16", verbose="ERROR")
    ch_names = list(raw.ch_names)
    n_ch = len(ch_names)
    sfreq = float(raw.info["sfreq"])
    size = path.stat().st_size
    meta = {
        "path": str(path),
        "header_n_times": int(raw.n_times),
        "file_size": int(size),
        "broken_duration": False,
        "recovered_n_times": None,
        "duration_s": None,
        "flat_channels": [],
        "nan_fraction": 0.0,
        "std": None,
    }
    max_ok = int(sfreq * 2000)
    if raw.n_times <= max_ok:
        raw.load_data()
        data = raw.get_data().astype(np.float32)
        meta["duration_s"] = float(raw.n_times / sfreq)
    else:
        meta["broken_duration"] = True
        n_times = (size - HDR_BYTES) // (n_ch * 2)
        meta["recovered_n_times"] = int(n_times)
        meta["duration_s"] = float(n_times / sfreq)
        cals = np.array([ch["cal"] * ch["range"] for ch in raw.info["chs"]], dtype=np.float64)
        with open(path, "rb") as f:
            f.seek(HDR_BYTES)
            flat = np.fromfile(f, dtype="<i2", count=n_times * n_ch)
        data = (flat.reshape(n_times, n_ch).T.astype(np.float64) * cals[:, None]).astype(np.float32)

    meta["nan_fraction"] = float(np.isnan(data).mean())
    ch_std = np.nanstd(data, axis=1)
    meta["std"] = float(np.nanmean(ch_std))
    meta["flat_channels"] = [ch_names[i] for i, s in enumerate(ch_std) if not np.isfinite(s) or s < 1e-12]
    return data, ch_names, sfreq, meta


def pick_ch30(data: np.ndarray, ch_names: list[str]) -> np.ndarray:
    idx = {}
    for i, n in enumerate(ch_names):
        idx[normalize_ch_name(n)] = i
        idx[n] = i
        idx[n.upper()] = i
    out = np.zeros((len(CH30), data.shape[1]), dtype=np.float32)
    missing = []
    for j, ch in enumerate(CH30):
        if ch in idx:
            out[j] = data[idx[ch]]
        elif ch.upper() in idx:
            out[j] = data[idx[ch.upper()]]
        else:
            missing.append(ch)
    return out, missing


def pick_oz(data: np.ndarray, ch_names: list[str]) -> np.ndarray:
    for i, n in enumerate(ch_names):
        if normalize_ch_name(n) == "Oz" or n.upper() == "OZ":
            return data[i]
    raise ValueError("Oz missing")


def bandpass(x: np.ndarray, sfreq: float, lo=0.5, hi=40.0) -> np.ndarray:
    nyq = sfreq / 2.0
    b, a = butter(4, [lo / nyq, min(hi / nyq, 0.99)], btype="band")
    if x.ndim == 1:
        return filtfilt(b, a, x).astype(np.float32)
    return np.stack([filtfilt(b, a, ch) for ch in x], axis=0).astype(np.float32)


def resample_to(data: np.ndarray, sfreq_src: float, sfreq_dst: float = SFREQ_DST) -> np.ndarray:
    if abs(sfreq_src - sfreq_dst) < 1e-6:
        return data.astype(np.float32)
    up, down = int(sfreq_dst), int(sfreq_src)
    g = np.gcd(up, down)
    up //= g
    down //= g
    if data.ndim == 1:
        return resample_poly(data, up, down).astype(np.float32)
    return np.stack([resample_poly(ch, up, down) for ch in data], axis=0).astype(np.float32)


def zscore_epoch(epoch: np.ndarray, eps=1e-8) -> np.ndarray:
    if epoch.ndim == 1:
        return ((epoch - epoch.mean()) / (epoch.std() + eps)).astype(np.float32)
    m = epoch.mean(axis=1, keepdims=True)
    s = epoch.std(axis=1, keepdims=True) + eps
    return ((epoch - m) / s).astype(np.float32)


def window_1d(x: np.ndarray, n_times: int, max_windows: int, rng: np.random.Generator) -> np.ndarray:
    starts = np.arange(0, len(x) - n_times + 1, n_times)
    if len(starts) > max_windows:
        starts = np.sort(rng.choice(starts, size=max_windows, replace=False))
    return np.stack([x[s:s + n_times] for s in starts], axis=0)


def window_2d(x: np.ndarray, n_times: int, max_windows: int, rng: np.random.Generator) -> np.ndarray:
    starts = np.arange(0, x.shape[1] - n_times + 1, n_times)
    if len(starts) > max_windows:
        starts = np.sort(rng.choice(starts, size=max_windows, replace=False))
    return np.stack([x[:, s:s + n_times] for s in starts], axis=0)


def bandpower_feats(epoch: np.ndarray, sfreq: float = SFREQ_DST) -> np.ndarray:
    """epoch (C,T) -> mean log-bandpower over channels for 4 bands + theta/alpha ratio."""
    feats = []
    for lo, hi in BANDS.values():
        vals = []
        for ch in epoch:
            f, pxx = welch(ch, fs=sfreq, nperseg=min(128, len(ch)))
            mask = (f >= lo) & (f < hi)
            vals.append(np.log10(np.maximum(pxx[mask].mean(), 1e-20)))
        feats.append(float(np.mean(vals)))
    # theta/alpha
    feats.append(feats[1] - feats[2])
    return np.asarray(feats, dtype=np.float32)


def build_dataset(archive: Path, max_windows: int):
    rng = np.random.default_rng(SEED)
    X30, Xoz, y, sub = [], [], [], []
    F, Fy, Fsub = [], [], []
    quality = []
    subjects = sorted(int(p.name) for p in archive.iterdir() if p.is_dir() and p.name.isdigit())
    print(f"Subjects: {subjects}")

    for sid in subjects:
        for kind, label in (("normal", 0), ("fatigue", 1)):
            path = find_cnt(archive, sid, kind)
            print(f"Loading {path.relative_to(archive)} ...", flush=True)
            data, ch_names, sfreq, meta = load_cnt(path)
            meta["subject"] = sid
            meta["label"] = kind
            quality.append(meta)
            if meta["nan_fraction"] > 0.01 or meta["std"] is None or meta["std"] < 1e-10:
                print(f"  WARNING bad signal: nan={meta['nan_fraction']} std={meta['std']}")
                continue
            data = bandpass(data, sfreq)
            data_rs = resample_to(data, sfreq, SFREQ_DST)
            d30, missing = pick_ch30(data_rs, ch_names)
            if missing:
                meta["missing_ch30"] = missing
                print(f"  missing CH30 mapped as zero: {missing}")
            oz = pick_oz(data_rs, ch_names)
            wins30 = window_2d(d30, N_TIMES, max_windows, rng)
            winsoz = window_1d(oz, N_TIMES, max_windows, rng)
            n = min(len(wins30), len(winsoz))
            for i in range(n):
                X30.append(zscore_epoch(wins30[i]))
                Xoz.append(winsoz[i].astype(np.float32))
                y.append(label)
                sub.append(sid)
                F.append(bandpower_feats(wins30[i]))
                Fy.append(label)
                Fsub.append(sid)
            print(f"  windows={n} dur={meta['duration_s']:.1f}s broken={meta['broken_duration']} std={meta['std']:.3e}")

    return {
        "X30": np.stack(X30),
        "Xoz": np.stack(Xoz),
        "y": np.asarray(y, np.int64),
        "sub": np.asarray(sub, np.int64),
        "F": np.stack(F),
        "Fy": np.asarray(Fy, np.int64),
        "Fsub": np.asarray(Fsub, np.int64),
        "quality": quality,
        "subjects": subjects,
    }


def loso_sklearn(F, y, sub, factory) -> list[dict]:
    rows = []
    for held in sorted(np.unique(sub)):
        te, tr = sub == held, sub != held
        clf = factory()
        clf.fit(F[tr], y[tr])
        pred = clf.predict(F[te])
        acc = float(accuracy_score(y[te], pred))
        f1 = float(f1_score(y[te], pred, average="macro", zero_division=0))
        rows.append({"subject": int(held), "n": int(te.sum()), "accuracy": acc, "macro_f1": f1})
        print(f"  sub {held:2d}: acc={acc:.4f} F1={f1:.4f} n={int(te.sum())}")
    return rows


def loso_cui(Xoz, y, sub, device) -> list[dict]:
    rows = []
    for held in sorted(np.unique(sub)):
        te, tr = sub == held, sub != held
        Xtr = Xoz[tr][:, None, None, :].astype(np.float64)
        Xte = Xoz[te][:, None, None, :].astype(np.float64)
        model = CuiCompactCNN(return_logprob=True).double().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        crit = nn.NLLLoss()
        dl = DataLoader(
            TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(y[tr])),
            batch_size=50, shuffle=True,
        )
        for _ in range(6):
            model.train()
            for xb, yb in dl:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                crit(model(xb), yb).backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(torch.from_numpy(Xte).to(device)).argmax(1).cpu().numpy()
        acc = float(accuracy_score(y[te], pred))
        f1 = float(f1_score(y[te], pred, average="macro", zero_division=0))
        print(f"  sub {held:2d}: acc={acc:.4f} F1={f1:.4f} n={int(te.sum())}")
        rows.append({"subject": int(held), "n": int(te.sum()), "accuracy": acc, "macro_f1": f1})
    return rows


def loso_eegnet(X, y, sub, device, epochs=20, patience=6) -> list[dict]:
    rows = []
    subjects = sorted(np.unique(sub).tolist())
    for held in subjects:
        te = sub == held
        tr = ~te
        idx = np.where(tr)[0]
        rng = np.random.default_rng(SEED + int(held))
        rng.shuffle(idx)
        n_va = max(16, int(0.15 * len(idx)))
        va_idx, tr_idx = idx[:n_va], idx[n_va:]
        model = EEGNet(n_channels=X.shape[1], n_times=X.shape[2], n_classes=2, F1=8, dropout=0.5).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        crit = nn.CrossEntropyLoss()
        best, bad, state = -1.0, 0, None

        def batches(Xa, ya, shuffle):
            return DataLoader(
                TensorDataset(torch.from_numpy(Xa[:, None]), torch.from_numpy(ya)),
                batch_size=32, shuffle=shuffle,
            )

        for _ in range(epochs):
            model.train()
            for xb, yb in batches(X[tr_idx], y[tr_idx], True):
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                crit(model(xb), yb).backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                preds, trues = [], []
                for xb, yb in batches(X[va_idx], y[va_idx], False):
                    preds.append(model(xb.to(device)).argmax(1).cpu().numpy())
                    trues.append(yb.numpy())
                vacc = float(accuracy_score(np.concatenate(trues), np.concatenate(preds)))
            if vacc > best + 1e-4:
                best, bad, state = vacc, 0, {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            preds = []
            for xb, _ in batches(X[te], y[te], False):
                preds.append(model(xb.to(device)).argmax(1).cpu().numpy())
            pred = np.concatenate(preds)
        acc = float(accuracy_score(y[te], pred))
        f1 = float(f1_score(y[te], pred, average="macro", zero_division=0))
        print(f"  sub {held:2d}: acc={acc:.4f} F1={f1:.4f} n={int(te.sum())}")
        rows.append({"subject": int(held), "n": int(te.sum()), "accuracy": acc, "macro_f1": f1})
    return rows


def mean_acc(rows):
    return float(np.mean([r["accuracy"] for r in rows])), float(np.mean([r["macro_f1"] for r in rows]))


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["subject", "n", "accuracy", "macro_f1"])
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, default=REPO / "archive")
    ap.add_argument("--max-windows", type=int, default=40)
    ap.add_argument("--cache", type=Path, default=REPO / "paper" / "eval_outputs" / "archive_cnt" / "cache_fast.npz")
    args = ap.parse_args()
    set_seed(SEED)
    out = REPO / "paper" / "eval_outputs" / "archive_cnt"
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")

    if args.cache.exists():
        print(f"Loading cache {args.cache}")
        z = np.load(args.cache, allow_pickle=True)
        data = {k: z[k] for k in z.files if k != "quality"}
        data["quality"] = list(z["quality"]) if "quality" in z.files else []
        # quality saved as object array of dicts
        if isinstance(data.get("quality"), np.ndarray):
            data["quality"] = list(data["quality"])
    else:
        data = build_dataset(args.archive, args.max_windows)
        np.savez_compressed(
            args.cache,
            X30=data["X30"], Xoz=data["Xoz"], y=data["y"], sub=data["sub"],
            F=data["F"], Fy=data["Fy"], Fsub=data["Fsub"],
            quality=np.array(data["quality"], dtype=object),
        )
        print(f"Cached {args.cache}")

    X30, Xoz, y, sub = data["X30"], data["Xoz"], data["y"], data["sub"]
    F, Fy, Fsub = data["F"], data["Fy"], data["Fsub"]
    quality = data.get("quality", [])
    print(f"windows X30={X30.shape} Xoz={Xoz.shape} F={F.shape} y={np.bincount(y)}")

    # Quality report
    broken = [q for q in quality if q.get("broken_duration")]
    qlines = [
        "DATA QUALITY REPORT\n",
        f"files={len(quality)}  broken_duration_headers={len(broken)} (recovered via {HDR_BYTES}-byte header)\n",
    ]
    for q in quality:
        qlines.append(
            f"sub{q.get('subject')} {q.get('label')}: dur={q.get('duration_s'):.1f}s "
            f"broken={q.get('broken_duration')} std={q.get('std'):.3e} "
            f"nan={q.get('nan_fraction'):.4f} flat={q.get('flat_channels')}\n"
        )
    usable = len(y) > 100 and len(np.unique(sub)) >= 5
    qlines.append(f"\nusable_for_eval={usable}  n_windows={len(y)}  n_subjects={len(np.unique(sub))}\n")
    (out / "data_quality.txt").write_text("".join(qlines), encoding="utf-8")
    print("".join(qlines))

    if not usable:
        print("DATA NOT GOOD ENOUGH / TOO BROKEN for reliable eval. Stopping.")
        (out / "summary.txt").write_text(
            "Archive CNT eval aborted: insufficient usable windows/subjects after load.\n" + "".join(qlines),
            encoding="utf-8",
        )
        return

    summary = {"methods": {}, "usable": True, "n_windows": int(len(y)), "n_subjects": int(len(np.unique(sub)))}

    print("=== Band-power + LogReg/SVM/RF LOSO ===")
    for name, factory in [
        ("bandpower_logreg", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))),
        ("bandpower_svm", lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))),
        ("bandpower_rf", lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED)),
    ]:
        print(name)
        rows = loso_sklearn(F, Fy, Fsub, factory)
        macc, mf1 = mean_acc(rows)
        write_csv(out / f"loso_{name}.csv", rows)
        summary["methods"][name] = {"loso_mean_accuracy": macc, "loso_mean_macro_f1": mf1}
        print(f"  mean acc={macc:.4f} F1={mf1:.4f}")

    print("=== Cui Oz CompactCNN LOSO ===")
    torch.manual_seed(0)
    rows = loso_cui(Xoz, y, sub, device)
    macc, mf1 = mean_acc(rows)
    write_csv(out / "loso_cui_oz.csv", rows)
    summary["methods"]["cui_oz"] = {"loso_mean_accuracy": macc, "loso_mean_macro_f1": mf1}
    print(f"  mean acc={macc:.4f} F1={mf1:.4f}")

    print("=== EEGNet LOSO ===")
    rows = loso_eegnet(X30, y, sub, device)
    macc, mf1 = mean_acc(rows)
    write_csv(out / "loso_eegnet.csv", rows)
    summary["methods"]["eegnet"] = {"loso_mean_accuracy": macc, "loso_mean_macro_f1": mf1}
    print(f"  mean acc={macc:.4f} F1={mf1:.4f}")

    # Holdout 11+12 for EEGNet
    te = np.isin(sub, [11, 12])
    tr = ~te
    idx = np.where(tr)[0]
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)
    n_va = max(16, int(0.15 * len(idx)))
    va_idx, tr_idx = idx[:n_va], idx[n_va:]
    model = EEGNet(n_channels=30, n_times=N_TIMES, n_classes=2, F1=8, dropout=0.5).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    best, bad, state = -1.0, 0, None
    for _ in range(25):
        model.train()
        dl = DataLoader(TensorDataset(torch.from_numpy(X30[tr_idx, None]), torch.from_numpy(y[tr_idx])), batch_size=32, shuffle=True)
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); crit(model(xb), yb).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            xb = torch.from_numpy(X30[va_idx, None]).to(device)
            pred = model(xb).argmax(1).cpu().numpy()
            vacc = float(accuracy_score(y[va_idx], pred))
        if vacc > best + 1e-4:
            best, bad, state = vacc, 0, {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 6:
                break
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(X30[te, None]).to(device)).argmax(1).cpu().numpy()
    yte = y[te]
    acc = float(accuracy_score(yte, pred))
    f1 = float(f1_score(yte, pred, average="macro", zero_division=0))
    report = classification_report(yte, pred, target_names=["normal", "fatigue"], digits=4, zero_division=0)
    summary["methods"]["eegnet_holdout_11_12"] = {
        "test_accuracy": acc, "test_macro_f1": f1, "report": report,
        "cm": confusion_matrix(yte, pred, labels=[0, 1]).tolist(),
    }

    lines = ["Archive CNT evaluation (Normal vs Fatigue)\n", f"n_windows={len(y)} n_subjects={len(np.unique(sub))}\n\n"]
    for k, v in summary["methods"].items():
        if "loso_mean_accuracy" in v:
            lines.append(f"{k}: LOSO acc={v['loso_mean_accuracy']:.4f} F1={v['loso_mean_macro_f1']:.4f}\n")
        else:
            lines.append(f"{k}: acc={v['test_accuracy']:.4f} F1={v['test_macro_f1']:.4f}\n{v['report']}\n")
    # verdict
    best_loso = max(
        (v["loso_mean_accuracy"] for v in summary["methods"].values() if "loso_mean_accuracy" in v),
        default=0.0,
    )
    if best_loso < 0.55:
        lines.append(
            "\nVERDICT: Data loads, but cross-subject signal looks weak "
            f"(best LOSO={best_loso:.3f} ~chance). Labels/recording quality may be poor "
            "or Normal vs Fatigue not separable with these methods.\n"
        )
    elif best_loso < 0.70:
        lines.append(
            f"\nVERDICT: Usable but modest (best LOSO={best_loso:.3f}). "
            "Better than chance; not as clean as Cui SADT Oz benchmark (~0.73).\n"
        )
    else:
        lines.append(f"\nVERDICT: Good separability (best LOSO={best_loso:.3f}).\n")

    text = "".join(lines)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(text)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
