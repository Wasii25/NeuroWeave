#!/usr/bin/env python3
"""
Evaluate NeuroWeave methods on archive/*.cnt (Normal vs Fatigue).

Methods:
  1) Entropy+blink features + RF / SVM / LogisticRegression
  2) EEGNet (30-ch mapped, resampled 128 Hz, 3 s)
  3) Cui Oz CompactCNN (Oz only, paper protocol)

Reports LOSO mean accuracy + holdout subjects 11+12.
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
from scipy.signal import resample_poly, butter, filtfilt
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

warnings.filterwarnings("ignore", category=RuntimeWarning)

HDR_BYTES = 250245
SFREQ_SRC = 1000.0
SFREQ_DST = 128.0
WIN_S = 3.0
N_TIMES = int(SFREQ_DST * WIN_S)  # 384
SEED = 42

# archive channel names (uppercase) -> CH30
_CH_ALIAS = {
    "FP1": "Fp1", "FP2": "Fp2",
    "FZ": "Fz", "FCZ": "FCz", "CZ": "Cz", "CPZ": "CPz", "PZ": "Pz", "OZ": "Oz",
}


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_cnt(archive: Path, subject: int, kind: str) -> Path:
    name = "Normal state.cnt" if kind == "normal" else "Fatigue state.cnt"
    hits = list((archive / str(subject)).rglob(name))
    if not hits:
        raise FileNotFoundError(f"missing {subject}/{name}")
    return hits[0]


def load_cnt(path: Path) -> tuple[np.ndarray, list[str], float]:
    """Return (n_channels, n_times) float32 volts-ish, channel names, sfreq."""
    import mne

    raw = mne.io.read_raw_cnt(str(path), preload=False, data_format="int16", verbose="ERROR")
    ch_names = list(raw.ch_names)
    n_ch = len(ch_names)
    sfreq = float(raw.info["sfreq"])
    max_ok = int(sfreq * 2000)  # 2000 s sanity
    if raw.n_times <= max_ok:
        raw.load_data()
        data = raw.get_data().astype(np.float32)
        return data, ch_names, sfreq

    # Broken duration header — read binary with fixed Neuroscan header size
    n_times = (path.stat().st_size - HDR_BYTES) // (n_ch * 2)
    cals = np.array([ch["cal"] * ch["range"] for ch in raw.info["chs"]], dtype=np.float64)
    with open(path, "rb") as f:
        f.seek(HDR_BYTES)
        flat = np.fromfile(f, dtype="<i2", count=n_times * n_ch)
    data = flat.reshape(n_times, n_ch).T.astype(np.float64) * cals[:, None]
    return data.astype(np.float32), ch_names, sfreq


def normalize_ch_name(name: str) -> str:
    u = name.strip().upper()
    if u in _CH_ALIAS:
        return _CH_ALIAS[u]
    # title-case common EEG labels
    if len(u) >= 2 and u[0] in "FCTPO" and u[1:].isdigit():
        return u[0] + u[1:]
    if u in {"T3", "T4", "T5", "T6", "A1", "A2"}:
        return u
    return name


def pick_ch30(data: np.ndarray, ch_names: list[str]) -> np.ndarray:
    """Map to CH30 order; missing channels filled with zeros."""
    name_to_idx = {normalize_ch_name(n): i for i, n in enumerate(ch_names)}
    # also try original
    for i, n in enumerate(ch_names):
        name_to_idx.setdefault(n, i)
    out = np.zeros((len(CH30), data.shape[1]), dtype=np.float32)
    for j, ch in enumerate(CH30):
        if ch in name_to_idx:
            out[j] = data[name_to_idx[ch]]
        elif ch.upper() in name_to_idx:
            out[j] = data[name_to_idx[ch.upper()]]
    return out


def pick_oz(data: np.ndarray, ch_names: list[str]) -> np.ndarray:
    name_to_idx = {normalize_ch_name(n): i for i, n in enumerate(ch_names)}
    for key in ("Oz", "OZ", "Oz "):
        if key in name_to_idx:
            return data[name_to_idx[key]]
        if key.upper() in {normalize_ch_name(n).upper(): i for i, n in enumerate(ch_names)}:
            pass
    # direct search
    for i, n in enumerate(ch_names):
        if normalize_ch_name(n) == "Oz" or n.upper() == "OZ":
            return data[i]
    raise ValueError(f"Oz not found in {ch_names}")


def bandpass(x: np.ndarray, sfreq: float, lo: float = 0.5, hi: float = 40.0) -> np.ndarray:
    nyq = sfreq / 2.0
    b, a = butter(4, [lo / nyq, min(hi / nyq, 0.99)], btype="band")
    if x.ndim == 1:
        return filtfilt(b, a, x).astype(np.float32)
    out = np.empty_like(x, dtype=np.float32)
    for i in range(x.shape[0]):
        out[i] = filtfilt(b, a, x[i])
    return out


def resample_to(data: np.ndarray, sfreq_src: float, sfreq_dst: float = SFREQ_DST) -> np.ndarray:
    if abs(sfreq_src - sfreq_dst) < 1e-6:
        return data.astype(np.float32)
    up, down = int(sfreq_dst), int(sfreq_src)
    # reduce fraction
    g = np.gcd(up, down)
    up //= g
    down //= g
    if data.ndim == 1:
        return resample_poly(data, up, down).astype(np.float32)
    return np.stack([resample_poly(ch, up, down) for ch in data], axis=0).astype(np.float32)


def window_signal(data: np.ndarray, n_times: int, max_windows: int, rng: np.random.Generator) -> np.ndarray:
    """data: (C,T) or (T,) -> (N, C, n_times) or (N, n_times)."""
    if data.ndim == 1:
        t = data.shape[0]
        starts = np.arange(0, t - n_times + 1, n_times)
        if len(starts) > max_windows:
            starts = rng.choice(starts, size=max_windows, replace=False)
            starts.sort()
        return np.stack([data[s : s + n_times] for s in starts], axis=0)
    t = data.shape[1]
    starts = np.arange(0, t - n_times + 1, n_times)
    if len(starts) > max_windows:
        starts = rng.choice(starts, size=max_windows, replace=False)
        starts.sort()
    return np.stack([data[:, s : s + n_times] for s in starts], axis=0)


def zscore_epoch(epoch: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    if epoch.ndim == 1:
        return ((epoch - epoch.mean()) / (epoch.std() + eps)).astype(np.float32)
    m = epoch.mean(axis=1, keepdims=True)
    s = epoch.std(axis=1, keepdims=True) + eps
    return ((epoch - m) / s).astype(np.float32)


def build_dataset(archive: Path, max_windows: int) -> dict:
    """Build arrays for CNN and feature paths."""
    rng = np.random.default_rng(SEED)
    X30, Xoz, y, sub = [], [], [], []
    feat_rows, feat_y, feat_sub = [], [], []

    subjects = sorted(int(p.name) for p in archive.iterdir() if p.is_dir() and p.name.isdigit())
    print(f"Subjects: {subjects}")

    from feature_extractor import compute_entropy_features, compute_blink_features

    for sid in subjects:
        for kind, label in (("normal", 0), ("fatigue", 1)):
            path = find_cnt(archive, sid, kind)
            print(f"Loading {path.relative_to(archive)} ...", flush=True)
            data, ch_names, sfreq = load_cnt(path)
            data = bandpass(data, sfreq)
            data_rs = resample_to(data, sfreq, SFREQ_DST)
            d30 = pick_ch30(data_rs, ch_names)
            oz = pick_oz(data_rs, ch_names)

            wins30 = window_signal(d30, N_TIMES, max_windows, rng)
            winsoz = window_signal(oz, N_TIMES, max_windows, rng)
            n = min(len(wins30), len(winsoz))
            wins30, winsoz = wins30[:n], winsoz[:n]
            for i in range(n):
                X30.append(zscore_epoch(wins30[i]))
                Xoz.append(winsoz[i].astype(np.float32))  # Cui: raw Oz (no zscore)
                y.append(label)
                sub.append(sid)

            # Features on a smaller subset (entropy is slow)
            n_feat = min(n, max(20, max_windows // 4))
            idx = rng.choice(n, size=n_feat, replace=False) if n > n_feat else np.arange(n)
            # frontal for blink: Fp1/Fp2 indices in CH30
            fp_idx = [CH30.index("Fp1"), CH30.index("Fp2")]
            for i in idx:
                ep = wins30[i]
                non_frontal = np.delete(ep, fp_idx, axis=0)
                try:
                    ent = compute_entropy_features(non_frontal, mse_scales=5)
                    blink = compute_blink_features(ep[fp_idx], sfreq=SFREQ_DST)
                    if not np.all(np.isfinite(np.concatenate([ent, blink]))):
                        continue
                    feat_rows.append(np.concatenate([ent, blink]).astype(np.float32))
                    feat_y.append(label)
                    feat_sub.append(sid)
                except Exception:
                    continue

    return {
        "X30": np.stack(X30),
        "Xoz": np.stack(Xoz),
        "y": np.asarray(y, dtype=np.int64),
        "sub": np.asarray(sub, dtype=np.int64),
        "F": np.stack(feat_rows) if feat_rows else np.zeros((0, 10), np.float32),
        "Fy": np.asarray(feat_y, dtype=np.int64),
        "Fsub": np.asarray(feat_sub, dtype=np.int64),
        "subjects": subjects,
    }


def loso_sklearn(F, y, sub, model_factory) -> list[dict]:
    rows = []
    for held in sorted(np.unique(sub)):
        te = sub == held
        tr = ~te
        if tr.sum() == 0 or te.sum() == 0:
            continue
        clf = model_factory()
        clf.fit(F[tr], y[tr])
        pred = clf.predict(F[te])
        acc = float(accuracy_score(y[te], pred))
        f1 = float(f1_score(y[te], pred, average="macro", zero_division=0))
        rows.append({"subject": int(held), "n": int(te.sum()), "accuracy": acc, "macro_f1": f1})
        print(f"  sub {held:2d}: acc={acc:.4f} F1={f1:.4f} n={te.sum()}")
    return rows


def train_eegnet_holdout(X, y, sub, test_subjects, device, epochs=40, patience=10):
    te = np.isin(sub, list(test_subjects))
    tr = ~te
    train_subs = sorted(np.unique(sub[tr]).tolist())
    val_sub = train_subs[-1]
    va = (sub == val_sub) & tr
    tr2 = tr & ~va

    def loader(Xa, ya, shuffle):
        ds = TensorDataset(torch.from_numpy(Xa[:, None]), torch.from_numpy(ya))
        return DataLoader(ds, batch_size=32, shuffle=shuffle)

    model = EEGNet(n_channels=X.shape[1], n_times=X.shape[2], n_classes=2, dropout=0.5, F1=16).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    crit = nn.CrossEntropyLoss()
    best, bad, state = -1.0, 0, None
    for _ in range(epochs):
        model.train()
        for xb, yb in loader(X[tr2], y[tr2], True):
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            preds, trues = [], []
            for xb, yb in loader(X[va], y[va], False):
                preds.append(model(xb.to(device)).argmax(1).cpu().numpy())
                trues.append(yb.numpy())
            acc = float(accuracy_score(np.concatenate(trues), np.concatenate(preds)))
        if acc > best + 1e-4:
            best, bad = acc, 0
            state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        pred = []
        for xb, _ in loader(X[te], y[te], False):
            pred.append(model(xb.to(device)).argmax(1).cpu().numpy())
        pred = np.concatenate(pred)
    return pred, y[te], best


def loso_eegnet(X, y, sub, device, epochs=25, patience=8) -> list[dict]:
    rows = []
    subjects = sorted(np.unique(sub).tolist())
    for held in subjects:
        te = sub == held
        tr = ~te
        train_subs = [s for s in subjects if s != held]
        val_sub = train_subs[-1]
        va = (sub == val_sub) & tr
        tr2 = tr & ~va
        if tr2.sum() < 16:
            tr2, va = tr, te  # fallback
            # use small random val from train
            idx = np.where(tr)[0]
            rng = np.random.default_rng(SEED + held)
            rng.shuffle(idx)
            n_va = max(16, int(0.15 * len(idx)))
            va_idx, tr_idx = idx[:n_va], idx[n_va:]
            Xtr, ytr, Xva, yva = X[tr_idx], y[tr_idx], X[va_idx], y[va_idx]
        else:
            Xtr, ytr, Xva, yva = X[tr2], y[tr2], X[va], y[va]
        Xte, yte = X[te], y[te]

        model = EEGNet(n_channels=X.shape[1], n_times=X.shape[2], n_classes=2, dropout=0.5, F1=8).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        crit = nn.CrossEntropyLoss()
        best, bad, state = -1.0, 0, None

        def batches(Xa, ya, shuffle, bs=32):
            ds = TensorDataset(torch.from_numpy(Xa[:, None]), torch.from_numpy(ya))
            return DataLoader(ds, batch_size=bs, shuffle=shuffle)

        for _ in range(epochs):
            model.train()
            for xb, yb in batches(Xtr, ytr, True):
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                crit(model(xb), yb).backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                preds, trues = [], []
                for xb, yb in batches(Xva, yva, False):
                    preds.append(model(xb.to(device)).argmax(1).cpu().numpy())
                    trues.append(yb.numpy())
                vacc = float(accuracy_score(np.concatenate(trues), np.concatenate(preds)))
            if vacc > best + 1e-4:
                best, bad = vacc, 0
                state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            preds = []
            for xb, _ in batches(Xte, yte, False):
                preds.append(model(xb.to(device)).argmax(1).cpu().numpy())
            pred = np.concatenate(preds)
        acc = float(accuracy_score(yte, pred))
        f1 = float(f1_score(yte, pred, average="macro", zero_division=0))
        print(f"  EEGNet LOSO sub {held:2d}: acc={acc:.4f} F1={f1:.4f} n={len(yte)}")
        rows.append({"subject": int(held), "n": int(len(yte)), "accuracy": acc, "macro_f1": f1})
    return rows


def loso_cui_oz(Xoz, y, sub, device) -> list[dict]:
    """Cui paper protocol: float64, Adam 1e-2, 6 epochs, batch 50."""
    rows = []
    for held in sorted(np.unique(sub)):
        te = sub == held
        tr = ~te
        Xtr = Xoz[tr][:, None, None, :].astype(np.float64)  # (N,1,1,T)
        Xte = Xoz[te][:, None, None, :].astype(np.float64)
        model = CuiCompactCNN(return_logprob=True).double().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        crit = nn.NLLLoss()
        ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(y[tr].astype(np.int64)))
        dl = DataLoader(ds, batch_size=50, shuffle=True)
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
        print(f"  CuiOz LOSO sub {held:2d}: acc={acc:.4f} F1={f1:.4f} n={int(te.sum())}")
        rows.append({"subject": int(held), "n": int(te.sum()), "accuracy": acc, "macro_f1": f1})
    return rows


def mean_row(rows: list[dict]) -> tuple[float, float]:
    if not rows:
        return float("nan"), float("nan")
    return float(np.mean([r["accuracy"] for r in rows])), float(np.mean([r["macro_f1"] for r in rows]))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["subject", "n", "accuracy", "macro_f1"])
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path, default=REPO / "archive")
    ap.add_argument("--max-windows", type=int, default=80, help="max 3s windows per recording")
    ap.add_argument("--skip-cnn", action="store_true")
    ap.add_argument("--cache", type=Path, default=REPO / "paper" / "eval_outputs" / "archive_cnt" / "cache.npz")
    args = ap.parse_args()

    set_seed(SEED)
    out = REPO / "paper" / "eval_outputs" / "archive_cnt"
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")

    if args.cache.exists():
        print(f"Loading cache {args.cache}")
        z = np.load(args.cache, allow_pickle=False)
        data = {k: z[k] for k in z.files}
        data["subjects"] = sorted(np.unique(data["sub"]).tolist())
    else:
        data = build_dataset(args.archive, args.max_windows)
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.cache,
            X30=data["X30"], Xoz=data["Xoz"], y=data["y"], sub=data["sub"],
            F=data["F"], Fy=data["Fy"], Fsub=data["Fsub"],
        )
        print(f"Cached to {args.cache}")

    X30, Xoz, y, sub = data["X30"], data["Xoz"], data["y"], data["sub"]
    F, Fy, Fsub = data["F"], data["Fy"], data["Fsub"]
    print(f"CNN windows: {X30.shape}  Oz: {Xoz.shape}  labels {np.bincount(y)}")
    print(f"Feature rows: {F.shape}  labels {np.bincount(Fy) if len(Fy) else []}")

    summary = {
        "dataset": "archive/*.cnt Normal vs Fatigue",
        "sfreq_src": SFREQ_SRC,
        "sfreq_dst": SFREQ_DST,
        "win_s": WIN_S,
        "max_windows_per_recording": args.max_windows,
        "n_cnn_windows": int(len(y)),
        "n_feature_rows": int(len(Fy)),
        "methods": {},
    }

    # ── Feature baselines ────────────────────────────────────────────
    print("\n=== Feature baselines (entropy+blink) LOSO ===")
    for name, factory in [
        ("logreg", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))),
        ("svm", lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))),
        ("rf", lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED)),
    ]:
        print(name)
        rows = loso_sklearn(F, Fy, Fsub, factory)
        macc, mf1 = mean_row(rows)
        write_csv(out / f"loso_{name}.csv", rows)
        summary["methods"][name] = {"loso_mean_accuracy": macc, "loso_mean_macro_f1": mf1, "rows": rows}
        print(f"  LOSO mean acc={macc:.4f} F1={mf1:.4f}")

    if not args.skip_cnn:
        print("\n=== Cui Oz CompactCNN LOSO ===")
        torch.manual_seed(0)
        rows = loso_cui_oz(Xoz, y, sub, device)
        macc, mf1 = mean_row(rows)
        write_csv(out / "loso_cui_oz.csv", rows)
        summary["methods"]["cui_oz"] = {"loso_mean_accuracy": macc, "loso_mean_macro_f1": mf1, "rows": rows}
        print(f"  LOSO mean acc={macc:.4f} F1={mf1:.4f}")

        print("\n=== EEGNet LOSO ===")
        rows = loso_eegnet(X30, y, sub, device)
        macc, mf1 = mean_row(rows)
        write_csv(out / "loso_eegnet.csv", rows)
        summary["methods"]["eegnet"] = {"loso_mean_accuracy": macc, "loso_mean_macro_f1": mf1, "rows": rows}
        print(f"  LOSO mean acc={macc:.4f} F1={mf1:.4f}")

        print("\n=== EEGNet holdout subjects 11+12 ===")
        pred, yte, vacc = train_eegnet_holdout(X30, y, sub, {11, 12}, device)
        acc = float(accuracy_score(yte, pred))
        f1 = float(f1_score(yte, pred, average="macro", zero_division=0))
        report = classification_report(yte, pred, target_names=["normal", "fatigue"], digits=4, zero_division=0)
        cm = confusion_matrix(yte, pred, labels=[0, 1]).tolist()
        summary["methods"]["eegnet_holdout_11_12"] = {
            "val_accuracy": vacc, "test_accuracy": acc, "test_macro_f1": f1, "cm": cm, "report": report,
        }
        print(f"holdout acc={acc:.4f} F1={f1:.4f}\n{report}")

    # write human summary
    lines = [
        "Archive CNT evaluation (Normal vs Fatigue)\n",
        f"device={device}  windows/recording<={args.max_windows}  sfreq {SFREQ_SRC}->{SFREQ_DST}\n",
        f"CNN windows={len(y)}  feature rows={len(Fy)}\n\n",
    ]
    for name, m in summary["methods"].items():
        if "loso_mean_accuracy" in m:
            lines.append(f"{name}: LOSO mean acc={m['loso_mean_accuracy']:.4f}  "
                         f"macro-F1={m['loso_mean_macro_f1']:.4f}\n")
        elif "test_accuracy" in m:
            lines.append(f"{name}: test acc={m['test_accuracy']:.4f}  "
                         f"macro-F1={m['test_macro_f1']:.4f}\n{m.get('report','')}\n")
    text = "".join(lines)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    # JSON without huge nested rows duplication for readability
    slim = {k: ({kk: vv for kk, vv in v.items() if kk != "rows"} if isinstance(v, dict) else v)
            for k, v in summary.items()}
    # keep rows in methods as compact
    for name, m in summary["methods"].items():
        if "rows" in m:
            slim["methods"][name]["per_subject"] = m["rows"]
    (out / "summary.json").write_text(json.dumps(slim, indent=2), encoding="utf-8")
    print("\n" + text)
    print(f"Wrote {out / 'summary.txt'}")


if __name__ == "__main__":
    main()
