#!/usr/bin/env python3
"""
Train EEGNet on dataset.mat with leave-one-subject-out (LOSO) evaluation,
then fit a deployable checkpoint on subjects 1–9 and test on 10–11.

Includes gaussian noise / amplitude / time-shift augmentation for higher
cross-subject accuracy.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "packages"))

from model.eegnet import EEGNet  # noqa: E402
from model.compact_cnn import CompactCNN, CuiCompactCNN  # noqa: E402
from model.sadt_data import (  # noqa: E402
    CH30, SFREQ, euclidean_align, load_dataset_mat, preprocess_all,
)

SEED = 42
LABELS = ["alert", "drowsy"]
OZ_IDX = CH30.index("Oz")


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def maybe_select_oz(X: np.ndarray, arch: str) -> np.ndarray:
    """For cui_oz, keep only Oz -> (N, 1, T)."""
    if arch == "cui_oz":
        return X[:, OZ_IDX : OZ_IDX + 1, :]
    return X


class EEGAugDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, augment: bool = True):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.int64)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        x = self.X[i].copy()
        if self.augment:
            x *= float(np.random.uniform(0.8, 1.2))
            x += np.random.randn(*x.shape).astype(np.float32) * 0.05
            shift = int(np.random.randint(-32, 33))
            if shift:
                x = np.roll(x, shift, axis=1)
            if x.shape[0] > 1 and np.random.rand() < 0.3:
                ch = int(np.random.randint(0, x.shape[0]))
                x[ch] = 0.0
        return torch.from_numpy(x[None]), torch.tensor(self.y[i], dtype=torch.long)


def make_loader(X, y, batch, shuffle, augment) -> DataLoader:
    return DataLoader(
        EEGAugDataset(X, y, augment=augment),
        batch_size=batch,
        shuffle=shuffle,
        drop_last=False,
    )


def build_model(arch: str, n_ch: int, n_t: int, dropout: float, F1: int, device: torch.device):
    if arch == "cui_oz":
        model = CuiCompactCNN(
            n_classes=2, channels=32, kernel_length=64,
            sample_length=n_t, n_in_channels=1, return_logprob=False,
        )
    elif arch == "compact":
        model = CompactCNN(n_channels=n_ch, n_times=n_t, n_classes=2, dropout=dropout)
    else:
        model = EEGNet(
            n_channels=n_ch, n_times=n_t, n_classes=2,
            dropout=dropout, F1=F1, D=2, kern_length=64,
        )
    return model.to(device)


def train_one(
    Xtr, ytr, Xva, yva, *,
    epochs, batch, lr, patience, dropout, F1, device, augment=True, arch="eegnet",
    bandpass=True, ea=False,
):
    model = build_model(arch, Xtr.shape[1], Xtr.shape[2], dropout, F1, device)
    counts = np.bincount(ytr, minlength=2).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    w = torch.tensor((counts.sum() / (2.0 * counts)).astype(np.float32), device=device)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.0 if arch == "cui_oz" else 0.05)
    opt = torch.optim.Adam(model.parameters(), lr=lr) if arch == "cui_oz" else torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=1e-3
    )
    sched = None if arch == "cui_oz" else torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(epochs, 1)
    )

    dl = make_loader(Xtr, ytr, batch, shuffle=True, augment=augment and arch != "cui_oz")
    best_acc = -1.0
    best_state = None
    bad = 0

    for _ in range(epochs):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        if sched is not None:
            sched.step()

        model.eval()
        with torch.no_grad():
            va_dl = make_loader(Xva, yva, batch, shuffle=False, augment=False)
            preds, trues = [], []
            for xb, yb in va_dl:
                preds.append(model(xb.to(device)).argmax(1).cpu().numpy())
                trues.append(yb.numpy())
            pred = np.concatenate(preds)
            true = np.concatenate(trues)
        acc = float(accuracy_score(true, pred))
        if acc > best_acc + 1e-4:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    return model, best_acc


@torch.no_grad()
def predict(model, X: np.ndarray, device: torch.device, batch: int = 64) -> np.ndarray:
    model.eval()
    preds = []
    for i in range(0, len(X), batch):
        xb = torch.tensor(X[i : i + batch, None], dtype=torch.float32, device=device)
        preds.append(model(xb).argmax(1).cpu().numpy())
    return np.concatenate(preds)


def train_cui_paper(
    Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, yte: np.ndarray,
    *, epochs: int, batch: int, lr: float, device: torch.device,
):
    """Faithful Cui LeaveOneOut protocol: raw Oz, float64, Adam lr=1e-2, NLLLoss."""
    model = CuiCompactCNN(
        n_classes=2, channels=32, kernel_length=64,
        sample_length=Xtr.shape[2], n_in_channels=1, return_logprob=True,
    ).double().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.NLLLoss()
    x_train = Xtr.reshape(Xtr.shape[0], 1, 1, Xtr.shape[2]).astype(np.float64)
    ds = torch.utils.data.TensorDataset(
        torch.from_numpy(x_train),
        torch.from_numpy(ytr.astype(np.int64)),
    )
    dl = DataLoader(ds, batch_size=batch, shuffle=True)
    for _ in range(epochs):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
    model.eval()
    x_test = Xte.reshape(Xte.shape[0], 1, 1, Xte.shape[2]).astype(np.float64)
    with torch.no_grad():
        probs = model(torch.from_numpy(x_test).to(device)).cpu().numpy()
        pred = probs.argmax(axis=-1)
    acc = float(accuracy_score(yte, pred))
    model.return_logprob = False
    # save float32-friendly weights for deploy: convert module to float
    model_f = CuiCompactCNN(
        n_classes=2, channels=32, kernel_length=64,
        sample_length=Xtr.shape[2], n_in_channels=1, return_logprob=False,
    )
    model_f.load_state_dict({k: v.float().cpu() for k, v in model.state_dict().items()})
    model_f.eval()
    return model_f, acc, pred


def loso_eval_cui(X, y, sub, *, epochs, batch, lr, device) -> list[dict]:
    rows = []
    subjects = sorted(np.unique(sub).tolist())
    Xoz = maybe_select_oz(X, "cui_oz")
    for held in subjects:
        te = sub == held
        tr = ~te
        _, acc, pred = train_cui_paper(
            Xoz[tr], y[tr], Xoz[te], y[te],
            epochs=epochs, batch=batch, lr=lr, device=device,
        )
        f1 = float(f1_score(y[te], pred, average="macro", zero_division=0))
        print(f"LOSO subject {held:2d}: n={int(te.sum()):4d}  acc={acc:.4f}  macro-F1={f1:.4f}")
        rows.append({
            "subject": int(held), "n": int(te.sum()),
            "accuracy": acc, "macro_f1": f1,
            "cm": confusion_matrix(y[te], pred, labels=[0, 1]).tolist(),
        })
    return rows


def final_holdout_cui(X, y, sub, *, test_subjects, save_path: Path,
                      epochs, batch, lr, device) -> dict:
    te = np.isin(sub, list(test_subjects))
    tr = ~te
    Xoz = maybe_select_oz(X, "cui_oz")
    model, acc, pred = train_cui_paper(
        Xoz[tr], y[tr], Xoz[te], y[te],
        epochs=epochs, batch=batch, lr=lr, device=device,
    )
    yte = y[te]
    f1 = float(f1_score(yte, pred, average="macro", zero_division=0))
    report = classification_report(yte, pred, target_names=LABELS, digits=4, zero_division=0)
    cm = confusion_matrix(yte, pred, labels=[0, 1])
    model.return_logprob = False
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)
    train_subs = sorted(int(s) for s in np.unique(sub[tr]))
    meta = {
        "architecture": "cui_oz",
        "n_channels": 1,
        "n_times": int(Xoz.shape[2]),
        "sfreq": SFREQ,
        "channels": ["Oz"],
        "oz_index": OZ_IDX,
        "n_classes": 2,
        "label_map": {"0": "Alert", "1": "EarlyFatigue"},
        "bandpass": False,
        "zscore": False,
        "euclidean_align": False,
        "train_subjects": train_subs,
        "test_subjects": sorted(int(s) for s in test_subjects),
        "test_accuracy": acc,
        "test_macro_f1": f1,
        "weights": str(save_path.name),
        "paper_protocol": {"lr": lr, "batch": batch, "epochs": epochs},
    }
    save_path.with_name("eegnet_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nFinal holdout test subjects {sorted(test_subjects)}")
    print(f"test_acc={acc:.4f}  macro-F1={f1:.4f}")
    print(report)
    print("CM:\n", cm)
    print(f"Saved {save_path}")
    return {
        "accuracy": acc, "macro_f1": f1, "report": report,
        "cm": cm.tolist(), "meta": meta, "y_true": yte, "y_pred": pred,
    }


def loso_eval(X, y, sub, **kw) -> list[dict]:
    rows = []
    subjects = sorted(np.unique(sub).tolist())
    arch = kw.get("arch", "eegnet")
    for held in subjects:
        te = sub == held
        tr = ~te
        train_subs = [s for s in subjects if s != held]
        val_sub = train_subs[-1]
        va = (sub == val_sub) & tr
        tr2 = tr & ~va
        if tr2.sum() < 32 or va.sum() < 8:
            idx = np.where(tr)[0]
            rng = np.random.default_rng(SEED + int(held))
            rng.shuffle(idx)
            n_va = max(16, int(0.15 * len(idx)))
            Xtr, ytr = X[idx[n_va:]], y[idx[n_va:]]
            Xva, yva = X[idx[:n_va]], y[idx[:n_va]]
        else:
            Xtr, ytr = X[tr2], y[tr2]
            Xva, yva = X[va], y[va]
        Xte, yte = X[te], y[te]
        Xtr = maybe_select_oz(Xtr, arch)
        Xva = maybe_select_oz(Xva, arch)
        Xte = maybe_select_oz(Xte, arch)
        model, _ = train_one(Xtr, ytr, Xva, yva, **kw)
        pred = predict(model, Xte, kw["device"])
        acc = float(accuracy_score(yte, pred))
        f1 = float(f1_score(yte, pred, average="macro", zero_division=0))
        print(f"LOSO subject {held:2d}: n={len(yte):4d}  acc={acc:.4f}  macro-F1={f1:.4f}")
        rows.append({
            "subject": int(held), "n": int(len(yte)),
            "accuracy": acc, "macro_f1": f1,
            "cm": confusion_matrix(yte, pred, labels=[0, 1]).tolist(),
        })
    return rows


def final_holdout(X, y, sub, *, test_subjects, save_path: Path, **kw) -> dict:
    te = np.isin(sub, list(test_subjects))
    tr = ~te
    train_subs = sorted(np.unique(sub[tr]).tolist())
    val_sub = train_subs[-1]
    va = (sub == val_sub) & tr
    tr2 = tr & ~va
    arch = kw.get("arch", "eegnet")

    Xtr = maybe_select_oz(X[tr2], arch)
    Xva = maybe_select_oz(X[va], arch)
    Xte = maybe_select_oz(X[te], arch)

    model, vacc = train_one(Xtr, y[tr2], Xva, y[va], **kw)
    pred = predict(model, Xte, kw["device"])
    yte = y[te]
    acc = float(accuracy_score(yte, pred))
    f1 = float(f1_score(yte, pred, average="macro", zero_division=0))
    report = classification_report(yte, pred, target_names=LABELS, digits=4, zero_division=0)
    cm = confusion_matrix(yte, pred, labels=[0, 1])

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), save_path)
    meta = {
        "architecture": arch,
        "n_channels": int(Xtr.shape[1]),
        "n_times": int(Xtr.shape[2]),
        "sfreq": SFREQ,
        "channels": ["Oz"] if arch == "cui_oz" else CH30,
        "oz_index": OZ_IDX,
        "n_classes": 2,
        "label_map": {"0": "Alert", "1": "EarlyFatigue"},
        "F1": kw.get("F1", 16),
        "D": 2,
        "kern_length": 64,
        "bandpass": kw.get("bandpass", True),
        "euclidean_align": kw.get("ea", False),
        "train_subjects": [int(s) for s in train_subs if s != val_sub],
        "val_subject": int(val_sub),
        "test_subjects": sorted(int(s) for s in test_subjects),
        "val_accuracy": vacc,
        "test_accuracy": acc,
        "test_macro_f1": f1,
        "weights": str(save_path.name),
    }
    meta_path = save_path.with_name("eegnet_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nFinal holdout test subjects {sorted(test_subjects)}")
    print(f"val_acc={vacc:.4f}  test_acc={acc:.4f}  macro-F1={f1:.4f}")
    print(report)
    print("CM:\n", cm)
    print(f"Saved {save_path}")
    return {
        "accuracy": acc, "macro_f1": f1, "report": report,
        "cm": cm.tolist(), "meta": meta, "y_true": yte, "y_pred": pred,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", type=Path, default=REPO / "dataset.mat")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--F1", type=int, default=16)
    ap.add_argument("--arch", choices=["eegnet", "compact", "cui_oz"], default="eegnet")
    ap.add_argument("--ea", action="store_true", help="Apply Euclidean Alignment")
    ap.add_argument("--skip-loso", action="store_true")
    ap.add_argument("--no-bandpass", action="store_true")
    ap.add_argument("--no-augment", action="store_true")
    args = ap.parse_args()

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}  mat={args.mat}  arch={args.arch}  F1={args.F1}  ea={args.ea}")

    eeg, y, sub = load_dataset_mat(args.mat)
    print(f"raw {eeg.shape}  labels {np.bincount(y)}  subjects {sorted(np.unique(sub))}")

    out_dir = REPO / "paper" / "eval_outputs" / "dataset_mat_cnn"
    out_dir.mkdir(parents=True, exist_ok=True)
    art = ROOT / "packages" / "model" / "artifacts"

    # ── Cui Oz paper protocol (best published cross-subject on this set) ──
    if args.arch == "cui_oz":
        print("cui_oz: raw Oz channel, no band-pass/z-score (paper protocol)")
        X = eeg.astype(np.float32)  # raw
        epochs = 6 if args.epochs == 80 else args.epochs
        batch = 50 if args.batch == 32 else args.batch
        lr = 1e-2 if abs(args.lr - 1e-3) < 1e-12 else args.lr
        torch.manual_seed(0)  # match Cui LeaveOneOut_acc.py
        print(f"paper protocol: epochs={epochs} batch={batch} lr={lr} dtype=float64")

        loso_rows = []
        mean_acc = mean_f1 = float("nan")
        if not args.skip_loso:
            print("\n=== LOSO evaluation (Cui protocol) ===")
            loso_rows = loso_eval_cui(
                X, y, sub, epochs=epochs, batch=batch, lr=lr, device=device,
            )
            mean_acc = float(np.mean([r["accuracy"] for r in loso_rows]))
            mean_f1 = float(np.mean([r["macro_f1"] for r in loso_rows]))
            print(f"\nLOSO mean accuracy={mean_acc:.4f}  mean macro-F1={mean_f1:.4f}")
            with open(out_dir / "loso_results.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["subject", "n", "accuracy", "macro_f1"])
                w.writeheader()
                for r in loso_rows:
                    w.writerow({k: r[k] for k in ["subject", "n", "accuracy", "macro_f1"]})

        print("\n=== Final deployable train (test subjects 10, 11) ===")
        final = final_holdout_cui(
            X, y, sub, test_subjects={10, 11},
            save_path=art / "eegnet_sadt_best.pt",
            epochs=epochs, batch=batch, lr=lr, device=device,
        )
        np.save(out_dir / "y_true.npy", final["y_true"])
        np.save(out_dir / "y_pred.npy", final["y_pred"])
        meta = final["meta"]
        meta["loso_mean_accuracy"] = None if np.isnan(mean_acc) else mean_acc
        meta["loso_mean_macro_f1"] = None if np.isnan(mean_f1) else mean_f1
        (art / "eegnet_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        summary = (
            f"cui_oz CompactCNN on dataset.mat (Cui SADT Oz)\n"
            f"device={device} epochs={epochs} batch={batch} lr={lr}\n"
            f"LOSO mean accuracy={mean_acc:.4f}  mean macro-F1={mean_f1:.4f}\n"
            f"Holdout subjects 10+11 accuracy={final['accuracy']:.4f}  "
            f"macro-F1={final['macro_f1']:.4f}\n\n"
            f"{final['report']}\nCM={final['cm']}\n"
            f"Note: published Cui CompactCNN LOSO mean is ~73.22% on this corpus;\n"
            f"80% LOSO is above published SOTA for subject-independent SADT.\n"
        )
        (out_dir / "summary.txt").write_text(summary, encoding="utf-8")
        print(summary)
        if not np.isnan(mean_acc) and mean_acc < 0.80:
            print(f"WARNING: LOSO mean {mean_acc:.3f} is below 0.80 "
                  f"(published cross-subject SOTA on this set ~0.732).")
        return

    print("Preprocessing...")
    use_bp = not args.no_bandpass
    X = preprocess_all(eeg, bandpass=use_bp)
    if args.ea:
        print("Euclidean Alignment...")
        X = euclidean_align(X, sub)
        for i in range(len(X)):
            m = X[i].mean(axis=1, keepdims=True)
            s = X[i].std(axis=1, keepdims=True) + 1e-8
            X[i] = (X[i] - m) / s

    train_kw = dict(
        epochs=args.epochs, batch=args.batch, lr=args.lr, patience=args.patience,
        dropout=args.dropout, F1=args.F1, device=device, augment=not args.no_augment,
        arch=args.arch, bandpass=use_bp, ea=args.ea,
    )

    loso_rows = []
    mean_acc = mean_f1 = float("nan")
    if not args.skip_loso:
        print("\n=== LOSO evaluation ===")
        loso_rows = loso_eval(X, y, sub, **train_kw)
        mean_acc = float(np.mean([r["accuracy"] for r in loso_rows]))
        mean_f1 = float(np.mean([r["macro_f1"] for r in loso_rows]))
        print(f"\nLOSO mean accuracy={mean_acc:.4f}  mean macro-F1={mean_f1:.4f}")
        with open(out_dir / "loso_results.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["subject", "n", "accuracy", "macro_f1"])
            w.writeheader()
            for r in loso_rows:
                w.writerow({k: r[k] for k in ["subject", "n", "accuracy", "macro_f1"]})

    print("\n=== Final deployable train (test subjects 10, 11) ===")
    final = final_holdout(
        X, y, sub, test_subjects={10, 11},
        save_path=art / "eegnet_sadt_best.pt", **train_kw,
    )
    np.save(out_dir / "y_true.npy", final["y_true"])
    np.save(out_dir / "y_pred.npy", final["y_pred"])

    meta = final["meta"]
    meta["loso_mean_accuracy"] = None if np.isnan(mean_acc) else mean_acc
    meta["loso_mean_macro_f1"] = None if np.isnan(mean_f1) else mean_f1
    (art / "eegnet_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    summary = (
        f"{args.arch} on dataset.mat (Cui SADT)\n"
        f"device={device} F1={args.F1} augment={not args.no_augment} "
        f"bandpass={use_bp} ea={args.ea}\n"
        f"LOSO mean accuracy={mean_acc:.4f}  mean macro-F1={mean_f1:.4f}\n"
        f"Holdout subjects 10+11 accuracy={final['accuracy']:.4f}  "
        f"macro-F1={final['macro_f1']:.4f}\n\n"
        f"{final['report']}\nCM={final['cm']}\n"
    )
    (out_dir / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    if not np.isnan(mean_acc) and mean_acc < 0.80:
        print(f"WARNING: LOSO mean {mean_acc:.3f} is below 0.80.")


if __name__ == "__main__":
    main()
