#!/usr/bin/env python3
"""
Boost SADT 3s accuracy on dataset.mat only (no archive CNT).

Phase 1 — zero-shot:
  - InterpretableCNN (Cui TNNLS 2022 protocol)
  - Occipital ensemble Oz+O1+O2 CompactCNN
  - Multi-seed average

Phase 2 — few-shot:
  - Freeze backbone, adapt linear head with K samples/class
  - Report LOSO-fewshot-K{5,10,20}

Writes measured results to paper/eval_outputs/dataset_mat_cnn/boost_*
and deployable weights to packages/model/artifacts/.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "packages"))

from model.compact_cnn import CuiCompactCNN  # noqa: E402
from model.interpretable_cnn import InterpretableCNN  # noqa: E402
from model.sadt_data import CH30, SFREQ, load_dataset_mat  # noqa: E402

OZ, O1, O2 = CH30.index("Oz"), CH30.index("O1"), CH30.index("O2")
LABELS = ["alert", "drowsy"]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_icnn(Xtr, ytr, Xte, yte, *, device, lr=1e-3, batch=50, epochs=11, seed=0):
    """Paper protocol: float64, Adam, NLLLoss, fixed epochs."""
    set_seed(seed)
    model = InterpretableCNN(return_logprob=True).double().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.NLLLoss()
    x_train = Xtr.reshape(Xtr.shape[0], 1, Xtr.shape[1], Xtr.shape[2]).astype(np.float64)
    ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(ytr.astype(np.int64)))
    dl = DataLoader(ds, batch_size=batch, shuffle=True)
    for _ in range(epochs):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            crit(model(xb), yb).backward()
            opt.step()
    model.eval()
    x_test = Xte.reshape(Xte.shape[0], 1, Xte.shape[1], Xte.shape[2]).astype(np.float64)
    with torch.no_grad():
        pred = model(torch.from_numpy(x_test).to(device)).argmax(1).cpu().numpy()
    acc = float(accuracy_score(yte, pred))
    # float32 deploy copy with logits
    deploy = InterpretableCNN(return_logprob=False)
    deploy.load_state_dict({k: v.float().cpu() for k, v in model.state_dict().items()})
    deploy.eval()
    return deploy, acc, pred


def train_cui_ch(X1, ytr, X1te, yte, *, device, seed=0, epochs=6, lr=1e-2, batch=50):
    """Single-channel CompactCNN (raw channel). X1: (N,T)."""
    set_seed(seed)
    model = CuiCompactCNN(return_logprob=True).double().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.NLLLoss()
    Xtr = X1[:, None, None, :].astype(np.float64)
    Xte = X1te[:, None, None, :].astype(np.float64)
    dl = DataLoader(
        TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.int64))),
        batch_size=batch, shuffle=True,
    )
    for _ in range(epochs):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            crit(model(xb), yb).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(Xte).to(device))
        pred = logits.argmax(1).cpu().numpy()
        # also return float logits for ensemble (convert to probs)
        probs = torch.exp(logits).cpu().numpy()
    deploy = CuiCompactCNN(return_logprob=False)
    deploy.load_state_dict({k: v.float().cpu() for k, v in model.state_dict().items()})
    deploy.eval()
    return deploy, float(accuracy_score(yte, pred)), pred, probs


def loso_icnn(X, y, sub, device, seeds=(0,)) -> dict:
    subjects = sorted(np.unique(sub).tolist())
    per_seed = []
    all_rows = []
    for seed in seeds:
        rows = []
        for held in subjects:
            te, tr = sub == held, sub != held
            _, acc, pred = train_icnn(X[tr], y[tr], X[te], y[te], device=device, seed=seed)
            f1 = float(f1_score(y[te], pred, average="macro", zero_division=0))
            rows.append({"subject": int(held), "n": int(te.sum()), "accuracy": acc, "macro_f1": f1, "seed": seed})
            print(f"  ICNN seed={seed} sub={held:2d} acc={acc:.4f}")
        mean_acc = float(np.mean([r["accuracy"] for r in rows]))
        per_seed.append(mean_acc)
        all_rows.extend(rows)
        print(f"  ICNN seed={seed} LOSO mean={mean_acc:.4f}")
    # average per-subject across seeds
    sub_acc = {}
    for r in all_rows:
        sub_acc.setdefault(r["subject"], []).append(r["accuracy"])
    avg_rows = [
        {"subject": s, "n": next(r["n"] for r in all_rows if r["subject"] == s),
         "accuracy": float(np.mean(v)), "macro_f1": float("nan")}
        for s, v in sorted(sub_acc.items())
    ]
    return {
        "per_seed_mean": per_seed,
        "loso_mean_accuracy": float(np.mean(per_seed)),
        "rows": avg_rows,
        "all_rows": all_rows,
    }


def loso_occipital_ensemble(X, y, sub, device, seed=0) -> dict:
    subjects = sorted(np.unique(sub).tolist())
    rows = []
    for held in subjects:
        te, tr = sub == held, sub != held
        probs_list = []
        for ch in (OZ, O1, O2):
            _, _, _, probs = train_cui_ch(
                X[tr, ch], y[tr], X[te, ch], y[te], device=device, seed=seed + ch,
            )
            probs_list.append(probs)
        avg = np.mean(np.stack(probs_list, axis=0), axis=0)
        pred = avg.argmax(axis=1)
        acc = float(accuracy_score(y[te], pred))
        f1 = float(f1_score(y[te], pred, average="macro", zero_division=0))
        rows.append({"subject": int(held), "n": int(te.sum()), "accuracy": acc, "macro_f1": f1})
        print(f"  EnsOcci sub={held:2d} acc={acc:.4f}")
    return {
        "loso_mean_accuracy": float(np.mean([r["accuracy"] for r in rows])),
        "loso_mean_macro_f1": float(np.mean([r["macro_f1"] for r in rows])),
        "rows": rows,
    }


def extract_feats(model, X, device, batch=64) -> np.ndarray:
    model = model.to(device)
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.tensor(X[i:i + batch, None], dtype=torch.float32, device=device)
            # match model dtype
            w = next(model.parameters())
            if w.dtype == torch.float64:
                xb = xb.double()
            outs.append(model.features(xb).float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def fewshot_finetune_fc(model, X_cal, y_cal, device, steps=80, lr=1e-2):
    """Fine-tune only the final linear layer on K-shot cal set."""
    model = model.to(device)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.fc.parameters():
        p.requires_grad = True
    opt = torch.optim.Adam(model.fc.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    xb = torch.tensor(X_cal[:, None], dtype=torch.float32, device=device)
    yb = torch.tensor(y_cal, dtype=torch.long, device=device)
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        # forward without logprob
        model.return_logprob = False
        loss = crit(model(xb), yb)
        loss.backward()
        opt.step()
    model.eval()
    for p in model.parameters():
        p.requires_grad = True
    return model


def fewshot_loso(X, y, sub, device, K_list=(5, 10, 20), seeds=(0, 1, 2)) -> dict:
    """
    For each held-out subject: train ICNN on other subjects, then
    (a) LR probe and (b) FC fine-tune on K samples/class; eval on rest.
    """
    subjects = sorted(np.unique(sub).tolist())
    results = {("lr", K): [] for K in K_list}
    results.update({("ft", K): [] for K in K_list})
    for seed in seeds:
        for held in subjects:
            te, tr = sub == held, sub != held
            model, _, _ = train_icnn(X[tr], y[tr], X[te], y[te], device=device, seed=seed)
            Xte = X[te]
            y_all = y[te]
            idx0 = np.where(y_all == 0)[0]
            idx1 = np.where(y_all == 1)[0]
            rng = np.random.default_rng(seed * 100 + held)
            F_all = extract_feats(model, Xte, device)
            for K in K_list:
                if len(idx0) < K + 5 or len(idx1) < K + 5:
                    k0 = min(K, max(1, len(idx0) - 5))
                    k1 = min(K, max(1, len(idx1) - 5))
                else:
                    k0 = k1 = K
                c0 = rng.choice(idx0, size=k0, replace=False)
                c1 = rng.choice(idx1, size=k1, replace=False)
                cal = np.concatenate([c0, c1])
                mask = np.ones(len(y_all), dtype=bool)
                mask[cal] = False
                if mask.sum() < 8:
                    continue

                # (a) logistic regression probe
                clf = LogisticRegression(max_iter=2000, class_weight="balanced")
                clf.fit(F_all[cal], y_all[cal])
                pred = clf.predict(F_all[mask])
                acc = float(accuracy_score(y_all[mask], pred))
                f1 = float(f1_score(y_all[mask], pred, average="macro", zero_division=0))
                results[("lr", K)].append({
                    "subject": int(held), "seed": seed, "K": K, "method": "lr",
                    "n_cal": int(len(cal)), "n_test": int(mask.sum()),
                    "accuracy": acc, "macro_f1": f1,
                })
                print(f"  fewshot-lr K={K} seed={seed} sub={held:2d} acc={acc:.4f}", flush=True)

                # (b) fine-tune FC only
                import copy
                m2 = copy.deepcopy(model)
                m2 = fewshot_finetune_fc(m2, Xte[cal], y_all[cal], device)
                with torch.no_grad():
                    xt = torch.tensor(Xte[mask, None], dtype=torch.float32, device=device)
                    m2.return_logprob = False
                    pred2 = m2(xt).argmax(1).cpu().numpy()
                acc2 = float(accuracy_score(y_all[mask], pred2))
                f12 = float(f1_score(y_all[mask], pred2, average="macro", zero_division=0))
                results[("ft", K)].append({
                    "subject": int(held), "seed": seed, "K": K, "method": "ft",
                    "n_cal": int(len(cal)), "n_test": int(mask.sum()),
                    "accuracy": acc2, "macro_f1": f12,
                })
                print(f"  fewshot-ft K={K} seed={seed} sub={held:2d} acc={acc2:.4f}", flush=True)

    summary = {}
    for key, rows in results.items():
        method, K = key
        name = f"{method}_K{K}"
        if not rows:
            summary[name] = {"loso_mean_accuracy": float("nan"), "rows": []}
            continue
        by_sub = {}
        for r in rows:
            by_sub.setdefault(r["subject"], []).append(r["accuracy"])
        mean_acc = float(np.mean([np.mean(v) for v in by_sub.values()]))
        mean_f1 = float(np.mean([r["macro_f1"] for r in rows]))
        summary[name] = {
            "loso_mean_accuracy": mean_acc,
            "loso_mean_macro_f1": mean_f1,
            "rows": rows,
        }
        print(f"  >>> LOSO-fewshot-{name} mean acc={mean_acc:.4f}", flush=True)
    return summary


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", type=Path, default=REPO / "dataset.mat")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--skip-ensemble", action="store_true")
    ap.add_argument("--skip-fewshot", action="store_true")
    ap.add_argument("--skip-zeroshot", action="store_true",
                    help="Reuse prior boost_summary.json LOSO; only run holdout/fewshot")
    ap.add_argument("--K", type=int, nargs="+", default=[5, 10, 20])
    args = ap.parse_args()

    out = REPO / "paper" / "eval_outputs" / "dataset_mat_cnn"
    out.mkdir(parents=True, exist_ok=True)
    art = ROOT / "packages" / "model" / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} mat={args.mat}", flush=True)

    eeg, y, sub = load_dataset_mat(args.mat)
    X = eeg.astype(np.float32)  # raw as in Cui papers
    print(f"raw {X.shape} labels={np.bincount(y)} subjects={sorted(np.unique(sub))}", flush=True)

    summary: dict = {"dataset": "dataset.mat", "protocol_notes": {}}

    # ── Phase 1a: InterpretableCNN multi-seed LOSO ───────────────────
    if args.skip_zeroshot and (out / "boost_summary.json").exists():
        prev = json.loads((out / "boost_summary.json").read_text(encoding="utf-8"))
        icnn = {
            "loso_mean_accuracy": prev["interpretable_cnn_zeroshot"]["loso_mean_accuracy"],
            "per_seed_mean": prev["interpretable_cnn_zeroshot"].get("per_seed_mean", []),
            "rows": [],
        }
        summary["interpretable_cnn_zeroshot"] = prev["interpretable_cnn_zeroshot"]
        if "occipital_ensemble_zeroshot" in prev:
            summary["occipital_ensemble_zeroshot"] = prev["occipital_ensemble_zeroshot"]
        print(f"Reused zero-shot LOSO={icnn['loso_mean_accuracy']:.4f}", flush=True)
    else:
        print("\n=== Zero-shot InterpretableCNN LOSO (multi-seed) ===", flush=True)
        icnn = loso_icnn(X, y, sub, device, seeds=tuple(args.seeds))
        summary["interpretable_cnn_zeroshot"] = {
            "loso_mean_accuracy": icnn["loso_mean_accuracy"],
            "per_seed_mean": icnn["per_seed_mean"],
        }
        write_csv(out / "boost_loso_icnn.csv", icnn["rows"], ["subject", "n", "accuracy", "macro_f1"])
        print(f"ICNN multi-seed LOSO mean={icnn['loso_mean_accuracy']:.4f}", flush=True)

    # ── Holdout 10+11 ICNN (FIXED seed — no test-driven seed shopping) ──
    print("\n=== Holdout subjects 10+11 InterpretableCNN (fixed seed=0; report all seeds) ===", flush=True)
    te = np.isin(sub, [10, 11])
    tr = ~te
    holdout_by_seed = []
    for seed in args.seeds:
        model_s, acc_s, pred_s = train_icnn(X[tr], y[tr], X[te], y[te], device=device, seed=seed)
        f1_s = float(f1_score(y[te], pred_s, average="macro", zero_division=0))
        holdout_by_seed.append({"seed": seed, "accuracy": acc_s, "macro_f1": f1_s})
        print(f"  holdout seed={seed} acc={acc_s:.4f} F1={f1_s:.4f}", flush=True)
    # Deploy uses pre-registered seed 0 only (no selection on test accuracy)
    hold_seed = 0
    model, acc, pred = train_icnn(X[tr], y[tr], X[te], y[te], device=device, seed=hold_seed)
    f1 = float(f1_score(y[te], pred, average="macro", zero_division=0))
    report = classification_report(y[te], pred, target_names=LABELS, digits=4, zero_division=0)
    cm = confusion_matrix(y[te], pred, labels=[0, 1]).tolist()
    torch.save(model.state_dict(), art / "eegnet_sadt_best.pt")
    meta = {
        "architecture": "interpretable_cnn",
        "n_channels": 30,
        "n_times": 384,
        "sfreq": SFREQ,
        "channels": CH30,
        "n_classes": 2,
        "label_map": {"0": "Alert", "1": "EarlyFatigue"},
        "bandpass": False,
        "zscore": False,
        "train_subjects": sorted(int(s) for s in np.unique(sub[tr])),
        "test_subjects": [10, 11],
        "test_accuracy": acc,
        "test_macro_f1": f1,
        "holdout_seed": hold_seed,
        "holdout_seed_selection": "fixed_seed_0_no_test_shopping",
        "holdout_all_seeds": holdout_by_seed,
        "loso_mean_accuracy": icnn["loso_mean_accuracy"],
        "loso_per_seed": icnn["per_seed_mean"],
        "weights": "eegnet_sadt_best.pt",
        "paper_protocol": {"lr": 1e-3, "batch": 50, "epochs": 11, "dtype": "float64_train"},
    }
    (art / "eegnet_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    summary["interpretable_cnn_holdout_10_11"] = {
        "test_accuracy": acc, "test_macro_f1": f1, "cm": cm, "report": report,
        "seed": hold_seed, "all_seeds": holdout_by_seed,
        "note": "Deploy/checkpoint uses fixed seed 0; all seeds reported without selection on test.",
    }
    print(f"holdout FIXED seed={hold_seed} acc={acc:.4f} F1={f1:.4f}\n{report}", flush=True)

    # ── Phase 1b: occipital ensemble ─────────────────────────────────
    if not args.skip_ensemble:
        print("\n=== Zero-shot occipital ensemble Oz+O1+O2 ===")
        ens = loso_occipital_ensemble(X, y, sub, device, seed=0)
        summary["occipital_ensemble_zeroshot"] = {
            "loso_mean_accuracy": ens["loso_mean_accuracy"],
            "loso_mean_macro_f1": ens["loso_mean_macro_f1"],
        }
        write_csv(out / "boost_loso_occipital_ens.csv", ens["rows"],
                  ["subject", "n", "accuracy", "macro_f1"])
        print(f"EnsOcci LOSO mean={ens['loso_mean_accuracy']:.4f}")

    # ── Phase 2: few-shot ────────────────────────────────────────────
    if not args.skip_fewshot:
        print("\n=== Few-shot LOSO (LR probe + FC fine-tune) ===", flush=True)
        few = fewshot_loso(X, y, sub, device, K_list=tuple(args.K), seeds=(0, 1, 2))
        summary["fewshot"] = {}
        for name, block in few.items():
            summary["fewshot"][name] = {
                "loso_mean_accuracy": block["loso_mean_accuracy"],
                "loso_mean_macro_f1": block.get("loso_mean_macro_f1"),
            }
            write_csv(
                out / f"boost_loso_fewshot_{name}.csv",
                block["rows"],
                ["subject", "seed", "K", "method", "n_cal", "n_test", "accuracy", "macro_f1"],
            )

    # ── Write summary ────────────────────────────────────────────────
    lines = [
        "SADT boost evaluation (dataset.mat only)\n",
        f"InterpretableCNN zero-shot LOSO (mean over seeds {args.seeds}): "
        f"{icnn['loso_mean_accuracy']:.4f}\n",
        f"InterpretableCNN holdout 10+11: {acc:.4f} (macro-F1 {f1:.4f})\n",
    ]
    if "occipital_ensemble_zeroshot" in summary:
        lines.append(
            f"Occipital ensemble Oz+O1+O2 LOSO: "
            f"{summary['occipital_ensemble_zeroshot']['loso_mean_accuracy']:.4f}\n"
        )
    if "fewshot" in summary:
        lines.append("\nFew-shot (LOSO-fewshot): LR probe / FC fine-tune on frozen ICNN\n")
        for k, v in summary["fewshot"].items():
            lines.append(f"  {k}: mean acc={v['loso_mean_accuracy']:.4f}\n")
        best_k = max(summary["fewshot"].items(), key=lambda kv: kv[1]["loso_mean_accuracy"] or 0)
        lines.append(f"\nBest few-shot: {best_k[0]} @ {best_k[1]['loso_mean_accuracy']:.4f}\n")
        if (best_k[1]["loso_mean_accuracy"] or 0) >= 0.85:
            lines.append("VERDICT: reached >=85% under few-shot protocol.\n")
        else:
            lines.append(
                "VERDICT: few-shot improved over zero-shot; "
                f"best={best_k[1]['loso_mean_accuracy']:.3f} "
                "(85% may need larger K or stronger adaptation).\n"
            )
    lines.append(
        "\nNote: zero-shot published ICNN ~78.35%; Oz CompactCNN ~73%. "
        "Do not claim 85% as zero-shot unless measured.\n"
    )
    text = "".join(lines)
    (out / "boost_summary.txt").write_text(text, encoding="utf-8")
    (out / "boost_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # also refresh main summary.txt with boost highlight
    (out / "summary.txt").write_text(
        f"Deploy: InterpretableCNN\n"
        f"LOSO multi-seed={icnn['loso_mean_accuracy']:.4f}\n"
        f"Holdout 10+11={acc:.4f}\n\n{report}\n"
        f"See boost_summary.txt for ensemble + few-shot.\n",
        encoding="utf-8",
    )
    print("\n" + text)
    print(f"Wrote {out / 'boost_summary.txt'} and {art / 'eegnet_sadt_best.pt'}")


if __name__ == "__main__":
    main()
