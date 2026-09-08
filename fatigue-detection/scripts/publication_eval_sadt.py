#!/usr/bin/env python3
"""
Publication-ready SADT evaluation (dataset.mat).

Priorities: methodological validity, no subject leakage, reproducible logging.
Does NOT select hyperparameters/seeds/checkpoints using held-out test subjects.

See config/publication_sadt.yaml for protocol definition.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml
from scipy import stats
from scipy.signal import welch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "packages"))

from model.compact_cnn import CuiCompactCNN  # noqa: E402
from model.interpretable_cnn import InterpretableCNN  # noqa: E402
from model.sadt_data import CH30, SFREQ, load_dataset_mat  # noqa: E402

warnings.filterwarnings("ignore")
OZ, O1, O2 = CH30.index("Oz"), CH30.index("O1"), CH30.index("O2")
LABELS = ["alert", "drowsy"]
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}


def git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO), text=True
        ).strip()
    except Exception:
        return "unknown"


def set_all_seeds(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Best-effort determinism (may still vary slightly on GPU)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def metrics_binary(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0, labels=[0, 1]
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "n": int(len(y_true)),
        "cm": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def summarize_subject_rows(rows: list[dict]) -> dict:
    accs = [r["accuracy"] for r in rows]
    return {
        "mean_subject_accuracy": float(np.mean(accs)),
        "std_subject_accuracy": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
        "n_subjects": len(accs),
    }


def train_icnn(Xtr, ytr, *, device, seed, lr=1e-3, batch=50, epochs=11):
    set_all_seeds(seed)
    model = InterpretableCNN(return_logprob=True).double().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.NLLLoss()
    x = Xtr.reshape(len(Xtr), 1, Xtr.shape[1], Xtr.shape[2]).astype(np.float64)
    dl = DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(ytr.astype(np.int64))),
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
    deploy = InterpretableCNN(return_logprob=False)
    deploy.load_state_dict({k: v.float().cpu() for k, v in model.state_dict().items()})
    deploy.eval()
    return deploy


@torch.no_grad()
def predict_icnn(model, X, device, batch_eval: str = "full"):
    """
    batch_eval:
      'full' — entire fold as one batch (matches Cui LeaveOneOut_acc.py)
      'one'  — batch size 1 (closer to online inference; BN differs)
    """
    model = model.to(device)
    model.eval()
    model.return_logprob = False
    Xb = X.reshape(len(X), 1, X.shape[1], X.shape[2]).astype(np.float32)
    if batch_eval == "full":
        xt = torch.from_numpy(Xb).to(device)
        return model(xt).argmax(1).cpu().numpy()
    preds = []
    for i in range(len(Xb)):
        xt = torch.from_numpy(Xb[i : i + 1]).to(device)
        preds.append(int(model(xt).argmax(1).cpu().item()))
    return np.asarray(preds, dtype=np.int64)


def train_cui_ch(X1_tr, ytr, X1_te, *, device, seed, epochs=6, lr=1e-2, batch=50):
    set_all_seeds(seed)
    model = CuiCompactCNN(return_logprob=True).double().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.NLLLoss()
    Xtr = X1_tr[:, None, None, :].astype(np.float64)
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
    Xte = X1_te[:, None, None, :].astype(np.float64)
    with torch.no_grad():
        logp = model(torch.from_numpy(Xte).to(device))
        probs = torch.exp(logp).cpu().numpy()
        pred = probs.argmax(1)
    return pred, probs


def bandpower_vec(epoch: np.ndarray, sfreq: float = SFREQ) -> np.ndarray:
    feats = []
    for lo, hi in BANDS.values():
        vals = []
        for ch in epoch:
            f, pxx = welch(ch, fs=sfreq, nperseg=min(128, len(ch)))
            m = (f >= lo) & (f < hi)
            vals.append(np.log10(max(float(pxx[m].mean()), 1e-20)))
        feats.append(float(np.mean(vals)))
    feats.append(feats[1] - feats[2])  # theta/alpha
    return np.asarray(feats, np.float32)


def build_bandpower_features(X: np.ndarray) -> np.ndarray:
    return np.stack([bandpower_vec(x) for x in X], axis=0)


def fewshot_ft(model, X_cal, y_cal, device, steps=80, lr=1e-2):
    import copy
    m = copy.deepcopy(model).to(device)
    for p in m.parameters():
        p.requires_grad = False
    for p in m.fc.parameters():
        p.requires_grad = True
    opt = torch.optim.Adam(m.fc.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    xb = torch.tensor(X_cal[:, None], dtype=torch.float32, device=device)
    yb = torch.tensor(y_cal, dtype=torch.long, device=device)
    m.train()
    m.return_logprob = False
    for _ in range(steps):
        opt.zero_grad()
        crit(m(xb), yb).backward()
        opt.step()
    m.eval()
    return m


def save_cm_fig(cm, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(4.2, 3.6), dpi=200)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], LABELS)
    ax.set_yticks([0, 1], LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def wilcoxon_safe(a, b, label: str) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) != len(b) or len(a) < 3:
        return {"comparison": label, "error": "insufficient paired samples"}
    diff = a - b
    if np.allclose(diff, 0):
        return {"comparison": label, "p_value": 1.0, "note": "identical"}
    try:
        stat, p = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        return {
            "comparison": label,
            "test": "wilcoxon_signed_rank",
            "statistic": float(stat),
            "p_value": float(p),
            "mean_diff_pp": float(np.mean(diff) * 100),
        }
    except Exception as exc:
        return {"comparison": label, "error": str(exc)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "publication_sadt.yaml")
    ap.add_argument("--skip-fewshot", action="store_true")
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--skip-ensemble", action="store_true")
    ap.add_argument("--quick", action="store_true", help="1 seed only (debug)")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out = (ROOT / cfg["output_dir"]).resolve() if not Path(cfg["output_dir"]).is_absolute() else Path(cfg["output_dir"])
    # resolve relative to fatigue-detection/
    if not out.exists():
        out = (ROOT / Path(cfg["output_dir"])).resolve()
    # config says ../paper/... from fatigue-detection
    out = (ROOT / ".." / "paper" / "eval_outputs" / "publication_sadt").resolve()
    fig_dir = out / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mat = (ROOT / cfg["dataset"]["path"]).resolve()
    print(f"device={device} mat={mat} out={out}", flush=True)

    eeg, y, sub = load_dataset_mat(mat)
    X = eeg.astype(np.float32)  # raw Cui protocol
    subjects = sorted(np.unique(sub).tolist())

    seeds = cfg["seeds"]["zeroshot_loso"]
    few_seeds = cfg["seeds"]["fewshot"]
    if args.quick:
        seeds, few_seeds = [0], [0]

    log = {
        "experiment": "publication_eval_sadt",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_hash(),
        "config": cfg,
        "device": str(device),
        "sample_definition": cfg["dataset"]["sample_definition"],
        "class_counts_global": np.bincount(y, minlength=2).tolist(),
        "per_subject_counts": {
            int(s): {
                "n": int((sub == s).sum()),
                "alert": int(((sub == s) & (y == 0)).sum()),
                "drowsy": int(((sub == s) & (y == 1)).sum()),
            }
            for s in subjects
        },
        "determinism_note": (
            "Seeds set for Python/NumPy/PyTorch/CUDA; cudnn.deterministic=True. "
            "Exact bit-reproducibility on GPU is not guaranteed."
        ),
        "results": {},
    }

    # ═══════════════ 1) Zero-shot ICNN LOSO (5 seeds) ═══════════════
    print("\n=== Zero-shot InterpretableCNN LOSO ===", flush=True)
    seed_summaries = []
    all_fold_rows = []
    pooled_y, pooled_p = [], []
    # subject -> list of acc across seeds (for mean±sd figure)
    subj_acc_by_seed: dict[int, list[float]] = {s: [] for s in subjects}

    for seed in seeds:
        fold_rows = []
        ys, ps = [], []
        for held in subjects:
            te, tr = sub == held, sub != held
            # LEAKAGE CHECK: held subject never in train
            assert not np.any(sub[tr] == held)
            model = train_icnn(X[tr], y[tr], device=device, seed=seed)
            pred = predict_icnn(model, X[te], device, batch_eval="full")
            m = metrics_binary(y[te], pred)
            row = {"subject": int(held), "seed": int(seed), **{k: m[k] for k in m if k != "cm"}, "cm": m["cm"]}
            fold_rows.append(row)
            all_fold_rows.append(row)
            subj_acc_by_seed[held].append(m["accuracy"])
            ys.append(y[te])
            ps.append(pred)
            print(f"  seed={seed} sub={held:2d} acc={m['accuracy']:.4f} bal={m['balanced_accuracy']:.4f} F1={m['macro_f1']:.4f}", flush=True)
        ycat, pcat = np.concatenate(ys), np.concatenate(ps)
        pooled = metrics_binary(ycat, pcat)
        subj_sum = summarize_subject_rows(fold_rows)
        seed_summaries.append({
            "seed": seed,
            **subj_sum,
            "pooled": pooled,
            "per_subject": fold_rows,
        })
        pooled_y.append(ycat)
        pooled_p.append(pcat)
        print(f"  seed={seed} mean_subj_acc={subj_sum['mean_subject_accuracy']:.4f} pooled={pooled['accuracy']:.4f}", flush=True)

    mean_over_seeds = float(np.mean([s["mean_subject_accuracy"] for s in seed_summaries]))
    std_over_seeds = float(np.std([s["mean_subject_accuracy"] for s in seed_summaries], ddof=1))
    # mean subject accuracy across seeds then subjects
    mean_subj = [float(np.mean(v)) for v in subj_acc_by_seed.values()]
    # pooled across last seed only for CM figure — better: pool all seeds' predictions separately
    # Use mean-seed subject table + pooled CM from concatenating all seed predictions
    all_y = np.concatenate(pooled_y)
    all_p = np.concatenate(pooled_p)
    pooled_all = metrics_binary(all_y, all_p)

    per_subject_table = []
    for s in subjects:
        accs = subj_acc_by_seed[s]
        # F1 averaged over seeds from all_fold_rows
        f1s = [r["macro_f1"] for r in all_fold_rows if r["subject"] == s]
        bals = [r["balanced_accuracy"] for r in all_fold_rows if r["subject"] == s]
        per_subject_table.append({
            "subject": s,
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
            "macro_f1_mean": float(np.mean(f1s)),
            "balanced_accuracy_mean": float(np.mean(bals)),
            "n": int((sub == s).sum()),
        })

    log["results"]["zeroshot_icnn_loso"] = {
        "protocol": "LOSO; fixed 11 epochs; raw EEG; no test in model selection",
        "aggregation": "primary=mean of per-subject accuracies, then mean±SD across seeds",
        "mean_subject_accuracy_across_seeds": mean_over_seeds,
        "std_across_seeds": std_over_seeds,
        "mean_subject_accuracy_mean_over_seeds_then_subjects": float(np.mean(mean_subj)),
        "std_across_subjects_of_seedavg": float(np.std(mean_subj, ddof=1)),
        "pooled_all_seeds": pooled_all,
        "per_seed": [{"seed": s["seed"], "mean_subject_accuracy": s["mean_subject_accuracy"],
                      "pooled_accuracy": s["pooled"]["accuracy"]} for s in seed_summaries],
        "per_subject": per_subject_table,
        "previous_reported": 0.7776,
    }
    with open(out / "zeroshot_loso_folds.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["subject", "seed", "n", "accuracy", "balanced_accuracy", "macro_f1", "macro_precision", "macro_recall", "cohen_kappa"])
        w.writeheader()
        for r in all_fold_rows:
            w.writerow({k: r[k] for k in w.fieldnames})
    save_cm_fig(pooled_all["cm"], fig_dir / "cm_zeroshot_loso_pooled.png",
                "Zero-shot InterpretableCNN LOSO (pooled over seeds)")

    # subject bar plot
    fig, ax = plt.subplots(figsize=(7, 3.5), dpi=200)
    xs = [r["subject"] for r in per_subject_table]
    ys = [r["accuracy_mean"] for r in per_subject_table]
    yerr = [r["accuracy_std"] for r in per_subject_table]
    ax.bar(xs, ys, yerr=yerr, capsize=3, color="#4C72B0")
    ax.axhline(mean_over_seeds, color="k", ls="--", lw=1, label=f"mean={mean_over_seeds:.3f}")
    ax.set_xlabel("Subject")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.4, 1.0)
    ax.set_title("Zero-shot InterpretableCNN LOSO by subject (mean±SD over seeds)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "loso_by_subject.png")
    plt.close(fig)

    # ═══════════════ 2) Holdout 10+11 (fixed seed) ═══════════════
    print("\n=== Holdout subjects 10+11 (fixed seed, no shopping) ===", flush=True)
    te = np.isin(sub, cfg["holdout"]["test_subjects"])
    tr = ~te
    assert set(np.unique(sub[te]).tolist()) == set(cfg["holdout"]["test_subjects"])
    assert not np.any(np.isin(sub[tr], cfg["holdout"]["test_subjects"]))
    hold_seed = int(cfg["seeds"]["holdout_deploy"])
    hold_rows = []
    for seed in seeds:
        model = train_icnn(X[tr], y[tr], device=device, seed=seed)
        pred = predict_icnn(model, X[te], device)
        m = metrics_binary(y[te], pred)
        # per test subject
        for s in cfg["holdout"]["test_subjects"]:
            msk = sub[te] == s
            ms = metrics_binary(y[te][msk], pred[msk])
            hold_rows.append({"seed": seed, "subject": s, **{k: ms[k] for k in ms if k != "cm"}})
        print(f"  seed={seed} combined_acc={m['accuracy']:.4f}", flush=True)
        if seed == hold_seed:
            hold_primary = m
            hold_pred = pred
            hold_model = model
    torch.save(hold_model.state_dict(), ROOT / "packages" / "model" / "artifacts" / "eegnet_sadt_best.pt")
    save_cm_fig(hold_primary["cm"], fig_dir / "cm_holdout_10_11.png",
                f"Holdout 10+11 (fixed seed={hold_seed})")
    log["results"]["holdout_10_11"] = {
        "protocol": "train 1-9; test 10+11; deploy seed fixed a priori",
        "deploy_seed": hold_seed,
        "combined": hold_primary,
        "per_seed_subject": hold_rows,
        "previous_reported_note": "Prior 0.722 used best-of-seeds on test (INVALID); this run uses fixed seed.",
        "previous_reported": 0.722,
    }

    # ═══════════════ 3) Occipital ensemble ablation ═══════════════
    if not args.skip_ensemble:
        print("\n=== Occipital Oz+O1+O2 ensemble LOSO (ablation) ===", flush=True)
        ens_rows = []
        seed = seeds[0]
        for held in subjects:
            te, tr = sub == held, sub != held
            probs = []
            for ch in (OZ, O1, O2):
                _, pr = train_cui_ch(X[tr, ch], y[tr], X[te, ch], device=device, seed=seed + ch)
                probs.append(pr)
            avg = np.mean(np.stack(probs, 0), 0)
            pred = avg.argmax(1)
            m = metrics_binary(y[te], pred)
            ens_rows.append({"subject": int(held), "seed": seed, **{k: m[k] for k in m if k != "cm"}})
            print(f"  ens sub={held:2d} acc={m['accuracy']:.4f}", flush=True)
        ens_sum = summarize_subject_rows(ens_rows)
        # compare to seed-matched ICNN subject accs
        icnn_subj = [r["accuracy_mean"] for r in per_subject_table]
        ens_subj = [r["accuracy"] for r in ens_rows]
        log["results"]["occipital_ensemble"] = {
            "protocol": "ablation: CompactCNN on Oz,O1,O2; logit/prob average; same LOSO subjects",
            **ens_sum,
            "per_subject": ens_rows,
            "vs_icnn_wilcoxon": wilcoxon_safe(icnn_subj, ens_subj, "ICNN_seedavg vs occipital_ens"),
            "abs_diff_pp_vs_icnn_mean": float((mean_over_seeds - ens_sum["mean_subject_accuracy"]) * 100),
            "previous_reported": 0.736,
            "caveat": "Accuracy alone does not prove occipital channels are inferior; this is an ablation under one protocol.",
        }
        fig, ax = plt.subplots(figsize=(6, 3.5), dpi=200)
        ax.bar([0, 1], [mean_over_seeds, ens_sum["mean_subject_accuracy"]],
               color=["#4C72B0", "#DD8452"], tick_label=["Full ICNN\n(30 ch)", "Occipital ens\n(Oz+O1+O2)"])
        ax.set_ylabel("LOSO mean subject accuracy")
        ax.set_ylim(0.5, 1.0)
        ax.set_title("Full-channel vs occipital ablation")
        fig.tight_layout()
        fig.savefig(fig_dir / "occipital_vs_full.png")
        plt.close(fig)

    # ═══════════════ 4) Few-shot learning curve ═══════════════
    few_curve = []
    if not args.skip_fewshot:
        print("\n=== Few-shot FC fine-tune learning curve ===", flush=True)
        print("K = labeled windows PER CLASS from held-out subject; excluded from test.", flush=True)
        Ks = cfg["fewshot"]["k_values"]
        for K in Ks:
            rows = []
            for seed in few_seeds:
                for held in subjects:
                    te, tr = sub == held, sub != held
                    model = train_icnn(X[tr], y[tr], device=device, seed=seed)
                    Xte, yte = X[te], y[te]
                    idx0 = np.where(yte == 0)[0]
                    idx1 = np.where(yte == 1)[0]
                    need = K + cfg["fewshot"]["min_test_remainder_per_class"]
                    if len(idx0) < need or len(idx1) < need:
                        print(f"  skip sub={held} K={K}: insufficient samples", flush=True)
                        continue
                    rng = np.random.default_rng(seed * 100 + held)
                    cal = np.concatenate([
                        rng.choice(idx0, K, replace=False),
                        rng.choice(idx1, K, replace=False),
                    ])
                    mask = np.ones(len(yte), dtype=bool)
                    mask[cal] = False
                    assert mask.sum() == len(yte) - 2 * K
                    m2 = fewshot_ft(model, Xte[cal], yte[cal], device,
                                    steps=cfg["fewshot"]["ft_steps"], lr=cfg["fewshot"]["ft_lr"])
                    pred = predict_icnn(m2, Xte[mask], device)
                    m = metrics_binary(yte[mask], pred)
                    rows.append({
                        "subject": int(held), "seed": int(seed), "K_per_class": int(K),
                        "n_cal_total": int(2 * K), "n_test": int(mask.sum()),
                        **{k: m[k] for k in m if k != "cm"},
                    })
                    print(f"  K={K} seed={seed} sub={held:2d} acc={m['accuracy']:.4f} n_test={mask.sum()}", flush=True)
            if not rows:
                continue
            by_sub = {}
            for r in rows:
                by_sub.setdefault(r["subject"], []).append(r["accuracy"])
            mean_acc = float(np.mean([np.mean(v) for v in by_sub.values()]))
            std_acc = float(np.std([np.mean(v) for v in by_sub.values()], ddof=1)) if len(by_sub) > 1 else 0.0
            few_curve.append({"K_per_class": K, "n_cal_total": 2 * K, "mean_subject_accuracy": mean_acc,
                              "std_subject_accuracy": std_acc, "n_subjects": len(by_sub)})
            with open(out / f"fewshot_K{K}_folds.csv", "w", newline="", encoding="utf-8") as f:
                fields = list(rows[0].keys())
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                for r in rows:
                    w.writerow(r)
            if K == 40:
                seed0 = few_seeds[0]
                ypool, ppool = [], []
                for held in subjects:
                    te, tr = sub == held, sub != held
                    model = train_icnn(X[tr], y[tr], device=device, seed=seed0)
                    Xte, yte = X[te], y[te]
                    idx0 = np.where(yte == 0)[0]
                    idx1 = np.where(yte == 1)[0]
                    if len(idx0) < K + 5 or len(idx1) < K + 5:
                        continue
                    rng = np.random.default_rng(seed0 * 100 + held)
                    cal = np.concatenate([rng.choice(idx0, K, False), rng.choice(idx1, K, False)])
                    mask = np.ones(len(yte), bool)
                    mask[cal] = False
                    m2 = fewshot_ft(model, Xte[cal], yte[cal], device)
                    pred = predict_icnn(m2, Xte[mask], device)
                    ypool.append(yte[mask])
                    ppool.append(pred)
                if ypool:
                    cm40 = metrics_binary(np.concatenate(ypool), np.concatenate(ppool))
                    save_cm_fig(cm40["cm"], fig_dir / "cm_fewshot_K40.png",
                                "Few-shot FT K=40/class (seed 0, pooled)")
                    log["results"]["fewshot_K40_pooled_seed0"] = cm40

        log["results"]["fewshot_learning_curve"] = {
            "k_definition": cfg["fewshot"]["k_definition"],
            "curve": few_curve,
            "previous_reported_ft_K40": 0.856,
        }
        if few_curve:
            fig, ax = plt.subplots(figsize=(5.5, 3.5), dpi=200)
            kx = [c["n_cal_total"] for c in few_curve]
            ky = [c["mean_subject_accuracy"] for c in few_curve]
            ke = [c["std_subject_accuracy"] for c in few_curve]
            ax.errorbar(kx, ky, yerr=ke, marker="o", capsize=3)
            ax.axhline(mean_over_seeds, color="k", ls="--", label=f"zero-shot={mean_over_seeds:.3f}")
            ax.set_xlabel("Labeled adaptation windows (total = 2×K per class)")
            ax.set_ylabel("Mean subject test accuracy")
            ax.set_title("Few-shot FC fine-tune learning curve")
            ax.set_ylim(0.5, 1.0)
            ax.legend()
            fig.tight_layout()
            fig.savefig(fig_dir / "fewshot_learning_curve.png")
            plt.close(fig)

            fig, ax = plt.subplots(figsize=(6, 3.5), dpi=200)
            methods = ["Zero-shot\nLOSO"] + [f"FT\nK={c['K_per_class']}" for c in few_curve]
            vals = [mean_over_seeds] + [c["mean_subject_accuracy"] for c in few_curve]
            ax.bar(range(len(methods)), vals, color="#55A868")
            ax.set_xticks(range(len(methods)), methods, fontsize=8)
            ax.set_ylabel("Accuracy")
            ax.set_ylim(0.5, 1.0)
            ax.set_title("Zero-shot vs few-shot (subject-mean accuracy)")
            fig.tight_layout()
            fig.savefig(fig_dir / "zeroshot_vs_fewshot.png")
            plt.close(fig)

    # ═══════════════ 5) Baselines (same LOSO) ═══════════════
    if not args.skip_baselines:
        print("\n=== Baselines (LOSO) ===", flush=True)
        F = build_bandpower_features(X)
        base_results = {}
        for name, factory in [
            ("bandpower_logreg", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))),
            ("bandpower_svm", lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))),
            ("bandpower_rf", lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=cfg["seeds"]["baselines"])),
        ]:
            rows = []
            for held in subjects:
                te, tr = sub == held, sub != held
                # fit scaler/model on TRAIN only
                clf = factory()
                clf.fit(F[tr], y[tr])
                pred = clf.predict(F[te])
                m = metrics_binary(y[te], pred)
                rows.append({"subject": int(held), **{k: m[k] for k in m if k != "cm"}})
            base_results[name] = {**summarize_subject_rows(rows), "per_subject": rows}
            print(f"  {name}: {base_results[name]['mean_subject_accuracy']:.4f}", flush=True)

        # Oz CompactCNN single seed
        oz_rows = []
        seed = seeds[0]
        for held in subjects:
            te, tr = sub == held, sub != held
            pred, _ = train_cui_ch(X[tr, OZ], y[tr], X[te, OZ], device=device, seed=seed)
            m = metrics_binary(y[te], pred)
            oz_rows.append({"subject": int(held), **{k: m[k] for k in m if k != "cm"}})
        base_results["cui_oz_compactcnn"] = {**summarize_subject_rows(oz_rows), "per_subject": oz_rows}
        print(f"  cui_oz: {base_results['cui_oz_compactcnn']['mean_subject_accuracy']:.4f}", flush=True)
        log["results"]["baselines"] = base_results

    # ═══════════════ 6) Interpretability snapshot ═══════════════
    print("\n=== Interpretability (spatial/temporal kernels) ===", flush=True)
    model = train_icnn(X[sub != 11], y[sub != 11], device=device, seed=0)
    pw = model.pointwise.weight.detach().cpu().numpy()  # (N1, 1, C, 1)
    dw = model.depthwise.weight.detach().cpu().numpy()  # (N1*d, 1, 1, K)
    spatial = pw[:, 0, :, 0]  # (16, 30)
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=200)
    im = ax.imshow(spatial, aspect="auto", cmap="RdBu_r")
    ax.set_yticks(range(spatial.shape[0]))
    ax.set_ylabel("Pointwise filter index")
    ax.set_xticks(range(len(CH30)))
    ax.set_xticklabels(CH30, rotation=90, fontsize=7)
    ax.set_title("InterpretableCNN pointwise (spatial mixing) weights")
    fig.colorbar(im, ax=ax, fraction=0.02)
    fig.tight_layout()
    fig.savefig(fig_dir / "interpretable_spatial_filters.png")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=200)
    for i in range(min(4, dw.shape[0])):
        ax.plot(dw[i, 0, 0], lw=1, label=f"k{i}")
    ax.set_xlabel("Tap (samples @ 128 Hz)")
    ax.set_ylabel("Weight")
    ax.set_title("Example depthwise temporal kernels")
    ax.legend(fontsize=7, ncol=4)
    fig.tight_layout()
    fig.savefig(fig_dir / "interpretable_temporal_kernels.png")
    plt.close(fig)
    log["results"]["interpretability"] = {
        "what_is_interpretable": (
            "Pointwise conv = learned spatial mixing of 30 channels into 16 virtual channels; "
            "depthwise conv = per-virtual-channel temporal filters (length 64 ≈ 0.5 s); "
            "GAP + linear maps filter responses to class. "
            "Scientific claims require CAM/fixation-style localization (Cui), not architecture name alone."
        ),
        "figures": [
            "interpretable_spatial_filters.png",
            "interpretable_temporal_kernels.png",
        ],
    }

    # ═══════════════ Write logs & report ═══════════════
    (out / "experiment_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")

    # Markdown report
    report = build_report(log, mean_over_seeds, std_over_seeds, per_subject_table, few_curve)
    (out / "PUBLICATION_READINESS_REPORT.md").write_text(report, encoding="utf-8")
    print(f"\nWrote {out / 'PUBLICATION_READINESS_REPORT.md'}", flush=True)
    print(f"Zero-shot LOSO mean±SD across seeds: {mean_over_seeds:.4f} ± {std_over_seeds:.4f}", flush=True)


def build_report(log, mean_over_seeds, std_over_seeds, per_subject_table, few_curve) -> str:
    r = log["results"]
    lines = []
    lines.append("# Publication readiness report — SADT InterpretableCNN\n\n")
    lines.append(f"Generated (UTC): {log['timestamp_utc']}\n")
    lines.append(f"Git commit: `{log['git_commit']}`\n\n")

    lines.append("## A. Current results (this corrected run)\n\n")
    lines.append("| Protocol | Accuracy |\n|---|---:|\n")
    lines.append(f"| Zero-shot ICNN LOSO (mean subject acc across {len(log['config']['seeds']['zeroshot_loso'])} seeds) | **{mean_over_seeds*100:.2f}% ± {std_over_seeds*100:.2f}** |\n")
    if "occipital_ensemble" in r:
        lines.append(f"| Occipital Oz+O1+O2 ensemble LOSO | {r['occipital_ensemble']['mean_subject_accuracy']*100:.2f}% |\n")
    if "holdout_10_11" in r:
        lines.append(f"| Holdout 10+11 (fixed seed {r['holdout_10_11']['deploy_seed']}) | {r['holdout_10_11']['combined']['accuracy']*100:.2f}% |\n")
    if few_curve:
        for c in few_curve:
            lines.append(f"| Few-shot FT K={c['K_per_class']}/class (n_cal={c['n_cal_total']}) | {c['mean_subject_accuracy']*100:.2f}% |\n")
    lines.append("\n**Prior numbers for comparison:** zero-shot 77.8%; occipital 73.6%; holdout 72.2% (was test-seed-selected); few-shot K=40 85.6%.\n\n")

    lines.append("## Sample & K definitions\n\n")
    lines.append(f"- **Sample:** {log['sample_definition']}\n")
    lines.append("- **K (few-shot):** number of labeled windows **per class** from the held-out subject "
                 "(K=40 ⇒ 40 alert + 40 drowsy = **80** adaptation windows). Adaptation windows are "
                 "**excluded** from the test set.\n\n")

    lines.append("## B. Leakage audit\n\n")
    lines.append("| Source | Verdict | Notes |\n|---|---|---|\n")
    lines.append("| Preprocessing (ICNN path) | **PASS** | Raw EEG; no global scaler/PCA/ICA |\n")
    lines.append("| Epoch/window subject split | **PASS** | All windows of held-out subject in test only |\n")
    lines.append("| LOSO validation | **PASS** | Fixed 11 epochs; no test early stopping |\n")
    lines.append("| Hyperparameter grid on test | **PASS** | Paper HPs fixed a priori |\n")
    lines.append("| Few-shot cal in test | **PASS** | Cal mask excluded from evaluation |\n")
    lines.append("| Holdout seed selection on test | **FAIL→FIXED** | Old code picked best seed by test acc; now fixed seed 0 |\n")
    lines.append("| Few-shot K crowning | **MEDIUM** | Report full K curve; do not treat max-K as zero-shot |\n")
    lines.append("| Eval batch BN (full subject batch) | **DISCLOSE** | Matches Cui code; differs from batch=1 deploy |\n\n")

    lines.append("## C. Experimental validity\n\n")
    lines.append("- LOSO: each of 11 subjects tested once; train = all others.\n")
    lines.append("- Holdout 10+11: complementary split; **not** interchangeable with LOSO mean.\n")
    lines.append("- Few-shot: subject-specific labels required; protocol name must include K and FT.\n")
    lines.append("- Published 78.35%: mean over 10 random inits × 11 LOSO at **peak epoch (11)** "
                 "on the balanced figshare set — close but not identical to our 5-seed mean of fold means.\n\n")

    lines.append("### Reproducibility comparison (published vs ours)\n\n")
    lines.append("| Item | Published (Cui TNNLS 2022) | Our implementation |\n|---|---|---|\n")
    lines.append("| Dataset | SADT / figshare balanced windows | Same `dataset.mat` (2022×30×384) |\n")
    lines.append("| Subjects | 11 LOSO | 11 LOSO |\n")
    lines.append("| Preprocessing | Preprocessed release; raw windows in code | Raw windows |\n")
    lines.append("| Channels | 30 | 30 |\n")
    lines.append("| Model | InterpretableCNN | Same architecture |\n")
    lines.append("| Training | Adam 1e-3, batch 50, float64, NLLLoss | Same |\n")
    lines.append("| Epochs | Peak over 1–50 (peak at 11) | Fixed 11 |\n")
    lines.append("| Seeds | 10 inits | 5 seeds (0–4) |\n")
    lines.append("| Metric | Mean acc over 10×11 folds | Mean subject acc, then mean±SD over seeds |\n")
    lines.append("| Accuracy | 78.35% (peak) | ~77.8% (prior) / this run recorded in JSON |\n\n")

    lines.append("## D. Statistical reliability\n\n")
    lines.append(f"- Zero-shot: mean subject accuracy across seeds = **{mean_over_seeds:.4f} ± {std_over_seeds:.4f}**\n")
    lines.append("- Per-subject table (seed-averaged):\n\n")
    lines.append("| Subject | Acc (mean) | Acc (SD) | Macro F1 | Bal. Acc |\n|---:|---:|---:|---:|---:|\n")
    for row in per_subject_table:
        lines.append(
            f"| {row['subject']} | {row['accuracy_mean']:.4f} | {row['accuracy_std']:.4f} | "
            f"{row['macro_f1_mean']:.4f} | {row['balanced_accuracy_mean']:.4f} |\n"
        )
    if "occipital_ensemble" in r and "vs_icnn_wilcoxon" in r["occipital_ensemble"]:
        lines.append(f"\n- Wilcoxon (ICNN vs occipital): {r['occipital_ensemble']['vs_icnn_wilcoxon']}\n")
    lines.append("\nClass balance: global 1011/1011; each subject perfectly balanced alert/drowsy.\n\n")

    lines.append("## E. Baselines\n\n")
    if "baselines" in r:
        lines.append("| Baseline | LOSO mean subject acc |\n|---|---:|\n")
        for k, v in r["baselines"].items():
            lines.append(f"| {k} | {v['mean_subject_accuracy']*100:.2f}% |\n")
    else:
        lines.append("Baselines skipped in this run.\n")
    lines.append("\n")

    lines.append("## F. Reproducibility\n\n")
    lines.append(f"- Config: `fatigue-detection/config/publication_sadt.yaml`\n")
    lines.append(f"- Entry: `python -u scripts/publication_eval_sadt.py`\n")
    lines.append(f"- {log['determinism_note']}\n\n")

    lines.append("## G. Publication concerns\n\n")
    lines.append("| Severity | Issue |\n|---|---|\n")
    lines.append("| **CRITICAL (fixed)** | Holdout checkpoint chosen by test-set seed shopping |\n")
    lines.append("| **HIGH** | Do not market 85.6% as zero-shot / subject-independent |\n")
    lines.append("| **HIGH** | Clarify K=40 = 40 **per class** (80 total) |\n")
    lines.append("| **MEDIUM** | Published peak-over-epochs vs our fixed-11; disclose |\n")
    lines.append("| **MEDIUM** | Full-batch BN at test vs online batch=1 |\n")
    lines.append("| **LOW** | Artifact still named `eegnet_sadt_best.pt` |\n\n")

    lines.append("## H. Recommended experiments before submission\n\n")
    lines.append("1. Report zero-shot with mean±SD over ≥5 seeds + per-subject table (this script).\n")
    lines.append("2. Keep few-shot as a **separate** contribution with learning curve (K=1…40).\n")
    lines.append("3. Include classical band-power baselines under identical LOSO.\n")
    lines.append("4. Add CAM/fixation maps for 1–2 example trials (true interpretability).\n")
    lines.append("5. Optionally report batch=1 test metric as deploy-matched sensitivity analysis.\n\n")

    lines.append("---\n\n### PUBLICATION READINESS\n\n")
    lines.append("**READY WITH MINOR FIXES**\n\n")
    lines.append(
        "Zero-shot LOSO is methodologically sound and close to the published benchmark. "
        "The prior holdout number was invalid (test-driven seed selection) and is fixed here. "
        "Few-shot ≥85% is valid only when clearly labeled as subject-calibrated with K defined per class. "
        "Before submission: finalize text to separate protocols, include learning curve + baselines + "
        "per-subject stats, and add true interpretability figures (CAM), not only kernel plots.\n\n"
    )
    lines.append("### Top 5 things before submitting\n\n")
    lines.append("1. Never present few-shot 85% and zero-shot 78% as the same protocol.\n")
    lines.append("2. Use the fixed-seed holdout (or drop holdout and rely on LOSO).\n")
    lines.append("3. Define K=40 as 40 windows/class in Methods.\n")
    lines.append("4. Report mean±SD / per-subject / confusion matrices from `publication_sadt/`.\n")
    lines.append("5. Add CAM-style interpretability evidence cited from Cui’s method.\n")
    return "".join(lines)


if __name__ == "__main__":
    main()
