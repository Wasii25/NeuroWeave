"""MEFAR dataset loader (NeuroSky 1-ch / band-power features)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

BAND_COLS = [
    "Delta", "Theta", "Alpha1", "Alpha2",
    "Beta1", "Beta2", "Gamma1", "Gamma2",
]
OPTIONAL_COLS = ["Attention", "Meditation"]
FEATURE_COLS = BAND_COLS + OPTIONAL_COLS


def find_mefar_root(root: str | Path) -> Path:
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(
            f"MEFAR dir not found: {root}. Download from "
            "https://data.mendeley.com/datasets/z3g26tphnv/5 and extract to data/mefar/"
        )
    if any(root.rglob("*.csv")):
        return root
    raise FileNotFoundError(f"No CSV files under {root}")


def _subject_from_name(path: Path) -> str:
    stem = path.stem
    m = re.search(r"(?:subject|sub|participant|p)[_\-]?(\d+)", stem, re.I)
    if m:
        return m.group(1)
    m = re.search(r"(\d+)", stem)
    return m.group(1) if m else stem


def _session_from_name(path: Path) -> str:
    low = path.stem.lower() + "/" + str(path.parent).lower()
    if "morning" in low or "_am" in low:
        return "morning"
    if "evening" in low or "night" in low or "_pm" in low:
        return "evening"
    return path.parent.name


def load_feature_tables(mefar_dir: str | Path, prefer: str = "MID") -> pd.DataFrame:
    """
    Load MEFAR preprocessed CSVs (band powers + class).
    prefer: DOWN | MID | UP corresponding to 1 / 32 / 64 Hz feature rates.
    """
    root = find_mefar_root(mefar_dir)
    prefer = prefer.upper()
    all_csv = sorted(Path(root).rglob("*.csv"))
    if prefer in ("DOWN", "MID", "UP"):
        filtered = [p for p in all_csv if prefer.lower() in str(p).lower()]
        if filtered:
            all_csv = filtered
    if not all_csv:
        raise FileNotFoundError(f"No MEFAR CSV under {root}")

    frames = []
    for p in all_csv:
        try:
            df = pd.read_csv(p)
        except Exception:
            continue
        cols_lower = {c.lower(): c for c in df.columns}
        class_col = None
        for key in ("class", "label", "y", "fatigue"):
            if key in cols_lower:
                class_col = cols_lower[key]
                break
        if class_col is None:
            continue
        feat_map = {}
        for want in FEATURE_COLS:
            if want.lower() in cols_lower:
                feat_map[want] = cols_lower[want.lower()]
        if len([c for c in BAND_COLS if c in feat_map]) < 4:
            continue
        sub = df.copy()
        sub["subject"] = _subject_from_name(p)
        sub["session"] = _session_from_name(p)
        sub["source_file"] = p.name
        sub["y"] = pd.to_numeric(sub[class_col], errors="coerce").fillna(0).astype(int).clip(0, 1)
        for want in FEATURE_COLS:
            if want in feat_map:
                sub[want] = pd.to_numeric(sub[feat_map[want]], errors="coerce")
            else:
                sub[want] = 0.0
        frames.append(sub[FEATURE_COLS + ["y", "subject", "session", "source_file"]])

    if not frames:
        raise RuntimeError(
            f"Could not parse MEFAR feature CSVs under {root}. "
            "Expected columns like Delta, Theta, ..., class."
        )
    out = pd.concat(frames, ignore_index=True)
    out = out.dropna(subset=["y"])
    out["y"] = out["y"].astype(np.int64)
    return out


def features_to_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return X (N, F), y (N,), subject_ids (N,) as int codes."""
    cols = [c for c in FEATURE_COLS if c in df.columns]
    X = df[cols].to_numpy(dtype=np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    y = df["y"].to_numpy(dtype=np.int64)
    subjects = df["subject"].astype(str).to_numpy()
    uniq = sorted(set(subjects.tolist()))
    smap = {s: i for i, s in enumerate(uniq)}
    sub_i = np.array([smap[s] for s in subjects], dtype=np.int64)
    return X, y, sub_i


def synthesize_windows_from_bands(
    df: pd.DataFrame,
    *,
    sfreq: float = 256.0,
    window_s: float = 3.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    When raw EEG is unavailable, synthesize approximate 1-ch waveforms from
    NeuroSky band powers so CNN/BiLSTM can train end-to-end.
    Proxy only — meta must disclose waveform_source=synthesized_from_bands.
    """
    rng = np.random.default_rng(seed)
    n_times = int(round(sfreq * window_s))
    t = np.arange(n_times, dtype=np.float32) / sfreq
    bands = {
        "Delta": 2.0,
        "Theta": 6.0,
        "Alpha1": 9.0,
        "Alpha2": 11.0,
        "Beta1": 16.0,
        "Beta2": 24.0,
        "Gamma1": 35.0,
        "Gamma2": 45.0,
    }
    xs, ys, subs = [], [], []
    subjects = df["subject"].astype(str).to_numpy()
    uniq = sorted(set(subjects.tolist()))
    smap = {s: i for i, s in enumerate(uniq)}

    for _, row in df.iterrows():
        sig = np.zeros(n_times, dtype=np.float32)
        for name, f0 in bands.items():
            amp = float(row.get(name, 0.0) or 0.0)
            amp = max(amp, 0.0) ** 0.5
            phase = float(rng.uniform(0, 2 * np.pi))
            sig += amp * np.sin(2 * np.pi * f0 * t + phase)
        sig += 0.01 * rng.standard_normal(n_times).astype(np.float32)
        if float(np.std(sig)) > 1e-8:
            sig = (sig - sig.mean()) / (sig.std() + 1e-8)
        xs.append(sig.astype(np.float32))
        ys.append(int(row["y"]))
        subs.append(smap[str(row["subject"])])

    return np.stack(xs, axis=0), np.asarray(ys, dtype=np.int64), np.asarray(subs, dtype=np.int64)
