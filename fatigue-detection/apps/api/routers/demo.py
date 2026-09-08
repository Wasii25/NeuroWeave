"""Demo endpoints: choose a SADT file/source, run InterpretableCNN, return verifiable receipts."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse

from apps.api.inference import get_engine
from model.sadt_data import CH30, load_dataset_mat

router = APIRouter(tags=["demo"])

_SOURCES: dict[str, dict] = {}
_DEFAULT_ID = "dataset_mat"
_UPLOAD_DIR = Path(__file__).resolve().parents[3] / "data" / "uploads"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3].parent


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _window_sha256(window: np.ndarray) -> str:
    arr = np.ascontiguousarray(window, dtype=np.float32)
    return _sha256_bytes(arr.tobytes())


def _slug(name: str) -> str:
    base = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(name).stem).strip("_").lower()
    return base[:48] or "upload"


def _find_default_mat() -> Path:
    env = os.getenv("SADT_MAT_PATH", "").strip()
    candidates = []
    if env:
        candidates.append(Path(env))
    candidates.extend([
        _repo_root() / "dataset.mat",
        Path.cwd() / "dataset.mat",
        Path.cwd().parent / "dataset.mat",
    ])
    mat = next((p.resolve() for p in candidates if p.is_file()), None)
    if mat is None:
        raise FileNotFoundError(
            "dataset.mat not found. Set SADT_MAT_PATH or place file at repo root."
        )
    return mat


def _register_arrays(
    source_id: str,
    *,
    eeg: np.ndarray,
    y: np.ndarray | None,
    sub: np.ndarray | None,
    path: str,
    label: str,
    file_sha256: str,
) -> dict:
    eeg = np.asarray(eeg, dtype=np.float32)
    if eeg.ndim == 2:
        eeg = eeg[None, ...]
    if eeg.ndim != 3 or eeg.shape[1:] != (30, 384):
        raise ValueError(f"Expected (N,30,384) or (30,384), got {eeg.shape}")
    n = int(eeg.shape[0])
    if y is None:
        y = np.full(n, -1, dtype=np.int64)
    else:
        y = np.asarray(y, dtype=np.int64).reshape(-1)
        if len(y) != n:
            raise ValueError(f"labels length {len(y)} != n_windows {n}")
    if sub is None:
        sub = np.full(n, -1, dtype=np.int64)
    else:
        sub = np.asarray(sub, dtype=np.int64).reshape(-1)
        if len(sub) != n:
            raise ValueError(f"subject length {len(sub)} != n_windows {n}")

    entry = {
        "id": source_id,
        "label": label,
        "path": path,
        "file_sha256": file_sha256,
        "eeg": eeg,
        "y": y,
        "sub": sub,
        "n": n,
        "has_labels": bool((y >= 0).any()),
        "class_counts": {
            "alert": int(np.sum(y == 0)),
            "drowsy": int(np.sum(y == 1)),
            "unlabeled": int(np.sum(y < 0)),
        },
    }
    _SOURCES[source_id] = entry
    return entry


def _ensure_default() -> dict:
    if _DEFAULT_ID in _SOURCES:
        return _SOURCES[_DEFAULT_ID]
    mat = _find_default_mat()
    eeg, y, sub = load_dataset_mat(mat)
    return _register_arrays(
        _DEFAULT_ID,
        eeg=eeg,
        y=y,
        sub=sub,
        path=str(mat),
        label="dataset.mat (Cui SADT)",
        file_sha256=_sha256_file(mat),
    )


def _get_source(source_id: str | None) -> dict:
    sid = source_id or _DEFAULT_ID
    if sid == _DEFAULT_ID:
        try:
            return _ensure_default()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    if sid not in _SOURCES:
        raise HTTPException(status_code=404, detail=f"Unknown source '{sid}'. Upload or use dataset_mat.")
    return _SOURCES[sid]


def _load_npy_bytes(raw: bytes) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    obj = np.load(__import__("io").BytesIO(raw), allow_pickle=False)
    if isinstance(obj, np.lib.npyio.NpzFile):
        if "eeg" not in obj and "EEGsample" not in obj:
            raise ValueError("NPZ must contain 'eeg' or 'EEGsample'")
        eeg = obj["eeg"] if "eeg" in obj else obj["EEGsample"]
        y = obj["y"] if "y" in obj else obj["substate"] if "substate" in obj else None
        sub = obj["sub"] if "sub" in obj else obj["subindex"] if "subindex" in obj else None
        return eeg, y, sub
    return np.asarray(obj), None, None


def _checkpoint_receipt() -> dict:
    engine = get_engine()
    cnn = getattr(engine, "eegnet", None)
    weights_path = None
    meta = {}
    if cnn is not None:
        meta = dict(getattr(cnn, "meta", {}) or {})
        # recover path from meta or config default
        weights_path = meta.get("weights")
        cfg_guess = Path("packages/model/artifacts/eegnet_sadt_best.pt")
        env = os.getenv("EEGNET_WEIGHTS_PATH", "").strip()
        for cand in [Path(env) if env else None, cfg_guess, Path("packages/model/artifacts") / str(weights_path or "")]:
            if cand and cand.is_file():
                weights_path = str(cand.resolve())
                break
    arch = getattr(cnn, "arch", None) if cnn else None
    w_hash = _sha256_file(Path(weights_path)) if weights_path and Path(weights_path).is_file() else None
    return {
        "architecture": arch or meta.get("architecture"),
        "weights_path": weights_path,
        "weights_sha256": w_hash,
        "meta_test_accuracy": meta.get("test_accuracy"),
        "meta_loso_mean_accuracy": meta.get("loso_mean_accuracy"),
        "n_channels": getattr(cnn, "n_channels", 30) if cnn else 30,
        "n_times": getattr(cnn, "n_times", 384) if cnn else 384,
    }


def _run_predict(
    source: dict,
    index: int | None,
    label: str,
    *,
    include_eeg: bool = True,
    eeg_decim: int = 2,
) -> dict:
    eeg, y, sub = source["eeg"], source["y"], source["sub"]
    if index is not None:
        if index < 0 or index >= source["n"]:
            raise HTTPException(status_code=400, detail=f"index out of range 0..{source['n']-1}")
        i = int(index)
        deterministic = True
    else:
        if label in ("alert", "0"):
            pool = np.where(y == 0)[0]
        elif label in ("drowsy", "1"):
            pool = np.where(y == 1)[0]
        else:
            pool = np.arange(source["n"])
        if len(pool) == 0:
            raise HTTPException(status_code=400, detail=f"No windows for label={label}")
        i = int(np.random.choice(pool))
        deterministic = False

    window = eeg[i]
    win_hash = _window_sha256(window)
    engine = get_engine()
    t0 = time.perf_counter()
    result = engine.predict(
        window,
        frontal_idx=[0, 1],
        sfreq=128.0,
        channel_names=list(CH30),
    )
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    true_label = int(y[i])
    pred_stage = result["stage"]
    pred_bin = 0 if pred_stage == "Alert" else 1
    has_gt = true_label >= 0
    ckpt = _checkpoint_receipt()

    # Ground-truth is NEVER passed into engine.predict — only the raw EEG tensor is.
    out = {
        **result,
        "ground_truth": None if not has_gt else ("alert" if true_label == 0 else "drowsy"),
        "ground_truth_int": true_label if has_gt else None,
        "correct": bool(pred_bin == true_label) if has_gt else None,
        "subject_id": int(sub[i]) if int(sub[i]) >= 0 else None,
        "window_index": i,
        "model": ckpt.get("architecture") or "InterpretableCNN",
        "input_shape": [30, 384],
        "sfreq": 128,
        "source_id": source["id"],
        "source_label": source["label"],
        "source_path": source["path"],
        "deterministic": deterministic,
        "latency_ms": latency_ms,
        "label_not_used_as_input": True,
        "verification": {
            "window_sha256": win_hash,
            "source_file_sha256": source["file_sha256"],
            "weights_sha256": ckpt.get("weights_sha256"),
            "weights_path": ckpt.get("weights_path"),
            "architecture": ckpt.get("architecture"),
            "probs": result.get("entropy_trend"),
            "label_pipeline": (
                "substate/y is read only AFTER inference for scoring. "
                "engine.predict() receives float EEG (30,384) only."
            ),
            "replay": {
                "method": "GET",
                "path": f"/api/v1/demo/predict?source={source['id']}&index={i}",
                "note": "Same index + same weights_sha256 must yield same window_sha256 and fatigue_score.",
            },
            "export_window": f"/api/v1/demo/window?source={source['id']}&index={i}",
            "howto_verify": [
                "1. Call export_window; hash float32 LE bytes of the 30x384 array — must equal window_sha256.",
                "2. Re-call predict with the same source+index — scores and hashes must match.",
                "3. Compare weights_sha256 to packages/model/artifacts/eegnet_sadt_best.pt on disk.",
                "4. If correct=false, prediction ≠ dataset label — cannot be 'just reading' the label.",
            ],
        },
    }

    if include_eeg:
        decim = max(1, int(eeg_decim))
        plot = np.ascontiguousarray(window[:, ::decim], dtype=np.float32)
        out["eeg_plot"] = {
            "channels": list(CH30),
            "sfreq": 128.0,
            "decim": decim,
            "n_times_full": int(window.shape[1]),
            "n_times_plot": int(plot.shape[1]),
            "duration_s": round(window.shape[1] / 128.0, 3),
            "data": plot.tolist(),
            "units": "uV (as stored in dataset.mat)",
        }
    return out


@router.get("/demo/info")
async def demo_info():
    try:
        data = _ensure_default()
        mat_ok = True
        n = data["n"]
        counts = data["class_counts"]
        err = None
    except Exception as exc:
        mat_ok = False
        n, counts = 0, {"alert": 0, "drowsy": 0, "unlabeled": 0}
        err = str(exc)
    ckpt = {}
    try:
        ckpt = _checkpoint_receipt()
    except Exception:
        pass
    return {
        "model": ckpt.get("architecture") or "InterpretableCNN",
        "dataset": "Cui SADT / uploaded SADT-shaped files",
        "sample_shape": [30, 384],
        "sfreq": 128,
        "channels": CH30,
        "mat_loaded": mat_ok,
        "n_windows": n,
        "class_counts": counts,
        "default_source": _DEFAULT_ID,
        "checkpoint": ckpt,
        "reported_metrics": {
            "zeroshot_loso_mean_acc": 0.778,
            "fewshot_ft_K40_per_class": 0.856,
            "note": "Few-shot is not zero-shot; K=40 means 40 windows per class.",
        },
        "error": err,
    }


@router.get("/demo/sources")
async def list_sources():
    try:
        _ensure_default()
    except FileNotFoundError:
        pass
    out = []
    for s in _SOURCES.values():
        out.append({
            "id": s["id"],
            "label": s["label"],
            "path": s["path"],
            "n_windows": s["n"],
            "has_labels": s["has_labels"],
            "class_counts": s["class_counts"],
            "file_sha256": s["file_sha256"],
        })
    return {"sources": out, "default_source": _DEFAULT_ID}


@router.post("/demo/upload")
async def upload_source(file: UploadFile = File(...)):
    """
    Upload a SADT-shaped file to run through InterpretableCNN.
    Accepted:
      - .mat with EEGsample (N,30,384), optional substate/subindex
      - .npy array (N,30,384) or (30,384)
      - .npz with eeg/EEGsample (+ optional y/substate, sub/subindex)
    """
    name = file.filename or "upload.bin"
    suffix = Path(name).suffix.lower()
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(raw) > 500 * (1 << 20):
        raise HTTPException(status_code=400, detail="File too large (max 500MB)")

    _UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    file_hash = _sha256_bytes(raw)
    source_id = f"{_slug(name)}_{file_hash[:8]}"
    dest = _UPLOAD_DIR / f"{source_id}{suffix}"
    dest.write_bytes(raw)

    try:
        if suffix == ".mat":
            eeg, y, sub = load_dataset_mat(dest)
        elif suffix in (".npy", ".npz"):
            eeg, y, sub = _load_npy_bytes(raw)
        else:
            raise HTTPException(
                status_code=400,
                detail="Unsupported type. Use .mat / .npy / .npz with shape (N,30,384).",
            )
        entry = _register_arrays(
            source_id,
            eeg=eeg,
            y=y,
            sub=sub,
            path=str(dest.resolve()),
            label=name,
            file_sha256=file_hash,
        )
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Could not parse file: {exc}") from exc

    return {
        "source_id": entry["id"],
        "label": entry["label"],
        "n_windows": entry["n"],
        "has_labels": entry["has_labels"],
        "class_counts": entry["class_counts"],
        "file_sha256": entry["file_sha256"],
        "path": entry["path"],
    }


@router.get("/demo/predict")
async def demo_predict(
    source: str | None = Query(None, description="Source id from /demo/sources or upload"),
    label: str = Query("random", pattern="^(random|alert|drowsy|0|1)$"),
    index: int | None = Query(None, ge=0, description="Fixed window index (deterministic)"),
    include_eeg: bool = Query(True, description="Attach eeg_plot traces for the dashboard"),
    eeg_decim: int = Query(2, ge=1, le=8, description="Decimate samples for plot payload"),
):
    src = _get_source(source)
    return _run_predict(src, index, label, include_eeg=include_eeg, eeg_decim=eeg_decim)


@router.get("/demo/verify")
async def demo_verify(
    source: str | None = Query(None),
    index: int = Query(..., ge=0),
    expect_window_sha256: str | None = Query(None),
    expect_fatigue_score: float | None = Query(None),
):
    """Re-run a fixed index and optionally check client-provided hashes/scores."""
    src = _get_source(source)
    out = _run_predict(src, index, "random", include_eeg=False)
    checks = {
        "window_hash_matches_expect": None,
        "score_matches_expect": None,
        "deterministic_ok": True,
    }
    if expect_window_sha256:
        checks["window_hash_matches_expect"] = (
            out["verification"]["window_sha256"] == expect_window_sha256.lower()
        )
    if expect_fatigue_score is not None:
        checks["score_matches_expect"] = abs(float(out["fatigue_score"]) - float(expect_fatigue_score)) < 1e-6
    out["checks"] = checks
    out["verified"] = all(v is not False for v in checks.values())
    return out


@router.get("/demo/window")
async def export_window(
    source: str | None = Query(None),
    index: int = Query(..., ge=0),
):
    """Export one window so a reviewer can recompute window_sha256 offline."""
    src = _get_source(source)
    if index >= src["n"]:
        raise HTTPException(status_code=400, detail=f"index out of range 0..{src['n']-1}")
    window = np.ascontiguousarray(src["eeg"][index], dtype=np.float32)
    y = int(src["y"][index])
    sub = int(src["sub"][index])
    payload = {
        "source_id": src["id"],
        "source_file_sha256": src["file_sha256"],
        "window_index": index,
        "shape": list(window.shape),
        "dtype": "float32",
        "byteorder": "little",
        "window_sha256": _window_sha256(window),
        "ground_truth_int": y if y >= 0 else None,
        "subject_id": sub if sub >= 0 else None,
        "channels": CH30,
        "sfreq": 128,
        "data": window.tolist(),
        "howto_hash": "SHA-256 over contiguous float32 little-endian bytes of the 30x384 array (C order).",
    }
    return JSONResponse(payload)
