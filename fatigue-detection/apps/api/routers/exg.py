"""1-channel EXG Pill / MEFAR drowsiness API (isolated from SADT InterpretableCNN)."""
from __future__ import annotations

from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from exg1ch.infer import get_exg_engine, get_latest, set_latest

router = APIRouter(tags=["exg1ch"])


class ExgPredictRequest(BaseModel):
    eeg: list[float] = Field(..., description="1-channel samples")
    sfreq: float = Field(256.0, description="Sampling rate of eeg")
    ingest: bool = Field(True, description="Store as /exg/latest for dashboard")


class ExgIngestRequest(BaseModel):
    result: dict[str, Any]


@router.get("/exg/info")
async def exg_info():
    eng = get_exg_engine()
    return {
        "model_family": "exg1ch",
        "ready": eng.ready,
        "weights_path": eng.weights_path,
        "sfreq": eng.sfreq,
        "window_s": eng.window_s,
        "n_times": eng.n_times,
        "meta": {
            k: eng.meta.get(k)
            for k in (
                "winning_model",
                "winning_loso_accuracy",
                "deploy_torch_model",
                "dataset",
                "waveform_source",
                "note",
                "results",
            )
            if k in eng.meta
        },
        "separate_from_sadt": True,
    }


@router.post("/exg/predict")
async def exg_predict(body: ExgPredictRequest):
    eng = get_exg_engine()
    if not eng.ready:
        raise HTTPException(
            status_code=503,
            detail="EXG1ch weights missing. Run: python scripts/train_exg1ch_mefar.py",
        )
    if len(body.eeg) < 16:
        raise HTTPException(status_code=400, detail="eeg too short")
    try:
        out = eng.predict_waveform(np.asarray(body.eeg, dtype=np.float32), float(body.sfreq))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if body.ingest:
        set_latest(out)
    return out


@router.post("/exg/ingest")
async def exg_ingest(body: ExgIngestRequest):
    set_latest(body.result)
    return {"ok": True}


@router.get("/exg/latest")
async def exg_latest():
    latest = get_latest()
    if latest is None:
        raise HTTPException(
            status_code=404,
            detail="No EXG prediction ingested yet. Start stream_exg_pill.py",
        )
    return latest
