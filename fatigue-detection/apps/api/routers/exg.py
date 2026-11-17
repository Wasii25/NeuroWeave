"""1-channel EXG Pill & ESP32 drowsiness API."""
from __future__ import annotations

import glob
import os
from typing import Any, Optional

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from exg1ch.infer import get_exg_engine, get_latest, set_latest

router = APIRouter(tags=["exg1ch_esp32"])


class ExgPredictRequest(BaseModel):
    eeg: list[float] = Field(..., description="1-channel EEG samples")
    sfreq: float = Field(256.0, description="Sampling rate of EEG")
    ingest: bool = Field(True, description="Store as latest for dashboard")
    eeg_plot: Optional[dict[str, Any]] = Field(None, description="Optional downsampled plot data")
    source: Optional[str] = Field("esp32_hardware", description="Device or stream source identifier")


class ExgIngestRequest(BaseModel):
    result: dict[str, Any]


class ExgWaveformRequest(BaseModel):
    eeg: list[float] = Field(..., description="Filtered 1-ch samples for oscilloscope")
    raw: list[float] | None = Field(None, description="Optional raw/centered samples")
    sfreq: float = Field(250.0, description="Sampling rate of eeg")
    source: str = Field("eeg_waves", description="Stream source id")
    port: str | None = None
    packets: int | None = None
    counter: int | None = None
    predict: bool = Field(True, description="Run EXG model when weights are available")


def _eeg_plot(samples: list[float], sfreq: float, raw: list[float] | None = None) -> dict:
    plot = {
        "channels": ["Fp1"],
        "sfreq": float(sfreq),
        "data": [list(samples)],
    }
    if raw is not None and len(raw) == len(samples):
        plot["raw"] = [list(raw)]
    return plot


@router.get("/exg/info")
async def exg_info():
    eng = get_exg_engine()
    return {
        "model_family": "exg1ch",
        "ready": eng.ready,
        "weights_path": getattr(eng, "weights_path", ""),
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
            if k in getattr(eng, "meta", {})
        },
        "hardware_support": ["ESP32", "BioAmp EXG Pill", "Web Serial", "Wi-Fi Direct"],
    }


@router.post("/exg/predict")
async def exg_predict(body: ExgPredictRequest):
    eng = get_exg_engine()
    if len(body.eeg) < 16:
        raise HTTPException(status_code=400, detail="eeg signal too short (< 16 samples)")

    try:
        out = eng.predict_waveform(np.asarray(body.eeg, dtype=np.float32), float(body.sfreq))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    out["eeg_plot"] = _eeg_plot(body.eeg, float(body.sfreq))
    if body.ingest:
        set_latest(out)
    return out


@router.post("/exg/waveform")
async def exg_waveform(body: ExgWaveformRequest):
    """Ingest live ESP32 waves for the EXG Pill oscilloscope (from eeg_waves.py)."""
    if len(body.eeg) < 16:
        raise HTTPException(status_code=400, detail="eeg too short")

    out: dict[str, Any] = {
        "fatigue_score": 0.0,
        "stage": "Alert",
        "confidence": 0.0,
        "class_probs": {"alert": 0.5, "drowsy": 0.5},
        "model": "waveform_stream",
        "model_family": "exg1ch",
        "source": body.source,
        "sfreq": float(body.sfreq),
        "n_times": len(body.eeg),
        "input_shape": [1, len(body.eeg)],
        "port": body.port,
        "packets": body.packets,
        "counter": body.counter,
        "eeg_plot": _eeg_plot(body.eeg, float(body.sfreq), body.raw),
    }

    eng = get_exg_engine()
    if body.predict and eng.ready:
        try:
            pred = eng.predict_waveform(
                np.asarray(body.eeg, dtype=np.float32), float(body.sfreq)
            )
            out.update(pred)
            out["eeg_plot"] = _eeg_plot(body.eeg, float(body.sfreq), body.raw)
            out["source"] = body.source
        except Exception:
            # Keep streaming waves even if a single predict window fails.
            pass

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
            detail="No EXG stream yet. Run: python eeg_waves.py (or stream_exg_pill.py)",
        )
    return latest
