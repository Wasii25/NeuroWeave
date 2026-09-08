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


class Esp32BatchRequest(BaseModel):
    samples: list[float] = Field(..., description="Batch of EEG samples from ESP32")
    sfreq: float = Field(256.0, description="Sampling rate")
    ingest: bool = Field(True, description="Store in rolling buffer")


@router.get("/hardware/ports")
async def list_hardware_ports():
    """Scan and list connected USB-serial hardware ports (macOS, Linux, Windows)."""
    usb_ports = []
    other_ports = []
    port_details = []

    # Direct pattern checks for USB-UART chips (CP2102, CH340, FTDI, ESP32-S2/S3 native CDC)
    usb_patterns = [
        "/dev/cu.usbserial*",
        "/dev/cu.wchusbserial*",
        "/dev/cu.SLAB_USBtoUART*",
        "/dev/cu.usbmodem*",
        "/dev/ttyUSB*",
        "/dev/ttyACM*",
    ]
    for pat in usb_patterns:
        for p in glob.glob(pat):
            if p not in usb_ports:
                usb_ports.append(p)
                port_details.append({"device": p, "description": "USB Serial Device (ESP32 compatible)", "is_usb": True})

    try:
        import serial.tools.list_ports
        for p in serial.tools.list_ports.comports():
            dev = p.device
            desc = p.description or ""
            hwid = p.hwid or ""
            is_usb = any(k in dev.lower() for k in ["usb", "wch", "slab", "uart", "modem"]) or any(k in desc.lower() for k in ["cp210", "ch34", "ftdi", "esp32", "serial"])
            if os.name == "nt" and dev.startswith("COM"):
                is_usb = True

            entry = {
                "device": dev,
                "description": desc,
                "hwid": hwid,
                "is_usb": is_usb,
            }

            if is_usb:
                if dev not in usb_ports:
                    usb_ports.append(dev)
                    port_details.append(entry)
            else:
                if dev not in other_ports:
                    other_ports.append(dev)
                    port_details.append(entry)
    except Exception:
        pass

    all_ports = sorted(list(set(usb_ports + other_ports)))
    clean_usb = sorted(list(set(usb_ports)))

    return {
        "ports": all_ports,
        "usb_ports": clean_usb,
        "esp32_detected": len(clean_usb) > 0,
        "recommended": clean_usb[0] if clean_usb else None,
        "details": port_details,
        "count": len(all_ports),
        "usb_count": len(clean_usb),
    }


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

    # Attach eeg_plot for live waveform visualizer in dashboard
    if body.eeg_plot:
        out["eeg_plot"] = body.eeg_plot
    else:
        decim = max(1, len(body.eeg) // 128)
        out["eeg_plot"] = {
            "channels": ["ESP32-EEG"],
            "data": [body.eeg[::decim]],
            "sfreq": float(body.sfreq),
            "duration_s": round(len(body.eeg) / float(body.sfreq), 2),
            "decim": decim,
        }

    if body.source:
        out["source"] = body.source

    if body.ingest:
        set_latest(out)
    return out


@router.post("/esp32/stream")
async def esp32_stream(body: Esp32BatchRequest):
    """Direct ingestion endpoint for ESP32 Wi-Fi HTTP client."""
    return await exg_predict(
        ExgPredictRequest(
            eeg=body.samples,
            sfreq=body.sfreq,
            ingest=body.ingest,
            source="esp32_wifi",
        )
    )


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
            detail="No ESP32/EXG stream ingested yet. Start stream_esp32.py or connect via Web Serial",
        )
    return latest
