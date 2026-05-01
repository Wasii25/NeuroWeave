"""
WebSocket /stream — for real-time dashboard updates.
Client sends EEG windows as JSON frames; server pushes predictions back.
"""
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
import numpy as np
import json

from apps.api.inference import get_engine

router = APIRouter()


@router.websocket("/stream")
async def stream(ws: WebSocket):
    await ws.accept()
    engine = get_engine()
    try:
        while True:
            raw = await ws.receive_text()
            data = json.loads(raw)
            eeg = np.array(data["eeg_window"], dtype=np.float32)
            frontal_idx = [i for i, ch in enumerate(data["channel_names"])
                           if ch in {"Fp1", "Fp2"}]
            result = engine.predict(eeg, frontal_idx, data.get("sfreq", 256.0))
            await ws.send_json(result)
    except WebSocketDisconnect:
        pass
