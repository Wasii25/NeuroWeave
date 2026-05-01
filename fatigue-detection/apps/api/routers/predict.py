"""POST /predict — synchronous single-window prediction."""
from fastapi import APIRouter, Depends, HTTPException
import numpy as np

from apps.api.schemas import PredictRequest, FatigueResponse
from apps.api.inference import get_engine

router = APIRouter()


@router.post("/predict", response_model=FatigueResponse)
async def predict(req: PredictRequest):
    engine = get_engine()
    eeg = np.array(req.eeg_window, dtype=np.float32)

    # resolve frontal channel indices
    frontal_names = {"Fp1", "Fp2"}
    frontal_idx = [i for i, ch in enumerate(req.channel_names)
                   if ch in frontal_names]
    if not frontal_idx:
        raise HTTPException(status_code=422,
                            detail="No frontal channels (Fp1/Fp2) found.")

    result = engine.predict(eeg, frontal_idx, req.sfreq)
    return FatigueResponse(**result)
