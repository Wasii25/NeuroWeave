"""POST /predict — synchronous single-window prediction."""
from fastapi import APIRouter, HTTPException
import numpy as np

from apps.api.schemas import PredictRequest, FatigueResponse
from apps.api.inference import get_engine

router = APIRouter()


@router.post("/predict", response_model=FatigueResponse)
async def predict(req: PredictRequest):
    engine = get_engine()
    eeg = np.array(req.eeg_window, dtype=np.float32)

    # Frontal channels required for BiLSTM path; optional for EEGNet (30-ch SADT)
    frontal_names = {"Fp1", "Fp2"}
    frontal_idx = [i for i, ch in enumerate(req.channel_names)
                   if ch in frontal_names]
    is_sadt = eeg.ndim == 2 and eeg.shape[0] == 30
    if not frontal_idx and not is_sadt:
        raise HTTPException(status_code=422,
                            detail="No frontal channels (Fp1/Fp2) found.")

    result = engine.predict(
        eeg, frontal_idx, req.sfreq, channel_names=req.channel_names
    )
    return FatigueResponse(**result)
