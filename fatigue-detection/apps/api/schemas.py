"""Pydantic request/response models for the fatigue API."""
from pydantic import BaseModel, Field
from enum import Enum
import numpy as np


class FatigueStage(str, Enum):
    alert = "Alert"
    early = "EarlyFatigue"
    severe = "SevereFatigue"


class PredictRequest(BaseModel):
    """Raw EEG window sent by the client.
    eeg_window: list of shape (n_channels, n_times) — values in μV
    """
    eeg_window: list[list[float]]
    channel_names: list[str]
    sfreq: float = 256.0


class FatigueResponse(BaseModel):
    fatigue_score: float = Field(..., ge=0.0, le=1.0,
                                  description="Continuous fatigue severity [0,1]")
    stage: FatigueStage
    confidence: float = Field(..., ge=0.0, le=1.0)
    entropy_trend: list[float] = Field(...,
        description="MSE scales + FuzzyEn + PermEn values")
    blink_rate: float       = Field(..., description="blinks per minute")
    blink_amplitude: float  = Field(..., description="mean peak amplitude in μV")
    blink_duration: float   = Field(..., description="mean blink duration in seconds")
