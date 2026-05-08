from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent / "packages"))
"""
Singleton inference engine.
Loaded once at startup; shared across all requests.
"""
import numpy as np
import torch
import os
from pathlib import Path

from feature_extractor import (compute_entropy_features,
                                compute_blink_features,
                                build_sequences, apply_scaler, load_scaler)
from model import FatigueLSTM

_STAGE_MAP = {0: "Alert", 1: "EarlyFatigue", 2: "SevereFatigue"}


class FatigueInferenceEngine:
    def __init__(self, weights_path: str, scaler_path: str,
                 cfg: dict, input_size: int):
        self.cfg = cfg
        self.model = FatigueLSTM(
            input_size=input_size,
            hidden_size=cfg["hidden_size"],
            num_layers=cfg["num_layers"],
            output_size=cfg["output_size"],
            dropout=0.0,   # no dropout at inference
        )
        self.model.load_state_dict(torch.load(weights_path, map_location="cpu"))
        self.model.eval()
        self.scaler = load_scaler(scaler_path)

    def predict(self, eeg_window: np.ndarray, frontal_idx: list[int],
                sfreq: float) -> dict:
        """
        Args:
            eeg_window: (n_channels, n_times) in μV
            frontal_idx: indices of frontal channels in eeg_window
            sfreq: sampling frequency

        Returns:
            dict matching FatigueResponse schema
        """
        # 1. entropy features (exclude frontal to avoid EOG contamination)
        non_frontal = np.delete(eeg_window, frontal_idx, axis=0)
        entropy_feats = compute_entropy_features(
            non_frontal, mse_scales=self.cfg.get("mse_scales", 5))

        # 2. blink features from frontal channels
        frontal_data = eeg_window[frontal_idx]
        blink_feats = compute_blink_features(frontal_data, sfreq=sfreq)

        # 3. combine + normalise
        feature_vec = np.concatenate([entropy_feats, blink_feats])
        feature_vec_norm = apply_scaler(
            feature_vec.reshape(1, -1), self.scaler).flatten()

        # 4. build minimal 1-step sequence (real usage feeds seq_len epochs)
        seq_len = self.cfg.get("seq_len", 10)
        # pad with zeros if we only have one epoch (e.g. first call)
        padded = np.zeros((seq_len, len(feature_vec_norm)), dtype=np.float32)
        padded[-1] = feature_vec_norm
        x = torch.tensor(padded).unsqueeze(0)  # (1, seq_len, n_features)

        # 5. model inference
        with torch.no_grad():
            logits, h_n = self.model(x)
            probs = torch.softmax(logits, dim=1).squeeze().numpy()

        pred_class = int(probs.argmax())
        confidence = float(probs.max())

        # 6. fatigue score: weighted sum → [0,1]
        fatigue_score = float(probs[1] * 0.5 + probs[2] * 1.0)

        return {
            "fatigue_score":    round(fatigue_score, 4),
            "stage":            _STAGE_MAP[pred_class],
            "confidence":       round(confidence, 4),
            "entropy_trend":    [round(v, 6) for v in entropy_feats.tolist()],
            "blink_rate":       round(float(blink_feats[0]), 2),
            "blink_amplitude":  round(float(blink_feats[1]), 2),
            "blink_duration":   round(float(blink_feats[2]), 4),
        }


# ── singleton ──────────────────────────────────────────────────────
_engine: FatigueInferenceEngine | None = None


def get_engine() -> FatigueInferenceEngine:
    global _engine
    if _engine is None:
        raise RuntimeError("Inference engine not initialised. Call init_engine() first.")
    return _engine


def init_engine(cfg: dict) -> None:
    global _engine
    import yaml
    weights_path = os.getenv("MODEL_WEIGHTS_PATH",
                              "packages/model/artifacts/lstm_best.pt")
    scaler_path = os.getenv("SCALER_PATH",
                             "packages/model/artifacts/scaler.pkl")
    # input_size = n_entropy_features + 3 blink features
    mse_scales = cfg["entropy"]["mse_scales"]
    input_size = mse_scales + 2 + 3   # MSE_s1..N + FuzzyEn + PermEn + blink×3
    _engine = FatigueInferenceEngine(
        weights_path=weights_path,
        scaler_path=scaler_path,
        cfg={**cfg["model"], **cfg["entropy"]},
        input_size=input_size,
    )
