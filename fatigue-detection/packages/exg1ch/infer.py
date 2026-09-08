"""Inference engine for 1-channel EXG drowsiness model (separate from SADT)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import yaml

from exg1ch.model import build_model
from exg1ch.preprocess import prep_window

_STAGE = {0: "Alert", 1: "EarlyFatigue"}


class Exg1chEngine:
    def __init__(self, cfg: dict, weights_path: str | Path | None = None):
        self.cfg = cfg
        self.sfreq = float(cfg.get("sfreq", 256))
        self.window_s = float(cfg.get("window_s", 3.0))
        self.n_times = int(round(self.sfreq * self.window_s))
        bp = cfg.get("bandpass", [0.5, 29.5])
        self.bandpass = (float(bp[0]), float(bp[1]))
        paths = cfg.get("paths", {})
        wpath = Path(weights_path or paths.get("weights", "packages/model/artifacts/exg1ch_best.pt"))
        meta_path = Path(paths.get("meta", wpath.with_name("exg1ch_meta.json")))
        self.meta: dict = {}
        if meta_path.is_file():
            self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if self.meta.get("deploy_torch_model"):
            self.cfg.setdefault("model", {})
            self.cfg["model"]["type"] = self.meta["deploy_torch_model"]
        elif self.meta.get("architecture") in ("cnn_bilstm", "cnn1d", "cnn"):
            self.cfg.setdefault("model", {})
            self.cfg["model"]["type"] = self.meta["architecture"]
        self.model = build_model(self.cfg)
        self.device = torch.device("cpu")
        self.ready = False
        if wpath.is_file():
            state = torch.load(wpath, map_location="cpu")
            if isinstance(state, dict) and "state_dict" in state:
                self.model.load_state_dict(state["state_dict"])
            else:
                self.model.load_state_dict(state)
            self.model.eval()
            self.ready = True
            self.weights_path = str(wpath.resolve())
        else:
            self.weights_path = str(wpath)

    def predict_waveform(self, eeg: np.ndarray, sfreq_in: float) -> dict:
        if not self.ready:
            # Lightweight DSP / spectral fallback: computes Relative Theta / (Alpha + Beta)
            x = np.asarray(eeg, dtype=np.float32)
            n = len(x)
            if n < 16:
                raise ValueError("EEG signal too short (< 16 samples)")
            # Compute FFT
            fft_vals = np.abs(np.fft.rfft(x - np.mean(x))) ** 2
            freqs = np.fft.rfftfreq(n, d=1.0 / float(sfreq_in))

            def band_power(low: float, high: float) -> float:
                idx = np.where((freqs >= low) & (freqs <= high))[0]
                return float(np.sum(fft_vals[idx])) if len(idx) > 0 else 1e-6

            p_delta = band_power(0.5, 4.0)
            p_theta = band_power(4.0, 8.0)
            p_alpha = band_power(8.0, 13.0)
            p_beta = band_power(13.0, 30.0)
            p_gamma = band_power(30.0, 45.0)

            total = p_delta + p_theta + p_alpha + p_beta + p_gamma + 1e-6
            theta_ratio = (p_theta + 0.5 * p_alpha) / (p_beta + 1e-6)
            # Sigmoid mapping centered around typical ratio ~ 1.5
            fatigue_score = round(float(1.0 / (1.0 + np.exp(-1.8 * (theta_ratio - 1.2)))), 4)
            stage = "SevereFatigue" if fatigue_score >= 0.75 else ("EarlyFatigue" if fatigue_score >= 0.50 else "Alert")
            conf = round(float(max(fatigue_score, 1.0 - fatigue_score)), 4)

            return {
                "fatigue_score": fatigue_score,
                "stage": stage,
                "confidence": conf,
                "class_probs": {
                    "alert": round(1.0 - fatigue_score, 4),
                    "drowsy": fatigue_score,
                },
                "bands": {
                    "Delta": round(p_delta / total, 3),
                    "Theta": round(p_theta / total, 3),
                    "Alpha": round(p_alpha / total, 3),
                    "Beta": round(p_beta / total, 3),
                    "Gamma": round(p_gamma / total, 3),
                },
                "model": "dsp_spectral_heuristic",
                "model_family": "exg1ch",
                "source": "esp32_hardware",
                "sfreq": self.sfreq,
                "n_times": n,
                "input_shape": [1, n],
            }
        x = prep_window(
            eeg,
            sfreq_in,
            sfreq_out=self.sfreq,
            n_times=self.n_times,
            bandpass_hz=self.bandpass,
            do_zscore=True,
        )
        xt = torch.tensor(x[None, None], dtype=torch.float32)
        with torch.no_grad():
            logits = self.model(xt)
            probs = torch.softmax(logits, dim=1).squeeze().numpy()
        pred = int(probs.argmax())
        return {
            "fatigue_score": round(float(probs[1]), 4),
            "stage": _STAGE.get(pred, "Alert"),
            "confidence": round(float(probs.max()), 4),
            "class_probs": {
                "alert": round(float(probs[0]), 4),
                "drowsy": round(float(probs[1]), 4),
            },
            "model": self.meta.get("deploy_torch_model")
                or self.cfg.get("model", {}).get("type", "cnn_bilstm"),
            "winning_offline_model": self.meta.get("winning_model"),
            "model_family": "exg1ch",
            "source": "exg_pill",
            "sfreq": self.sfreq,
            "n_times": self.n_times,
            "input_shape": [1, self.n_times],
        }

    def predict_features(self, feats: np.ndarray) -> dict:
        """For RF/sklearn winners stored as joblib — optional."""
        raise NotImplementedError("Feature-model path uses sklearn artifact via train script export")


_engine: Exg1chEngine | None = None
_latest: dict | None = None


def load_exg_cfg(path: str | Path = "config/exg1ch.yaml") -> dict:
    p = Path(path)
    if not p.is_file():
        return {}
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def init_exg_engine(cfg: dict | None = None) -> Exg1chEngine:
    global _engine
    cfg = cfg or load_exg_cfg()
    _engine = Exg1chEngine(cfg)
    return _engine


def get_exg_engine() -> Exg1chEngine:
    if _engine is None:
        init_exg_engine()
    assert _engine is not None
    return _engine


def set_latest(result: dict) -> None:
    global _latest
    _latest = dict(result)


def get_latest() -> dict | None:
    return _latest
