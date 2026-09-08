from __future__ import annotations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent / "packages"))
"""
Singleton inference engine.
Supports:
  - EEGNet path for real SADT windows (30, 384) @ 128 Hz
  - BiLSTM legacy path for continuous 10-ch feature sequences
"""
import json
import numpy as np
import torch
import os
from pathlib import Path

from model import FatigueLSTM, EEGNet
from model.compact_cnn import CuiCompactCNN
from model.interpretable_cnn import (
    InterpretableCNN,
    install_running_batchnorm,
    load_bn_running_state,
    save_bn_running_state,
)
from model.sadt_data import CH30, SFREQ as SADT_SFREQ, load_dataset_mat, preprocess_epoch

_STAGE_MAP_3 = {0: "Alert", 1: "EarlyFatigue", 2: "SevereFatigue"}
_STAGE_MAP_2 = {0: "Alert", 1: "EarlyFatigue"}
_OZ_IDX = CH30.index("Oz")


class FatigueInferenceEngine:
    """Legacy BiLSTM entropy+blink path."""

    def __init__(self, weights_path: str, scaler_path: str,
                 cfg: dict, input_size: int):
        from feature_extractor import load_scaler  # lazy: needs mne

        self.cfg = cfg
        self.model = FatigueLSTM(
            input_size=input_size,
            hidden_size=cfg["hidden_size"],
            num_layers=cfg["num_layers"],
            output_size=cfg["output_size"],
            dropout=0.0,
        )
        self.model.load_state_dict(torch.load(weights_path, map_location="cpu"))
        self.model.eval()
        self.scaler = load_scaler(scaler_path)

    def predict(self, eeg_window: np.ndarray, frontal_idx: list[int],
                sfreq: float) -> dict:
        from feature_extractor import (
            compute_entropy_features, compute_blink_features, apply_scaler,
        )

        non_frontal = np.delete(eeg_window, frontal_idx, axis=0)
        entropy_feats = compute_entropy_features(
            non_frontal, mse_scales=self.cfg.get("mse_scales", 5))
        frontal_data = eeg_window[frontal_idx]
        blink_feats = compute_blink_features(frontal_data, sfreq=sfreq)
        feature_vec = np.concatenate([entropy_feats, blink_feats])
        feature_vec_norm = apply_scaler(
            feature_vec.reshape(1, -1), self.scaler).flatten()
        seq_len = self.cfg.get("seq_len", 10)
        padded = np.zeros((seq_len, len(feature_vec_norm)), dtype=np.float32)
        padded[-1] = feature_vec_norm
        x = torch.tensor(padded).unsqueeze(0)
        with torch.no_grad():
            logits, _ = self.model(x)
            probs = torch.softmax(logits, dim=1).squeeze().numpy()
        pred_class = int(probs.argmax())
        confidence = float(probs.max())
        if probs.shape[0] >= 3:
            fatigue_score = float(probs[1] * 0.5 + probs[2] * 1.0)
        else:
            fatigue_score = float(probs[1]) if probs.shape[0] > 1 else 0.0
        return {
            "fatigue_score":    round(fatigue_score, 4),
            "stage":            _STAGE_MAP_3.get(pred_class, "Alert"),
            "confidence":       round(confidence, 4),
            "entropy_trend":    [round(v, 6) for v in entropy_feats.tolist()],
            "blink_rate":       round(float(blink_feats[0]), 2),
            "blink_amplitude":  round(float(blink_feats[1]), 2),
            "blink_duration":   round(float(blink_feats[2]), 4),
        }


class EEGNetInferenceEngine:
    """Raw-EEG CNN path for SADT-shaped windows (EEGNet or Cui Oz CompactCNN)."""

    def __init__(self, weights_path: str, meta: dict, cfg: dict):
        self.cfg = cfg
        self.meta = meta
        self.arch = str(meta.get("architecture", "eegnet"))
        self.n_channels = int(meta.get("n_channels", cfg.get("n_channels", 30)))
        self.n_times = int(meta.get("n_times", cfg.get("n_times", 384)))
        self.sfreq = float(meta.get("sfreq", cfg.get("sfreq", SADT_SFREQ)))
        self.channels = list(meta.get("channels", CH30))
        self.oz_index = int(meta.get("oz_index", _OZ_IDX))
        self.bandpass = bool(meta.get("bandpass", self.arch not in ("cui_oz", "interpretable_cnn")))
        self.zscore = bool(meta.get("zscore", self.arch not in ("cui_oz", "interpretable_cnn")))

        if self.arch == "cui_oz":
            self.model = CuiCompactCNN(
                n_classes=int(meta.get("n_classes", 2)),
                channels=32,
                kernel_length=64,
                sample_length=self.n_times,
                n_in_channels=1,
                return_logprob=False,
            )
        elif self.arch in ("interpretable_cnn", "interpretable"):
            self.model = InterpretableCNN(
                n_classes=int(meta.get("n_classes", 2)),
                n_channels=self.n_channels,
                n_times=self.n_times,
                return_logprob=False,
            )
        else:
            self.model = EEGNet(
                n_channels=self.n_channels,
                n_times=self.n_times,
                n_classes=int(meta.get("n_classes", 2)),
                dropout=0.0,
                F1=int(meta.get("F1", cfg.get("F1", 16))),
                D=int(meta.get("D", cfg.get("D", 2))),
                kern_length=int(meta.get("kern_length", cfg.get("kern_length", 64))),
            )
        state = torch.load(weights_path, map_location="cpu")
        self.model.load_state_dict(state)
        self.model.eval()
        self._subject_adapters: dict[str, dict] = {}
        self.bn_online_fixed = False
        if self.arch in ("interpretable_cnn", "interpretable"):
            self.bn_online_fixed = self._ensure_interpretable_bn_running(weights_path, meta, cfg)

    def _ensure_interpretable_bn_running(
        self, weights_path: str, meta: dict, cfg: dict
    ) -> bool:
        """
        Paper BN (no running stats) collapses at batch=1 → ~56% constant confidence.
        Freeze running mean/var from train subjects so single-window API inference works.
        """
        bn_path = Path(
            os.getenv(
                "EEGNET_BN_STATS_PATH",
                str(Path(weights_path).with_name("eegnet_bn_running.pt")),
            )
        )
        try:
            if bn_path.is_file():
                load_bn_running_state(self.model, bn_path)
                print(f"Loaded InterpretableCNN BN running stats from {bn_path}")
                return True
            mat = self._resolve_sadt_mat(cfg, meta)
            if mat is None:
                print("WARN: no dataset.mat for BN calibration; API batch=1 confidence will be broken")
                return False
            eeg, _y, sub = load_dataset_mat(mat)
            train_subs = meta.get("train_subjects") or list(range(1, 10))
            mask = np.isin(sub, np.asarray(train_subs, dtype=np.int64))
            if not mask.any():
                mask = np.ones(len(sub), dtype=bool)
            install_running_batchnorm(self.model, eeg[mask], batch_size=50)
            bn_path.parent.mkdir(parents=True, exist_ok=True)
            save_bn_running_state(self.model, bn_path)
            print(f"Calibrated InterpretableCNN BN running stats -> {bn_path}")
            return True
        except Exception as exc:
            print(f"WARN: BN running-stat fix failed ({exc}); live confidence may stay ~56%")
            return False

    @staticmethod
    def _resolve_sadt_mat(cfg: dict, meta: dict) -> Path | None:
        env = os.getenv("SADT_MAT_PATH", "").strip()
        candidates = []
        if env:
            candidates.append(Path(env))
        if meta.get("mat_path"):
            candidates.append(Path(meta["mat_path"]))
        here = Path(__file__).resolve()
        # apps/api/inference.py → NeuroWeave root
        repo = here.parents[3]
        candidates.extend([
            repo / "dataset.mat",
            Path.cwd() / "dataset.mat",
            Path.cwd().parent / "dataset.mat",
        ])
        for p in candidates:
            if p and p.is_file():
                return p.resolve()
        return None

    def calibrate_subject(
        self,
        subject_id: str,
        windows: np.ndarray,
        labels: np.ndarray,
        steps: int = 80,
        lr: float = 1e-2,
    ) -> dict:
        """
        Few-shot FC fine-tune for one subject.
        windows: (N, C, T) raw SADT-shaped; labels: (N,) 0/1.
        Returns measured train accuracy on the calibration set.
        """
        import copy
        windows = np.asarray(windows, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.int64)
        if windows.ndim != 3:
            raise ValueError("windows must be (N, channels, times)")
        adapted = copy.deepcopy(self.model)
        for p in adapted.parameters():
            p.requires_grad = False
        for p in adapted.fc.parameters():
            p.requires_grad = True
        opt = torch.optim.Adam(adapted.fc.parameters(), lr=lr)
        crit = torch.nn.CrossEntropyLoss()
        xb = torch.tensor(windows[:, None], dtype=torch.float32)
        yb = torch.tensor(labels, dtype=torch.long)
        adapted.train()
        for _ in range(steps):
            opt.zero_grad()
            loss = crit(adapted(xb), yb)
            loss.backward()
            opt.step()
        adapted.eval()
        with torch.no_grad():
            pred = adapted(xb).argmax(1).numpy()
        acc = float((pred == labels).mean())
        self._subject_adapters[str(subject_id)] = {
            "state_dict": {k: v.detach().cpu().clone() for k, v in adapted.state_dict().items()},
            "n_cal": int(len(labels)),
            "cal_accuracy": acc,
        }
        return {"subject_id": str(subject_id), "n_cal": int(len(labels)), "cal_accuracy": acc}

    def clear_calibration(self, subject_id: str | None = None) -> None:
        if subject_id is None:
            self._subject_adapters.clear()
        else:
            self._subject_adapters.pop(str(subject_id), None)

    def _align_channels(self, eeg: np.ndarray, channel_names: list[str] | None) -> np.ndarray:
        """Return array ready for the loaded CNN."""
        if self.arch == "cui_oz":
            if eeg.ndim == 1:
                x = eeg.reshape(1, -1)
            elif eeg.shape[0] == 1:
                x = eeg
            elif eeg.shape[0] >= 30:
                x = eeg[self.oz_index : self.oz_index + 1]
            elif channel_names and "Oz" in channel_names:
                x = eeg[channel_names.index("Oz") : channel_names.index("Oz") + 1]
            else:
                raise ValueError("cui_oz model needs Oz channel (index 28) or 30-ch SADT window")
        else:
            if eeg.shape[0] == self.n_channels:
                x = eeg
            elif channel_names:
                name_to_idx = {n: i for i, n in enumerate(channel_names)}
                rows = []
                for ch in self.channels:
                    if ch not in name_to_idx:
                        raise ValueError(f"Missing channel {ch} in request")
                    rows.append(eeg[name_to_idx[ch]])
                x = np.stack(rows, axis=0)
            else:
                raise ValueError(
                    f"Expected {self.n_channels} channels, got {eeg.shape[0]}"
                )
        if x.shape[1] > self.n_times:
            x = x[:, : self.n_times]
        elif x.shape[1] < self.n_times:
            pad = np.zeros((x.shape[0], self.n_times - x.shape[1]), dtype=np.float32)
            x = np.concatenate([x, pad], axis=1)
        return x.astype(np.float32)

    def predict(self, eeg_window: np.ndarray,
                channel_names: list[str] | None = None,
                sfreq: float | None = None,
                subject_id: str | None = None) -> dict:
        x = self._align_channels(eeg_window, channel_names)
        if self.arch in ("cui_oz", "interpretable_cnn", "interpretable"):
            pass
        else:
            x = preprocess_epoch(x, bandpass=self.bandpass)
        xt = torch.tensor(x[None, None], dtype=torch.float32)
        model = self.model
        if subject_id is not None and str(subject_id) in self._subject_adapters:
            import copy
            model = copy.deepcopy(self.model)
            model.load_state_dict(self._subject_adapters[str(subject_id)]["state_dict"])
            model.eval()
        with torch.no_grad():
            logits = model(xt)
            probs = torch.softmax(logits, dim=1).squeeze().numpy()
        if probs.ndim == 0:
            probs = np.array([1.0 - float(probs), float(probs)], dtype=np.float64)
        pred = int(probs.argmax())
        confidence = float(probs.max())
        fatigue_score = float(probs[1]) if probs.shape[0] > 1 else float(pred)
        return {
            "fatigue_score":    round(max(0.0, min(1.0, fatigue_score)), 4),
            "stage":            _STAGE_MAP_2.get(pred, "Alert"),
            "confidence":       round(confidence, 4),
            "class_probs": {
                "alert": round(float(probs[0]), 4),
                "drowsy": round(float(probs[1]), 4) if probs.shape[0] > 1 else None,
            },
            "entropy_trend":    [round(float(v), 6) for v in probs.tolist()],
            "blink_rate":       0.0,
            "blink_amplitude":  0.0,
            "blink_duration":   0.0,
            "bn_online_fixed":  bool(getattr(self, "bn_online_fixed", False)),
        }


class HybridInferenceEngine:
    """Route by window shape: SADT CNN vs legacy BiLSTM."""

    def __init__(self, eegnet: EEGNetInferenceEngine | None,
                 lstm: FatigueInferenceEngine | None,
                 prefer: str = "eegnet"):
        self.eegnet = eegnet
        self.lstm = lstm
        self.prefer = prefer

    def predict(self, eeg_window: np.ndarray, frontal_idx: list[int],
                sfreq: float, channel_names: list[str] | None = None,
                subject_id: str | None = None) -> dict:
        eeg_window = np.asarray(eeg_window, dtype=np.float32)
        is_sadt = eeg_window.ndim == 2 and (
            eeg_window.shape == (30, 384)
            or (eeg_window.shape[0] == 30 and abs(float(sfreq) - 128.0) < 1.0)
        )

        if is_sadt and self.eegnet is not None:
            return self.eegnet.predict(
                eeg_window, channel_names=channel_names, sfreq=sfreq,
                subject_id=subject_id,
            )
        if self.prefer == "eegnet" and self.eegnet is not None and eeg_window.shape[0] == 30:
            return self.eegnet.predict(
                eeg_window, channel_names=channel_names, sfreq=sfreq,
                subject_id=subject_id,
            )
        if self.lstm is None:
            raise RuntimeError("No suitable inference backend for this window shape")
        return self.lstm.predict(eeg_window, frontal_idx, sfreq)

    def calibrate_subject(self, subject_id: str, windows: np.ndarray, labels: np.ndarray) -> dict:
        if self.eegnet is None:
            raise RuntimeError("SADT CNN path not loaded; cannot calibrate")
        return self.eegnet.calibrate_subject(subject_id, windows, labels)


_engine: HybridInferenceEngine | None = None


def get_engine() -> HybridInferenceEngine:
    global _engine
    if _engine is None:
        raise RuntimeError("Inference engine not initialised. Call init_engine() first.")
    return _engine


def init_engine(cfg: dict) -> None:
    global _engine
    model_type = cfg.get("model", {}).get("type", "eegnet")

    eegnet_engine = None
    lstm_engine = None

    eeg_cfg = cfg.get("eegnet", {})
    weights = os.getenv(
        "EEGNET_WEIGHTS_PATH",
        eeg_cfg.get("weights_path", "packages/model/artifacts/eegnet_sadt_best.pt"),
    )
    meta_path = Path(weights).with_name("eegnet_meta.json")
    if Path(weights).exists():
        meta = {}
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        eegnet_engine = EEGNetInferenceEngine(weights, meta, eeg_cfg)
        print(f"Loaded SADT CNN ({eegnet_engine.arch}) from {weights}")
    else:
        print(f"EEGNet weights not found at {weights}; CNN path disabled")

    lstm_weights = os.getenv("MODEL_WEIGHTS_PATH", "packages/model/artifacts/lstm_best.pt")
    scaler_path = os.getenv("SCALER_PATH", "packages/model/artifacts/scaler.pkl")
    if Path(lstm_weights).exists():
        try:
            mse_scales = cfg["entropy"]["mse_scales"]
            input_size = mse_scales + 2 + 3
            lstm_engine = FatigueInferenceEngine(
                weights_path=lstm_weights,
                scaler_path=scaler_path,
                cfg={**cfg["model"], **cfg["entropy"]},
                input_size=input_size,
            )
            print(f"Loaded BiLSTM from {lstm_weights}")
        except Exception as exc:
            print(f"BiLSTM init skipped: {exc}")

    if eegnet_engine is None and lstm_engine is None:
        raise RuntimeError("No model weights available for inference")

    prefer = model_type if model_type in ("eegnet", "lstm") else "eegnet"
    _engine = HybridInferenceEngine(eegnet_engine, lstm_engine, prefer=prefer)
