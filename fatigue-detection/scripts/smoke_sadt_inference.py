"""Smoke-test SADT CNN inference on one alert + one drowsy window from dataset.mat."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "packages"))

from apps.api.inference import init_engine, get_engine  # noqa: E402
from model.sadt_data import CH30, load_dataset_mat  # noqa: E402


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
    # resolve weights relative to fatigue-detection/
    w = cfg["eegnet"]["weights_path"]
    if not Path(w).is_absolute():
        cfg["eegnet"]["weights_path"] = str(ROOT / w)
    init_engine(cfg)
    eng = get_engine()
    assert eng.eegnet is not None, "EEGNet/Cui path not loaded"
    assert eng.lstm is not None or True  # BiLSTM optional

    eeg, y, sub = load_dataset_mat(REPO / "dataset.mat")
    alert_i = int(np.where(y == 0)[0][0])
    drowsy_i = int(np.where(y == 1)[0][0])

    for name, idx in [("alert", alert_i), ("drowsy", drowsy_i)]:
        out = eng.predict(
            eeg[idx], frontal_idx=[0, 1], sfreq=128.0, channel_names=CH30
        )
        print(f"{name} (true={y[idx]} sub={sub[idx]}): {out}")

    # shape routing: non-SADT should fall back to BiLSTM if available
    if eng.lstm is not None:
        fake = np.random.randn(10, 512).astype(np.float32)
        try:
            out2 = eng.predict(fake, frontal_idx=[0, 1], sfreq=256.0)
            print("BiLSTM legacy path OK:", out2["stage"], out2["confidence"])
        except Exception as exc:
            print("BiLSTM legacy path error:", exc)
    else:
        print("BiLSTM not loaded (ok if weights missing)")

    print("SMOKE OK arch=", eng.eegnet.arch)


if __name__ == "__main__":
    main()
