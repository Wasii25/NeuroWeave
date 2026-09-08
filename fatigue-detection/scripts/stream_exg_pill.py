#!/usr/bin/env python
"""
Stream 1-channel BioAmp EXG Pill samples from Arduino serial into the EXG API.

Arduino: use Upside Down Labs EEG Filter sketch (~256 Hz), print one sample per line.

Usage (from fatigue-detection/):
  set PYTHONPATH=packages;.
  python scripts/stream_exg_pill.py --port COM3
  python scripts/stream_exg_pill.py --demo   # no hardware: synthetic sine → API
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_cfg(path: Path) -> dict:
    if path.is_file():
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {}


def post_window(api_url: str, samples: list[float], sfreq: float) -> dict:
    r = requests.post(
        api_url,
        json={"eeg": samples, "sfreq": sfreq, "ingest": True},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()


def run_demo(api_url: str, sfreq: float, window_s: float, n_iters: int = 20):
    n = int(round(sfreq * window_s))
    t = np.arange(n) / sfreq
    for i in range(n_iters):
        # alternate "alert-like" (higher beta) vs "drowsy-like" (higher theta)
        if i % 2 == 0:
            sig = 0.3 * np.sin(2 * np.pi * 18 * t) + 0.05 * np.random.randn(n)
        else:
            sig = 0.5 * np.sin(2 * np.pi * 6 * t) + 0.05 * np.random.randn(n)
        out = post_window(api_url, sig.astype(float).tolist(), sfreq)
        print(f"[demo {i}] stage={out.get('stage')} score={out.get('fatigue_score')} conf={out.get('confidence')}")
        time.sleep(1.0)


def run_serial(port: str, baud: int, api_url: str, sfreq: float, window_s: float):
    try:
        import serial
    except ImportError as exc:
        raise SystemExit("pip install pyserial") from exc

    n = int(round(sfreq * window_s))
    buf: deque[float] = deque(maxlen=n)
    print(f"Opening {port} @ {baud}, window={n} samples ({window_s}s @ {sfreq}Hz)")
    ser = serial.Serial(port, baud, timeout=1)
    time.sleep(2.0)
    last_post = 0.0
    try:
        while True:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            # accept "123" or "ch,123" or float
            part = line.split(",")[-1].strip()
            try:
                val = float(part)
            except ValueError:
                continue
            buf.append(val)
            now = time.time()
            if len(buf) >= n and (now - last_post) >= 1.0:
                out = post_window(api_url, list(buf), sfreq)
                print(
                    f"stage={out.get('stage')} score={out.get('fatigue_score')} "
                    f"conf={out.get('confidence')} model={out.get('model')}"
                )
                last_post = now
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        ser.close()


def main():
    cfg = load_cfg(ROOT / "config" / "exg1ch.yaml")
    ser_cfg = cfg.get("serial", {})
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=ser_cfg.get("port", "COM3"))
    ap.add_argument("--baud", type=int, default=int(ser_cfg.get("baud", 115200)))
    ap.add_argument("--api", default=ser_cfg.get("api_url", "http://127.0.0.1:8000/api/v1/exg/predict"))
    ap.add_argument("--sfreq", type=float, default=float(cfg.get("sfreq", 256)))
    ap.add_argument("--window-s", type=float, default=float(cfg.get("window_s", 3.0)))
    ap.add_argument("--demo", action="store_true", help="Synthetic stream without Arduino")
    args = ap.parse_args()

    if args.demo:
        run_demo(args.api, args.sfreq, args.window_s)
    else:
        run_serial(args.port, args.baud, args.api, args.sfreq, args.window_s)


if __name__ == "__main__":
    main()
