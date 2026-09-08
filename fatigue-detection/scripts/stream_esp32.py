#!/usr/bin/env python3
"""
NeuroWeave ESP32 Real-Time EEG Biosignal Streamer & Bridge

Reads 256 Hz EEG samples from an ESP32 microcontroller via USB Serial (or simulated in --demo mode),
aggregates 3.0-second sliding windows (768 samples), extracts live band power features, and streams
predictions & live waveform snapshots to the NeuroWeave FastAPI backend and Dashboard.

Usage:
  python scripts/stream_esp32.py               # Auto-detects ESP32 serial port
  python scripts/stream_esp32.py --port /dev/cu.usbserial-0001
  python scripts/stream_esp32.py --demo        # Interactive hardware simulation mode
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import requests

# Root setup
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages"))
sys.path.insert(0, str(ROOT))


def find_serial_ports() -> list[str]:
    """Scan and return potential ESP32 / USB-serial ports across macOS, Linux, and Windows."""
    ports: list[str] = []

    # macOS USB Serial devices
    ports.extend(glob.glob("/dev/cu.usbserial*"))
    ports.extend(glob.glob("/dev/cu.wchusbserial*"))
    ports.extend(glob.glob("/dev/cu.SLAB_USBtoUART*"))
    ports.extend(glob.glob("/dev/cu.usbmodem*"))

    # Linux devices
    ports.extend(glob.glob("/dev/ttyUSB*"))
    ports.extend(glob.glob("/dev/ttyACM*"))

    # Windows COM ports (if on Windows)
    if os.name == "nt":
        for i in range(1, 32):
            ports.append(f"COM{i}")

    # Fallback to pyserial list_ports if available
    try:
        import serial.tools.list_ports
        for p in serial.tools.list_ports.comports():
            if p.device not in ports:
                ports.append(p.device)
    except Exception:
        pass

    return ports


def filter_eeg_window(samples: list[float], sfreq: float = 256.0) -> list[float]:
    """Applies 0.5-30 Hz bandpass and 50Hz notch filters to remove drift and powerline noise."""
    arr = np.asarray(samples, dtype=np.float32)
    if len(arr) < 32:
        return samples

    try:
        from scipy.signal import butter, filtfilt, iirnotch
        # 2nd-order Butterworth bandpass (0.5 to 30.0 Hz)
        b, a = butter(2, [0.5, 30.0], btype="bandpass", fs=sfreq)
        clean = filtfilt(b, a, arr)
        # 50Hz Notch filter
        b_n, a_n = iirnotch(50.0, 20.0, fs=sfreq)
        clean = filtfilt(b_n, a_n, clean)
        return clean.astype(float).tolist()
    except Exception:
        # Fallback simple DC removal
        return (arr - np.mean(arr)).tolist()


def evaluate_signal_quality(samples: list[float]) -> dict:
    """Assess electrode contact impedance and wire connection status."""
    arr = np.asarray(samples, dtype=np.float32)
    if len(arr) < 16:
        return {"quality": 0, "status": "SYNCING", "lead_off": False}

    rms = float(np.sqrt(np.mean(arr ** 2)))
    p2p = float(np.ptp(arr))

    if rms < 0.2 or p2p < 0.3:
        return {"quality": 5, "status": "FLATLINE / SENSOR OFF", "lead_off": True}
    if rms > 700 or p2p > 2000:
        return {"quality": 15, "status": "RAIL SATURATED / WIRE DETACHED", "lead_off": True}
    if rms > 160 or p2p > 500:
        return {"quality": 55, "status": "MODERATE NOISE (MOVEMENT)", "lead_off": False}
    return {"quality": 95, "status": "OPTIMAL CONTACT (CLEAN EEG)", "lead_off": False}


def post_window(api_url: str, samples: list[float], sfreq: float) -> dict:
    """Filter window, assess wire quality, and send to backend endpoint."""
    # Apply DSP noise reduction filter
    clean_samples = filter_eeg_window(samples, sfreq)
    sqi = evaluate_signal_quality(clean_samples)

    # Downsample for real-time dashboard plotting (128 points)
    downsample_factor = max(1, len(clean_samples) // 128)
    plot_data = clean_samples[::downsample_factor]

    payload = {
        "eeg": clean_samples,
        "sfreq": float(sfreq),
        "ingest": True,
        "eeg_plot": {
            "channels": ["ESP32-EEG"],
            "data": [plot_data],
            "sfreq": sfreq,
            "duration_s": round(len(clean_samples) / sfreq, 2),
            "decim": downsample_factor,
        },
        "source": "esp32_hardware",
        "signal_quality": sqi,
    }

    resp = requests.post(api_url, json=payload, timeout=5)
    resp.raise_for_status()
    out = resp.json()
    out["sqi"] = sqi
    return out


def run_demo(api_url: str, sfreq: float = 256.0, window_s: float = 3.0, fps: float = 2.0):
    """Generates synthetic EEG mimicking real alert/drowsy transitions for hardware-in-the-loop test."""
    n = int(round(sfreq * window_s))
    print(f"\n⚡ Starting ESP32 EEG Streamer in [DEMO / SIMULATION] mode")
    print(f"Target API: {api_url}")
    print(f"Window: {n} samples ({window_s}s @ {sfreq} Hz) | Update Rate: {fps} Hz\n")
    print(f"{'STEP':<8}{'STAGE':<16}{'FATIGUE SCORE':<16}{'CONFIDENCE':<14}{'STATUS'}")
    print("=" * 64)

    step = 0
    t_global = 0.0

    try:
        while True:
            t = np.arange(n) / sfreq + t_global
            t_global += 1.0 / fps

            # Transition between alert (high beta 18-22 Hz) and fatigued (high theta 5-7 Hz, slow alpha 8-10 Hz)
            phase = (math.sin(step * 0.1) + 1.0) / 2.0  # oscillates 0.0 to 1.0 smoothly

            # Alert component (Beta: 18Hz)
            beta = 0.25 * (1.0 - phase) * np.sin(2 * np.pi * 18 * t)
            # Drowsy component (Theta: 6Hz, Alpha: 9Hz)
            theta = 0.45 * phase * np.sin(2 * np.pi * 6 * t)
            alpha = 0.35 * phase * np.sin(2 * np.pi * 9 * t)
            # Background 1/f noise
            noise = 0.08 * np.random.randn(n)

            # Add occasional eye-blink artifacts (0.2s duration)
            if step % 7 == 0:
                blink_loc = n // 2
                blink = 1.2 * np.exp(-0.5 * ((np.arange(n) - blink_loc) / 12) ** 2)
            else:
                blink = 0.0

            signal = beta + theta + alpha + noise + blink

            try:
                out = post_window(api_url, signal.astype(float).tolist(), sfreq)
                stage = out.get("stage", "Unknown")
                score = out.get("fatigue_score", 0.0)
                conf = out.get("confidence", 0.0)

                # Color formatting
                stage_color = "\033[92m" if stage == "Alert" else ("\033[93m" if stage == "EarlyFatigue" else "\033[91m")
                reset_color = "\033[0m"

                print(
                    f"#{step:<7}{stage_color}{stage:<16}{reset_color}"
                    f"{score:<16.3f}{(conf * 100):<12.1f}% [Streaming 256Hz]"
                )
            except requests.exceptions.RequestException as e:
                print(f"#{step:<7} \033[91mAPI Offline\033[0m ({e.__class__.__name__}) — Retrying in 1s...")

            step += 1
            time.sleep(1.0 / fps)

    except KeyboardInterrupt:
        print("\n\nStreamer stopped by user.")


def run_serial(port: str, baud: int, api_url: str, sfreq: float, window_s: float):
    """Streams live EEG from ESP32 serial port to the API."""
    try:
        import serial
    except ImportError:
        print("ERROR: 'pyserial' not found. Install it via: pip install pyserial")
        sys.exit(1)

    n = int(round(sfreq * window_s))
    buf: deque[float] = deque(maxlen=n)

    print(f"\n=======================================================")
    print(f" NeuroWeave ESP32 Hardware Streamer")
    print(f"=======================================================")
    print(f" Connecting to: {port} at {baud} baud")
    print(f" Buffer Window: {n} samples ({window_s}s @ {sfreq} Hz)")
    print(f" API Target:    {api_url}")
    print(f"=======================================================\n")

    try:
        ser = serial.Serial(port, baud, timeout=1)
    except Exception as exc:
        print(f"\033[91mFailed to open serial port {port}:\033[0m {exc}")
        ports = find_serial_ports()
        if ports:
            print(f"Available ports found: {', '.join(ports)}")
        else:
            print("No USB serial devices detected. Ensure ESP32 is plugged in with data USB cable.")
            print("Tip: Run with '--demo' to test the software pipeline without hardware.")
        sys.exit(1)

    print("Connected! Initializing EEG buffer (waiting for 3.0s of data)...")
    time.sleep(1.5)

    last_post = 0.0
    sample_count = 0
    start_time = time.time()

    try:
        while True:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            if not line:
                continue

            # Check for ESP32 boot banner
            if line.startswith("INIT:NEUROWAVE_ESP32_EEG"):
                print(f"★ ESP32 Handshake Received: {line}")
                continue

            # Parse sample: handles comma-delimited ("timestamp,val") or single value
            part = line.split(",")[-1].strip()
            try:
                val = float(part)
            except ValueError:
                continue

            buf.append(val)
            sample_count += 1
            now = time.time()

            # Output telemetry every 1.0 second once window is filled
            if len(buf) >= n and (now - last_post) >= 1.0:
                try:
                    out = post_window(api_url, list(buf), sfreq)
                    stage = out.get("stage", "Unknown")
                    score = out.get("fatigue_score", 0.0)
                    conf = out.get("confidence", 0.0)

                    actual_hz = sample_count / (now - start_time) if (now - start_time) > 0 else sfreq
                    stage_color = "\033[92m" if stage == "Alert" else ("\033[93m" if stage == "EarlyFatigue" else "\033[91m")
                    reset = "\033[0m"

                    print(
                        f"[{time.strftime('%H:%M:%S')}] {stage_color}{stage:<14}{reset} "
                        f"Fatigue={score:.3f} Conf={conf*100:.1f}% | "
                        f"Rate={actual_hz:.1f} Hz | Samples={sample_count}"
                    )
                except requests.exceptions.RequestException as err:
                    print(f"[{time.strftime('%H:%M:%S')}] \033[91mAPI Error:\033[0m {err}")

                last_post = now

    except KeyboardInterrupt:
        print("\nStopping ESP32 serial streamer...")
    finally:
        ser.close()
        print("Serial port closed.")


def main():
    parser = argparse.ArgumentParser(description="NeuroWeave ESP32 Hardware EEG Streamer")
    parser.add_argument("--port", default="auto", help="Serial port (or 'auto' to discover)")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate (default: 115200)")
    parser.add_argument("--api", default="http://127.0.0.1:8000/api/v1/exg/predict", help="Backend API predict URL")
    parser.add_argument("--sfreq", type=float, default=256.0, help="Sampling frequency in Hz")
    parser.add_argument("--window-s", type=float, default=3.0, help="Window size in seconds")
    parser.add_argument("--demo", action="store_true", help="Run simulated EEG stream without ESP32 hardware")

    args = parser.parse_args()

    if args.demo:
        run_demo(args.api, args.sfreq, args.window_s)
        return

    # Auto-detect port if requested
    port = args.port
    if port == "auto":
        candidates = find_serial_ports()
        if not candidates:
            print("No serial ports detected.")
            print("Run with '--demo' to test pipeline or verify ESP32 is plugged in.")
            sys.exit(1)
        port = candidates[0]
        print(f"Auto-selected serial port: {port}")

    run_serial(port, args.baud, args.api, args.sfreq, args.window_s)


if __name__ == "__main__":
    main()
