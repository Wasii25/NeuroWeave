"""
Live ESP32-S3 EEG reader (binary packets @ 230400 baud, 250 Hz).

Default: stream filtered windows into the NeuroWeave EXG API so the EXG Pill
dashboard LiveEEGOscilloscope shows the same waves (no Tk / matplotlib window).

Usage (repo root, API running on :8000):
  python eeg_waves.py
  python eeg_waves.py --port COM5
  python eeg_waves.py --plot          # old matplotlib window
"""
from __future__ import annotations

import argparse
import struct
import time
from collections import deque
from typing import Iterator

import numpy as np
import requests
import serial
from serial.tools import list_ports

BAUD_RATE = 230400
SAMPLE_RATE_HZ = 250.0
WINDOW_SECONDS = 4
WINDOW_SAMPLES = int(SAMPLE_RATE_HZ * WINDOW_SECONDS)

SYNC = b"\xC7\x7C"
END_BYTE = 0x01
PACKET_LENGTH = 6  # sync(2) + counter(1) + one uint16 sample(2) + end(1)

DEFAULT_API = "http://127.0.0.1:8000/api/v1/exg/waveform"


def find_esp32_port() -> str:
    ports = list(list_ports.comports())

    for port in ports:
        if port.vid == 0x303A:
            return port.device

    if len(ports) == 1:
        return ports[0].device

    choices = ", ".join(port.device for port in ports) or "none"
    raise RuntimeError(
        f"ESP32-S3 serial port not found. Available ports: {choices}"
    )


def parse_packets(buffer: bytearray) -> Iterator[tuple[int, int]]:
    while True:
        sync_index = buffer.find(SYNC)
        if sync_index < 0:
            if len(buffer) > 1:
                del buffer[:-1]
            return

        if sync_index:
            del buffer[:sync_index]

        if len(buffer) < PACKET_LENGTH:
            return

        packet = buffer[:PACKET_LENGTH]
        if packet[-1] != END_BYTE:
            del buffer[0]
            continue

        counter = packet[2]
        sample = struct.unpack(">H", packet[3:5])[0]
        del buffer[:PACKET_LENGTH]
        yield counter, sample


class EEGFilter:
    """First-order 0.5-40 Hz band-pass filter."""

    def __init__(self, sample_rate_hz: float = SAMPLE_RATE_HZ):
        dt = 1.0 / sample_rate_hz
        hp_rc = 1.0 / (2.0 * np.pi * 0.5)
        lp_rc = 1.0 / (2.0 * np.pi * 40.0)
        self.hp_alpha = hp_rc / (hp_rc + dt)
        self.lp_alpha = dt / (lp_rc + dt)
        self.previous_input = 0.0
        self.previous_highpass = 0.0
        self.previous_output = 0.0

    def process(self, value: float) -> float:
        highpass = self.hp_alpha * (
            self.previous_highpass + value - self.previous_input
        )
        output = self.previous_output + self.lp_alpha * (
            highpass - self.previous_output
        )

        self.previous_input = value
        self.previous_highpass = highpass
        self.previous_output = output
        return output


def open_serial(port: str | None = None) -> tuple[serial.Serial, str]:
    resolved = port or find_esp32_port()
    print(f"Opening {resolved} at {BAUD_RATE} baud...")
    ser = serial.Serial(resolved, BAUD_RATE, timeout=0)
    ser.reset_input_buffer()
    return ser, resolved


def stream_to_dashboard(
    port: str | None = None,
    api_url: str = DEFAULT_API,
    post_hz: float = 12.0,
    predict: bool = True,
) -> None:
    """Read ESP32 packets and push rolling windows to the EXG Pill dashboard API."""
    serial_port, resolved = open_serial(port)
    samples = deque([0.0] * WINDOW_SAMPLES, maxlen=WINDOW_SAMPLES)
    raw_samples = deque([0.0] * WINDOW_SAMPLES, maxlen=WINDOW_SAMPLES)
    packet_buffer = bytearray()
    eeg_filter = EEGFilter()
    packets_received = 0
    last_counter = None
    last_post = 0.0
    post_interval = 1.0 / max(post_hz, 1.0)

    print(
        f"Streaming → {api_url}\n"
        f"Open EXG Pill dashboard oscilloscope (no Tk window). Ctrl+C to stop."
    )

    try:
        while True:
            waiting = serial_port.in_waiting
            if waiting:
                packet_buffer.extend(serial_port.read(waiting))

            for counter, raw_sample in parse_packets(packet_buffer):
                raw_f = float(raw_sample)
                # Center around mid-ADC so band-pass sees AC EEG, not DC offset.
                centered = raw_f - 2048.0
                samples.append(eeg_filter.process(centered))
                raw_samples.append(centered)
                packets_received += 1
                last_counter = counter

            now = time.time()
            if packets_received < 32 or (now - last_post) < post_interval:
                time.sleep(0.001)
                continue

            payload = {
                "eeg": list(samples),
                "raw": list(raw_samples),
                "sfreq": SAMPLE_RATE_HZ,
                "source": "eeg_waves",
                "port": resolved,
                "packets": packets_received,
                "counter": last_counter,
                "predict": predict,
            }
            try:
                r = requests.post(api_url, json=payload, timeout=2.0)
                r.raise_for_status()
                last_post = now
                if packets_received % 250 == 0:
                    body = r.json()
                    print(
                        f"packets={packets_received} counter={last_counter} "
                        f"stage={body.get('stage')} score={body.get('fatigue_score')}"
                    )
            except requests.RequestException as exc:
                print(f"API post failed ({exc}) — is uvicorn on :8000?")
                time.sleep(0.5)
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        serial_port.close()
        print("Serial port closed.")


def run_plot(port: str | None = None) -> None:
    """Optional matplotlib window (legacy). Prefer stream_to_dashboard for the web UI."""
    import matplotlib

    try:
        matplotlib.use("QtAgg", force=True)
    except Exception:
        matplotlib.use("TkAgg", force=True)

    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    serial_port, resolved = open_serial(port)
    samples = deque([0.0] * WINDOW_SAMPLES, maxlen=WINDOW_SAMPLES)
    packet_buffer = bytearray()
    eeg_filter = EEGFilter()
    packets_received = 0
    last_counter = None

    x_axis = np.arange(WINDOW_SAMPLES) / SAMPLE_RATE_HZ
    figure, axis = plt.subplots(figsize=(12, 6))
    (wave_line,) = axis.plot(x_axis, samples, color="#1464f4", linewidth=1.1)
    status = axis.text(
        0.01,
        0.98,
        "Waiting for EEG data...",
        transform=axis.transAxes,
        va="top",
    )

    axis.set_title("Live EEG Waveform")
    axis.set_xlabel("Time (seconds)")
    axis.set_ylabel("Filtered ADC amplitude")
    axis.set_xlim(0, WINDOW_SECONDS)
    axis.set_ylim(-100, 100)
    axis.grid(alpha=0.25)

    def update(_frame):
        nonlocal packets_received, last_counter

        waiting = serial_port.in_waiting
        if waiting:
            packet_buffer.extend(serial_port.read(waiting))

        for counter, raw_sample in parse_packets(packet_buffer):
            centered = float(raw_sample) - 2048.0
            samples.append(eeg_filter.process(centered))
            packets_received += 1
            last_counter = counter

        values = np.asarray(samples)
        wave_line.set_ydata(values)

        visible_peak = max(25.0, float(np.percentile(np.abs(values), 99)) * 1.25)
        axis.set_ylim(-visible_peak, visible_peak)
        status.set_text(
            f"Port: {resolved}  |  Packets: {packets_received}"
            + (f"  |  Counter: {last_counter}" if last_counter is not None else "")
        )

        return wave_line, status

    animation = FuncAnimation(
        figure, update, interval=30, blit=False, cache_frame_data=False
    )

    try:
        plt.tight_layout()
        plt.show()
    finally:
        serial_port.close()
        print("Serial port closed.")

    return animation


def main():
    ap = argparse.ArgumentParser(description="ESP32 EEG → NeuroWeave EXG Pill oscilloscope")
    ap.add_argument("--port", default=None, help="Serial port (auto-detect Espressif VID if omitted)")
    ap.add_argument("--api", default=DEFAULT_API, help="Waveform ingest URL")
    ap.add_argument("--plot", action="store_true", help="Use matplotlib window instead of dashboard")
    ap.add_argument("--no-predict", action="store_true", help="Ingest waves only (skip EXG model)")
    ap.add_argument("--post-hz", type=float, default=12.0, help="Dashboard update rate")
    args = ap.parse_args()

    if args.plot:
        run_plot(args.port)
    else:
        stream_to_dashboard(
            port=args.port,
            api_url=args.api,
            post_hz=args.post_hz,
            predict=not args.no_predict,
        )


if __name__ == "__main__":
    main()
