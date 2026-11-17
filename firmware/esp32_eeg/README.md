# NeuroWeave ESP32 EEG Firmware Guide

This firmware turns any standard ESP32 development board (e.g., ESP32 NodeMCU, DOIT DevKit V1, ESP32-WROOM-32) into a real-time 256 Hz EEG acquisition device for NeuroWeave Fatigue Detection.

---

## 1. Hardware Pinout

| ESP32 Pin | BioAmp EXG Pill / EEG Sensor | Notes |
|:---|:---|:---|
| **3V3** | VCC | Clean 3.3V analog power rail |
| **GND** | GND | Ground |
| **GPIO 34** | OUT / Signal | **ADC1_CH6** (Safe to use simultaneously with Wi-Fi & Bluetooth) |
| **GPIO 2** | Onboard LED | Status heartbeat blink (1 Hz = sampling active) |

> **Electrode Placement (Single-Channel Fp1 / Forehead Montage)**:
> - **IN+**: Forehead / Fp1 or Fp2 (Signal)
> - **IN-**: Forehead reference or mastoid (behind ear)
> - **REF**: Earlobe or bony point (Ground reference)

---

## 2. Flashing using Arduino IDE

1. Open **Arduino IDE** (v2.x recommended).
2. Install ESP32 board support:
   - **Settings** -> **Additional Boards Manager URLs**:
     `https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json`
   - **Tools** -> **Board** -> **Boards Manager** -> Search `esp32` -> Click **Install**.
3. Select board: **Tools** -> **Board** -> **esp32** -> **ESP32 Dev Module**.
4. Select Port: **Tools** -> **Port** -> Select your ESP32 serial port (`/dev/cu.usbserial...` on Mac or `COMx` on Windows).
5. Open `firmware/esp32_eeg/esp32_eeg.ino`.
6. Click **Upload** (arrow icon). If your board requires pressing BOOT, hold the **BOOT** button when `Connecting......` appears.

---

## 3. Streaming to the NeuroWeave Dashboard

Once flashed, you have 3 ways to view live EEG and fatigue detection:

### Option A: Direct Web Serial in Browser (Zero Install!)
1. Open the NeuroWeave Dashboard (`http://localhost:5173`).
2. Click **⬡ ESP32 Live** in the top bar.
3. Click **🔌 Connect ESP32 (Web Serial)**.
4. Select your ESP32 in the browser popup and click **Connect**.
5. Live EEG waveforms and fatigue predictions stream directly at 256 Hz!

### Option B: Python Bridge Streamer
Run the dedicated streaming script from the repository root:
```bash
python fatigue-detection/scripts/stream_esp32.py --port auto
```
If your ESP32 is not yet connected or you want to verify the pipeline:
```bash
python fatigue-detection/scripts/stream_esp32.py --demo
```

### Option C: Wi-Fi Direct Ingestion
In `esp32_eeg.ino`:
1. Set `#define ENABLE_WIFI 1`
2. Enter your `WIFI_SSID`, `WIFI_PASSWORD`, and `API_URL` (e.g. `http://192.168.1.50:8000/api/v1/esp32/stream`).
3. Flash the ESP32. It will post EEG windows over your local Wi-Fi directly to the backend.
