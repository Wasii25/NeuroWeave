/*
 * ============================================================================
 * NeuroWeave ESP32 EEG / EXG Biosignal Acquisition & Auto-Filter Firmware
 * ============================================================================
 * 
 * Hardware Wiring Guide (BioAmp EXG Pill / AD8232 / OpenBCI):
 *   ESP32 Pin          EEG Sensor Wire          Function
 *   -------------------------------------------------------------------------
 *   3V3        <---->  VCC / +3.3V             Clean Analog Power Rail
 *   GND        <---->  GND                     Common System Ground
 *   GPIO 34    <---->  OUT / Signal            ADC1_CH6 (Zero Wi-Fi conflict)
 *   GPIO 2     <---->  Onboard LED             Status Heartbeat Indicator
 * 
 * Electrode Placement (Forehead Single-Channel Fp1 Montage):
 *   - IN+ (Signal)    -> Left Forehead (Fp1, ~2cm above left eyebrow)
 *   - IN- (Reference) -> Mastoid (bony ridge behind ear) or right forehead
 *   - REF (Ground)    -> Earlobe or back of neck
 * 
 * Multi-Stage Noise Reduction Pipeline (Runs on ESP32):
 *   1. 4x Hardware ADC Oversampling (reduces quantization noise)
 *   2. DC Offset Remover (0.5 Hz High-Pass Filter)
 *   3. 50Hz / 60Hz Powerline Hum Notch Filter (Q = 20)
 *   4. 30 Hz Butterworth Low-Pass Filter (EMG/Muscle Artifact Attenuation)
 *   5. Real-Time Hardware Lead-Off / Wire Detachment Detection
 * ============================================================================
 */

#include <Arduino.h>

// ---------------------- User Configuration ----------------------
#define EEG_PIN            34        // ADC1_CH6 (Safe with Wi-Fi / Bluetooth)
#define LED_PIN            2         // ESP32 On-board LED
#define BAUD_RATE          115200    // USB Serial Baud Rate
#define SAMPLE_RATE_HZ     256       // 256 Hz standard physiological sampling rate
#define NOTCH_50HZ         true      // true = 50Hz (India/EU/Asia), false = 60Hz (Americas)

// Optional Wi-Fi Direct Ingestion (Set to 1 to enable)
#define ENABLE_WIFI        0
#if ENABLE_WIFI
  #include <WiFi.h>
  #include <HTTPClient.h>
  const char* WIFI_SSID     = "YOUR_WIFI_SSID";
  const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
  const char* API_URL       = "http://192.168.1.100:8000/api/v1/esp32/stream";
  #define WIFI_BATCH_SIZE   128     // Send 0.5s of data per HTTP POST
  float wifiBuffer[WIFI_BATCH_SIZE];
  int wifiBufIdx = 0;
#endif

// ---------------------- Timing Constants ----------------------
const unsigned long SAMPLE_INTERVAL_US = 1000000UL / SAMPLE_RATE_HZ; // ~3906 us
unsigned long lastSampleTime = 0;
unsigned long lastLedBlink    = 0;
bool ledState = false;

// ---------------------- Baseline Calibration ----------------------
float baselineOffset_mV = 1650.0f; // Default center ~1.65V

// ---------------------- Digital Filter States ----------------------
// 1. DC Blocking High-Pass Filter (0.5 Hz @ 256 Hz)
const float DC_POLE = 0.992f;
float hp_prevInput = 0.0f;
float hp_prevOutput = 0.0f;

// 2. 50Hz / 60Hz Notch Filter (2nd Order IIR Biquad @ 256 Hz, Q ~ 20)
#if NOTCH_50HZ
  const float nb0 =  0.95654323f;
  const float nb1 = -0.62916666f;
  const float nb2 =  0.95654323f;
  const float na1 = -0.62916666f;
  const float na2 =  0.91308645f;
#else
  const float nb0 =  0.95654323f;
  const float nb1 = -0.19832773f;
  const float nb2 =  0.95654323f;
  const float na1 = -0.19832773f;
  const float na2 =  0.91308645f;
#endif
float notch_x1 = 0.0f, notch_x2 = 0.0f;
float notch_y1 = 0.0f, notch_y2 = 0.0f;

// 3. 30 Hz Low-Pass Filter (Butterworth 2nd Order @ 256 Hz for EMG/noise rejection)
// fc = 30Hz, fs = 256Hz -> w0 = 2*pi*30/256 = 0.7363 rad
const float lp_b0 = 0.0913f;
const float lp_b1 = 0.1826f;
const float lp_b2 = 0.0913f;
const float lp_a1 = -0.9824f;
const float lp_a2 = 0.3476f;
float lp_x1 = 0.0f, lp_x2 = 0.0f;
float lp_y1 = 0.0f, lp_y2 = 0.0f;

// Filter Pipeline Function
float filterSample(float raw_uV) {
  // Stage 1: DC Blocker (High-Pass 0.5 Hz)
  float dcClean = raw_uV - hp_prevInput + DC_POLE * hp_prevOutput;
  hp_prevInput = raw_uV;
  hp_prevOutput = dcClean;

  // Stage 2: 50/60Hz Mains Notch
  float notchOut = nb0 * dcClean + nb1 * notch_x1 + nb2 * notch_x2 - na1 * notch_y1 - na2 * notch_y2;
  notch_x2 = notch_x1;
  notch_x1 = dcClean;
  notch_y2 = notch_y1;
  notch_y1 = notchOut;

  // Stage 3: 30Hz Low-Pass (Attenuate muscle tension & RF noise)
  float lpOut = lp_b0 * notchOut + lp_b1 * lp_x1 + lp_b2 * lp_x2 - lp_a1 * lp_y1 - lp_a2 * lp_y2;
  lp_x2 = lp_x1;
  lp_x1 = notchOut;
  lp_y2 = lp_y1;
  lp_y1 = lpOut;

  return lpOut;
}

#if ENABLE_WIFI
void sendWifiBatch() {
  if (WiFi.status() != WL_CONNECTED) return;
  HTTPClient http;
  http.begin(API_URL);
  http.addHeader("Content-Type", "application/json");

  String json = "{\"samples\":[";
  for (int i = 0; i < WIFI_BATCH_SIZE; i++) {
    json += String(wifiBuffer[i], 2);
    if (i < WIFI_BATCH_SIZE - 1) json += ",";
  }
  json += "],\"sfreq\":256.0}";

  int httpCode = http.POST(json);
  http.end();
}
#endif

void setup() {
  Serial.begin(BAUD_RATE);
  pinMode(LED_PIN, OUTPUT);
  pinMode(EEG_PIN, INPUT);

  // Configure ESP32 ADC: 12-bit (0 - 4095), 11dB attenuation (~0 - 3.3V full scale)
  analogReadResolution(12);
  analogSetAttenuation(ADC_11db);

  delay(600);

  // Initial Handshake Banner
  Serial.println("INIT:NEUROWAVE_ESP32_EEG");
  Serial.printf("CONF:SFREQ=%d:BAUD=%d:PIN=%d:NOTCH=%s\n",
    SAMPLE_RATE_HZ, BAUD_RATE, EEG_PIN, NOTCH_50HZ ? "50Hz" : "60Hz");

  // Calibrate Initial Baseline DC Offset (average 300 readings)
  long sum = 0;
  for (int i = 0; i < 300; i++) {
    sum += analogRead(EEG_PIN);
    delayMicroseconds(2000);
  }
  baselineOffset_mV = ((sum / 300.0f) * 3300.0f) / 4095.0f;
  Serial.printf("INFO:CALIBRATED_BASELINE=%.1fmV\n", baselineOffset_mV);

#if ENABLE_WIFI
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  while (WiFi.status() != WL_CONNECTED) {
    delay(200);
    digitalWrite(LED_PIN, !digitalRead(LED_PIN));
  }
  digitalWrite(LED_PIN, HIGH);
#endif

  lastSampleTime = micros();
}

void loop() {
  unsigned long now = micros();

  // Strict 256 Hz Interval Loop (3906.25 us)
  if (now - lastSampleTime >= SAMPLE_INTERVAL_US) {
    lastSampleTime += SAMPLE_INTERVAL_US;

    // 4x Hardware ADC Oversampling (Averages out thermal and digital clock ripple)
    int adcSum = 0;
    for (int k = 0; k < 4; k++) {
      adcSum += analogRead(EEG_PIN);
    }
    float rawAdc = adcSum / 4.0f;

    // Real-Time Lead-Off / Wire Detachment Detection
    // If ADC is clamped near 0V or near 3.3V (rail saturation), electrode wire is disconnected
    if (rawAdc < 30.0f || rawAdc > 4065.0f) {
      Serial.println("WARN:LEAD_OFF:0.0");
      return;
    }

    // Convert to millivolts and microvolts relative to calibrated baseline
    float voltage_mV = (rawAdc * 3300.0f) / 4095.0f;
    float deviation_uV = (voltage_mV - baselineOffset_mV) * 10.0f; // Scale to uV

    // Apply Multi-Stage DSP Auto-Filter (DC Blocker + Notch + 30Hz Low-Pass)
    float clean_uV = filterSample(deviation_uV);

    // Stream single filtered microvolt sample per line
    Serial.println(clean_uV, 2);

#if ENABLE_WIFI
    wifiBuffer[wifiBufIdx++] = clean_uV;
    if (wifiBufIdx >= WIFI_BATCH_SIZE) {
      sendWifiBatch();
      wifiBufIdx = 0;
    }
#endif
  }

  // 1 Hz Status Heartbeat Blink on GPIO 2
  if (millis() - lastLedBlink >= 500) {
    lastLedBlink = millis();
    ledState = !ledState;
    digitalWrite(LED_PIN, ledState ? HIGH : LOW);
  }
}
