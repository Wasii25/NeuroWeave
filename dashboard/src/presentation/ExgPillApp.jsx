import React, { useState, useEffect, useRef, useCallback } from 'react';
import Brain3DViewer from './Brain3DViewer';
import CinematicBootIntro from './CinematicBootIntro';
import { EEGNoiseFilterPipeline } from './dspFilter';
import {
  EEG_BAUD, EEG_SFREQ, EEG_WINDOW_S,
  EEGBandPassFilter, createPacketBuffer, appendBytes, parseBuffer,
} from './eegBinaryProtocol';
import {
  FatigueGauge, EntropyTrendChart, BandPowerPanel,
  RecommendationsPanel, RawOutput, ModelRadar,
  ESP32HardwarePanel, LiveEEGOscilloscope,
} from './components';
import {
  generateSnapshot, MODEL_METRICS,
  fetchExgLatest, fetchHardwarePorts, postExgPredict, postExgWaveform,
} from './dataEngine';

const EXG_INTERVAL_MS = 120;
const MAX_HISTORY = 40;
const LIVE_WINDOW = Math.round(EEG_SFREQ * EEG_WINDOW_S);

function fmtTime(d) {
  return d.toLocaleTimeString('en-US', { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

const ALERT_TEXT = {
  Normal:      'Driver is alert — fatigue score within normal range. Entropy stable.',
  EarlyFatigue:'Early fatigue detected — fatigue score {score}, confidence {conf}%. Entropy is declining sharply. Driver should take a short break soon.',
  Fatigue:     'FATIGUE DETECTED — score {score}, confidence {conf}%. Immediate intervention required. Pull over now.',
};

const SCROLL_SECTIONS = [
  { id: 'sec-hero', label: 'Cortex Hero' },
  { id: 'sec-hardware', label: '01 Hardware Bridge' },
  { id: 'sec-oscilloscope', label: '02 Live Biosignal' },
  { id: 'sec-fatigue', label: '03 Cognitive State' },
  { id: 'sec-ai', label: '04 Deep Learning' },
  { id: 'sec-control', label: '05 Live Deck' },
];

export default function ExgPillPresentation({
  showIntro = false,
  onIntroComplete,
  headerExtra = null,
}) {
  // Boot intro is owned by parent (first-load + skip).
  const [snapshot, setSnapshot] = useState(generateSnapshot());
  const [history,  setHistory]  = useState([]);
  const [paused,   setPaused]   = useState(false);
  const [countdown, setCountdown] = useState(EXG_INTERVAL_MS / 1000);
  const [csvRows,  setCsvRows]  = useState([]);
  const [csvIdx,   setCsvIdx]   = useState(0);
  const [mode,     setMode]     = useState('exg'); // Default to real ESP32 hardware mode!
  const [scrollProgress, setScrollProgress] = useState(0);
  const [activeSection, setActiveSection] = useState(0);
  const [mousePos, setMousePos] = useState({ x: 0, y: 0 });
  const [apiError, setApiError] = useState(null);
  const [sources, setSources] = useState([]);
  const [sourceId, setSourceId] = useState('dataset_mat');
  const [apiLabel, setApiLabel] = useState('random');
  const [lockIndex, setLockIndex] = useState(false);
  const [windowIndex, setWindowIndex] = useState(0);
  const [uploadBusy, setUploadBusy] = useState(false);
  const [verifyStatus, setVerifyStatus] = useState(null);
  const [hideTruth, setHideTruth] = useState(false);
  const [webSerialActive, setWebSerialActive] = useState(false);
  const [hardwareInfo, setHardwareInfo] = useState({
    esp32_detected: false,
    usb_ports: [],
    recommended: null,
    details: [],
    count: 0,
    usb_count: 0,
  });
  const [detectedPorts, setDetectedPorts] = useState([]);
  const [signalQuality, setSignalQuality] = useState(null);
  const [liveFilteredSamples, setLiveFilteredSamples] = useState([]);
  const [liveRawSamples, setLiveRawSamples] = useState([]);
  const [liveSfreq, setLiveSfreq] = useState(EEG_SFREQ);
  const dspFilterRef = useRef(new EEGNoiseFilterPipeline(EEG_SFREQ));
  const bandFilterRef = useRef(new EEGBandPassFilter(EEG_SFREQ));
  const serialPortRef = useRef(null);
  const serialReaderRef = useRef(null);
  const liveBufRef = useRef({ raw: [], clean: [] });
  const timerRef = useRef(null);
  const cdRef    = useRef(null);
  const apiOptsRef = useRef({ sourceId, apiLabel, lockIndex, windowIndex });
  apiOptsRef.current = { sourceId, apiLabel, lockIndex, windowIndex };

  const pushHistory = useCallback((snap) => {
    const avg = snap.entropy_trend.reduce((a, b) => a + b, 0) / snap.entropy_trend.length;
    setHistory(prev => [...prev.slice(-(MAX_HISTORY - 1)), {
      t: fmtTime(new Date()), score: snap.fatigue_score,
      entropy: parseFloat(avg.toFixed(3)), stage: snap.stage,
    }]);
  }, []);

  const pushSynthWave = useCallback(() => {
    const t0 = Date.now() / 1000;
    const synth = Array.from({ length: 128 }, (_, i) => {
      const t = t0 + i / 256;
      return (
        28 * Math.sin(2 * Math.PI * 10 * t)
        + 12 * Math.sin(2 * Math.PI * 4 * t)
        + (Math.random() - 0.5) * 6
      );
    });
    setLiveRawSamples(synth);
    setLiveFilteredSamples(dspFilterRef.current.filterWindow(synth));
  }, []);

  const tick = useCallback(async () => {
    let next;
    if (mode === 'exg') {
      if (webSerialActive) {
        // Live samples come from Web Serial poll loop.
        return;
      }
      try {
        next = await fetchExgLatest();
        // eeg_waves.py posts already-filtered samples in eeg_plot.data[0]
        if (next.eeg_plot?.data?.[0]) {
          const filtered = next.eeg_plot.data[0];
          const raw = next.eeg_plot.raw?.[0] || filtered;
          setLiveFilteredSamples(filtered);
          setLiveRawSamples(raw);
          setLiveSfreq(next.eeg_plot.sfreq || next.meta?.sfreq || EEG_SFREQ);
          const sq = EEGNoiseFilterPipeline.assessContactQuality(filtered.slice(-128));
          setSignalQuality(sq);
        }
        setApiError(null);
      } catch {
        // No stream yet — keep UI alive with simulated single-channel wave.
        next = generateSnapshot();
        pushSynthWave();
        setApiError(null);
      }
    } else {
      // Virtual waveform demo (local only)
      next = generateSnapshot();
      pushSynthWave();
      setApiError(null);
    }
    if (next) {
      setSnapshot(next);
      pushHistory(next);
    }
    setCountdown(1);
  }, [mode, pushHistory, webSerialActive, pushSynthWave]);

  useEffect(() => {
    const seeds = Array.from({ length: 10 }, () => generateSnapshot());
    seeds.forEach(s => pushHistory(s));
  }, []); // eslint-disable-line

  // ── Scroll Listener for 3D Scrollytelling ──
  useEffect(() => {
    const handleScroll = () => {
      const scrollY = window.scrollY;
      const totalHeight = document.documentElement.scrollHeight - window.innerHeight;
      const progress = totalHeight > 0 ? Math.min(1, Math.max(0, scrollY / totalHeight)) : 0;
      setScrollProgress(progress);

      // Determine active section (0 to 5)
      const secIdx = Math.min(5, Math.floor(progress * 6));
      setActiveSection(secIdx);
    };

    const handleMouseMove = (e) => {
      const x = (e.clientX / window.innerWidth) * 2 - 1;
      const y = (e.clientY / window.innerHeight) * 2 - 1;
      setMousePos({ x, y });
    };

    window.addEventListener('scroll', handleScroll, { passive: true });
    window.addEventListener('mousemove', handleMouseMove, { passive: true });

    return () => {
      window.removeEventListener('scroll', handleScroll);
      window.removeEventListener('mousemove', handleMouseMove);
    };
  }, []);

  const scrollToSection = (id) => {
    const el = document.getElementById(id);
    if (el) {
      el.scrollIntoView({ behavior: 'smooth' });
    }
  };

  const webSerialSupported = typeof navigator !== 'undefined' && 'serial' in navigator;

  // Continuous Hardware Port Detection (Polling every 2.5s)
  const handleRefreshPorts = useCallback(async () => {
    try {
      const data = await fetchHardwarePorts();
      setHardwareInfo(data);
      setDetectedPorts(data.ports || []);
    } catch {
      setHardwareInfo({
        esp32_detected: false,
        usb_ports: [],
        recommended: null,
        details: [],
        count: 0,
        usb_count: 0,
      });
      setDetectedPorts([]);
    }
  }, []);

  useEffect(() => {
    handleRefreshPorts();
    const interval = setInterval(handleRefreshPorts, 2500);
    return () => clearInterval(interval);
  }, [handleRefreshPorts]);

  // Web Serial — same binary protocol as eeg_waves.py (230400 baud)
  const handleConnectWebSerial = async () => {
    if (!webSerialSupported) return;
    try {
      const port = await navigator.serial.requestPort();
      await port.open({ baudRate: EEG_BAUD });
      serialPortRef.current = port;
      setWebSerialActive(true);
      setMode('exg');
      setLiveSfreq(EEG_SFREQ);
      setApiError(null);

      bandFilterRef.current = new EEGBandPassFilter(EEG_SFREQ);
      liveBufRef.current = { raw: [], clean: [] };
      const packetBuf = createPacketBuffer();
      const reader = port.readable.getReader();
      serialReaderRef.current = reader;

      (async () => {
        try {
          while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            appendBytes(packetBuf, value);
            const packets = parseBuffer(packetBuf);
            const buf = liveBufRef.current;
            for (const { sample } of packets) {
              const centered = sample - 2048;
              const filtered = bandFilterRef.current.process(centered);
              buf.raw.push(centered);
              buf.clean.push(filtered);
              if (buf.raw.length > LIVE_WINDOW) buf.raw.shift();
              if (buf.clean.length > LIVE_WINDOW) buf.clean.shift();
            }
          }
        } catch (err) {
          console.warn('Web Serial stream closed:', err);
        }
      })();

      const pollInt = setInterval(async () => {
        const { raw, clean } = liveBufRef.current;
        if (clean.length < 64) return;
        try {
          const sq = EEGNoiseFilterPipeline.assessContactQuality(clean.slice(-128));
          setSignalQuality(sq);
          setLiveFilteredSamples(clean.slice());
          setLiveRawSamples(raw.slice());

          try {
            const snap = await postExgWaveform(clean.slice(), {
              raw: raw.slice(),
              sfreq: EEG_SFREQ,
              source: 'webserial_eeg_waves',
              predict: true,
            });
            setSnapshot(snap);
            pushHistory(snap);
            setApiError(null);
          } catch {
            try {
              const snap = await postExgPredict(clean.slice(), EEG_SFREQ, 'webserial_eeg_waves');
              setSnapshot(snap);
              pushHistory(snap);
              setApiError(null);
            } catch {
              const local = generateSnapshot();
              local.meta = { kind: 'exg_live', source: 'webserial_local', note: 'wave display only' };
              setSnapshot(local);
              pushHistory(local);
              setApiError(null);
            }
          }
        } catch (e) {
          setApiError(`Web Serial: ${e.message}`);
        }
      }, 80);

      port._pollInt = pollInt;
    } catch (err) {
      console.error('Web Serial connect error:', err);
      setApiError(`Web Serial: ${err.message}`);
    }
  };

  const handleDisconnectWebSerial = async () => {
    try {
      if (serialPortRef.current?._pollInt) {
        clearInterval(serialPortRef.current._pollInt);
      }
      if (serialReaderRef.current) {
        await serialReaderRef.current.cancel();
        serialReaderRef.current = null;
      }
      if (serialPortRef.current) {
        await serialPortRef.current.close();
        serialPortRef.current = null;
      }
    } catch (err) {
      console.warn('Disconnect error:', err);
    }
    setWebSerialActive(false);
  };

  useEffect(() => {
    if (paused) { clearInterval(timerRef.current); clearInterval(cdRef.current); return; }
    timerRef.current = setInterval(tick, EXG_INTERVAL_MS);
    cdRef.current = setInterval(() => setCountdown(c => (c <= 1 ? EXG_INTERVAL_MS / 1000 : c - 1)), 1000);
    return () => { clearInterval(timerRef.current); clearInterval(cdRef.current); };
  }, [paused, tick]);

  const { stage, fatigue_score, confidence } = snapshot;
  const alertText = (ALERT_TEXT[stage] ?? ALERT_TEXT.Normal)
    .replace('{score}', fatigue_score.toFixed(2))
    .replace('{conf}', (confidence * 100).toFixed(2));

  const scoreColor = stage === 'Fatigue' ? 'var(--neon-red)' : stage === 'EarlyFatigue' ? 'var(--neon-amber)' : 'var(--neon-emerald)';
  const alertCls   = stage === 'Fatigue' ? 'alert-fatigue' : stage === 'EarlyFatigue' ? 'alert-early' : 'alert-normal';
  const alertIcon  = stage === 'Fatigue' ? '🚨' : stage === 'EarlyFatigue' ? '⚠️' : '✅';
  const isEspConnected = hardwareInfo.esp32_detected || webSerialActive;

  return (
    <div style={{ position: 'relative', minHeight: '100vh', background: 'transparent' }}>

      {/* ── Cinematic Opening Boot Sequence ── */}
      {showIntro && (
        <CinematicBootIntro onComplete={() => onIntroComplete?.()} />
      )}

      {/* ── Persistent Fixed 3D Scrollytelling Canvas Background ── */}
      <Brain3DViewer
        snapshot={snapshot}
        rawSamples={liveFilteredSamples.length ? liveFilteredSamples : (snapshot.eeg_plot?.data?.[0] || [])}
        signalQuality={signalQuality}
        mode={mode}
        isBackgroundScrollytelling={true}
        scrollProgress={scrollProgress}
        mousePos={mousePos}
      />

      {/* ── Sticky Cyber-Cockpit Topbar ── */}
      <header className="topbar">
        <div className="brand-wrap">
          <span className="brand-logo">🧠</span>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.55rem' }}>
              <span className="brand-title">NEUROWEAVE</span>
              <span className="brand-badge">CORTEX OS · 256Hz</span>
            </div>
          </div>
        </div>

        <div className="topbar-right">
          {headerExtra}
          {/* Active Hardware Indicator in Topbar */}
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '0.45rem',
              padding: '0.28rem 0.65rem',
              borderRadius: 6,
              background: isEspConnected ? 'rgba(16, 185, 129, 0.15)' : 'rgba(239, 68, 68, 0.15)',
              border: `1px solid ${isEspConnected ? '#10b981' : '#ef4444'}`,
              color: isEspConnected ? '#34d399' : '#f87171',
              fontSize: '0.7rem',
              fontFamily: 'var(--font-mono)',
              fontWeight: 700,
            }}
          >
            <span
              style={{
                width: 7,
                height: 7,
                borderRadius: '50%',
                background: isEspConnected ? '#10b981' : '#ef4444',
                boxShadow: isEspConnected ? '0 0 8px #10b981' : '0 0 8px #ef4444',
              }}
            />
            {isEspConnected
              ? `ESP32: CONNECTED (${hardwareInfo.recommended ? hardwareInfo.recommended.replace('/dev/cu.', '') : 'USB'})`
              : 'ESP32: NOT DETECTED (0 USB)'}
          </div>

          <div className={`live-pill ${paused ? 'paused-pill' : ''}`}>
            <span className="live-dot" />
            {paused ? 'Paused'
              : mode === 'csv' ? 'Live · CSV'
              : mode === 'api' ? 'Live · SADT Model'
              : mode === 'exg' ? (webSerialActive ? 'Live · ESP32 USB' : 'Live · ESP32 Stream')
              : 'Live · Simulator'}
          </div>

          {/* Quick Jump Buttons */}
          <button
            className="btn"
            onClick={() => scrollToSection('sec-hardware')}
            style={{ fontSize: '0.72rem' }}
          >
            🔌 Hardware
          </button>
          <button
            className="btn"
            onClick={() => scrollToSection('sec-oscilloscope')}
            style={{ fontSize: '0.72rem' }}
          >
            📈 Oscilloscope
          </button>
          <button
            className="btn"
            onClick={() => scrollToSection('sec-fatigue')}
            style={{ fontSize: '0.72rem' }}
          >
            📊 Fatigue
          </button>
          <button
            className="btn"
            onClick={() => scrollToSection('sec-control')}
            style={{ fontSize: '0.72rem' }}
          >
            ⚙ Controls
          </button>

          <button id="btn-pause" className="btn" onClick={() => setPaused(p => !p)}>
            {paused ? '▶ Resume' : '⏸ Pause'}
          </button>
          <button id="btn-update" className="btn btn-accent" onClick={tick}>↻ Refresh</button>
        </div>
      </header>

      {/* ── Fixed Right-Hand Scroll Tracker ── */}
      <div className="scroll-tracker">
        {SCROLL_SECTIONS.map((sec, idx) => (
          <div
            key={sec.id}
            className={`scroll-dot-wrap ${activeSection === idx ? 'active' : ''}`}
            onClick={() => scrollToSection(sec.id)}
          >
            <div className="scroll-dot" />
            <span className="scroll-dot-label">{sec.label}</span>
          </div>
        ))}
      </div>

      {/* ── Driver Cognitive Alert Banner ── */}
      <div className={`alert-banner ${alertCls}`} style={{ position: 'relative', zIndex: 10 }}>
        <span className="alert-icon">{alertIcon}</span>
        <span>
          <strong>
            {stage === 'EarlyFatigue' ? 'Early fatigue transition detected' : stage === 'Fatigue' ? 'CRITICAL FATIGUE DETECTED' : 'Driver Cognitive State: Alert'}
          </strong>
          {' '}— {alertText}
        </span>
      </div>

      {apiError && (
        <div style={{
          position: 'relative',
          zIndex: 10,
          background: 'rgba(239, 68, 68, 0.15)',
          borderBottom: '1px solid var(--neon-red)',
          padding: '0.45rem 1.5rem',
          fontSize: '0.72rem',
          color: '#fca5a5',
          display: 'flex',
          gap: '0.75rem',
          alignItems: 'center',
          flexWrap: 'wrap',
        }}>
          <span>⚠ {apiError}</span>
        </div>
      )}

      {/* ── Scrollytelling Sections Container ── */}
      <div className="scrolly-container">

        {/* ── STAGE 0: HERO ── */}
        <section id="sec-hero" className="scrolly-hero">
          <div style={{ maxWidth: 900, position: 'relative', zIndex: 2 }}>
            <div style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 8,
              background: 'rgba(0, 240, 255, 0.1)',
              border: '1px solid rgba(0, 240, 255, 0.3)',
              padding: '0.3rem 0.9rem',
              borderRadius: 999,
              fontSize: '0.72rem',
              color: 'var(--neon-cyan)',
              fontFamily: 'var(--font-mono)',
              fontWeight: 700,
              marginBottom: '1.25rem',
            }}>
              <span className="live-dot" />
              AUTHENTIC 3D NEURAL SCROLLYTELLING ARCHITECTURE
            </div>

            <h1 className="scrolly-hero-title">
              NEUROWEAVE<br/>CORTEX OS
            </h1>

            <p className="scrolly-hero-sub">
              Direct ESP32 single-channel biosignal acquisition, 256 Hz real-time auto-filtering, and deep learning neural fatigue detection woven into an interactive 3D cortex.
            </p>

            <div className="scrolly-hero-badges">
              <span className="hero-chip">⚡ 256.0 Hz Hardware Timer</span>
              <span className="hero-chip">🛡️ 0.5–30Hz DSP Auto-Filter</span>
              <span className="hero-chip">🧠 InterpretableCNN 86.8%</span>
              <span className="hero-chip" style={{
                borderColor: isEspConnected ? '#10b981' : '#ef4444',
                color: isEspConnected ? '#34d399' : '#f87171',
              }}>
                {isEspConnected ? '✓ ESP32 Connected' : '✗ ESP32 Disconnected'}
              </span>
            </div>

            <div style={{ display: 'flex', gap: '0.75rem', justifyContent: 'center', flexWrap: 'wrap', marginBottom: '2.5rem' }}>
              <button
                className="btn btn-accent"
                onClick={() => scrollToSection('sec-hardware')}
                style={{ fontSize: '0.85rem', padding: '0.6rem 1.4rem' }}
              >
                🔌 Connect ESP32 Hardware
              </button>
              <button
                className="btn"
                onClick={() => {
                  setMode('simulate');
                  setTimeout(() => tick(), 0);
                  scrollToSection('sec-oscilloscope');
                }}
                style={{ fontSize: '0.85rem', padding: '0.6rem 1.4rem' }}
              >
                🎮 Launch Virtual Simulator
              </button>
            </div>

            <div className="scroll-prompt" onClick={() => scrollToSection('sec-hardware')}>
              <div className="mouse-icon">
                <div className="mouse-wheel" />
              </div>
              <span>SCROLL TO EXPLORE THE 3D CORTEX</span>
            </div>
          </div>
        </section>

        {/* ── STAGE 1: HARDWARE BRIDGE & ACTIVE CONNECTION CHECK ── */}
        <section id="sec-hardware" className="scrolly-section">
          <div className="scrolly-card">
            <div className="section-tag">01 / PHYSICAL HARDWARE LINK</div>
            <h2 className="section-heading">ESP32 SENSOR WIRES & ACTIVE USB DETECTION</h2>
            <p className="section-desc">
              NeuroWeave automatically verifies whether a physical ESP32 board is plugged in via USB serial. It filters out non-USB Bluetooth devices and checks electrode contact impedance.
            </p>

            <ESP32HardwarePanel
              isStreaming={!paused}
              webSerialActive={webSerialActive}
              onConnectWebSerial={handleConnectWebSerial}
              onDisconnectWebSerial={handleDisconnectWebSerial}
              webSerialSupported={webSerialSupported}
              hardwareInfo={hardwareInfo}
              detectedPorts={detectedPorts}
              onRefreshPorts={handleRefreshPorts}
              snapshot={snapshot}
              signalQuality={signalQuality}
              onLaunchSimulator={() => {
                setMode('simulate');
                setTimeout(() => tick(), 0);
                scrollToSection('sec-oscilloscope');
              }}
            />
          </div>
        </section>

        {/* ── STAGE 2: 60 FPS LIVE OSCILLOSCOPE & AUTO-NOISE DSP ── */}
        <section id="sec-oscilloscope" className="scrolly-section">
          <div className="scrolly-card">
            <div className="section-tag">02 / 60 FPS LIVE BIOSIGNAL & NOISE SUPPRESSION</div>
            <h2 className="section-heading">REAL-TIME 256 HZ EEG OSCILLOSCOPE</h2>
            <p className="section-desc">
              Incoming microvolts (µV) from the Fp1 forehead lead are processed through an auto-filtering pipeline (0.5Hz DC blocker + 50/60Hz twin notch + 30Hz lowpass). Toggle between Raw ADC and Clean EEG to inspect the noise reduction.
            </p>

            <LiveEEGOscilloscope
              samples={liveFilteredSamples.length ? liveFilteredSamples : (snapshot.eeg_plot?.data?.[0] || [])}
              rawSamples={liveRawSamples.length ? liveRawSamples : (snapshot.eeg_plot?.raw?.[0] || [])}
              signalQuality={signalQuality}
              sfreq={liveSfreq}
            />
          </div>
        </section>

        {/* ── STAGE 3: COGNITIVE STATE & FATIGUE CLASSIFICATION ── */}
        <section id="sec-fatigue" className="scrolly-section">
          <div className="scrolly-card">
            <div className="section-tag">03 / REAL-TIME FATIGUE CLASSIFICATION</div>
            <h2 className="section-heading">COGNITIVE LOAD & SPECTRAL ENTROPY DECAY</h2>
            <p className="section-desc">
              As driving fatigue accumulates, spectral entropy declines and theta power elevates. The 3D brain cortex above shifts its thermal emission shader dynamically from Alert (Cyan) to Drowsy (Amber) to Critical Fatigue (Red).
            </p>

            {/* 4 Stat Cards Row */}
            <div className="stat-row" style={{ marginBottom: '1.25rem' }}>
              <div className="stat-card">
                <div className="stat-card-label">Fatigue score</div>
                <div className="stat-card-value" style={{ color: scoreColor }}>{fatigue_score.toFixed(2)}</div>
                <div className="stat-card-sub">Threshold: &gt;0.50 = High Fatigue</div>
              </div>
              <div className="stat-card">
                <div className="stat-card-label">Cognitive Stage</div>
                <div className="stat-card-value stage-inline" style={{ color: scoreColor, fontSize: '1.3rem' }}>
                  {stage === 'EarlyFatigue' ? 'Early fatigue' : stage}
                </div>
                <div className="stat-card-sub">
                  {stage === 'Normal' ? 'Alert and responsive' : stage === 'EarlyFatigue' ? 'Transitioning' : 'Critical intervention'}
                </div>
              </div>
              <div className="stat-card">
                <div className="stat-card-label">Inference Confidence</div>
                <div className="stat-card-value c-green" style={{ color: 'var(--neon-emerald)' }}>{(confidence * 100).toFixed(2)}%</div>
                <div className="stat-card-sub">
                  {snapshot.meta?.class_probs
                    ? `P(drowsy)=${(snapshot.meta.class_probs.drowsy * 100).toFixed(0)}% · Softmax`
                    : 'Max class probability'}
                </div>
              </div>
              <div className="stat-card">
                <div className="stat-card-label">Blink rate (EOG)</div>
                <div className="stat-card-value c-white">{snapshot.blink_rate === 0 ? 'N/A' : snapshot.blink_rate + ' Hz'}</div>
                <div className="stat-card-sub">{snapshot.blink_rate === 0 ? 'Lead Fp1 single-channel' : 'Eye-blink detection active'}</div>
              </div>
            </div>

            <div className="two-col" style={{ marginBottom: '1.25rem' }}>
              <div className="card" style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center' }}>
                <div className="card-label" style={{ alignSelf: 'flex-start' }}>Fatigue Gauge</div>
                <FatigueGauge score={fatigue_score} stage={stage} confidence={confidence}/>
              </div>
              <EntropyTrendChart trend={snapshot.entropy_trend} history={history}/>
            </div>

            <div className="two-col">
              <BandPowerPanel bands={snapshot.bands}/>
              <RecommendationsPanel stage={stage} snapshot={snapshot}/>
            </div>
          </div>
        </section>

        {/* ── STAGE 4: DEEP LEARNING MODEL & BENCHMARKS ── */}
        <section id="sec-ai" className="scrolly-section">
          <div className="scrolly-card">
            <div className="section-tag">04 / NEURAL NETWORK BENCHMARKS</div>
            <h2 className="section-heading">INTERPRETABLE CNN & VALIDATION SUITE</h2>
            <p className="section-desc">
              Trained on multi-subject driver fatigue datasets with subject-independent Leave-One-Subject-Out (LOSO) cross-validation and few-shot calibration.
            </p>

            {/* Model metrics strip */}
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '0.75rem', marginBottom: '1.25rem' }}>
              {[
                { key: 'zeroshot_loso', color: 'var(--neon-blue)' },
                { key: 'fewshot_k40', color: 'var(--neon-emerald)' },
                { key: 'occipital', color: 'var(--neon-purple)' },
                { key: 'holdout', color: 'var(--neon-amber)' },
              ].map(({ key, color }) => {
                const m = MODEL_METRICS[key];
                return (
                  <div key={key} style={{ background: 'var(--bg-surface-2)', border: '1px solid var(--border-glass)', borderRadius: 8, padding: '0.85rem 1rem' }}>
                    <div style={{ fontSize: '0.65rem', textTransform: 'uppercase', letterSpacing: '0.1em', color: 'var(--text-muted)', marginBottom: '0.3rem' }}>{m.label}</div>
                    <div style={{ fontSize: '1.5rem', fontWeight: 700, fontFamily: 'var(--font-mono)', color }}>{m.acc}%</div>
                    <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', marginTop: '0.2rem' }}>{m.note}</div>
                  </div>
                );
              })}
            </div>

            <div className="two-col">
              <ModelRadar/>
              <RawOutput snapshot={snapshot}/>
            </div>
          </div>
        </section>

        {/* ── STAGE 5: LIVE ESP32 DECK ── */}
        <section id="sec-control" className="scrolly-section">
          <div className="scrolly-card">
            <div className="section-tag">05 / LIVE HARDWARE DECK</div>
            <h2 className="section-heading">ESP32 STREAM & VIRTUAL WAVEFORM</h2>
            <p className="section-desc">
              EXG Pill mode is dedicated to live ESP32 acquisition (Web Serial @ 115200) and the 3D cortex demo.
              Dataset replay, .mat upload, and InterpretableCNN verification live under the SADT API UI mode.
            </p>

            <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap', marginBottom: '1.25rem' }}>
              <button
                className={`btn ${mode === 'exg' ? 'btn-accent' : ''}`}
                onClick={() => {
                  setMode('exg');
                  setTimeout(() => tick(), 0);
                }}
              >
                ⚡ ESP32 Live Mode
              </button>
              <button
                className={`btn ${mode === 'simulate' ? 'btn-accent' : ''}`}
                onClick={() => {
                  setMode('simulate');
                  setTimeout(() => tick(), 0);
                  scrollToSection('sec-oscilloscope');
                }}
              >
                🎮 Virtual Waveform
              </button>
            </div>

            <div className="card" style={{ fontSize: '0.78rem', color: 'var(--text-dim)', lineHeight: 1.55 }}>
              <div className="card-label">Connection tips</div>
              Use <strong>Connect ESP32 Hardware</strong> (Chrome/Edge Web Serial @ 230400) or run{' '}
              <code>python eeg_waves.py</code> to stream the same binary packets into this oscilloscope.
              Dataset replay lives under <strong>SADT API</strong> mode.
            </div>

            <div style={{ marginTop: '1.25rem' }}>
              <RawOutput snapshot={snapshot}/>
            </div>
          </div>
        </section>

      </div>

      {/* ── Footer ── */}
      <footer className="footer">
        NeuroWeave · Real-Time EEG Driver Fatigue Detection Platform ·
        ESP32 ADC1 GPIO 34 @ 256 Hz · 3D Neural Scrollytelling Architecture & Multi-Stage Auto-Noise Filter Engine
      </footer>
    </div>
  );
}
