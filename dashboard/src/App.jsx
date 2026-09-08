import React, { useState, useEffect, useRef, useCallback } from 'react';
import Papa from 'papaparse';
import Brain3DViewer from './Brain3DViewer';
import CinematicBootIntro from './CinematicBootIntro';
import { EEGNoiseFilterPipeline } from './dspFilter';
import {
  FatigueGauge, EntropyTrendChart, BandPowerPanel,
  RecommendationsPanel, RawOutput, ModelRadar, DatasetMetaPanel,
  PredictionVsLabelPanel, EEGMontagePlot, ESP32HardwarePanel,
  LiveEEGOscilloscope,
} from './components';
import {
  generateSnapshot, parseCSVRow, fetchFromAPI, MODEL_METRICS,
  listDemoSources, uploadDemoSource, verifyFromAPI, fetchExgLatest,
  fetchHardwarePorts, postExgPredict,
} from './dataEngine';

const INTERVAL_MS = 10000;
const EXG_INTERVAL_MS = 1500;
const MAX_HISTORY = 40;

function fmtTime(d) {
  return d.toLocaleTimeString('en-US', { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

const ALERT_TEXT = {
  Normal:      'Driver is alert — fatigue score within normal range. Entropy stable.',
  EarlyFatigue:'Early fatigue detected — fatigue score {score}, confidence {conf}%. Entropy is declining sharply. Driver should take a short break soon.',
  Fatigue:     'FATIGUE DETECTED — score {score}, confidence {conf}%. Immediate intervention required. Pull over now.',
};

const ctrlStyle = {
  background: 'var(--bg-surface-2)',
  border: '1px solid var(--border-glass)',
  borderRadius: 6,
  color: 'var(--text-main)',
  fontSize: '0.72rem',
  padding: '0.25rem 0.45rem',
  fontFamily: 'var(--font-mono)',
};

const SCROLL_SECTIONS = [
  { id: 'sec-hero', label: 'Cortex Hero' },
  { id: 'sec-hardware', label: '01 Hardware Bridge' },
  { id: 'sec-oscilloscope', label: '02 Live Biosignal' },
  { id: 'sec-fatigue', label: '03 Cognitive State' },
  { id: 'sec-ai', label: '04 Deep Learning' },
  { id: 'sec-control', label: '05 Mission Deck' },
];

export default function App() {
  const [showIntro, setShowIntro] = useState(true);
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
  const dspFilterRef = useRef(new EEGNoiseFilterPipeline(256.0));
  const serialPortRef = useRef(null);
  const serialReaderRef = useRef(null);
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

  const refreshSources = useCallback(async () => {
    try {
      const data = await listDemoSources();
      setSources(data.sources || []);
      if (data.default_source && !data.sources?.some(s => s.id === sourceId)) {
        setSourceId(data.default_source);
      }
    } catch {
      /* API may be down until Use API */
    }
  }, [sourceId]);

  const tick = useCallback(async () => {
    let next;
    if (mode === 'exg') {
      try {
        next = await fetchExgLatest();
        if (next.eeg_plot?.data?.[0]) {
          const rawTrace = next.eeg_plot.data[0];
          setLiveRawSamples(rawTrace);
          // Auto-filtering
          const cleanTrace = dspFilterRef.current.filterWindow(rawTrace);
          setLiveFilteredSamples(cleanTrace);
          const sq = EEGNoiseFilterPipeline.assessContactQuality(cleanTrace);
          setSignalQuality(sq);
        }
        setApiError(null);
      } catch (e) {
        if (!webSerialActive) {
          setApiError(null);
        }
        return;
      }
    } else if (mode === 'api') {
      try {
        const opts = apiOptsRef.current;
        next = await fetchFromAPI({
          source: opts.sourceId,
          label: opts.apiLabel,
          index: opts.lockIndex ? Number(opts.windowIndex) : null,
        });
        if (!opts.lockIndex && next.meta?.window_index != null) {
          setWindowIndex(next.meta.window_index);
        }
        setApiError(null);
        setVerifyStatus(null);
      } catch (e) {
        setApiError(e.message);
        return;
      }
    } else if (mode === 'csv' && csvRows.length > 0) {
      next = parseCSVRow(csvRows[csvIdx % csvRows.length]);
      setCsvIdx(i => i + 1);
    } else {
      next = generateSnapshot();
    }
    if (next) {
      setSnapshot(next);
      pushHistory(next);
    }
    setCountdown((mode === 'exg' ? EXG_INTERVAL_MS : INTERVAL_MS) / 1000);
  }, [mode, csvRows, csvIdx, pushHistory, webSerialActive]);

  useEffect(() => {
    const seeds = Array.from({ length: 10 }, () => generateSnapshot());
    seeds.forEach(s => pushHistory(s));
  }, []); // eslint-disable-line

  useEffect(() => {
    if (mode === 'api') refreshSources();
  }, [mode, refreshSources]);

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

  // Web Serial Connection Handler
  const handleConnectWebSerial = async () => {
    if (!webSerialSupported) return;
    try {
      const port = await navigator.serial.requestPort();
      await port.open({ baudRate: 115200 });
      serialPortRef.current = port;
      setWebSerialActive(true);
      setMode('exg');
      setApiError(null);

      const textDecoder = new TextDecoderStream();
      port.readable.pipeTo(textDecoder.writable).catch(() => {});
      const reader = textDecoder.readable.getReader();
      serialReaderRef.current = reader;

      let lineBuf = '';
      const rawWindow = [];
      const cleanWindow = [];
      const sfreq = 256;
      const windowSize = sfreq * 3;

      (async () => {
        try {
          while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            lineBuf += value;
            const lines = lineBuf.split('\n');
            lineBuf = lines.pop() || '';
            for (const line of lines) {
              const clean = line.trim();
              if (!clean || clean.startsWith('INIT') || clean.startsWith('CONF') || clean.startsWith('INFO')) continue;
              if (clean.startsWith('WARN:LEAD_OFF')) {
                setSignalQuality({
                  qualityPct: 0,
                  status: 'LEAD DETACHED / WIRE DETACHED',
                  color: '#ef4444',
                  leadOff: true,
                  rms: 0,
                  advice: 'Electrode wire unclipped or skin contact lost. Press Fp1 to forehead.',
                });
                continue;
              }
              const part = clean.split(',').pop().trim();
              const rawVal = parseFloat(part);
              if (!isNaN(rawVal)) {
                // Multi-stage auto filtering
                const filteredVal = dspFilterRef.current.processSample(rawVal);
                rawWindow.push(rawVal);
                cleanWindow.push(filteredVal);
                if (cleanWindow.length > windowSize) cleanWindow.shift();
                if (rawWindow.length > windowSize) rawWindow.shift();
              }
            }
          }
        } catch (err) {
          console.warn('Web Serial stream closed:', err);
        }
      })();

      // Inference update loop
      const pollInt = setInterval(async () => {
        if (cleanWindow.length >= 64) {
          try {
            const sq = EEGNoiseFilterPipeline.assessContactQuality(cleanWindow.slice(-128));
            setSignalQuality(sq);
            setLiveFilteredSamples(cleanWindow.slice(-128));
            setLiveRawSamples(rawWindow.slice(-128));

            const snap = await postExgPredict(cleanWindow.slice(), sfreq, 'esp32_webserial');
            setSnapshot(snap);
            pushHistory(snap);
            setApiError(null);
          } catch (e) {
            setApiError(`Inference: ${e.message}`);
          }
        }
      }, 1000);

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
    const ms = mode === 'exg' ? EXG_INTERVAL_MS : INTERVAL_MS;
    timerRef.current = setInterval(tick, ms);
    cdRef.current    = setInterval(() => setCountdown(c => c <= 1 ? ms / 1000 : c - 1), 1000);
    return () => { clearInterval(timerRef.current); clearInterval(cdRef.current); };
  }, [paused, tick, mode]);

  function handleCSV(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    Papa.parse(file, {
      header: true, skipEmptyLines: true,
      complete: (r) => { setCsvRows(r.data); setCsvIdx(0); setMode('csv'); },
    });
  }

  async function handleMatUpload(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadBusy(true);
    setApiError(null);
    try {
      const info = await uploadDemoSource(file);
      await refreshSources();
      setSourceId(info.source_id);
      setWindowIndex(0);
      setLockIndex(true);
      setMode('api');
      setTimeout(() => tick(), 0);
    } catch (err) {
      setApiError(err.message);
    } finally {
      setUploadBusy(false);
      e.target.value = '';
    }
  }

  async function handleVerify() {
    const m = snapshot.meta;
    if (!m?.verification || m.window_index == null) return;
    try {
      const out = await verifyFromAPI({
        source: m.source_id || sourceId,
        index: m.window_index,
        expect_window_sha256: m.verification.window_sha256,
        expect_fatigue_score: snapshot.fatigue_score,
      });
      const ok = out.verified === true
        && out.checks?.window_hash_matches_expect !== false
        && out.checks?.score_matches_expect !== false;
      setVerifyStatus({
        ok,
        text: ok
          ? `Verified — replay matched window_sha256 + score ${out.fatigue_score}`
          : `Mismatch — hash=${out.checks?.window_hash_matches_expect} score=${out.checks?.score_matches_expect}`,
      });
      if (ok) {
        const next = await fetchFromAPI({
          source: m.source_id || sourceId,
          index: m.window_index,
          label: 'random',
        });
        setSnapshot(next);
      }
    } catch (err) {
      setVerifyStatus({ ok: false, text: err.message });
    }
  }

  const { stage, fatigue_score, confidence } = snapshot;
  const alertText = (ALERT_TEXT[stage] ?? ALERT_TEXT.Normal)
    .replace('{score}', fatigue_score.toFixed(2))
    .replace('{conf}', (confidence * 100).toFixed(2));

  const scoreColor = stage === 'Fatigue' ? 'var(--neon-red)' : stage === 'EarlyFatigue' ? 'var(--neon-amber)' : 'var(--neon-emerald)';
  const alertCls   = stage === 'Fatigue' ? 'alert-fatigue' : stage === 'EarlyFatigue' ? 'alert-early' : 'alert-normal';
  const alertIcon  = stage === 'Fatigue' ? '🚨' : stage === 'EarlyFatigue' ? '⚠️' : '✅';
  const selectedSource = sources.find(s => s.id === sourceId);
  const isEspConnected = hardwareInfo.esp32_detected || webSerialActive;

  return (
    <div style={{ position: 'relative', minHeight: '100vh', background: 'transparent' }}>

      {/* ── Cinematic Opening Boot Sequence ── */}
      {showIntro && (
        <CinematicBootIntro onComplete={() => setShowIntro(false)} />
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
              rawSamples={liveRawSamples.length ? liveRawSamples : (snapshot.eeg_plot?.data?.[0] || [])}
              signalQuality={signalQuality}
              sfreq={256}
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

        {/* ── STAGE 5: MISSION CONTROL & REPLAY DECK ── */}
        <section id="sec-control" className="scrolly-section">
          <div className="scrolly-card">
            <div className="section-tag">05 / MISSION CONTROL & DATA REPLAY</div>
            <h2 className="section-heading">SOURCE CONTROLS & EXPERIMENTATION</h2>
            <p className="section-desc">
              Toggle acquisition sources, replay driving datasets (.mat / .npy), load CSV feature tables, or run virtual stress tests.
            </p>

            <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap', marginBottom: '1.25rem' }}>
              <button
                className={`btn ${mode === 'exg' ? 'btn-accent' : ''}`}
                onClick={() => {
                  setMode('exg');
                  setTimeout(() => tick(), 0);
                }}
              >
                ⚡ ESP32 Hardware Mode
              </button>
              <button
                className={`btn ${mode === 'api' ? 'btn-accent' : ''}`}
                onClick={() => {
                  setMode('api');
                  setTimeout(() => tick(), 0);
                }}
              >
                🧠 SADT Deep Learning Model
              </button>
              <button
                className={`btn ${mode === 'simulate' ? 'btn-accent' : ''}`}
                onClick={() => {
                  setMode('simulate');
                  setTimeout(() => tick(), 0);
                }}
              >
                🎮 Virtual Simulator Mode
              </button>
            </div>

            {mode === 'api' && (
              <div className="card" style={{ display: 'flex', flexWrap: 'wrap', gap: '0.75rem 1.25rem', alignItems: 'center', marginBottom: '1.25rem' }}>
                <div className="card-label" style={{ width: '100%', marginBottom: 0 }}>Inference Source Controls</div>
                <label style={{ fontSize: '0.68rem', color: 'var(--text-muted)', display: 'flex', flexDirection: 'column', gap: 4 }}>
                  File / source
                  <select style={ctrlStyle} value={sourceId} onChange={e => setSourceId(e.target.value)}>
                    {(sources.length ? sources : [{ id: 'dataset_mat', label: 'dataset.mat (Cui SADT)', n_windows: '?' }]).map(s => (
                      <option key={s.id} value={s.id}>
                        {s.label} ({s.n_windows} windows)
                      </option>
                    ))}
                  </select>
                </label>

                <label style={{ fontSize: '0.68rem', color: 'var(--text-muted)', display: 'flex', flexDirection: 'column', gap: 4 }}>
                  Class filter
                  <select
                    style={ctrlStyle}
                    value={apiLabel}
                    disabled={lockIndex}
                    onChange={e => {
                      setApiLabel(e.target.value);
                      setLockIndex(false);
                    }}
                  >
                    <option value="random">random</option>
                    <option value="alert">alert only (ground truth)</option>
                    <option value="drowsy">drowsy only (ground truth)</option>
                  </select>
                </label>

                <label style={{ fontSize: '0.68rem', color: 'var(--text-muted)', display: 'flex', alignItems: 'center', gap: 6, marginTop: 14 }}>
                  <input type="checkbox" checked={lockIndex} onChange={e => setLockIndex(e.target.checked)} />
                  Lock window index
                </label>

                <label style={{ fontSize: '0.68rem', color: 'var(--text-muted)', display: 'flex', flexDirection: 'column', gap: 4 }}>
                  Index
                  <input
                    type="number"
                    min={0}
                    max={(selectedSource?.n_windows ?? 1) - 1}
                    style={{ ...ctrlStyle, width: 90 }}
                    value={windowIndex}
                    disabled={!lockIndex}
                    onChange={e => setWindowIndex(Number(e.target.value))}
                  />
                </label>

                <label className="btn" style={{ marginTop: 14, cursor: uploadBusy ? 'wait' : 'pointer' }}>
                  {uploadBusy ? 'Uploading…' : 'Upload .mat / .npy'}
                  <input type="file" accept=".mat,.npy,.npz" onChange={handleMatUpload} style={{ display: 'none' }} disabled={uploadBusy} />
                </label>
              </div>
            )}

            {(mode === 'csv' || mode === 'api') && snapshot.meta && (
              <div style={{ marginBottom: '1.25rem' }}>
                <DatasetMetaPanel
                  meta={snapshot.meta}
                  rowIdx={csvIdx}
                  total={csvRows.length}
                  onVerify={mode === 'api' ? handleVerify : undefined}
                  verifyStatus={verifyStatus}
                />
              </div>
            )}

            {mode === 'api' && snapshot.meta?.kind === 'sadt' && (
              <div style={{ marginBottom: '1.25rem' }}>
                <PredictionVsLabelPanel
                  meta={snapshot.meta}
                  hideTruth={hideTruth}
                  onToggleHide={() => setHideTruth(h => !h)}
                />
              </div>
            )}

            {(mode === 'api' || mode === 'exg') && snapshot.eeg_plot && (
              <div style={{ marginBottom: '1.25rem' }}>
                <EEGMontagePlot
                  eegPlot={snapshot.eeg_plot}
                  windowIndex={snapshot.meta?.window_index}
                  subjectId={snapshot.meta?.subject_id}
                />
              </div>
            )}

            {/* CSV Upload */}
            <div className="card" style={{ display: 'flex', alignItems: 'center', gap: '1.5rem', flexWrap: 'wrap' }}>
              <div>
                <div className="card-label" style={{ marginBottom: '0.4rem' }}>Load CSV Data</div>
                <label id="csv-label" htmlFor="csv-upload" style={{
                  display: 'inline-flex', alignItems: 'center', gap: '0.5rem',
                  padding: '0.45rem 1.1rem', border: '1px dashed var(--border-glass)',
                  borderRadius: 6, cursor: 'pointer', fontSize: '0.75rem', color: 'var(--text-muted)',
                  transition: 'border-color 0.2s',
                }}>
                  📁 Upload CSV
                  <input id="csv-upload" type="file" accept=".csv" onChange={handleCSV} style={{ display: 'none' }}/>
                </label>
              </div>
              <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', lineHeight: 1.6 }}>
                <strong style={{ color: 'var(--text-dim)' }}>Replay multi-channel feature sets:</strong><br/>
                Columns: <code style={{ fontFamily: 'var(--font-mono)', fontSize:'0.65rem', color:'#888' }}>
                  {'{channel}_{feature}_{preprocessing}'}
                </code> — e.g. CZ_PE_standard, T4_psd_AL, FP1_AE_BH ...
                {csvRows.length > 0 && (
                  <span style={{ marginLeft: '1rem', color: 'var(--neon-emerald)' }}>
                    ✅ {csvRows.length} rows loaded
                  </span>
                )}
              </div>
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
