import React, { useState, useEffect, useRef, useCallback } from 'react';
import Papa from 'papaparse';
import {
  FatigueGauge, EntropyTrendChart, BandPowerPanel,
  RecommendationsPanel, RawOutput, ModelRadar, DatasetMetaPanel
} from './components';
import { generateSnapshot, parseCSVRow, fetchFromAPI, MODEL_METRICS } from './dataEngine';

const INTERVAL_MS = 10000;
const MAX_HISTORY = 40;

function fmtTime(d) {
  return d.toLocaleTimeString('en-US', { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

const ALERT_TEXT = {
  Normal:      'Driver is alert — fatigue score within normal range. Entropy stable.',
  EarlyFatigue:'Early fatigue detected — fatigue score {score}, confidence {conf}%. Entropy is declining sharply. Driver should take a short break soon.',
  Fatigue:     'FATIGUE DETECTED — score {score}, confidence {conf}%. Immediate intervention required. Pull over now.',
};

export default function App() {
  const [snapshot, setSnapshot] = useState(generateSnapshot());
  const [history,  setHistory]  = useState([]);
  const [paused,   setPaused]   = useState(false);
  const [countdown, setCountdown] = useState(INTERVAL_MS / 1000);
  const [csvRows,  setCsvRows]  = useState([]);
  const [csvIdx,   setCsvIdx]   = useState(0);
  const [mode,     setMode]     = useState('simulate');
  const [apiError, setApiError] = useState(null);
  const timerRef = useRef(null);
  const cdRef    = useRef(null);

  const pushHistory = useCallback((snap) => {
    const avg = snap.entropy_trend.reduce((a, b) => a + b, 0) / snap.entropy_trend.length;
    setHistory(prev => [...prev.slice(-(MAX_HISTORY - 1)), {
      t: fmtTime(new Date()), score: snap.fatigue_score,
      entropy: parseFloat(avg.toFixed(3)), stage: snap.stage,
    }]);
  }, []);

  const tick = useCallback(async () => {
    let next;
    if (mode === 'api') {
      try {
        next = await fetchFromAPI();
        setApiError(null);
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
    setSnapshot(next);
    pushHistory(next);
    setCountdown(INTERVAL_MS / 1000);
  }, [mode, csvRows, csvIdx, pushHistory]);

  // Seed initial history
  useEffect(() => {
    const seeds = Array.from({ length: 10 }, () => generateSnapshot());
    seeds.forEach(s => pushHistory(s));
  }, []); // eslint-disable-line

  useEffect(() => {
    if (paused) { clearInterval(timerRef.current); clearInterval(cdRef.current); return; }
    timerRef.current = setInterval(tick, INTERVAL_MS);
    cdRef.current    = setInterval(() => setCountdown(c => c <= 1 ? INTERVAL_MS / 1000 : c - 1), 1000);
    return () => { clearInterval(timerRef.current); clearInterval(cdRef.current); };
  }, [paused, tick]);

  function handleCSV(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    Papa.parse(file, {
      header: true, skipEmptyLines: true,
      complete: (r) => { setCsvRows(r.data); setCsvIdx(0); setMode('csv'); },
    });
  }

  const { stage, fatigue_score, confidence } = snapshot;
  const alertText = (ALERT_TEXT[stage] ?? ALERT_TEXT.Normal)
    .replace('{score}', fatigue_score.toFixed(2))
    .replace('{conf}', (confidence * 100).toFixed(2));

  const scoreColor = stage === 'Fatigue' ? 'var(--red)' : stage === 'EarlyFatigue' ? 'var(--amber)' : 'var(--green)';
  const alertCls   = stage === 'Fatigue' ? 'alert-fatigue' : stage === 'EarlyFatigue' ? 'alert-early' : 'alert-normal';
  const alertIcon  = stage === 'Fatigue' ? '🚨' : stage === 'EarlyFatigue' ? '⚠️' : '✅';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', minHeight: '100vh' }}>

      {/* ── Topbar ── */}
      <header className="topbar">
        <span className="topbar-title">EEG Fatigue Monitor</span>
        <div className="topbar-right">
          <div className={`live-pill ${paused ? 'paused-pill' : ''}`}>
            <span className="live-dot"/>
            {paused ? 'Paused' : mode === 'csv' ? 'Live · CSV' : mode === 'api' ? 'Live · API' : 'Live output'}
          </div>
          <span className="source-chip">
            {mode === 'csv' ? `CSV row ${csvIdx}/${csvRows.length}` : mode === 'api' ? 'FastAPI · localhost:8000' : 'Random sample · SEED-VIG'}
          </span>
          <button
            className={`btn ${mode === 'api' ? 'btn-accent' : ''}`}
            onClick={() => setMode(m => m === 'api' ? 'simulate' : 'api')}
          >
            {mode === 'api' ? '⬡ API ON' : '⬡ Use API'}
          </button>
          {!paused && <span className="countdown">Next: {countdown}s</span>}
          <button id="btn-pause" className="btn" onClick={() => setPaused(p => !p)}>
            {paused ? '▶ Resume' : '⏸ Pause'}
          </button>
          <button id="btn-update" className="btn btn-accent" onClick={tick}>↻ Refresh</button>
        </div>
      </header>

      {/* ── Alert Banner ── */}
      <div className={`alert-banner ${alertCls}`}>
        <span className="alert-icon">{alertIcon}</span>
        <span><strong>{stage === 'EarlyFatigue' ? 'Early fatigue detected' : stage === 'Fatigue' ? 'FATIGUE DETECTED' : 'Driver alert'}</strong> — {alertText}</span>
      </div>

      {/* ── API Error Banner ── */}
      {apiError && (
        <div style={{ background: '#3a1a1a', borderBottom: '1px solid var(--red)', padding: '0.4rem 1.5rem', fontSize: '0.72rem', color: 'var(--red)', display: 'flex', gap: '0.75rem', alignItems: 'center' }}>
          <span>⚠ API unreachable — {apiError}</span>
          <span style={{ color: 'var(--text-muted)' }}>Make sure <code>uvicorn apps.api.main:app --port 8000</code> is running</span>
        </div>
      )}
      <div className="page">

        {/* Dataset meta — only in CSV mode */}
        {mode === 'csv' && snapshot.meta && (
          <DatasetMetaPanel meta={snapshot.meta} rowIdx={csvIdx} total={csvRows.length}/>
        )}

        {/* ── 4 Stat Cards ── */}
        <div className="stat-row">
          <div className="stat-card">
            <div className="stat-card-label">Fatigue score</div>
            <div className="stat-card-value" style={{ color: scoreColor }}>{fatigue_score.toFixed(2)}</div>
            <div className="stat-card-sub">Threshold: &gt;0.50 = High</div>
          </div>
          <div className="stat-card">
            <div className="stat-card-label">Stage</div>
            <div className="stat-card-value stage-inline" style={{ color: scoreColor, fontSize: '1.3rem' }}>
              {stage === 'EarlyFatigue' ? 'Early fatigue' : stage}
            </div>
            <div className="stat-card-sub">
              {stage === 'Normal' ? 'Alert and responsive' : stage === 'EarlyFatigue' ? 'Transitioning' : 'Critical — act now'}
            </div>
          </div>
          <div className="stat-card">
            <div className="stat-card-label">Confidence</div>
            <div className="stat-card-value c-green">{(confidence * 100).toFixed(2)}%</div>
            <div className="stat-card-sub">Model certainty</div>
          </div>
          <div className="stat-card">
            <div className="stat-card-label">Blink rate</div>
            <div className="stat-card-value c-white">{snapshot.blink_rate === 0 ? 'N/A' : snapshot.blink_rate + ' Hz'}</div>
            <div className="stat-card-sub">{snapshot.blink_rate === 0 ? 'No EOG data' : 'EOG channel active'}</div>
          </div>
        </div>

        {/* ── Row 2: Gauge + Entropy ── */}
        <div className="two-col">
          <div className="card" style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center' }}>
            <div className="card-label" style={{ alignSelf: 'flex-start' }}>Fatigue Gauge</div>
            <FatigueGauge score={fatigue_score} stage={stage} confidence={confidence}/>
          </div>
          <EntropyTrendChart trend={snapshot.entropy_trend} history={history}/>
        </div>

        {/* ── Row 3: Band Power + Recommendations ── */}
        <div className="two-col">
          <BandPowerPanel bands={snapshot.bands}/>
          <RecommendationsPanel stage={stage} snapshot={snapshot}/>
        </div>

        {/* ── Row 4: Model metrics strip ── */}
        <div className="card">
          <div className="card-label">ML Model Performance (Training Dataset — LOO Cross-Validation)</div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4,1fr)', gap: '0.75rem' }}>
            {[
              { name: 'SVM',     ...MODEL_METRICS.svm,  color: 'var(--blue)' },
              { name: 'Random Forest', ...MODEL_METRICS.rf, color: 'var(--green)' },
              { name: 'KNN',     ...MODEL_METRICS.knn,  color: 'var(--purple)' },
              { name: 'BP Neural Net', ...MODEL_METRICS.bp, color: 'var(--amber)' },
            ].map(m => (
              <div key={m.name} style={{ background: 'var(--bg-card2)', border: '1px solid var(--border)', borderRadius: 6, padding: '0.7rem 0.9rem' }}>
                <div style={{ fontSize: '0.62rem', textTransform: 'uppercase', letterSpacing: '0.1em', color: 'var(--text-muted)', marginBottom: '0.3rem' }}>{m.name}</div>
                <div style={{ fontSize: '1.4rem', fontWeight: 700, fontFamily: 'var(--font-mono)', color: m.color }}>{m.acc}%</div>
                <div style={{ fontSize: '0.65rem', color: 'var(--text-muted)', marginTop: '0.15rem' }}>ROC-AUC: {m.roc}</div>
              </div>
            ))}
          </div>
        </div>

        {/* ── Row 5: Model radar + Raw JSON ── */}
        <div className="two-col">
          <ModelRadar/>
          <RawOutput snapshot={snapshot}/>
        </div>

        {/* ── CSV Upload ── */}
        <div className="card" style={{ display: 'flex', alignItems: 'center', gap: '1.5rem', flexWrap: 'wrap' }}>
          <div>
            <div className="card-label" style={{ marginBottom: '0.4rem' }}>Load CSV Data</div>
            <label id="csv-label" htmlFor="csv-upload" style={{
              display: 'inline-flex', alignItems: 'center', gap: '0.5rem',
              padding: '0.4rem 1rem', border: '1px dashed var(--border)',
              borderRadius: 6, cursor: 'pointer', fontSize: '0.75rem', color: 'var(--text-muted)',
              transition: 'border-color 0.2s',
            }}>
              📁 Upload CSV
              <input id="csv-upload" type="file" accept=".csv" onChange={handleCSV} style={{ display: 'none' }}/>
            </label>
          </div>
          <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)', lineHeight: 1.6 }}>
            <strong style={{ color: 'var(--text-dim)' }}>This dataset:</strong><br/>
            <code style={{ fontFamily: 'var(--font-mono)', fontSize: '0.65rem', color: 'var(--blue)' }}>
              complete-clean-2022-02-26-is_complete_dataset_true___brains_true___reref_false
            </code><br/>
            Columns: <code style={{ fontFamily: 'var(--font-mono)', fontSize:'0.65rem', color:'#888' }}>
              {'{channel}_{feature}_{preprocessing}'}
            </code> — e.g. CZ_PE_standard, T4_psd_AL, FP1_AE_BH ...
            {csvRows.length > 0 && (
              <span style={{ marginLeft: '1rem', color: 'var(--green)' }}>
                ✅ {csvRows.length} rows loaded
              </span>
            )}
          </div>
        </div>
      </div>

      {/* ── Footer ── */}
      <footer className="footer">
        NeuroWeave · EEG Driver Fatigue Detection · Updates every {INTERVAL_MS/1000}s ·
        Multiple entropy fusion (PE, AE, SE, FE) · SVM / RF / KNN / BP-NN
      </footer>
    </div>
  );
}
