import React, { useState, useEffect, useRef, useCallback } from 'react';
import Papa from 'papaparse';
import {
  FatigueGauge, EntropyTrendChart, BandPowerPanel,
  RecommendationsPanel, RawOutput, ModelRadar, DatasetMetaPanel,
  PredictionVsLabelPanel, EEGMontagePlot,
} from './components';
import {
  generateSnapshot, parseCSVRow, fetchFromAPI, MODEL_METRICS,
  listDemoSources, uploadDemoSource, verifyFromAPI, fetchExgLatest,
} from './dataEngine';

const INTERVAL_MS = 10000;
const EXG_INTERVAL_MS = 2000;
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
  background: 'var(--bg-card2)',
  border: '1px solid var(--border)',
  borderRadius: 6,
  color: 'var(--text)',
  fontSize: '0.72rem',
  padding: '0.25rem 0.45rem',
  fontFamily: 'var(--font-mono)',
};

export default function SadTDashboard({ headerExtra = null }) {
  const [snapshot, setSnapshot] = useState(generateSnapshot());
  const [history,  setHistory]  = useState([]);
  const [paused,   setPaused]   = useState(false);
  const [countdown, setCountdown] = useState(INTERVAL_MS / 1000);
  const [csvRows,  setCsvRows]  = useState([]);
  const [csvIdx,   setCsvIdx]   = useState(0);
  const [mode,     setMode]     = useState('simulate');
  const [apiError, setApiError] = useState(null);
  const [sources, setSources] = useState([]);
  const [sourceId, setSourceId] = useState('dataset_mat');
  const [apiLabel, setApiLabel] = useState('random');
  const [lockIndex, setLockIndex] = useState(false);
  const [windowIndex, setWindowIndex] = useState(0);
  const [uploadBusy, setUploadBusy] = useState(false);
  const [verifyStatus, setVerifyStatus] = useState(null);
  const [hideTruth, setHideTruth] = useState(false);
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
        setApiError(null);
      } catch (e) {
        setApiError(e.message);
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
    setSnapshot(next);
    pushHistory(next);
    setCountdown((mode === 'exg' ? EXG_INTERVAL_MS : INTERVAL_MS) / 1000);
  }, [mode, csvRows, csvIdx, pushHistory]);

  useEffect(() => {
    const seeds = Array.from({ length: 10 }, () => generateSnapshot());
    seeds.forEach(s => pushHistory(s));
  }, []); // eslint-disable-line

  useEffect(() => {
    if (mode === 'api') refreshSources();
  }, [mode, refreshSources]);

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

  const scoreColor = stage === 'Fatigue' ? 'var(--red)' : stage === 'EarlyFatigue' ? 'var(--amber)' : 'var(--green)';
  const alertCls   = stage === 'Fatigue' ? 'alert-fatigue' : stage === 'EarlyFatigue' ? 'alert-early' : 'alert-normal';
  const alertIcon  = stage === 'Fatigue' ? '🚨' : stage === 'EarlyFatigue' ? '⚠️' : '✅';
  const selectedSource = sources.find(s => s.id === sourceId);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', minHeight: '100vh' }}>

      <header className="topbar">
        <span className="topbar-title">EEG Fatigue Monitor</span>
        <div className="topbar-right">
          {headerExtra}
          <div className={`live-pill ${paused ? 'paused-pill' : ''}`}>
            <span className="live-dot"/>
            {paused ? 'Paused'
              : mode === 'csv' ? 'Live · CSV'
              : mode === 'api' ? 'Live · SADT'
              : mode === 'exg' ? 'Live · EXG 1ch'
              : 'Live output'}
          </div>
          <span className="source-chip">
            {mode === 'csv'
              ? `CSV row ${csvIdx}/${csvRows.length}`
              : mode === 'api'
                ? `${sourceId} · ${lockIndex ? `idx ${windowIndex}` : 'random'}`
                : mode === 'exg'
                  ? '1-ch EXG Pill · MEFAR model'
                  : 'Simulated sample'}
          </span>
          <button
            className={`btn ${mode === 'api' ? 'btn-accent' : ''}`}
            onClick={() => {
              setMode(m => {
                const next = m === 'api' ? 'simulate' : 'api';
                if (next === 'api') setTimeout(() => tick(), 0);
                return next;
              });
            }}
          >
            {mode === 'api' ? '⬡ SADT API ON' : '⬡ SADT API'}
          </button>
          <button
            className={`btn ${mode === 'exg' ? 'btn-accent' : ''}`}
            onClick={() => {
              setMode(m => {
                const next = m === 'exg' ? 'simulate' : 'exg';
                if (next === 'exg') setTimeout(() => tick(), 0);
                return next;
              });
            }}
          >
            {mode === 'exg' ? '⬡ EXG ON' : '⬡ EXG Pill'}
          </button>
          {!paused && <span className="countdown">Next: {countdown}s</span>}
          <button id="btn-pause" className="btn" onClick={() => setPaused(p => !p)}>
            {paused ? '▶ Resume' : '⏸ Pause'}
          </button>
          <button id="btn-update" className="btn btn-accent" onClick={tick}>↻ Refresh</button>
        </div>
      </header>

      <div className={`alert-banner ${alertCls}`}>
        <span className="alert-icon">{alertIcon}</span>
        <span><strong>{stage === 'EarlyFatigue' ? 'Early fatigue detected' : stage === 'Fatigue' ? 'FATIGUE DETECTED' : 'Driver alert'}</strong> — {alertText}</span>
      </div>

      {apiError && (
        <div style={{ background: '#3a1a1a', borderBottom: '1px solid var(--red)', padding: '0.4rem 1.5rem', fontSize: '0.72rem', color: 'var(--red)', display: 'flex', gap: '0.75rem', alignItems: 'center', flexWrap: 'wrap' }}>
          <span>⚠ {apiError}</span>
          <span style={{ color: 'var(--text-muted)' }}>
            {mode === 'exg'
              ? <>Start API + <code>python scripts/stream_exg_pill.py --demo</code> (or --port COMx)</>
              : <>Make sure <code>uvicorn apps.api.main:app --port 8000</code> is running</>}
          </span>
        </div>
      )}
      <div className="page">

        {mode === 'exg' && (
          <div className="card">
            <div className="card-label">EXG Pill · 1-channel model (separate from SADT InterpretableCNN)</div>
            <div style={{ fontSize: '0.75rem', color: 'var(--text-dim)', lineHeight: 1.55 }}>
              Polls <code>/api/v1/exg/latest</code>. Stream from Arduino with{' '}
              <code>python scripts/stream_exg_pill.py --port COM3</code> or try{' '}
              <code>--demo</code> without hardware. Metrics below still show SADT paper numbers — EXG accuracy is in <code>exg1ch_meta.json</code>.
            </div>
            {snapshot.meta?.class_probs && (
              <div style={{ marginTop: '0.6rem', fontFamily: 'var(--font-mono)', fontSize: '0.75rem', color: 'var(--cyan)' }}>
                P(alert)={snapshot.meta.class_probs.alert} · P(drowsy)={snapshot.meta.class_probs.drowsy} · model={snapshot.meta.model}
              </div>
            )}
          </div>
        )}
        {mode === 'api' && (
          <div className="card" style={{ display: 'flex', flexWrap: 'wrap', gap: '0.75rem 1.25rem', alignItems: 'center' }}>
            <div className="card-label" style={{ width: '100%', marginBottom: 0 }}>Inference source</div>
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
                  setLockIndex(false); // filter only applies to random draws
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
            {lockIndex && (
              <div style={{ fontSize: '0.65rem', color: 'var(--amber)', marginTop: 14, maxWidth: 280 }}>
                Filter ignored — locked on window #{windowIndex} only (not “force alert prediction”).
              </div>
            )}
            {!lockIndex && apiLabel !== 'random' && (
              <div style={{ fontSize: '0.65rem', color: 'var(--text-muted)', marginTop: 14, maxWidth: 280 }}>
                Random draws only from windows whose ground truth is {apiLabel}. The model can still misclassify them.
              </div>
            )}
            <label className="btn" style={{ marginTop: 14, cursor: uploadBusy ? 'wait' : 'pointer' }}>
              {uploadBusy ? 'Uploading…' : 'Upload .mat / .npy'}
              <input type="file" accept=".mat,.npy,.npz" onChange={handleMatUpload} style={{ display: 'none' }} disabled={uploadBusy} />
            </label>
            {selectedSource?.file_sha256 && (
              <div style={{ fontSize: '0.62rem', color: 'var(--text-muted)', fontFamily: 'var(--font-mono)', maxWidth: 280 }}>
                file sha256 {selectedSource.file_sha256.slice(0, 16)}…
              </div>
            )}
          </div>
        )}

        {(mode === 'csv' || mode === 'api') && snapshot.meta && (
          <DatasetMetaPanel
            meta={snapshot.meta}
            rowIdx={csvIdx}
            total={csvRows.length}
            onVerify={mode === 'api' ? handleVerify : undefined}
            verifyStatus={verifyStatus}
          />
        )}

        {mode === 'api' && snapshot.meta?.kind === 'sadt' && (
          <PredictionVsLabelPanel
            meta={snapshot.meta}
            hideTruth={hideTruth}
            onToggleHide={() => setHideTruth(h => !h)}
          />
        )}

        {mode === 'api' && (
          <EEGMontagePlot
            eegPlot={snapshot.eeg_plot}
            windowIndex={snapshot.meta?.window_index}
            subjectId={snapshot.meta?.subject_id}
          />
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
            <div className="stat-card-sub">
              {snapshot.meta?.class_probs
                ? `P(drowsy)=${(snapshot.meta.class_probs.drowsy * 100).toFixed(0)}% · max softmax`
                : 'Max class probability'}
            </div>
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
          <div className="card-label">InterpretableCNN · Cui SADT (dataset.mat)</div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4,1fr)', gap: '0.75rem' }}>
            {[
              { key: 'zeroshot_loso', color: 'var(--blue)' },
              { key: 'fewshot_k40', color: 'var(--green)' },
              { key: 'occipital', color: 'var(--purple)' },
              { key: 'holdout', color: 'var(--amber)' },
            ].map(({ key, color }) => {
              const m = MODEL_METRICS[key];
              return (
                <div key={key} style={{ background: 'var(--bg-card2)', border: '1px solid var(--border)', borderRadius: 6, padding: '0.7rem 0.9rem' }}>
                  <div style={{ fontSize: '0.62rem', textTransform: 'uppercase', letterSpacing: '0.1em', color: 'var(--text-muted)', marginBottom: '0.3rem' }}>{m.label}</div>
                  <div style={{ fontSize: '1.4rem', fontWeight: 700, fontFamily: 'var(--font-mono)', color }}>{m.acc}%</div>
                  <div style={{ fontSize: '0.65rem', color: 'var(--text-muted)', marginTop: '0.15rem' }}>{m.note}</div>
                </div>
              );
            })}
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
        NeuroWeave · EEG Driver Fatigue Detection ·
        SADT InterpretableCNN or EXG 1-ch · {mode === 'exg' ? 'EXG poll 2s' : `Updates every ${INTERVAL_MS/1000}s`}
      </footer>
    </div>
  );
}
