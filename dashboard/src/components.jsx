import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, ReferenceLine, RadarChart, Radar,
  PolarGrid, PolarAngleAxis
} from 'recharts';
import { MODEL_METRICS } from './dataEngine';

// ── Semicircle Fatigue Gauge ──────────────────────────────────────────────
export function FatigueGauge({ score, stage, confidence }) {
  const pct   = Math.min(Math.max(score, 0), 1);
  const R      = 72, cx = 95, cy = 88;
  const start  = Math.PI;
  const end    = 2 * Math.PI;
  const angle  = start + pct * (end - start);

  const pt = (r, a) => [cx + r * Math.cos(a), cy + r * Math.sin(a)];
  const arc = (from, to, r) => {
    const [x1, y1] = pt(r, from), [x2, y2] = pt(r, to);
    const large = (to - from) > Math.PI ? 1 : 0;
    return `M${x1},${y1} A${r},${r},0,${large},1,${x2},${y2}`;
  };

  const color = stage === 'Fatigue' ? '#ef4444' : stage === 'EarlyFatigue' ? '#f59e0b' : '#22c55e';
  const [nx, ny] = pt(R, angle);

  return (
    <div className="gauge-wrap">
      <svg width={190} height={105} aria-label="Semicircle fatigue gauge">
        {/* Track */}
        <path d={arc(Math.PI, 2*Math.PI, R)} fill="none" stroke="#333" strokeWidth={14} strokeLinecap="round"/>
        {/* Alert zone markers */}
        <path d={arc(Math.PI, Math.PI + 0.35*Math.PI, R)} fill="none" stroke="#22c55e" strokeWidth={14} strokeLinecap="butt" opacity={0.3}/>
        <path d={arc(Math.PI + 0.35*Math.PI, Math.PI + 0.65*Math.PI, R)} fill="none" stroke="#f59e0b" strokeWidth={14} strokeLinecap="butt" opacity={0.3}/>
        <path d={arc(Math.PI + 0.65*Math.PI, 2*Math.PI, R)} fill="none" stroke="#ef4444" strokeWidth={14} strokeLinecap="round" opacity={0.3}/>
        {/* Active fill */}
        <path d={arc(Math.PI, angle, R)} fill="none" stroke={color} strokeWidth={14} strokeLinecap="round"/>
        {/* Needle tip */}
        <circle cx={nx} cy={ny} r={5} fill={color}/>
        {/* Center label */}
        <text x={cx} y={cy - 8} textAnchor="middle" fill="#888" fontSize={10} fontFamily="Inter">Alert</text>
      </svg>
      <div className="gauge-pct" style={{ color }}>{Math.round(pct * 100)}%</div>
      <div className={`gauge-stage-pill stage-${stage}`}>{stage === 'EarlyFatigue' ? 'Early fatigue' : stage}</div>
      <div className="gauge-conf">Confidence: {(confidence * 100).toFixed(2)}%</div>
    </div>
  );
}

// ── Entropy Line Chart (7 windows) ────────────────────────────────────────
export function EntropyTrendChart({ trend, history }) {
  // Use rolling history if available, else just current trend
  const data = history.length >= 7
    ? history.slice(-7).map((h, i) => ({ w: `W${i+1}`, entropy: h.entropy }))
    : trend.map((v, i) => ({ w: `W${i+1}`, entropy: v }));

  const last  = data[data.length - 1]?.entropy ?? 0;
  const prev  = data[data.length - 2]?.entropy ?? last;
  const dropping = last < prev;

  return (
    <div className="card">
      <div className="card-label">Entropy Trend (7 Windows)</div>
      <ResponsiveContainer width="100%" height={180}>
        <LineChart data={data} margin={{ top: 4, right: 12, left: -20, bottom: 0 }}>
          <CartesianGrid strokeDasharray="2 4"/>
          <XAxis dataKey="w" tick={{ fontSize: 11 }}/>
          <YAxis domain={[0.5, 3.0]} tick={{ fontSize: 11 }}/>
          <Tooltip
            contentStyle={{ background: '#252525', border: '1px solid #383838', borderRadius: 6, fontSize: 12 }}
          />
          <Line
            type="monotone" dataKey="entropy" stroke="#60a5fa" strokeWidth={2}
            dot={{ r: 4, fill: '#60a5fa', strokeWidth: 0 }}
            activeDot={{ r: 5, fill: '#fff' }}
          />
          <ReferenceLine y={1.8} stroke="rgba(245,158,11,0.4)" strokeDasharray="4 3"/>
        </LineChart>
      </ResponsiveContainer>
      <p className="entropy-annotation">
        {dropping
          ? '↓ Sharp entropy drop in recent windows indicates cognitive load increase / fatigue onset.'
          : '↑ Entropy is stable or rising — sustained alertness maintained.'}
      </p>
    </div>
  );
}

// ── EEG Band Power bars ────────────────────────────────────────────────────
const BAND_COLORS = {
  Delta: '#a78bfa',
  Theta: '#818cf8',
  Alpha: '#22c55e',
  Beta:  '#38bdf8',
  Gamma: '#2dd4bf',
};

export function BandPowerPanel({ bands = {} }) {
  const entries = Object.entries(bands);
  if (entries.length === 0) return null;
  return (
    <div className="card">
      <div className="card-label">EEG Band Power (Estimated)</div>
      <div className="band-list">
        {entries.map(([name, rawVal]) => {
          const val = parseFloat(rawVal);
          return (
            <div key={name} className="band-row">
              <span className="band-name">{name}</span>
              <div className="band-track">
                <div className="band-fill" style={{ width: `${val * 100}%`, background: BAND_COLORS[name] }}/>
              </div>
              <span className="band-val">{val.toFixed(2)}</span>
            </div>
          );
        })}
      </div>
      <p className="card-note">High theta + low alpha = classic fatigue EEG signature.</p>
    </div>
  );
}

// ── Recommendations ────────────────────────────────────────────────────────
function getRecos(stage, snapshot) {
  const base = [
    { text: 'Schedule a 10–15 min rest break within the next 20 minutes.', stage: 'early' },
    { text: 'Increase cabin temperature slightly to boost alertness.', stage: 'normal' },
    { text: 'Enable audio alerting — entropy drop is accelerating.', stage: 'early' },
  ];
  if (snapshot.blink_rate === 0) base.push({ text: 'EOG blink data missing — attach eye electrodes for full signal.', stage: 'early' });
  if (stage === 'Fatigue') {
    return [
      { text: 'STOP DRIVING — pull over at the nearest safe location immediately.', stage: 'fatigue' },
      { text: 'Alert co-driver or emergency contacts.', stage: 'fatigue' },
      { text: 'Rest for minimum 30 minutes before resuming.', stage: 'fatigue' },
      { text: 'EOG blink amplitude confirms microsleep risk.', stage: 'fatigue' },
    ];
  }
  if (stage === 'Normal') {
    return [
      { text: 'Driver alert — continue monitoring.', stage: 'normal' },
      { text: 'Entropy levels are healthy (>1.8).', stage: 'normal' },
      { text: 'No EOG anomalies detected.', stage: 'normal' },
    ];
  }
  return base;
}

export function RecommendationsPanel({ stage, snapshot }) {
  const recos = getRecos(stage, snapshot);
  return (
    <div className="card">
      <div className="card-label">Recommendations</div>
      <div className="reco-list">
        {recos.map((r, i) => (
          <div key={i} className="reco-item">
            <div className={`reco-box reco-${r.stage}`}/>
            <span>{r.text}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

// ── Raw JSON output ────────────────────────────────────────────────────────
export function RawOutput({ snapshot }) {
  const { fatigue_score, stage, confidence, entropy_trend, blink_rate, blink_amplitude, blink_duration, meta } = snapshot;
  return (
    <div className="raw-block">
      <div className="raw-label">Raw ML Output · Current Sample</div>
      <pre className="raw-code">
        <span className="json-key">"fatigue_score"</span>{': '}
        <span className="json-num">{fatigue_score.toFixed(4)}</span>{',\n'}
        <span className="json-key">"stage"</span>{'         : '}
        <span className="json-str">"{stage}"</span>{',\n'}
        <span className="json-key">"confidence"</span>{'    : '}
        <span className="json-num">{confidence.toFixed(4)}</span>{',\n'}
        <span className="json-key">"entropy_trend"</span>{': '}
        <span className="json-arr">[{entropy_trend.join(', ')}]</span>{'\n'}
        {meta && (<>
          <span className="json-key" style={{color:'#555'}}>{'// PE='}{ meta.pe }{'  AE='}{ meta.ae }{'  SE='}{ meta.se }{'  FE='}{ meta.fe }</span>{'\n'}
        </>)}
        <span className="json-key">"blink_rate"</span>{'    : '}
        <span className="json-num">{blink_rate.toFixed(1)}</span>
        <span className="json-key" style={{ color: '#555' }}>{blink_rate === 0 ? '  ← no EOG' : ''}</span>{'\n'}
        <span className="json-key">"blink_amplitude"</span>{': '}
        <span className="json-num">{blink_amplitude.toFixed(1)}</span>{'\n'}
        <span className="json-key">"blink_duration"</span>{'  : '}
        <span className="json-num">{blink_duration}</span>
      </pre>
    </div>
  );
}

// ── Dataset Metadata Panel ─────────────────────────────────────────────────
export function DatasetMetaPanel({ meta, rowIdx, total, onVerify, verifyStatus }) {
  if (!meta) return null;

  if (meta.kind === 'sadt') {
    const gtFatigue = meta.ground_truth_int === 1;
    const v = meta.verification || {};
    const items = [
      { label: 'Model', value: meta.model },
      { label: 'Source', value: meta.source_label || meta.source_id },
      { label: 'Subject', value: meta.subject_id != null ? `S${meta.subject_id}` : '—' },
      { label: 'Window', value: `#${meta.window_index}` },
      {
        label: 'Ground Truth',
        value: meta.ground_truth_int == null ? 'unlabeled' : (gtFatigue ? 'Drowsy' : 'Alert'),
        color: meta.ground_truth_int == null ? 'var(--text-muted)' : (gtFatigue ? 'var(--red)' : 'var(--green)'),
      },
      {
        label: 'Match',
        value: meta.correct == null ? '—' : (meta.correct ? 'Correct' : 'Miss'),
        color: meta.correct == null ? 'var(--text-muted)' : (meta.correct ? 'var(--green)' : 'var(--red)'),
      },
      {
        label: 'Mode',
        value: meta.deterministic ? 'Fixed index' : 'Random draw',
        color: meta.deterministic ? 'var(--green)' : 'var(--amber)',
      },
      {
        label: 'Latency',
        value: meta.latency_ms != null ? `${meta.latency_ms} ms` : '—',
      },
    ];
    return (
      <div className="card">
        <div className="card-label">SADT inference receipt — choose file + verify hashes</div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4,1fr)', gap: '0.5rem' }}>
          {items.map(({ label, value, color }) => (
            <div key={label} style={{ background: 'var(--bg-card2)', border: '1px solid var(--border)', borderRadius: 6, padding: '0.5rem 0.75rem' }}>
              <div style={{ fontSize: '0.62rem', textTransform: 'uppercase', letterSpacing: '0.08em', color: 'var(--text-muted)', marginBottom: 3 }}>{label}</div>
              <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.8rem', fontWeight: 600, color: color ?? 'var(--cyan)', wordBreak: 'break-all' }}>{value}</div>
            </div>
          ))}
        </div>

        <div style={{ marginTop: '0.75rem', display: 'grid', gap: '0.35rem', fontFamily: 'var(--font-mono)', fontSize: '0.68rem', color: 'var(--text-dim)' }}>
          <div><span style={{ color: 'var(--text-muted)' }}>window_sha256 </span>{v.window_sha256 || '—'}</div>
          <div><span style={{ color: 'var(--text-muted)' }}>source_file_sha256 </span>{v.source_file_sha256 || '—'}</div>
          <div><span style={{ color: 'var(--text-muted)' }}>weights_sha256 </span>{v.weights_sha256 || '—'}</div>
          <div><span style={{ color: 'var(--text-muted)' }}>weights_path </span>{v.weights_path || '—'}</div>
          <div><span style={{ color: 'var(--text-muted)' }}>replay </span>{v.replay?.path || '—'}</div>
        </div>

        <div style={{ marginTop: '0.75rem', display: 'flex', gap: '0.5rem', flexWrap: 'wrap', alignItems: 'center' }}>
          {onVerify && (
            <button type="button" className="btn btn-accent" onClick={onVerify}>↻ Re-verify this index</button>
          )}
          {v.export_window && (
            <a className="btn" href={v.export_window} target="_blank" rel="noreferrer">Export window JSON</a>
          )}
          {verifyStatus && (
            <span style={{ fontSize: '0.72rem', color: verifyStatus.ok ? 'var(--green)' : 'var(--red)' }}>
              {verifyStatus.text}
            </span>
          )}
        </div>
        <div className="card-note" style={{ marginTop: '0.6rem' }}>
          Verifiable: lock a window index, re-run — same <code>window_sha256</code> and score. Export the window and hash float32 LE bytes offline. Compare <code>weights_sha256</code> to the checkpoint file on disk.
        </div>
      </div>
    );
  }

  const items = [
    { label: 'Driver ID',     value: meta.driver_id },
    { label: 'Epoch',         value: meta.epoch_id },
    { label: 'Ground Truth',  value: meta.is_fatigue === 1 ? '🔴 Fatigue' : '🟢 Normal',
      color: meta.is_fatigue === 1 ? 'var(--red)' : 'var(--green)' },
    { label: 'Avg PE Entropy',value: meta.pe },
    { label: 'Avg AE',        value: meta.ae },
    { label: 'Avg SE',        value: meta.se },
    { label: 'Avg FE',        value: meta.fe },
    { label: 'Row',           value: `${rowIdx} / ${total}` },
  ];
  return (
    <div className="card">
      <div className="card-label">📂 Dataset Row Info — {total} total epochs</div>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4,1fr)', gap: '0.5rem' }}>
        {items.map(({ label, value, color }) => (
          <div key={label} style={{ background: 'var(--bg-card2)', border: '1px solid var(--border)', borderRadius: 6, padding: '0.5rem 0.75rem' }}>
            <div style={{ fontSize: '0.62rem', textTransform: 'uppercase', letterSpacing: '0.08em', color: 'var(--text-muted)', marginBottom: 3 }}>{label}</div>
            <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.85rem', fontWeight: 600, color: color ?? 'var(--cyan)' }}>{value}</div>
          </div>
        ))}
      </div>
      <div className="card-note" style={{ marginTop: '0.6rem' }}>
        Channels used for entropy: CZ · FP1 · F4 · P3 · O1 · C3 · T4 (PE = spectral entropy, AE = approximate, SE = sample, FE = fuzzy)
      </div>
    </div>
  );
}

// ── Model Radar ────────────────────────────────────────────────────────────
export function ModelRadar() {
  const data = [
    { model: 'LOSO', accuracy: MODEL_METRICS.zeroshot_loso.acc },
    { model: 'K=40', accuracy: MODEL_METRICS.fewshot_k40.acc },
    { model: 'Oz ens', accuracy: MODEL_METRICS.occipital.acc },
    { model: 'Holdout', accuracy: MODEL_METRICS.holdout.acc },
  ];
  return (
    <div className="card">
      <div className="card-label">InterpretableCNN protocols (accuracy %)</div>
      <ResponsiveContainer width="100%" height={220}>
        <RadarChart data={data} margin={{ top: 10, right: 30, left: 30, bottom: 10 }}>
          <PolarGrid stroke="rgba(255,255,255,0.07)"/>
          <PolarAngleAxis dataKey="model" tick={{ fill: '#888', fontSize: 12 }}/>
          <Radar name="Accuracy" dataKey="accuracy" stroke="#60a5fa" fill="#60a5fa" fillOpacity={0.18}/>
          <Tooltip contentStyle={{ background: '#252525', border: '1px solid #383838', borderRadius: 6, fontSize: 12 }}/>
        </RadarChart>
      </ResponsiveContainer>
    </div>
  );
}

// ── Prediction vs dataset label (proof they are separate) ─────────────────
export function PredictionVsLabelPanel({ meta, hideTruth, onToggleHide }) {
  if (!meta || meta.kind !== 'sadt') return null;
  const modelPred = meta.class_probs
    ? (meta.class_probs.drowsy >= meta.class_probs.alert ? 'drowsy' : 'alert')
    : '—';
  const gt = meta.ground_truth;
  const disagree = meta.correct === false;

  return (
    <div className="card">
      <div className="card-label">Model prediction vs dataset label</div>
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.75rem' }}>
        <div style={{ background: 'var(--bg-card2)', border: '1px solid var(--border)', borderRadius: 6, padding: '0.75rem' }}>
          <div style={{ fontSize: '0.62rem', letterSpacing: '0.08em', textTransform: 'uppercase', color: 'var(--text-muted)' }}>From InterpretableCNN</div>
          <div style={{ fontFamily: 'var(--font-mono)', fontSize: '1.2rem', fontWeight: 700, color: 'var(--cyan)', marginTop: 4 }}>
            {modelPred.toUpperCase()}
          </div>
          <div style={{ fontSize: '0.7rem', color: 'var(--text-dim)', marginTop: 6, fontFamily: 'var(--font-mono)' }}>
            P(alert)={(meta.class_probs?.alert ?? 0).toFixed(3)} · P(drowsy)={(meta.class_probs?.drowsy ?? 0).toFixed(3)}
          </div>
          <div style={{ fontSize: '0.65rem', color: 'var(--text-muted)', marginTop: 8 }}>
            Built from softmax(logits). Input was raw EEG only — label was not fed in.
          </div>
        </div>
        <div style={{ background: 'var(--bg-card2)', border: '1px solid var(--border)', borderRadius: 6, padding: '0.75rem' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <div style={{ fontSize: '0.62rem', letterSpacing: '0.08em', textTransform: 'uppercase', color: 'var(--text-muted)' }}>From dataset.mat <code>substate</code></div>
            <button type="button" className="btn" style={{ fontSize: '0.65rem', padding: '0.15rem 0.5rem' }} onClick={onToggleHide}>
              {hideTruth ? 'Reveal label' : 'Hide label'}
            </button>
          </div>
          <div style={{ fontFamily: 'var(--font-mono)', fontSize: '1.2rem', fontWeight: 700, color: hideTruth ? 'var(--text-muted)' : (gt === 'drowsy' ? 'var(--red)' : 'var(--green)'), marginTop: 4 }}>
            {hideTruth ? '••••••' : (gt ? gt.toUpperCase() : 'UNLABELED')}
          </div>
          <div style={{ fontSize: '0.7rem', marginTop: 6, color: disagree ? 'var(--amber)' : 'var(--text-dim)' }}>
            {hideTruth
              ? 'Hidden so you judge the model output first.'
              : (meta.correct == null
                ? 'No label available for this file.'
                : (meta.correct
                  ? 'Match — prediction equals file label (still computed by the CNN).'
                  : 'Mismatch — model ≠ file label. This cannot be “just reading” the classification.'))}
          </div>
        </div>
      </div>
      <div className="card-note" style={{ marginTop: '0.65rem' }}>
        How to prove it: (1) find a <strong>Miss</strong> — label and prediction differ; (2) lock an index and re-verify hashes;
        (3) export the window JSON and run the checkpoint offline. Filter “alert only” only restricts which windows are drawn, then the CNN still predicts.
      </div>
    </div>
  );
}

// ── EEG montage (stacked channel waves for current window) ────────────────
export function EEGMontagePlot({ eegPlot, windowIndex, subjectId }) {
  const canvasRef = useRef(null);
  const wrapRef = useRef(null);
  const [gain, setGain] = useState(1);
  const [showOccipital, setShowOccipital] = useState(false);

  const channels = eegPlot?.channels || [];
  const data = eegPlot?.data;
  const visibleIdx = useMemo(() => {
    if (!channels.length) return [];
    if (!showOccipital) return channels.map((_, i) => i);
    const want = new Set(['O1', 'Oz', 'O2', 'P3', 'Pz', 'P4']);
    return channels.map((c, i) => (want.has(c) ? i : -1)).filter(i => i >= 0);
  }, [channels, showOccipital]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap || !data?.length) return;

    const dpr = window.devicePixelRatio || 1;
    const width = Math.max(320, wrap.clientWidth);
    const rowH = showOccipital ? 36 : 18;
    const padL = 44;
    const padR = 12;
    const padT = 8;
    const padB = 22;
    const height = padT + padB + Math.max(1, visibleIdx.length) * rowH;

    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.fillStyle = '#141414';
    ctx.fillRect(0, 0, width, height);

    const nT = data[0]?.length || 0;
    if (!nT) return;
    const plotW = width - padL - padR;

    // amplitude scale from visible channels
    let maxAbs = 1e-6;
    for (const ci of visibleIdx) {
      const row = data[ci];
      for (let t = 0; t < row.length; t++) maxAbs = Math.max(maxAbs, Math.abs(row[t]));
    }
    const amp = (rowH * 0.38 * gain) / maxAbs;

    ctx.strokeStyle = 'rgba(255,255,255,0.06)';
    ctx.lineWidth = 1;
    for (let i = 0; i < visibleIdx.length; i++) {
      const y0 = padT + i * rowH + rowH / 2;
      ctx.beginPath();
      ctx.moveTo(padL, y0);
      ctx.lineTo(width - padR, y0);
      ctx.stroke();
    }

    // time ticks
    const dur = eegPlot.duration_s || (nT * (eegPlot.decim || 1) / (eegPlot.sfreq || 128));
    ctx.fillStyle = '#777';
    ctx.font = '10px monospace';
    for (let s = 0; s <= dur + 1e-6; s += 0.5) {
      const x = padL + (s / dur) * plotW;
      ctx.fillText(`${s.toFixed(1)}s`, x - 8, height - 6);
      ctx.strokeStyle = 'rgba(255,255,255,0.04)';
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, height - padB);
      ctx.stroke();
    }

    visibleIdx.forEach((ci, i) => {
      const row = data[ci];
      const y0 = padT + i * rowH + rowH / 2;
      const hue = (ci * 37) % 360;
      ctx.strokeStyle = `hsl(${hue} 70% 62%)`;
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      for (let t = 0; t < nT; t++) {
        const x = padL + (t / (nT - 1)) * plotW;
        const y = y0 - row[t] * amp;
        if (t === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.fillStyle = '#9ca3af';
      ctx.font = '10px monospace';
      ctx.fillText(channels[ci], 4, y0 + 3);
    });
  }, [data, visibleIdx, channels, gain, showOccipital, eegPlot]);

  if (!data?.length) {
    return (
      <div className="card">
        <div className="card-label">EEG window montage</div>
        <div style={{ color: 'var(--text-muted)', fontSize: '0.75rem' }}>No EEG traces on this snapshot (API mode only).</div>
      </div>
    );
  }

  return (
    <div className="card">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.5rem' }}>
        <div className="card-label" style={{ marginBottom: 0 }}>
          EEG window #{windowIndex ?? '—'}
          {subjectId != null ? ` · subject S${subjectId}` : ''}
          {' · '}{eegPlot.duration_s}s @ {eegPlot.sfreq} Hz
          {eegPlot.decim > 1 ? ` (plot decim×${eegPlot.decim})` : ''}
        </div>
        <div style={{ display: 'flex', gap: '0.75rem', alignItems: 'center', fontSize: '0.7rem', color: 'var(--text-muted)' }}>
          <label style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
            <input type="checkbox" checked={showOccipital} onChange={e => setShowOccipital(e.target.checked)} />
            Occipital / parietal only
          </label>
          <label style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            Gain
            <input type="range" min={0.4} max={3} step={0.1} value={gain} onChange={e => setGain(Number(e.target.value))} />
          </label>
        </div>
      </div>
      <div ref={wrapRef} style={{ marginTop: '0.6rem', width: '100%', overflowX: 'auto' }}>
        <canvas ref={canvasRef} />
      </div>
      <div className="card-note" style={{ marginTop: '0.5rem' }}>
        These are the same 30-channel samples sent into InterpretableCNN (before BN). Waves come from the file; the class badge above comes from the network.
      </div>
    </div>
  );
}
