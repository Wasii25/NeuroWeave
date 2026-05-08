import React from 'react';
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
export function DatasetMetaPanel({ meta, rowIdx, total }) {
  if (!meta) return null;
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
    { model: 'SVM',   accuracy: MODEL_METRICS.svm.acc,  roc: MODEL_METRICS.svm.roc * 100 },
    { model: 'RF',    accuracy: MODEL_METRICS.rf.acc,   roc: MODEL_METRICS.rf.roc * 100 },
    { model: 'KNN',   accuracy: MODEL_METRICS.knn.acc,  roc: MODEL_METRICS.knn.roc * 100 },
    { model: 'BP-NN', accuracy: MODEL_METRICS.bp.acc,   roc: MODEL_METRICS.bp.roc * 100 },
  ];
  return (
    <div className="card">
      <div className="card-label">Model Comparison (Accuracy vs ROC×100)</div>
      <ResponsiveContainer width="100%" height={220}>
        <RadarChart data={data} margin={{ top: 10, right: 30, left: 30, bottom: 10 }}>
          <PolarGrid stroke="rgba(255,255,255,0.07)"/>
          <PolarAngleAxis dataKey="model" tick={{ fill: '#888', fontSize: 12 }}/>
          <Radar name="Accuracy" dataKey="accuracy" stroke="#60a5fa" fill="#60a5fa" fillOpacity={0.18}/>
          <Radar name="ROC×100" dataKey="roc"      stroke="#a78bfa" fill="#a78bfa" fillOpacity={0.12}/>
          <Tooltip contentStyle={{ background: '#252525', border: '1px solid #383838', borderRadius: 6, fontSize: 12 }}/>
        </RadarChart>
      </ResponsiveContainer>
    </div>
  );
}
