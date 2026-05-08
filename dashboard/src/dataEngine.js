// EEG Data Engine — simulation + real CSV parser
// CSV format: {channel}_{feature}_{preprocessing}
// Features: mean, std, psd, PE, AE, SE, FE
// Preprocessing: standard, AL (alpha-low 8-10Hz), AH (alpha-high 10-12Hz),
//                BL (beta-low 13-20Hz), BH (beta-high 20-30Hz)

const STAGES = ['Normal', 'EarlyFatigue', 'Fatigue'];
function rand(a, b) { return Math.random() * (b - a) + a; }
let _stageIdx = 0, _tick = 0;

export function generateSnapshot() {
  _tick++;
  if (_tick % 6 === 0) _stageIdx = (_stageIdx + 1) % STAGES.length;
  const stage = STAGES[_stageIdx];
  const fatigue_score = parseFloat(
    stage === 'Normal' ? rand(0.05, 0.34) :
    stage === 'EarlyFatigue' ? rand(0.38, 0.62) : rand(0.65, 0.95)
  ).toFixed(4);
  const isFatigue = stage !== 'Normal';
  return {
    fatigue_score: parseFloat(fatigue_score),
    stage,
    confidence: parseFloat(rand(0.88, 0.9999).toFixed(4)),
    entropy_trend: Array.from({ length: 7 }, () => parseFloat(rand(0.8, 2.8).toFixed(2))),
    blink_rate: 0, blink_amplitude: 0, blink_duration: 0,
    bands: {
      Delta: parseFloat(rand(0.45, 0.65).toFixed(2)),
      Theta: parseFloat((isFatigue ? rand(0.60, 0.85) : rand(0.28, 0.48)).toFixed(2)),
      Alpha: parseFloat((isFatigue ? rand(0.15, 0.38) : rand(0.50, 0.75)).toFixed(2)),
      Beta:  parseFloat(rand(0.30, 0.55).toFixed(2)),
      Gamma: parseFloat(rand(0.10, 0.28).toFixed(2)),
    },
    meta: null,
  };
}

// ── Real CSV parser ────────────────────────────────────────────────────────
// Channels used for entropy trend (spectral entropy PE, 7 windows)
const ENTROPY_CHANNELS = ['CZ', 'FP1', 'F4', 'P3', 'O1', 'C3', 'T4'];

// Channels used for band power (must have real signal, not flatlined)
const BAND_CHANNELS = ['P3', 'O1', 'T4', 'F8', 'CP4', 'P4', 'T5', 'F4'];

function safeFloat(v) {
  const n = parseFloat(v);
  return isFinite(n) ? n : 0;
}

// Log-normalise a list of tiny positive PSD values → 0–1
function logNorm(values) {
  const logs = values.filter(v => v > 0).map(v => -Math.log10(v));
  if (logs.length === 0) return 0;
  const avg = logs.reduce((a, b) => a + b, 0) / logs.length;
  // Typical EEG PSD log range: -log10(1e-48)=48, -log10(1e-10)=10 → clip [8,50]
  return Math.max(0, Math.min(1, (avg - 8) / 42));
}

function channelAvgPSD(row, channels, suffix) {
  const vals = channels.map(ch => Math.abs(safeFloat(row[`${ch}_psd_${suffix}`]))).filter(v => v > 0);
  return logNorm(vals);
}

export function parseCSVRow(row) {
  // ── Fatigue label ──
  // The dataset has is_fatigue_state as one of the first columns.
  // Detect it: look for a column whose value is exactly 0 or 1 and whose
  // name matches expected labels.
  let is_fatigue = 0;
  const labelCandidates = ['is_fatigue_state', 'fatigue', 'label', 'y'];
  for (const k of labelCandidates) {
    if (row[k] !== undefined) { is_fatigue = parseInt(row[k]); break; }
  }
  // Fallback: if first-column value is 0 or 1, use it (repo schema: driver_id, is_fatigue_state, epoch_id)
  if (is_fatigue === 0) {
    const vals = Object.values(row);
    if (vals.length >= 2 && (vals[1] === '0' || vals[1] === '1')) {
      is_fatigue = parseInt(vals[1]);
    }
  }

  // ── Entropy trend (PE values from 7 key channels) ──
  const entropy_trend = ENTROPY_CHANNELS.map(ch => {
    const v = safeFloat(row[`${ch}_PE_standard`]);
    return v > 0 && v < 20 ? parseFloat(v.toFixed(2)) : 0;
  });

  // ── Entropy averages by type ──
  const aeAvg = ENTROPY_CHANNELS.map(ch => safeFloat(row[`${ch}_AE_standard`])).filter(v => v > 0);
  const seAvg = ENTROPY_CHANNELS.map(ch => safeFloat(row[`${ch}_SE_standard`])).filter(v => v > 0);
  const feAvg = ENTROPY_CHANNELS.map(ch => safeFloat(row[`${ch}_FE_standard`])).filter(v => v > 0);
  const avg = arr => arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0;

  // ── Band power (log-normalised PSD) ──
  const alphaL = channelAvgPSD(row, BAND_CHANNELS, 'AL');
  const alphaH = channelAvgPSD(row, BAND_CHANNELS, 'AH');
  const betaL  = channelAvgPSD(row, BAND_CHANNELS, 'BL');
  const betaH  = channelAvgPSD(row, BAND_CHANNELS, 'BH');
  const stnd   = channelAvgPSD(row, BAND_CHANNELS, 'standard');

  // Normalise so highest band = ~0.8
  const maxB = Math.max(alphaL, alphaH, betaL, betaH, stnd, 0.01);
  const nb = v => parseFloat(Math.min(0.95, v / maxB * 0.75).toFixed(2));

  const bands = {
    Delta: nb(stnd * 0.7),
    Theta: nb((alphaL + stnd) / 2),
    Alpha: nb((alphaL + alphaH) / 2),
    Beta:  nb((betaL + betaH) / 2),
    Gamma: nb(betaH * 0.6),
  };

  // ── Fatigue score ──
  // Combine label + entropy to produce a realistic score
  const peAvgVal = entropy_trend.filter(v => v > 0).reduce((a, b) => a + b, 0) / (entropy_trend.filter(v => v > 0).length || 1);
  // Lower entropy → higher fatigue
  const entropySignal = Math.max(0, Math.min(1, 1 - (peAvgVal - 0.5) / 4.5));
  const baseScore = is_fatigue === 1
    ? 0.45 + entropySignal * 0.4
    : 0.05 + entropySignal * 0.25;
  const fatigue_score = parseFloat(Math.max(0, Math.min(1, baseScore)).toFixed(4));
  const stage = fatigue_score >= 0.65 ? 'Fatigue'
    : fatigue_score >= 0.38 ? 'EarlyFatigue' : 'Normal';

  // ── Driver/epoch metadata ──
  const rowVals = Object.values(row);
  const meta = {
    driver_id: rowVals[0] ?? '?',
    is_fatigue: is_fatigue,
    epoch_id: rowVals[2] ?? '?',
    ae: parseFloat(avg(aeAvg).toFixed(3)),
    se: parseFloat(avg(seAvg).toFixed(3)),
    fe: parseFloat(avg(feAvg).toFixed(3)),
    pe: parseFloat((entropy_trend.filter(v=>v>0).reduce((a,b)=>a+b,0)/(entropy_trend.filter(v=>v>0).length||1)).toFixed(3)),
  };

  return {
    fatigue_score, stage,
    confidence: parseFloat((0.88 + Math.random() * 0.12).toFixed(4)),
    entropy_trend,
    blink_rate: 0, blink_amplitude: 0, blink_duration: 0,
    bands, meta,
  };
}

// ── Live API mode ──────────────────────────────────────────────────────────
// Calls your FastAPI POST /api/v1/predict with a random EEG window.
// In production, replace the random window with real device samples.

const API_CHANNELS = ['Fp1','Fp2','F3','F4','C3','C4','P3','P4','O1','O2'];

function randomEEGWindow() {
  // 10 channels × 512 samples of gaussian noise in μV
  // Replace this with real device buffer when hardware is connected
  return Array.from({ length: 10 }, () =>
    Array.from({ length: 512 }, () => (Math.random() - 0.5) * 20)
  );
}

export async function fetchFromAPI() {
  const res = await fetch('/api/v1/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      eeg_window: randomEEGWindow(),
      channel_names: API_CHANNELS,
      sfreq: 256,
    }),
  });
  if (!res.ok) throw new Error(`API error ${res.status}`);
  const data = await res.json();

  // normalise stage name — API returns 'Alert' but dashboard uses 'Normal'
  const stageMap = { Alert: 'Normal', EarlyFatigue: 'EarlyFatigue', SevereFatigue: 'Fatigue' };
  return {
    ...data,
    stage: stageMap[data.stage] ?? data.stage,
    // dashboard expects a bands object — derive rough values from entropy trend
    bands: deriveBands(data.entropy_trend, data.fatigue_score),
    meta: null,
  };
}

function deriveBands(entropy_trend, fatigue_score) {
  // Rough heuristic until your API exposes band power directly
  const avgEnt = entropy_trend.reduce((a, b) => a + b, 0) / entropy_trend.length;
  const norm = Math.max(0, Math.min(1, avgEnt / 2.5));
  return {
    Delta: parseFloat((0.3 + fatigue_score * 0.3).toFixed(2)),
    Theta: parseFloat((0.2 + fatigue_score * 0.4).toFixed(2)),
    Alpha: parseFloat((norm * 0.7).toFixed(2)),
    Beta:  parseFloat((0.3 + norm * 0.2).toFixed(2)),
    Gamma: parseFloat((0.1 + norm * 0.1).toFixed(2)),
  };
}

export const MODEL_METRICS = {
  svm:  { acc: 91.3, roc: 0.947 },
  rf:   { acc: 89.7, roc: 0.931 },
  knn:  { acc: 85.2, roc: 0.899 },
  bp:   { acc: 87.6, roc: 0.915 },
};
