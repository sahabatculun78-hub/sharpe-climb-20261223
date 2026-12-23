// Secondary baseline causal drift and persistence sleeve sharing depth observations.
import { clipReturns, fillDemeanedRatio, makeMat, stepCovRow, stepVolPair } from './risk.js';
import { SYMBOLS } from './universe.js';

const M = SYMBOLS.length;
const DRIFT_DECAY = Math.exp(-Math.LN2 / 144);
const NU = 2.0;
const DEPTH_BETA = 1.5;
const CLIP_SIGMA = 3.0;
const SH_DECAY = 0.992;

/** Create causal state for the secondary baseline sleeve. */
export function createAnchorState() {
  const cov = makeMat(M, M);
  for (let i = 0; i < M; i++) cov[i][i] = 1e-4;
  return {
    bars: 0,
    lpPrev: new Array(M).fill(0),
    varSlow: new Array(M).fill(1e-4),
    varFast: new Array(M).fill(1e-4),
    cov,
    driftNum: new Array(M).fill(0),
    driftDen: new Array(M).fill(0),
    shadowW: new Array(M).fill(0),
    shadowPnl: 0,
    shadowVar: 1e-8,
    shadowWt: 0,
    shadowN: 0,
    rets: new Array(M).fill(0),
    clipped: new Array(M).fill(0),
    raw: new Array(M).fill(0),
    scale: new Array(M).fill(1),
    outCov: makeMat(M, M),
  };
}

function stepAnchorShadow(st) {
  if (st.bars < 48) return;
  let sr = 0;
  for (let i = 0; i < M; i++) sr += st.shadowW[i] * st.rets[i];
  if (st.shadowWt > 10) {
    const barSd = Math.sqrt(Math.max(st.shadowVar / st.shadowWt, 1e-8));
    sr = Math.max(-CLIP_SIGMA * barSd, Math.min(CLIP_SIGMA * barSd, sr));
  }
  st.shadowPnl = SH_DECAY * st.shadowPnl + sr;
  st.shadowVar = SH_DECAY * st.shadowVar + sr * sr;
  st.shadowWt = SH_DECAY * st.shadowWt + 1;
  st.shadowN += 1;
}

function stepAnchorWeights(st) {
  if (st.bars < 47) return;
  const est = fillDemeanedRatio(st.driftNum, st.driftDen, st.raw);
  let gross = 0;
  for (let i = 0; i < M; i++) {
    est[i] /= Math.sqrt(Math.max(st.varSlow[i], 1e-6));
    gross += Math.abs(est[i]);
  }
  for (let i = 0; i < M; i++) st.shadowW[i] = gross > 0 ? est[i] / gross : 0;
}

function stepAnchorCov(st, hour) {
  clipReturns(st.rets, st.varSlow, st.clipped);
  const first = st.bars === 1;
  for (let i = 0; i < M; i++) {
    if (!hour.bars[SYMBOLS[i]].filled) {
      stepVolPair(st.varSlow, st.varFast, i, st.clipped[i] * st.clipped[i], first);
    }
    stepCovRow(st.cov[i], st.clipped, i, first);
  }
}

/** Update the secondary baseline state for the current bar. */
export function updateAnchorState(st, hour, lp, symDepthDev) {
  if (st.bars > 0) {
    let mktRet = 0;
    for (let i = 0; i < M; i++) {
      st.rets[i] = lp[i] - st.lpPrev[i];
      mktRet += st.rets[i] / M;
    }
    stepAnchorShadow(st);
    for (let i = 0; i < M; i++) {
      if (hour.bars[SYMBOLS[i]].filled) continue;
      const vLag = Math.max(st.varSlow[i], st.varFast[i]);
      const resid = st.rets[i] - mktRet;
      const z = resid / Math.sqrt(Math.max(vLag, 1e-7));
      const wt = (((NU + 1) / (NU + z * z)) / Math.max(vLag, 1e-6)) * Math.exp(DEPTH_BETA * Math.min(0, symDepthDev[i]));
      st.driftNum[i] = DRIFT_DECAY * st.driftNum[i] + wt * resid;
      st.driftDen[i] = DRIFT_DECAY * st.driftDen[i] + wt;
    }
    stepAnchorWeights(st);
    stepAnchorCov(st, hour);
  }
  for (let i = 0; i < M; i++) st.lpPrev[i] = lp[i];
  st.bars += 1;
}

/** Expected return vector for the secondary baseline sleeve. */
export function anchorAlpha(st) {
  return fillDemeanedRatio(st.driftNum, st.driftDen, st.raw);
}

/** Persistence confidence multiplier for the secondary baseline sleeve. */
export function anchorConfidence(st) {
  if (st.shadowN < 72) return 1;
  const tStat = st.shadowPnl / Math.sqrt(Math.max(st.shadowVar, 1e-12));
  return Math.max(0.25, Math.min(1.6, 0.72 + 0.4 * tStat));
}
