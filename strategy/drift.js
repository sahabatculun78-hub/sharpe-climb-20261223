// Primary causal return, volatility, covariance, and persistence state estimators.
import { solveLinear } from './optimizer.js';
import { clipReturns, fillBetas, fillDemeanedRatio, fillShrunkCov, makeMat, meanSlowSd, stepCovRow, stepVolPair } from './risk.js';
import { SYMBOLS } from './universe.js';

const M = SYMBOLS.length;
const IDX_JITO = 2;
const IDX_SOL = 5;
const DRIFT_DECAY = Math.exp(-Math.LN2 / 144);
const ALPHA_VS = 1 - Math.exp(-Math.LN2 / 48);
const ALPHA_VF_UP = 1 - Math.exp(-Math.LN2 / 4);
const ALPHA_VF_DN = 1 - Math.exp(-Math.LN2 / 16);
const ALPHA_DEP = 1 - Math.exp(-Math.LN2 / 120);
const BETA_DECAY = Math.exp(-Math.LN2 / 336);
const SP_HL = 24;
const ALPHA_SP = 1 - Math.exp(-Math.LN2 / SP_HL);
const SP_DECAY = 0.994;
const SP_TILT = 1.2;
const GK_OC_COEF = 2 * Math.LN2 - 1;
const ROBUST_NU = 1.35;
const DRIFT_DEPTH_BETA = 1.5;
const BETA_MIX = 0.55;
const SHADOW_DECAY = 0.992;
const SHADOW_CLIP = 3.0;
const NU_COEF = 0.04;
const S0_COEF = 0.048;
const NU_CONF_POW = 0.8;
const CONF_MAX = 2.4;

/** Create causal state for return, covariance, stress, and persistence estimation. */
export function createDriftState() {
  const cov = makeMat(M, M);
  for (let i = 0; i < M; i++) cov[i][i] = 1e-4;
  return {
    bars: 0,
    cPrev: new Array(M).fill(1),
    varSlow: new Array(M).fill(1e-4),
    varFast: new Array(M).fill(1e-4),
    gkSlow: new Array(M).fill(1e-4),
    gkFast: new Array(M).fill(1e-4),
    cov,
    avgLogDepth: new Array(M).fill(0),
    symDepthDev: new Array(M).fill(0),
    mktDepthDev: 0,
    betaNum: new Array(M).fill(0),
    betaDen: 0,
    driftNum: new Array(M).fill(0),
    driftDen: new Array(M).fill(0),
    shadowW: new Array(M).fill(0),
    shadowSd: 0.005,
    shadowPnl: 0,
    shadowVar: 1e-8,
    shadowN: 0,
    emaSp: 0,
    spPrev: 0,
    spSigPrev: 0,
    spPnl: 0,
    spVar: 1e-8,
    spN: 0,
    buf: {
      rets: new Array(M).fill(0),
      gk: new Array(M).fill(0),
      betas: new Array(M).fill(1),
      clipped: new Array(M).fill(0),
      raw: new Array(M).fill(0),
      alpha: new Array(M).fill(0),
      scale: new Array(M).fill(1),
      sw: new Array(M).fill(0),
      shMat: makeMat(M, M),
      outCov: makeMat(M, M),
      aug: makeMat(M, M + 1),
    },
  };
}

function barRangeVar(bar) {
  const hi = Math.max(bar.h, bar.l);
  const lo = Math.max(1e-12, Math.min(bar.h, bar.l));
  const hl = Math.log(hi / lo);
  const oc = Math.log(bar.c / Math.max(1e-12, bar.o));
  return Math.max(0, 0.5 * hl * hl - GK_OC_COEF * oc * oc);
}

function updateDepth(st, hour) {
  let mktDev = 0;
  for (let i = 0; i < M; i++) {
    const bar = hour.bars[SYMBOLS[i]];
    const ld = Math.log(bar.c_depth[0] > 0 ? bar.c_depth[0] : 1);
    st.avgLogDepth[i] = st.bars === 0 ? ld : (1 - ALPHA_DEP) * st.avgLogDepth[i] + ALPHA_DEP * ld;
    st.symDepthDev[i] = ld - st.avgLogDepth[i];
    mktDev += st.symDepthDev[i] / M;
  }
  st.mktDepthDev = mktDev;
}

function updateShadow(st, rets, spNow) {
  if (st.bars >= 48) {
    let sr = 0;
    for (let i = 0; i < M; i++) sr += st.shadowW[i] * rets[i];
    sr = Math.max(-SHADOW_CLIP, Math.min(SHADOW_CLIP, sr / Math.max(st.shadowSd, 1e-4)));
    st.shadowPnl = SHADOW_DECAY * st.shadowPnl + sr;
    st.shadowVar = SHADOW_DECAY * st.shadowVar + sr * sr;
    st.shadowN += 1;
    const sRet = Math.max(-0.03, Math.min(0.03, st.spSigPrev * (spNow - st.spPrev)));
    st.spPnl = SP_DECAY * st.spPnl + sRet;
    st.spVar = SP_DECAY * st.spVar + sRet * sRet;
    st.spN += 1;
  }
  st.spSigPrev = Math.max(-1, Math.min(1, -(spNow - st.emaSp) / 0.01));
}

function refreshShadowWeights(st) {
  if (st.bars < 47) return;
  const mu = fillDemeanedRatio(st.driftNum, st.driftDen, st.buf.raw);
  const cMat = fillShrunkCov(st.cov, 1e-6, 1, st.buf.shMat);
  const sw = solveLinear(cMat, mu, st.buf.aug, st.buf.sw);
  let gross = 0;
  for (let i = 0; i < M; i++) gross += Math.abs(sw[i]);
  if (gross > 0) {
    for (let i = 0; i < M; i++) sw[i] /= gross;
  }
  let vp = 0;
  for (let i = 0; i < M; i++) {
    for (let j = 0; j < M; j++) vp += sw[i] * cMat[i][j] * sw[j];
  }
  st.shadowSd = Math.sqrt(Math.max(vp, 1e-8));
  for (let i = 0; i < M; i++) st.shadowW[i] = sw[i];
}

function updateDriftAccum(st, rets, mktRet, hour) {
  const betas = fillBetas(st);
  for (let i = 0; i < M; i++) {
    if (hour.bars[SYMBOLS[i]].filled) continue;
    const vr = Math.max(1, st.varFast[i] / Math.max(st.varSlow[i], 1e-7));
    const vLag = st.varSlow[i] * vr;
    const sd = Math.sqrt(Math.max(vLag, 1e-7));
    const resid = rets[i] - (1 - BETA_MIX + BETA_MIX * betas[i]) * mktRet;
    const z = resid / sd;
    const depW = Math.exp(DRIFT_DEPTH_BETA * Math.min(0, st.symDepthDev[i]));
    const wt = (((ROBUST_NU + 1) / (ROBUST_NU + z * z)) / Math.max(vLag, 1e-6)) * depW;
    st.driftNum[i] = DRIFT_DECAY * st.driftNum[i] + wt * resid;
    st.driftDen[i] = DRIFT_DECAY * st.driftDen[i] + wt;
  }
}

function updateSymbolVol(st, i, r2, gki, first) {
  stepVolPair(st.varSlow, st.varFast, i, r2, first);
  if (first) {
    st.gkSlow[i] = Math.max(gki, 1e-7);
    st.gkFast[i] = Math.max(gki, 1e-7);
    return;
  }
  const gkc = Math.min(gki, 16 * st.gkSlow[i]);
  st.gkSlow[i] = (1 - ALPHA_VS) * st.gkSlow[i] + ALPHA_VS * Math.min(gki, 9 * st.gkSlow[i]);
  const ag = gkc > st.gkFast[i] ? ALPHA_VF_UP : ALPHA_VF_DN;
  st.gkFast[i] = (1 - ag) * st.gkFast[i] + ag * gkc;
}

function updateCovAndVol(st, rets, gk, hour) {
  const clipped = st.buf.clipped;
  const clipMkt = clipReturns(rets, st.varSlow, clipped);
  st.betaDen = BETA_DECAY * st.betaDen + clipMkt * clipMkt;
  const first = st.bars === 1;
  for (let i = 0; i < M; i++) {
    st.betaNum[i] = BETA_DECAY * st.betaNum[i] + clipped[i] * clipMkt;
    if (!hour.bars[SYMBOLS[i]].filled) {
      updateSymbolVol(st, i, clipped[i] * clipped[i], gk[i], first);
    }
    stepCovRow(st.cov[i], clipped, i, first);
  }
}

/** Update all primary causal state trackers for the current bar. */
export function updateDriftState(st, hour, cNow, lp) {
  updateDepth(st, hour);
  const spNow = lp[IDX_JITO] - lp[IDX_SOL];
  st.emaSp = st.bars === 0 ? spNow : (1 - ALPHA_SP) * st.emaSp + ALPHA_SP * spNow;
  if (st.bars > 0) {
    const rets = st.buf.rets;
    const gk = st.buf.gk;
    let mktRet = 0;
    for (let i = 0; i < M; i++) {
      rets[i] = cNow[i] / st.cPrev[i] - 1;
      mktRet += rets[i] / M;
      gk[i] = barRangeVar(hour.bars[SYMBOLS[i]]);
    }
    updateShadow(st, rets, spNow);
    updateDriftAccum(st, rets, mktRet, hour);
    updateCovAndVol(st, rets, gk, hour);
    refreshShadowWeights(st);
  }
  for (let i = 0; i < M; i++) st.cPrev[i] = cNow[i];
  st.spPrev = spNow;
  st.bars += 1;
}

/** Causal confidence multiplier from normalized shadow persistence. */
export function driftConfidence(st) {
  if (st.shadowN < 72) return 1;
  const tStat = st.shadowPnl / Math.sqrt(Math.max(st.shadowVar, 1e-12));
  return Math.max(0.25, Math.min(CONF_MAX, 0.72 + 0.4 * tStat));
}

/** Cross-sectionally demeaned expected return vector for optimization. */
export function driftAlpha(st, conf) {
  const mu = fillDemeanedRatio(st.driftNum, st.driftDen, st.buf.raw);
  if (st.spN >= 72) {
    const spT = st.spPnl / Math.sqrt(Math.max(st.spVar, 1e-12));
    const spGate = Math.max(0, Math.min(1.8, 0.6 * (spT - 0.5)));
    if (spGate > 0) mu[IDX_JITO] += (SP_TILT * spGate * -(st.spPrev - st.emaSp)) / SP_HL;
  }
  const mktSd = meanSlowSd(st);
  const denom = Math.max(1e-7, S0_COEF * mktSd);
  const nu = NU_COEF * mktSd * conf ** NU_CONF_POW;
  const out = st.buf.alpha;
  let mean = 0;
  for (let i = 0; i < M; i++) {
    out[i] = mu[i] + nu * Math.tanh(mu[i] / denom);
    mean += out[i] / M;
  }
  for (let i = 0; i < M; i++) out[i] -= mean;
  return out;
}
