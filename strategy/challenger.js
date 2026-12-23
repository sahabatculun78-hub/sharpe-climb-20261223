// PSD stress-beta covariance, pure pair-hedge alpha, proximal exact L1-QP solver, and adaptive deadband.
import { driftConfidence } from './drift.js';
import { solveL1QPExact } from './optimizer.js';
import { fillBetas, fillShrunkCov, meanSlowSd } from './risk.js';
import { SYMBOLS } from './universe.js';

const M = SYMBOLS.length;
const IDX_JITO = 2;
const IDX_SOL = 5;
const ANC_LAMBDA = 2.0;
const CHAL_GAMMA = 3.5;
const FACTOR_PEN = 2.0;
const DIAG_BETA = 2.3;
const DIAG_BETA_POW = 1.2;
const CORR240_W = 0.8;
const OFF_SCALE = 0.65;
const B_RES_W = 0.85;
const SP_HL = 96;
const SP_TILT = 5.0;
const MKT_DRIFT_GAIN = 0.75;
const MKT_DRIFT_THRESH = 0.5;
const FSTAT_MOD = 0.15;
const FSTAT_CENTER = 0.7;
const CM_BASE = 0.08;
const CM_ADAP = 0.15;
const INIT_CM = 0.018;
const INIT_L2 = 2.8;
const DAILY_L2 = 1.8;
const L2_EXIT_MULT = 0.35;
const BAND_BASE = 0.024;
const BAND_NEG_GUARD = 1.5;

function fillStressScales(drift, outScale) {
  const mktDepMult = Math.exp(-0.5 * Math.min(0, drift.mktDepthDev));
  let meanSc2 = 0;
  for (let i = 0; i < M; i++) {
    const vr = Math.max(1, drift.varFast[i] / Math.max(drift.varSlow[i], 1e-7));
    const gr = Math.max(1, drift.gkFast[i] / Math.max(drift.gkSlow[i], 1e-8));
    const sc = Math.sqrt(Math.max(vr, gr)) * Math.exp(-1.25 * Math.min(0, drift.symDepthDev[i]));
    outScale[i] = sc;
    meanSc2 += (sc * sc) / M;
  }
  return { mktDepMult, mktStress: meanSc2 * mktDepMult * mktDepMult };
}

function buildChallengerCov(drift, st) {
  const base = fillShrunkCov(drift.cov, 1e-7, OFF_SCALE, st.outCov);
  const scale = drift.buf.scale;
  const { mktDepMult, mktStress } = fillStressScales(drift, scale);
  for (let i = 0; i < M; i++) {
    const si = scale[i] * mktDepMult;
    for (let j = 0; j < M; j++) base[i][j] *= si * scale[j];
  }
  for (let i = 0; i < M; i++) {
    for (let j = 0; j < M; j++) {
      if (i === j) continue;
      const c240 = st.cov240[i][j] / Math.sqrt(Math.max(st.cov240[i][i] * st.cov240[j][j], 1e-14));
      base[i][j] = (1 - CORR240_W) * base[i][j] + CORR240_W * OFF_SCALE * c240 * Math.sqrt(Math.max(base[i][i] * base[j][j], 1e-14));
    }
  }
  const bs = fillBetas(drift);
  const msd = meanSlowSd(drift);
  const mv = FACTOR_PEN * msd * msd * mktStress;
  const diagMv = DIAG_BETA * msd * msd * mktStress;
  for (let i = 0; i < M; i++) {
    base[i][i] += diagMv * bs[i] ** DIAG_BETA_POW;
    for (let j = 0; j < M; j++) base[i][j] += mv * bs[i] * bs[j];
  }
  return base;
}

function computeChallengerAlpha(st, drift, conf, baseMu) {
  const pMu = baseMu.slice();
  if (st.spN96 >= 72) {
    const spT = st.spPnl96 / Math.sqrt(Math.max(st.spVar96, 1e-12));
    const spGate = Math.max(0, Math.min(2.2, 0.7 * (spT - 0.4)));
    if (spGate > 0) {
      const pd = (SP_TILT * spGate * -(st.spPrev96 - st.emaSp96)) / SP_HL;
      pMu[IDX_JITO] += 0.5 * pd;
      pMu[IDX_SOL] -= 0.5 * pd;
    }
  }
  const cMu = new Array(M);
  for (let i = 0; i < M; i++) {
    const sdi = Math.sqrt(Math.max(drift.varSlow[i], 1e-7));
    cMu[i] = pMu[i] + 0.04 * sdi * conf ** 0.8 * Math.tanh(pMu[i] / Math.max(1e-7, 0.048 * sdi));
  }
  const bs0 = fillBetas(drift);
  let bb = 0, bm = 0;
  for (let i = 0; i < M; i++) { bb += bs0[i] * bs0[i]; bm += bs0[i] * cMu[i]; }
  for (let i = 0; i < M; i++) cMu[i] -= bs0[i] * (bm / Math.max(bb, 1e-9));
  if (st.mktShN >= 72 && st.mktDen > 0) {
    const mktT = st.mktShPnl / Math.sqrt(Math.max(st.mktShVar, 1e-12));
    const mGate = Math.max(0, Math.min(1.5, 0.7 * (mktT - MKT_DRIFT_THRESH)));
    if (mGate > 0) {
      const mSd = Math.sqrt(Math.max(st.mktVar, 1e-7));
      const mMu = 0.05 * mSd * Math.tanh(st.mktNum / st.mktDen / Math.max(1e-7, 0.05 * mSd));
      const bs = fillBetas(drift);
      for (let i = 0; i < M; i++) cMu[i] += MKT_DRIFT_GAIN * mGate * bs[i] * mMu;
    }
  }
  return cMu;
}

function computeBaseMuAndFStat(st, drift) {
  const hMu = new Array(M);
  const bMu = new Array(M);
  let hm = 0;
  let bm = 0;
  for (let i = 0; i < M; i++) {
    hMu[i] = drift.driftDen[i] > 0 ? drift.driftNum[i] / drift.driftDen[i] : 0;
    hm += hMu[i] / M;
    bMu[i] = st.bDen[i] > 0 ? st.bNum[i] / st.bDen[i] : 0;
    bm += bMu[i] / M;
  }
  const baseMu = new Array(M);
  let fStat = 0;
  for (let i = 0; i < M; i++) {
    baseMu[i] = (1 - B_RES_W) * (hMu[i] - hm) + B_RES_W * (bMu[i] - bm);
    fStat += (baseMu[i] * baseMu[i] * drift.driftDen[i]) / M;
  }
  return { baseMu, fStat };
}

function resolveDampingParams(st, drift, tUse, zClean) {
  let cmP = CM_BASE * (drift.shadowN >= 72 ? Math.max(0.45, Math.min(2.4, 1 - CM_ADAP * tUse)) : 1);
  const scaleL2 = 1 / (1 + ANC_LAMBDA);
  let l2En = DAILY_L2 * scaleL2;
  let l2Ex = l2En * L2_EXIT_MULT;
  let lateEntered = false;
  if (!st.qpReady) {
    return { cmP: INIT_CM, l2En: INIT_L2 * scaleL2, l2Ex: INIT_L2 * scaleL2, lateEntered };
  }
  let cg = 0;
  for (let i = 0; i < M; i++) cg += Math.abs(st.chalVec[i]);
  if (st.stageOpens < 1 && cg < 0.35 && zClean > 0.65) {
    st.stageOpens += 1;
    cmP = 0.022;
    l2En = 0.4;
    lateEntered = true;
  } else {
    l2En = Math.max(0.25, Math.min(3.5, l2En * Math.max(0.5, Math.min(2.2, 1 - 0.35 * tUse))));
  }
  return { cmP, l2En, l2Ex, lateEntered };
}

/** Run the joint anchor-regularized exact L1-QP challenger step. */
export function stepChallengerQP(st, drift, headVec, costs) {
  const fastT = drift.shadowN >= 72 ? drift.shadowPnl / Math.sqrt(Math.max(drift.shadowVar, 1e-12)) : 0;
  const bExpT = st.bShN >= 72 ? st.bShPnl / Math.sqrt(Math.max(st.bShVar, 1e-12)) : 0;
  const tUse = 0.35 * fastT + 0.65 * bExpT;

  const { baseMu, fStat } = computeBaseMuAndFStat(st, drift);
  const zClean = tUse + 0.15 * (Math.min(4, fStat) - 1.2);
  const fMult = Math.max(0.55, Math.min(1.7, 1 + FSTAT_MOD * (Math.min(4, fStat) - FSTAT_CENTER)));
  const conf = Math.max(0.25, Math.min(2.8, driftConfidence(drift) * fMult));

  const cMu = computeChallengerAlpha(st, drift, conf, baseMu);
  const cCov = buildChallengerCov(drift, st);
  const gammaC = CHAL_GAMMA / conf;
  const effGamma = gammaC * (1 + ANC_LAMBDA);
  const effMu = new Array(M);
  for (let i = 0; i < M; i++) {
    let cw = 0;
    for (let j = 0; j < M; j++) cw += cCov[i][j] * headVec[j];
    effMu[i] = cMu[i] + ANC_LAMBDA * gammaC * cw;
  }
  const { cmP, l2En, l2Ex, lateEntered } = resolveDampingParams(st, drift, tUse, zClean);
  st.chalVec = solveL1QPExact(effMu, cCov, costs, st.chalVec, effGamma, cmP, 1.0, l2En, l2Ex);
  st.qpReady = true;
  return { tUse, lateEntered };
}

/** Apply conviction-adaptive, cost-scaled soft deadband to blended target weights. */
export function applyAdaptiveBand(st, drift, target, costs, tUse, lateEntered) {
  if (!st.hasEntered) return;
  const hasShadow = drift.shadowN >= 72;
  const tMult = hasShadow ? Math.max(0.4, Math.min(2.4, 1 - 0.55 * tUse)) : 1;
  const sf = Math.max(0, Math.min(1, 0.8 - 0.5 * tUse));
  for (let i = 0; i < M; i++) {
    const prev = st.curBook[i];
    const diff = target[i] - prev;
    const vr = Math.max(1, drift.varFast[i] / Math.max(drift.varSlow[i], 1e-7));
    const gr = Math.max(1, drift.gkFast[i] / Math.max(drift.gkSlow[i], 1e-8));
    let band = BAND_BASE * (costs[i] / 0.0075) * tMult;
    if (hasShadow && tUse < -0.15 && Math.abs(target[i]) > Math.abs(prev)) band *= BAND_NEG_GUARD;
    if (Math.abs(target[i]) < Math.abs(prev) && Math.max(vr, gr) > 2) band *= 0.35;
    if (lateEntered) band *= 0.25;
    if (Math.abs(diff) <= band) target[i] = prev;
    else target[i] = target[i] - sf * Math.sign(diff) * band;
  }
}
