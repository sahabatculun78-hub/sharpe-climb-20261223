// Causal beta-residual drift with residual vol, structural correlation, long-HL pair tracker, and shadows.
import { fillBetas, makeMat, stepVolPair } from './risk.js';
import { SYMBOLS } from './universe.js';

const M = SYMBOLS.length;
const IDX_JITO = 2;
const IDX_SOL = 5;
const DRIFT_DECAY = Math.exp(-Math.LN2 / 144);
const ALPHA_CORR = 1 - Math.exp(-Math.LN2 / 240);
const BETA_ALPHA = 1 - Math.exp(-Math.LN2 / 168);
const BETA_PRIOR = 48 * BETA_ALPHA;
const SHADOW_DECAY = 0.9985;
const MKT_SH_DECAY = 0.996;
const SP_HL = 96;
const ALPHA_SP96 = 1 - Math.exp(-Math.LN2 / SP_HL);
const SP_DECAY = 0.996;

/** Create causal state for the challenger estimators and execution buffer. */
export function createChallengerState() {
  const cov240 = makeMat(M, M);
  for (let i = 0; i < M; i++) cov240[i][i] = 1e-4;
  return {
    prevC: new Array(M).fill(1),
    prevLp: new Array(M).fill(0),
    bNum: new Array(M).fill(0),
    bDen: new Array(M).fill(0),
    vResSlow: new Array(M).fill(1e-4),
    vResFast: new Array(M).fill(1e-4),
    cov240,
    mktVar: 1e-4,
    covMkt: new Array(M).fill(1e-4),
    betaHat: new Array(M).fill(1),
    bShW: new Array(M).fill(0),
    bShPnl: 0,
    bShVar: 1e-8,
    bShWt: 0,
    bShN: 0,
    mktNum: 0,
    mktDen: 0,
    mktShW: 0,
    mktShPnl: 0,
    mktShVar: 1e-8,
    mktShWt: 0,
    mktShN: 0,
    emaSp96: 0,
    spPrev96: 0,
    spSigPrev96: 0,
    spPnl96: 0,
    spVar96: 1e-8,
    spN96: 0,
    chalVec: new Array(M).fill(0),
    curBook: new Array(M).fill(0),
    qpReady: false,
    hasEntered: false,
    stageOpens: 0,
    preVarSlow: new Array(M).fill(1e-4),
    preBetas: new Array(M).fill(1),
    outCov: makeMat(M, M),
  };
}

/** Snapshot pre-bar risk estimates from shared drift state before advancing it. */
export function snapshotPreDrift(st, drift) {
  const bs = fillBetas(drift);
  for (let i = 0; i < M; i++) {
    st.preVarSlow[i] = drift.varSlow[i];
    st.preBetas[i] = bs[i];
  }
}

function updateShadows(st, barsBefore, lRets, facRet) {
  if (barsBefore < 48) return;
  let bsr = 0;
  for (let i = 0; i < M; i++) bsr += st.bShW[i] * lRets[i];
  if (st.bShWt > 10) {
    const bs = Math.sqrt(Math.max(st.bShVar / st.bShWt, 1e-8));
    bsr = Math.max(-3 * bs, Math.min(3 * bs, bsr));
  }
  st.bShPnl = SHADOW_DECAY * st.bShPnl + bsr;
  st.bShVar = SHADOW_DECAY * st.bShVar + bsr * bsr;
  st.bShWt = SHADOW_DECAY * st.bShWt + 1;
  st.bShN += 1;

  let msr = st.mktShW * facRet;
  if (st.mktShWt > 10) {
    const ms = Math.sqrt(Math.max(st.mktShVar / st.mktShWt, 1e-8));
    msr = Math.max(-3 * ms, Math.min(3 * ms, msr));
  }
  st.mktShPnl = MKT_SH_DECAY * st.mktShPnl + msr;
  st.mktShVar = MKT_SH_DECAY * st.mktShVar + msr * msr;
  st.mktShWt = MKT_SH_DECAY * st.mktShWt + 1;
  st.mktShN += 1;
}

function updateSpreadTracker(st, barsBefore, lp) {
  const spNow = lp[IDX_JITO] - lp[IDX_SOL];
  st.emaSp96 = barsBefore === 0 ? spNow : (1 - ALPHA_SP96) * st.emaSp96 + ALPHA_SP96 * spNow;
  if (barsBefore >= 48) {
    const sRet = Math.max(-0.03, Math.min(0.03, st.spSigPrev96 * (spNow - st.spPrev96)));
    st.spPnl96 = SP_DECAY * st.spPnl96 + sRet;
    st.spVar96 = SP_DECAY * st.spVar96 + sRet * sRet;
    st.spN96 += 1;
  }
  st.spSigPrev96 = Math.max(-1, Math.min(1, -(spNow - st.emaSp96) / 0.01));
  st.spPrev96 = spNow;
}

function updateResidualAndCov(st, drift, hour, barsBefore, rets, facRet, isSyncJump) {
  const first = barsBefore === 1;
  let anyFilled = false;
  for (let i = 0; i < M; i++) {
    const filled = hour.bars[SYMBOLS[i]].filled;
    if (filled) anyFilled = true;
    if (!filled) {
      const bRes = rets[i] - st.preBetas[i] * facRet;
      const vrLag = Math.max(st.vResSlow[i], st.vResFast[i]);
      const z = bRes / Math.sqrt(Math.max(vrLag, 1e-7));
      const depW = Math.exp(1.5 * Math.min(0, drift.symDepthDev[i]));
      const wt = ((2.35 / (1.35 + z * z)) / Math.max(vrLag, 1e-6)) * depW;
      st.bNum[i] = DRIFT_DECAY * st.bNum[i] + wt * bRes;
      st.bDen[i] = DRIFT_DECAY * st.bDen[i] + wt;
      const bSd = Math.sqrt(Math.max(st.vResSlow[i], 1e-7));
      const rc = Math.max(-3.5 * bSd, Math.min(3.5 * bSd, bRes));
      stepVolPair(st.vResSlow, st.vResFast, i, rc * rc, first);
    }
  }
  if (!anyFilled && !isSyncJump) {
    const cl = new Array(M);
    for (let i = 0; i < M; i++) {
      const sd = Math.sqrt(Math.max(st.preVarSlow[i], 1e-7));
      cl[i] = Math.max(-3 * sd, Math.min(3 * sd, rets[i]));
    }
    for (let i = 0; i < M; i++) {
      const row = st.cov240[i];
      for (let j = 0; j < M; j++) {
        const prod = cl[i] * cl[j];
        row[j] = first ? (i === j ? Math.max(prod, 1e-6) : 0) : (1 - ALPHA_CORR) * row[j] + ALPHA_CORR * prod;
      }
    }
  }
}

function updateBetasAndShadowW(st, drift, barsBefore, lRets, lMkt) {
  const mC = Math.max(-0.05, Math.min(0.05, lMkt));
  st.mktVar = (1 - BETA_ALPHA) * st.mktVar + BETA_ALPHA * mC * mC;
  let bSum = 0;
  for (let i = 0; i < M; i++) {
    const rC = Math.max(-0.08, Math.min(0.08, lRets[i]));
    st.covMkt[i] = (1 - BETA_ALPHA) * st.covMkt[i] + BETA_ALPHA * rC * mC;
    st.betaHat[i] = Math.max(0.35, Math.min(1.85, (st.covMkt[i] + BETA_PRIOR * st.mktVar) / (st.mktVar * (1 + BETA_PRIOR) + 1e-8)));
    bSum += st.betaHat[i];
  }
  for (let i = 0; i < M; i++) st.betaHat[i] /= bSum / M;
  if (barsBefore < 47) return;
  let wb = 0;
  let bb = 0;
  for (let i = 0; i < M; i++) {
    wb += drift.shadowW[i] * st.betaHat[i];
    bb += st.betaHat[i] * st.betaHat[i];
  }
  const proj = new Array(M);
  let mean = 0;
  for (let i = 0; i < M; i++) {
    proj[i] = drift.shadowW[i] - (wb / bb) * st.betaHat[i];
    mean += proj[i];
  }
  mean /= M;
  let gross = 0;
  for (let i = 0; i < M; i++) {
    proj[i] -= mean;
    gross += Math.abs(proj[i]);
  }
  for (let i = 0; i < M; i++) st.bShW[i] = gross > 0 ? proj[i] / gross : 0;
}

function detectSyncJump(st, rets, facRet) {
  let jumpCnt = 0;
  for (let i = 0; i < M; i++) {
    if (Math.abs(rets[i]) > 2.4 * Math.sqrt(Math.max(st.preVarSlow[i], 1e-7))) jumpCnt += 1;
  }
  const mktZ = Math.abs(facRet) / Math.sqrt(Math.max(st.mktVar, 1e-7));
  const isSyncJump = jumpCnt >= 4 || mktZ > 2.8;
  const syncJumpW = isSyncJump ? 1 / (1 + 0.5 * mktZ * mktZ) : 1;
  return { isSyncJump, syncJumpW };
}

/** Update challenger causal estimators after shared drift state has advanced. */
export function updateChallengerState(st, drift, hour, cNow, lp, barsBefore) {
  updateSpreadTracker(st, barsBefore, lp);
  if (barsBefore > 0) {
    const rets = new Array(M);
    const lRets = new Array(M);
    let ewMkt = 0;
    let lMkt = 0;
    for (let i = 0; i < M; i++) {
      rets[i] = cNow[i] / st.prevC[i] - 1;
      ewMkt += rets[i] / M;
      lRets[i] = lp[i] - st.prevLp[i];
      lMkt += lRets[i] / M;
    }
    let ws = 0;
    let rs = 0;
    for (let i = 0; i < M; i++) {
      const sd = Math.sqrt(Math.max(st.preVarSlow[i], 1e-6));
      const rUse = Math.max(-2.2 * sd, Math.min(2.2 * sd, rets[i]));
      ws += 1 / sd;
      rs += rUse / sd;
    }
    const facRet = ws > 0 ? rs / ws : ewMkt;
    const { isSyncJump, syncJumpW } = detectSyncJump(st, rets, facRet);
    updateShadows(st, barsBefore, lRets, facRet);
    const mSd = Math.sqrt(Math.max(st.mktVar, 1e-7));
    const mz = facRet / mSd;
    const mwt = ((2.35 / (1.35 + mz * mz)) / Math.max(st.mktVar, 1e-6)) * syncJumpW;
    st.mktNum = DRIFT_DECAY * st.mktNum + mwt * facRet;
    st.mktDen = DRIFT_DECAY * st.mktDen + mwt;
    st.mktShW = st.mktDen > 0 ? Math.max(-1, Math.min(1, st.mktNum / st.mktDen / Math.max(0.05 * mSd, 1e-6))) : 0;
    updateResidualAndCov(st, drift, hour, barsBefore, rets, facRet, isSyncJump);
    updateBetasAndShadowW(st, drift, barsBefore, lRets, lMkt);
  }
  for (let i = 0; i < M; i++) {
    st.prevC[i] = cNow[i];
    st.prevLp[i] = lp[i];
  }
}
