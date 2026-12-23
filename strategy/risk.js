// Causal covariance shrinkage, factor exposure, and stress-adjusted risk matrix helpers.
import { SYMBOLS } from './universe.js';

const M = SYMBOLS.length;
const COV_SHRINK = 0.25;
const DIAG_SHRINK = 0.35;
const FACTOR_PEN = 2.0;
const BETA_PRIOR = 24 * 5e-5;
const SYM_DEPTH_BETA = 2.5;
const MKT_DEPTH_BETA = 0.5;

const ALPHA_COV = 1 - Math.exp(-Math.LN2 / 48);
const ALPHA_VS = 1 - Math.exp(-Math.LN2 / 48);
const ALPHA_VF_UP = 1 - Math.exp(-Math.LN2 / 4);
const ALPHA_VF_DN = 1 - Math.exp(-Math.LN2 / 16);
const CLIP_SIGMA = 3.0;

/** Allocate a zero-initialized 2D array. */
export function makeMat(rows, cols) {
  return Array.from({ length: rows }, () => new Array(cols).fill(0));
}

/** Winsorize returns by slow volatility and return equal-weighted clipped mean. */
export function clipReturns(rets, varSlow, out) {
  let mean = 0;
  for (let i = 0; i < M; i++) {
    const sd = Math.sqrt(Math.max(varSlow[i], 1e-7));
    out[i] = Math.max(-CLIP_SIGMA * sd, Math.min(CLIP_SIGMA * sd, rets[i]));
    mean += out[i] / M;
  }
  return mean;
}

/** Update slow and asymmetric-fast return variance trackers for one symbol. */
export function stepVolPair(varSlow, varFast, i, r2, first) {
  if (first) {
    varSlow[i] = Math.max(r2, 1e-6);
    varFast[i] = Math.max(r2, 1e-6);
    return;
  }
  varSlow[i] = (1 - ALPHA_VS) * varSlow[i] + ALPHA_VS * r2;
  const af = r2 > varFast[i] ? ALPHA_VF_UP : ALPHA_VF_DN;
  varFast[i] = (1 - af) * varFast[i] + af * r2;
}

/** Update one row of the exponentially weighted covariance matrix. */
export function stepCovRow(covRow, clipped, i, first) {
  const ci = clipped[i];
  for (let j = 0; j < M; j++) {
    const prod = ci * clipped[j];
    const init = i === j ? Math.max(prod, 1e-6) : 0;
    covRow[j] = first ? init : (1 - ALPHA_COV) * covRow[j] + ALPHA_COV * prod;
  }
}

/** Demean drift ratios into a reusable output buffer. */
export function fillDemeanedRatio(num, den, out) {
  let mean = 0;
  for (let i = 0; i < M; i++) {
    out[i] = den[i] > 0 ? num[i] / den[i] : 0;
    mean += out[i];
  }
  mean /= M;
  for (let i = 0; i < M; i++) out[i] -= mean;
  return out;
}

/** Cross-sectional mean slow volatility. */
export function meanSlowSd(st) {
  let sum = 0;
  for (let i = 0; i < M; i++) sum += Math.sqrt(Math.max(st.varSlow[i], 1e-7));
  return sum / M;
}

/** Causal normalized factor loadings into reusable scratch buffer. */
export function fillBetas(st) {
  const betas = st.buf.betas;
  if (st.bars < 12) {
    for (let i = 0; i < M; i++) betas[i] = 1;
    return betas;
  }
  let mean = 0;
  const den = Math.max(st.betaDen + BETA_PRIOR, 1e-8);
  for (let i = 0; i < M; i++) {
    betas[i] = Math.max(0.35, Math.min(1.85, (st.betaNum[i] + BETA_PRIOR) / den));
    mean += betas[i] / M;
  }
  for (let i = 0; i < M; i++) betas[i] /= mean;
  return betas;
}

function meanOffDiagCorr(cov) {
  let sum = 0;
  let cnt = 0;
  for (let i = 0; i < M; i++) {
    for (let j = i + 1; j < M; j++) {
      const denom = Math.sqrt(Math.max(cov[i][i] * cov[j][j], 1e-14));
      sum += cov[i][j] / denom;
      cnt += 1;
    }
  }
  return cnt > 0 ? Math.max(0, Math.min(0.9, sum / cnt)) : 0;
}

/** Populate constant-correlation shrunk covariance matrix into scratch buffer. */
export function fillShrunkCov(cov, ridge, offDiagScale, out) {
  const avgCorr = meanOffDiagCorr(cov);
  for (let i = 0; i < M; i++) {
    const row = out[i];
    for (let j = 0; j < M; j++) {
      if (i === j) {
        row[j] = cov[i][i] + ridge;
      } else {
        const target = avgCorr * Math.sqrt(Math.max(cov[i][i] * cov[j][j], 1e-14));
        row[j] = ((1 - COV_SHRINK) * cov[i][j] + COV_SHRINK * target) * offDiagScale;
      }
    }
  }
  return out;
}

function applyStressScale(base, scale, mktDepMult) {
  for (let i = 0; i < M; i++) {
    const row = base[i];
    const si = scale[i] * mktDepMult;
    for (let j = 0; j < M; j++) row[j] *= si * scale[j];
  }
}

/** Regularized stress-adjusted covariance matrix for primary portfolio optimization. */
export function stressCovariance(st) {
  const base = fillShrunkCov(st.cov, 1e-7, 1 - DIAG_SHRINK, st.buf.outCov);
  const mktDepMult = Math.exp(-MKT_DEPTH_BETA * Math.min(0, st.mktDepthDev));
  const scale = st.buf.scale;
  for (let i = 0; i < M; i++) {
    const vr = Math.max(1, st.varFast[i] / Math.max(st.varSlow[i], 1e-7));
    const gr = Math.max(1, st.gkFast[i] / Math.max(st.gkSlow[i], 1e-8));
    const fDep = Math.exp(-0.5 * SYM_DEPTH_BETA * Math.min(0, st.symDepthDev[i]));
    scale[i] = Math.sqrt(Math.max(vr, gr)) * fDep;
  }
  applyStressScale(base, scale, mktDepMult);
  const bs = fillBetas(st);
  const msd = meanSlowSd(st);
  const mv = FACTOR_PEN * msd * msd;
  for (let i = 0; i < M; i++) {
    const row = base[i];
    const mbi = mv * bs[i];
    for (let j = 0; j < M; j++) row[j] += mbi * bs[j];
  }
  return base;
}

/** Stress-adjusted covariance matrix for secondary sleeve optimization. */
export function baseStressCovariance(st, symDepthDev, mktDepthDev) {
  const base = fillShrunkCov(st.cov, 1e-7, 1, st.outCov);
  const mktDepMult = Math.exp(-MKT_DEPTH_BETA * Math.min(0, mktDepthDev));
  const scale = st.scale;
  for (let i = 0; i < M; i++) {
    const fVol = Math.sqrt(Math.max(1, st.varFast[i] / Math.max(st.varSlow[i], 1e-7)));
    const fDep = Math.exp(-0.5 * SYM_DEPTH_BETA * Math.min(0, symDepthDev[i]));
    scale[i] = fVol * fDep;
  }
  applyStressScale(base, scale, mktDepMult);
  return base;
}
