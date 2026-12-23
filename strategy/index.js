import { createEstimator } from './posterior.js';
import { createExecution } from './execution.js';
// Daily reference portfolio plus event-driven repricing from closed bars.
import { anchorAlpha, anchorConfidence, createAnchorState, updateAnchorState } from './anchor.js';
import { applyAdaptiveBand, stepChallengerQP } from './challenger.js';
import { createChallengerState, snapshotPreDrift, updateChallengerState } from './challenger-state.js';
import { createDriftState, driftAlpha, driftConfidence, updateDriftState } from './drift.js';
import { createJointBook } from './joint-book.js';
import { solveL1QP } from './optimizer.js';
import { baseStressCovariance, stressCovariance } from './risk.js';
import { FEE_BPS, REFERENCE_TRADE_USDC, SLIPPAGE_BPS, SYMBOLS } from './universe.js';

const M = SYMBOLS.length;
const GRID = 1000000;
const HOUR_MS = 3600000;
const MOM_REB_MS = 168 * HOUR_MS;
const QP_MS = 24 * HOUR_MS;
const ANCHOR_W = 0.65;
const ANCHOR_MOM = 0.2;
const PRIM_MOM = 0.06;
const MOM_DAMP = 0.55;
const QP_CAP = 1.0;
const ANCHOR_GAMMA = 12.2;
const PRIM_GAMMA = 11.6;
const COST_MULT = 0.11;
const INIT_COST_MULT = 0.018;
const INIT_L2 = 2.4;
const DAILY_L2 = 1.8;
const L2_EXIT_MULT = 0.35;
const MIN_WARMUP = 168;
const OUTER_HEAD_W = 0.3;
const RAW_HEAD_W = 0.5;

function estimateCost(symbol, bar) {
  const fee = FEE_BPS[symbol] ?? 4;
  let impact = 0;
  for (const depth of bar.c_depth) {
    if (depth > 0) impact += REFERENCE_TRADE_USDC / depth;
  }
  return (fee + SLIPPAGE_BPS) / 10000 + impact;
}

function normaliseBook(srcA, wA, srcB, wB, out) {
  let gross = 0;
  for (let i = 0; i < M; i++) {
    out[i] = wA * srcA[i] + wB * srcB[i];
    gross += Math.abs(out[i]);
  }
  const scale = gross > 1 ? 1 / gross : 1;
  for (let i = 0; i < M; i++) out[i] = Math.trunc(out[i] * scale * GRID) / GRID;
}

function quantiseWeights(vec) {
  let gross = 0;
  for (let i = 0; i < M; i++) gross += Math.abs(vec[i]);
  const scale = gross > 1 ? 1 / gross : 1;
  const out = {};
  for (let i = 0; i < M; i++) {
    const q = Math.trunc(vec[i] * scale * GRID);
    if (q !== 0) out[SYMBOLS[i]] = q / GRID;
  }
  return out;
}

function demeanedLogRet(closes, win) {
  const rets = new Array(M).fill(null);
  let sum = 0;
  let cnt = 0;
  for (let i = 0; i < M; i++) {
    const arr = closes[i];
    if (arr.length > win) {
      rets[i] = Math.log(arr[arr.length - 1] / arr[arr.length - 1 - win]);
      sum += rets[i];
      cnt += 1;
    }
  }
  if (cnt < 2) return null;
  const mean = sum / cnt;
  for (let i = 0; i < M; i++) {
    if (rets[i] !== null) rets[i] -= mean;
  }
  return rets;
}

function computeMomentumBook(closes) {
  const sc = new Array(M).fill(0);
  const d168 = demeanedLogRet(closes, 168);
  const d336 = demeanedLogRet(closes, 336);
  for (let i = 0; i < M; i++) {
    if (d168 !== null && d168[i] !== null) sc[i] += d168[i];
    if (d336 !== null && d336[i] !== null) sc[i] += 2 * d336[i];
  }
  let gross = 0;
  for (let i = 0; i < M; i++) gross += Math.abs(sc[i]);
  if (gross <= 0) return null;
  return sc.map((x) => x / gross);
}

function createBaselineSleeve() {
  const closes = Array.from({ length: M }, () => []);
  const drift = createDriftState();
  const anchor = createAnchorState();
  const anchorBook = new Array(M).fill(0);
  const primBook = new Array(M).fill(0);
  const combined = new Array(M).fill(0);
  const headVec = new Array(M).fill(0);
  let rawMom = new Array(M).fill(0);
  let dampMom = new Array(M).fill(0);
  let momInit = false;
  let lastMomReb = -1e15;
  let anchorQp = new Array(M).fill(0);
  let anchorWork = new Array(M).fill(0);
  let primQp = new Array(M).fill(0);
  let primWork = new Array(M).fill(0);
  let qpReady = false;

  return {
    drift,
    headVec,
    step(hour, cNow, lp, costs) {
      for (let i = 0; i < M; i++) {
        closes[i].push(cNow[i]);
        if (closes[i].length > 500) closes[i].shift();
      }
      updateDriftState(drift, hour, cNow, lp);
      updateAnchorState(anchor, hour, lp, drift.symDepthDev);

      let changed = false;
      if (hour.t - lastMomReb >= MOM_REB_MS) {
        const nextMom = computeMomentumBook(closes);
        if (nextMom !== null) {
          rawMom = nextMom;
          if (momInit) {
            for (let i = 0; i < M; i++) dampMom[i] = MOM_DAMP * dampMom[i] + (1 - MOM_DAMP) * nextMom[i];
          } else {
            for (let i = 0; i < M; i++) dampMom[i] = nextMom[i];
            momInit = true;
          }
          lastMomReb = hour.t;
          changed = true;
        }
      }
      const qpTrig = drift.bars >= MIN_WARMUP && (!qpReady || hour.t % QP_MS === 0);
      if (qpTrig) {
        const cm = qpReady ? COST_MULT : INIT_COST_MULT;
        const aMu = anchorAlpha(anchor);
        const aCov = baseStressCovariance(anchor, drift.symDepthDev, drift.mktDepthDev);
        const nextA = solveL1QP(aMu, aCov, costs, anchorQp, ANCHOR_GAMMA / anchorConfidence(anchor), cm, QP_CAP, 0, 0, anchorWork);
        anchorWork = anchorQp;
        anchorQp = nextA;

        const conf = driftConfidence(drift);
        const pMu = driftAlpha(drift, conf);
        const pCov = stressCovariance(drift);
        const l2Enter = qpReady ? DAILY_L2 : INIT_L2;
        const l2Exit = qpReady ? DAILY_L2 * L2_EXIT_MULT : INIT_L2;
        const nextP = solveL1QP(pMu, pCov, costs, primQp, PRIM_GAMMA / conf, cm, QP_CAP, l2Enter, l2Exit, primWork);
        primWork = primQp;
        primQp = nextP;
        qpReady = true;
        changed = true;
      }
      if (changed) {
        normaliseBook(rawMom, ANCHOR_MOM, anchorQp, 1 - ANCHOR_MOM, anchorBook);
        normaliseBook(dampMom, PRIM_MOM, primQp, 1 - PRIM_MOM, primBook);
        let gross = 0;
        for (let i = 0; i < M; i++) {
          combined[i] = ANCHOR_W * anchorBook[i] + (1 - ANCHOR_W) * primBook[i];
          gross += Math.abs(combined[i]);
        }
        const scale = gross > 1 ? 1 / gross : 1;
        for (let i = 0; i < M; i++) headVec[i] = Math.trunc(combined[i] * scale * GRID) / GRID;
      }
      return qpTrig;
    },
  };
}

// Pool openings are compared to the previous close. Each first hop enters once.
function observeBar(hour, lp, last, oldDepth, ok) {
  const gaps = new Float64Array(M), r = new Float64Array(M);
  let u = 0, depth = 0;
  for (let i = 0; i < M; i++) {
    const b = hour.bars[SYMBOLS[i]];
    const hl = Math.log(b.h / b.l), co = Math.log(b.c / b.o);
    const range = Math.sqrt(Math.max(1e-7, 0.5 * hl * hl - (2 * Math.LN2 - 1) * co * co));
    u += Math.log(Math.max(0.0005, Math.min(0.045, range)));
    depth += Math.log(b.c_depth[0]);
    gaps[i] = Math.log(b.o_depth[0] / oldDepth[i]);
    r[i] = lp[i] - last[i];
  }
  gaps.sort();
  const gap = (gaps[3] + gaps[4]) / 2;
  let agree = 0;
  for (let i = 0; i < M; i++) if (Math.abs(gaps[i] - gap) < 0.002) agree++;
  const edge = Math.abs(gap) > 0.1 && agree >= 6 ? Math.sign(gap) : 0;
  const y = new Float64Array([r[0], r[1], r[3], r[4], 0.5 * (r[2] + r[5]), r[6], r[7]]);
  return { y, r, u: u / M, depth: depth / M, gap, edge, spread: lp[2] - lp[5], ok, hour: (hour.t / HOUR_MS) % 24 };
}

function createForecast(joint) {
  const estimate = createEstimator(), last = new Float64Array(M), oldDepth = new Float64Array(M);
  let ready = false, carried = false;
  return (hour, lp) => {
    const filled = SYMBOLS.some(s => hour.bars[s].filled);
    let value = null;
    if (ready) {
      const seen = observeBar(hour, lp, last, oldDepth, !filled && !carried);
      joint.observe(hour, lp, seen); // first: the estimator may overwrite the edge
      value = estimate(seen);
    }
    for (let i = 0; i < M; i++) {
      last[i] = lp[i];
      oldDepth[i] = hour.bars[SYMBOLS[i]].c_depth[0];
    }
    carried = filled;
    ready = true;
    return value;
  };
}

function blendReference(holder, drift, headVec, chalVec, weight, costs, tUse, lateEntered, target) {
  for (let i = 0; i < M; i++) target[i] = weight * headVec[i] + (1 - weight) * chalVec[i];
  applyAdaptiveBand(holder, drift, target, costs, tUse, lateEntered);
  holder.hasEntered = true;
  for (let i = 0; i < M; i++) holder.curBook[i] = target[i];
  return quantiseWeights(holder.curBook);
}

export function createStrategy() {
  const joint = createJointBook();
  const estimate = createForecast(joint);
  const execute = createExecution();
  const baseline = createBaselineSleeve();
  const chal = createChallengerState();
  const rawHolder = { hasEntered: false, curBook: new Array(M).fill(0) };
  const cNow = new Array(M).fill(0);
  const lp = new Array(M).fill(0);
  const costs = new Array(M).fill(0);
  const target = new Array(M).fill(0);
  let reference = null;
  let rawHead = null;
  let book = {};

  return {
    onBar(hour) {
      for (let i = 0; i < M; i++) {
        const bar = hour.bars[SYMBOLS[i]];
        cNow[i] = bar.c;
        lp[i] = Math.log(bar.c);
        costs[i] = estimateCost(SYMBOLS[i], bar);
      }
      const forecast = estimate(hour, lp);
      const barsBefore = baseline.drift.bars;
      snapshotPreDrift(chal, baseline.drift);
      const qpTrig = baseline.step(hour, cNow, lp, costs);
      updateChallengerState(chal, baseline.drift, hour, cNow, lp, barsBefore);

      if (qpTrig) {
        const { tUse, lateEntered } = stepChallengerQP(chal, baseline.drift, baseline.headVec, costs);
        reference = blendReference(chal, baseline.drift, baseline.headVec, chal.chalVec, OUTER_HEAD_W, costs, tUse, lateEntered, target);
        rawHead = blendReference(rawHolder, baseline.drift, baseline.headVec, chal.chalVec, RAW_HEAD_W, costs, tUse, lateEntered, target);
        book = forecast ? quantiseWeights(execute(forecast, reference, rawHead, costs, hour.t)) : reference;
      } else if (forecast && reference !== null) {
        book = quantiseWeights(execute(forecast, reference, rawHead, costs, hour.t));
      }
      const final = joint.decide((hour.t / HOUR_MS) % 24, costs, book);
      return final ? quantiseWeights(final) : { ...book };
    },
  };
}
