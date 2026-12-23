// The final book out of two opinions about the coming days: the reference book of the other sleeves, read as the expected
// returns for which it would be the right book under this risk model, and the forecast read off the whole prefix (drifts
// with their phases, JITOSOL's way back to SOL). Both go into one mean-variance problem, so costs, the gross limit and the
// hedge are settled once, on the result.
import { driftAhead } from './drift-phases.js';
import { JITOSOL, readPair, SOL } from './pair.js';
import { SYMBOLS } from './universe.js';
import { barVariance, createVolatility } from './volatility.js';

const { abs, cbrt, max, min, sqrt } = Math;
const M = SYMBOLS.length;
const WARMUP = 168;
const WINDOW = 504; // scored hours
const EVERY = 12; // hours between two decisions, besides the switches of the stress regime
const AVERSION = 38; // risk aversion per unit of hourly variance
const REFERENCE = 125; // the same for the reference book, which keeps the result closer to it than an even share would
const HOLD = 50; // hours over which a trade has to earn its cost, growing with the cube root of the prefix
const WIND_DOWN = 100; // hours before the end from which trades have less and less time to pay
const STRESS_HOLD = 0.28;
const STRESS_AVERSION = 1.3;
const GROSS_BONUS = 4.1e-5; // per hour and unit of gross: fills the book where it adds least risk
const LONG_RUN = 0.75; // weight of the long-run variance against the current one in the variance ahead
const LASTING_LIFT = 0.75;
const REGIME_KEEP = 0.53; // mean share of the present regime's excess variance kept over the coming hundred hours (half-life near two days) // share of the present trend level's excess variance that the coming hours keep on average
// Trades fill at opens, after an hour's first five-minute step. What is random in that step is every symbol's own and
// gone by the close: this share of an hour's variance cannot be hedged with another symbol.
const FILL_NOISE = 11 / 72;
const MARKET_VARIANCE = 1.13 - FILL_NOISE; // with jumps, per unit of the model's market level
const OWN_VARIANCE = 1.38 - FILL_NOISE / 3; // the same for an own level, the scale of a Student shock
const LINKED_VARIANCE = 0.7; // part of the pair's own variance that its shared shocks explain at a correlation of one
const PAIR_SWEEPS = 5;
// Autocorrelation-conditioned drift (original): per-symbol EWMA lag-1 autocorr of
// idiosyncratic returns; drift scaled by (1+K*(ac-mean_ac)). Trend-persistent names
// get amplified drift, mean-reverting names faded. Mirror-symmetric (ac unsigned).
const AC_K = 1.5;
const AC_ALPHA = 1 - Math.exp(-Math.LN2 / 168);
// Signed intrabar flow alpha (original): EWMA close-location, demeaned, vol-scaled.
const FLOW_K = 0.05;
const FLOW_ALPHA = 1 - Math.exp(-Math.LN2 / 336);

// Idiosyncratic skewness fade (original): EWMA 2nd/3rd moments of demeaned returns,
// standardized skew demeaned, faded (K<0), scaled by own vol into drift units.
const SKEW_K = -0.08;
const SKEW_ALPHA = 1 - Math.exp(-Math.LN2 / 336);
// Semivariance asymmetry (original): EWMA up/down semivariance of demeaned
// returns, signal (up-down)/(up+down) demeaned, vol-scaled into drift.
const SEMI_K = 0.15;
const SEMI_ALPHA = 1 - Math.exp(-Math.LN2 / 144);
// Hit-rate asymmetry fade (original): EWMA sign of demeaned returns (direction
// breadth, magnitude-free), demeaned, vol-scaled, faded. Odd under mirror.
const HIT_K = -0.5;
const HIT_ALPHA = 1 - Math.exp(-Math.LN2 / 336);

// Best weight of one symbol for 0.5 v x^2 - g x + k |x - held| + price |x|: the better of a long and a short position.
function leg(g, v, k, held, price) {
  const side = (h) => held + (h > k ? h - k : h < -k ? h + k : 0) / v;
  const loss = (x) => x * (0.5 * v * x - g) + k * abs(x - held) + price * abs(x);
  const long = max(0, side(g - price - v * held)), short = min(0, side(g + price - v * held));
  return loss(long) <= loss(short) ? long : short;
}

const exposure = (w, beta) => w.reduce((sum, x, i) => sum + x * beta[i], 0);
const grossOf = (w) => w.reduce((sum, x) => sum + abs(x), 0);

// All legs against one charge per unit of market exposure; the right charge is the exposure's own marginal variance.
// JITOSOL and SOL also carry each other's shared shocks (cross) and are settled against each other.
function bookAt(price, { mu, v, k, held, beta, factor, cross }) {
  const w = new Float64Array(M);
  let low = -2 * factor, high = 2 * factor;
  for (let round = 0; round < 24; round++) {
    const charge = 0.5 * (low + high);
    const settle = (i, shared) => { w[i] = leg(mu[i] - charge * beta[i] - shared, v[i], k[i], held[i], price); };
    for (let i = 0; i < M; i++) settle(i, 0);
    for (let sweep = 0; sweep < PAIR_SWEEPS; sweep++) {
      settle(JITOSOL, cross * w[SOL]);
      settle(SOL, cross * w[JITOSOL]);
    }
    if (factor * exposure(w, beta) > charge) low = charge;
    else high = charge;
  }
  return w;
}

// The book with the gross bonus, or with the lowest price on gross that keeps it within one.
function bestBook(problem) {
  const w = bookAt(-GROSS_BONUS, problem);
  if (grossOf(w) <= 1) return w;
  let low = -GROSS_BONUS, high = 1e-4;
  while (grossOf(bookAt(high, problem)) > 1) { low = high; high *= 2; }
  for (let round = 0; round < 14; round++) {
    const price = 0.5 * (low + high);
    if (grossOf(bookAt(price, problem)) > 1) low = price;
    else high = price;
  }
  return bookAt(high, problem);
}

// Expected log returns per hour over the coming days, and how much of their own shocks JITOSOL and SOL share.
function forecast(vol) {
  const pair = readPair(vol), drift = driftAhead(vol, pair.link);
  drift[JITOSOL] += pair.weight * (drift[SOL] - drift[JITOSOL]) + pair.move;
  return { drift, link: pair.link };
}

// Variances of the next scored hours and the expected simple returns, half the variance above the log drift.
function outlook(vol, { drift, link }, stressed) {
  const { beta, own, hi, hm } = vol, now = stressed ? vol.stressed ** 2 : 1 + LASTING_LIFT * (vol.liftNow - 1), scale = 1 + REGIME_KEEP * (now - 1);
  const ahead = (now) => scale * (LONG_RUN + (1 - LONG_RUN) * now);
  const level = vol.market * ahead(hm), market = MARKET_VARIANCE * level;
  const idio = own.map((x, i) => OWN_VARIANCE * x * ahead(hi[i]) + FILL_NOISE * beta[i] ** 2 * level);
  const shared = LINKED_VARIANCE * link * sqrt(idio[JITOSOL] * idio[SOL]);
  return { beta, market, idio, shared, mu: drift.map((x, i) => x + 0.5 * (idio[i] + beta[i] ** 2 * market)) };
}

// The returns for which `book` would be the best one at no cost, for one unit of risk aversion.
function impliedReturns(book, { beta, market, idio, shared }) {
  const pull = market * exposure(book, beta), mu = idio.map((x, i) => x * book[i] + pull * beta[i]);
  mu[JITOSOL] += shared * book[SOL];
  mu[SOL] += shared * book[JITOSOL];
  return mu;
}

/** `observe` takes every closed hour, `decide` returns the target weights, or null before the warm-up is over. */
export function createJointBook() {
  const vol = createVolatility(), variance = new Float64Array(M);
  const skM2 = new Float64Array(M).fill(1e-4), skM3 = new Float64Array(M); let skN = 0;
  const acCov = new Float64Array(M), acVar = new Float64Array(M).fill(1e-4), acPrev = new Float64Array(M);
  let acN = 0;
  const flow = new Float64Array(M); let flowN = 0;
  const svUp = new Float64Array(M).fill(5e-5), svDn = new Float64Array(M).fill(5e-5); let svN = 0;
  const hit = new Float64Array(M); let hitN = 0;
  let held = new Float64Array(M), elapsed = -1, stressed = 0;

  function target(costs, reference) {
    vol.fit();
    const fc = forecast(vol), view = outlook(vol, fc, stressed), implied = impliedReturns(reference, view);
    if (acN > 24) {
      const ac = Array.from({length:M},(_,i)=>Math.max(-0.5,Math.min(0.5,acCov[i]/Math.max(acVar[i],1e-8))));
      const acMean = ac.reduce((a,b)=>a+b,0)/M;
      for (let i=0;i<M;i++) view.mu[i] += AC_K * (ac[i]-acMean) * fc.drift[i];
    }
    const bias = 1 - (1 - FLOW_ALPHA) ** Math.max(flowN, 1);
    let flowMean = 0; for (let i = 0; i < M; i++) flowMean += flow[i] / bias / M;
    for (let i = 0; i < M; i++) view.mu[i] += FLOW_K * sqrt(view.idio[i]) * (flow[i] / bias - flowMean);
    if (skN > 24) {
      const sk = Array.from({length:M},(_,i)=>Math.max(-2,Math.min(2,skM3[i]/Math.max(skM2[i],1e-8)**1.5)));
      const skMean = sk.reduce((a,b)=>a+b,0)/M;
      for (let i=0;i<M;i++) view.mu[i] += SKEW_K * sqrt(view.idio[i]) * (sk[i]-skMean);
    }
    if (SEMI_K !== 0 && svN > 24) {
      const sv = Array.from({length:M},(_,i)=>Math.max(-1,Math.min(1,(svUp[i]-svDn[i])/Math.max(svUp[i]+svDn[i],1e-8))));
      const svMean = sv.reduce((a,b)=>a+b,0)/M;
      for (let i=0;i<M;i++) view.mu[i] += SEMI_K * sqrt(view.idio[i]) * (sv[i]-svMean);
    }
    if (HIT_K !== 0 && hitN > 24) {
      const hitMean = hit.reduce((a,b)=>a+b,0)/M;
      for (let i=0;i<M;i++) view.mu[i] += HIT_K * sqrt(view.idio[i]) * (hit[i]-hitMean);
    }
    const aversion = AVERSION * (stressed ? STRESS_AVERSION : 1) + REFERENCE;
    const left = min(1, max(0.1, (WINDOW - elapsed) / WIND_DOWN));
    const hold = HOLD * cbrt((vol.n + 1) / WARMUP) * left * (stressed ? STRESS_HOLD : 1);
    return bestBook({
      mu: view.mu.map((x, i) => x + REFERENCE * implied[i]), v: view.idio.map((x) => aversion * x), k: costs.map((c) => c / hold),
      held, beta: view.beta, factor: aversion * view.market, cross: aversion * view.shared,
    });
  }

  return {
    // seen: hour of the day, log returns r, whether the bars are whole, and the common switch of the pools' depth
    observe(hour, logClose, { r, ok, edge, hour: hourOfDay }) {
      for (let i = 0; i < M; i++) {
        const { o, h, l } = hour.bars[SYMBOLS[i]];
        variance[i] = barVariance(Math.log(o), Math.log(h), Math.log(l), logClose[i], logClose[i] - r[i]);
      }
      if (ok) {
        let rm=0; for(let i=0;i<M;i++) rm+=r[i]/M;
        for(let i=0;i<M;i++){ const resid=r[i]-rm;
          skM2[i]+=SKEW_ALPHA*(resid*resid-skM2[i]);
          skM3[i]+=SKEW_ALPHA*(resid**3-skM3[i]); }
        skN++;
        for(let i=0;i<M;i++){ const resid=r[i]-rm;
          svUp[i]+=SEMI_ALPHA*((resid>0?resid*resid:0)-svUp[i]);
          svDn[i]+=SEMI_ALPHA*((resid<0?resid*resid:0)-svDn[i]); }
        svN++;
        for(let i=0;i<M;i++){ const resid=r[i]-rm;
          hit[i]+=HIT_ALPHA*((resid>0?1:resid<0?-1:0)-hit[i]); }
        hitN++;
      }
      vol.push(hourOfDay, r, variance, ok, edge);
      if (ok) {
        let rm=0; for(let i=0;i<M;i++) rm+=r[i]/M;
        for(let i=0;i<M;i++){ const resid=r[i]-rm;
          if(acN>0) acCov[i]+=AC_ALPHA*(resid*acPrev[i]-acCov[i]);
          acVar[i]+=AC_ALPHA*(resid*resid-acVar[i]);
          acPrev[i]=resid; }
        acN++;
        for (let i = 0; i < M; i++) {
          const b = hour.bars[SYMBOLS[i]];
          const lh = Math.log(Math.max(b.h, b.l)), ll = Math.log(Math.min(b.h, b.l)), lc = logClose[i];
          const clv = lh > ll ? Math.max(-1, Math.min(1, (2 * lc - lh - ll) / (lh - ll))) : 0;
          flow[i] += FLOW_ALPHA * (clv - flow[i]);
        }
        flowN++;
      }
    },
    decide(hourOfDay, costs, book) {
      if (vol.n < WARMUP - 1) return null;
      const now = vol.stress[vol.n - 1];
      elapsed++;
      if (elapsed === 0 || now !== stressed || hourOfDay % EVERY === 0) {
        stressed = now;
        const next = target(costs, SYMBOLS.map((s) => book[s] || 0));
        if (next.every(Number.isFinite)) held = next;
      }
      return held;
    },
  };
}
