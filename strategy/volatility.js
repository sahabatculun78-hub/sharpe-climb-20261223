// Hourly variance of one path, refitted on everything seen so far:
//   s2(i, t) = (beta_i^2 * market * hm(t) + own_i * hi(i, t)) * profile(hour of day) * (stress, or lift(t) outside it)
// The market factor and every symbol's own part follow a GARCH(1,1) on their own standardised shocks (hm, hi). A bar's
// range shows the total variance of its hour, the closing returns split it between the market and the own part. Outside
// stress the whole market sits on one of two levels (lift), the wider one while it trends.
import { readTrendLevel } from './trend-level.js';
import { SYMBOLS } from './universe.js';

const { cos, exp, log, max, min, sin, sqrt, PI } = Math;
const M = SYMBOLS.length;
const HOURS = 2048; // longest prefix kept, twelve weeks
const MARKET = { shock: 0.105, keep: 0.855, square: 1 }; // GARCH weights and the mean of the squared shock
const OWN = { shock: 0.07, keep: 0.877, square: 1.27 };
const SHOCK_CAP = 14;
const BETA_START = [0.5, 1.36, 0.9, 1.24, 1.19, 0.9, 0.7, 1.21];
const BETA_HOURS = 40; // what the starting betas weigh, in hours of returns
const BETA_ERROR = 0.08;
const OWN_USUAL = [24, 49, 20, 46, 50, 20, 22, 43]; // own volatilities relative to each other; a path scales them all
const OWN_SPREAD = 0.45;
const WITNESS = [1, 1, 0.75, 1, 1, 0.75, 1, 1]; // JITOSOL and SOL share own shocks: less than two market readings
const STRESS_START = 1.65;
const STRESS_HOURS = 24;
const PROFILE_START = { c: -0.12, s: -0.09 }; // highest near 14:30 UTC
const PROFILE_HOURS = 60;
const BURN = 12; // hours the recursions need to forget their start
const FIRST_ROUNDS = 10;
const ROUNDS = 2;
// An hour is twelve five-minute steps and a bar opens after the first: the mean Rogers-Satchell term of such an hour and
// the variance of its first step around the straight line, both per unit of hourly variance.
const RANGE_MEAN = 0.5566;
const FIRST_STEP = 11 / 144;

/** The variance of one hour as its bar shows it, from log prices; `before` is the previous close. */
export function barVariance(o, h, l, c, before) {
  const range = (h - c) * (h - o) + (l - c) * (l - o);
  const open = o - before - (c - before) / 12;
  return max(1e-9, (4 * range / RANGE_MEAN + open * open / FIRST_STEP) / 5);
}

// Twelve steps show less of the range when the hour travelled far: mean of barVariance per unit variance, given z^2.
const rangeSeen = (z2) => 1 - 0.132 * z2 / (1 + 0.16 * z2);

function start(s) {
  const total = new Float64Array(M);
  let spread = 0, betas = 0;
  for (let i = 0; i < M; i++) {
    let sum = 0, n = 0;
    for (let t = 0; t < s.n; t++) if (s.ok[t]) { sum += log(s.v[t * M + i]); n++; }
    total[i] = 1.25 * exp(sum / max(1, n));
    spread += sqrt(total[i]);
    betas += s.beta[i];
  }
  s.market = (0.62 * spread / betas) ** 2;
  for (let i = 0; i < M; i++) s.own[i] = max(0.3 * total[i], total[i] - s.beta[i] ** 2 * s.market);
  s.ready = true;
}

// One causal pass: the conditional variance of the market (mv) and of every own part (iv) in each hour.
function filter(s) {
  const { n, r, hod, stress, lift, beta, own, market, mv, iv, shape, hi, z, ok } = s;
  for (let h = 0; h < 24; h++) shape[h] = exp(2 * (s.profile.c * cos(PI * h / 12) + s.profile.s * sin(PI * h / 12)));
  let hm = 1;
  hi.fill(1);
  z.fill(0);
  s.zm = 0;
  s.hours = 0;
  for (let t = 0; t < n; t++) {
    const level = shape[hod[t]] * (stress[t] ? s.stressed ** 2 : lift[t]), row = t * M, m = market * hm * level;
    const use = t >= BURN && ok[t] ? 1 : 0;
    let num = 0, den = 1 / m;
    for (let i = 0; i < M; i++) {
      iv[row + i] = own[i] * hi[i] * level;
      const w = WITNESS[i] * beta[i] / iv[row + i];
      num += w * r[row + i];
      den += w * beta[i];
    }
    mv[t] = m;
    const f = num / den, shock = min(SHOCK_CAP, (f * f + 1 / den) / m);
    s.zm += use * shock;
    s.hours += use;
    hm = 1 - MARKET.shock * MARKET.square - MARKET.keep + hm * (MARKET.keep + MARKET.shock * shock);
    for (let i = 0; i < M; i++) {
      const e = r[row + i] - beta[i] * f, z2 = min(SHOCK_CAP, (e * e + beta[i] * beta[i] / den) / iv[row + i]);
      z[i] += use * z2;
      hi[i] = 1 - OWN.shock * OWN.square - OWN.keep + hi[i] * (OWN.keep + OWN.shock * z2);
    }
  }
  s.hm = hm;
}

// The bar ranges fix every symbol's total level as a line, own = p - q * (multiple of the market level), and with it the
// stress multiple, the daily profile and the mean width of every hour's bars.
function readRanges(s) {
  const { n, r, v, stress, beta, own, mv, iv, hod, ok, profile, width } = s;
  const p = new Float64Array(M), q = new Float64Array(M), b = new Float64Array(M), sum = [0, 0], count = [0, 0];
  let cc = PROFILE_HOURS, ss = PROFILE_HOURS;
  let cy = PROFILE_HOURS * (PROFILE_START.c - profile.c), sy = PROFILE_HOURS * (PROFILE_START.s - profile.s);
  width.fill(-1, 0, n); // not read
  for (let t = BURN; t < n; t++) {
    if (!ok[t]) continue;
    const row = t * M;
    let x = 0;
    width[t] = 0;
    for (let i = 0; i < M; i++) {
      const m = beta[i] * beta[i] * mv[t], e = iv[row + i], all = m + e, w = 1 / (all * all), u = e / own[i];
      const seen = v[row + i] / rangeSeen(r[row + i] ** 2 / all), y = min(seen, 12 * all);
      x += y / all / M;
      width[t] += min(5, seen / all) / M;
      p[i] += w * y * u;
      q[i] += w * m * u;
      b[i] += w * u * u;
    }
    const off = 0.5 * (min(x, 4) - 1), c = cos(PI * hod[t] / 12), g = sin(PI * hod[t] / 12);
    sum[stress[t]] += x;
    count[stress[t]]++;
    cc += c * c;
    ss += g * g;
    cy += c * off;
    sy += g * off;
  }
  for (let i = 0; i < M; i++) { p[i] /= b[i]; q[i] /= b[i]; }
  if (count[0] > 0 && count[1] > 0) {
    const ratio = (sum[1] / count[1]) / (sum[0] / count[0]), seen = count[1] / (count[1] + STRESS_HOURS);
    s.stressed = max(1.1, min(3.5, exp(seen * log(s.stressed * sqrt(ratio)) + (1 - seen) * log(STRESS_START))));
  }
  profile.c += 0.7 * cy / cc;
  profile.s += 0.7 * sy / ss;
  return { p, q };
}

// Least squares over three readings, each with its own error: the ranges fix the sums, the residual returns the own
// parts, the market's returns the market part.
function fitLevels(s) {
  const { p, q } = readRanges(s), { own, z, hours, beta } = s;
  const noise = 4 / max(24, hours), residual = new Float64Array(M);
  let top = s.zm / hours / MARKET.square / (1.5 * noise), bottom = 1 / (1.5 * noise), scale = 0;
  for (let i = 0; i < M; i++) {
    residual[i] = own[i] * z[i] / hours / OWN.square;
    const a = q[i] / (noise * residual[i] ** 2 + (BETA_ERROR / beta[i] * q[i]) ** 2);
    top += a * (p[i] - residual[i]);
    bottom += a * q[i];
    scale += log(own[i] / OWN_USUAL[i] ** 2) / M;
  }
  const multiple = max(0.5, min(2, top / bottom));
  for (let i = 0; i < M; i++) {
    const usual = exp(scale) * OWN_USUAL[i] ** 2, u = 1 / (OWN_SPREAD * usual) ** 2, a = 1 / (noise * residual[i] ** 2);
    const c = 1 / (q[i] ** 2 * (1 / bottom + (BETA_ERROR / beta[i]) ** 2) + 1e-4 * p[i] ** 2);
    own[i] = max(0.2 * usual, (u * usual + a * residual[i] + c * (p[i] - multiple * q[i])) / (u + a + c));
  }
  s.market *= multiple ** 0.8;
}

// Every symbol's beta against the market as the other seven show it; the mean beta stays one.
function fitBetas(s) {
  const { n, r, beta, mv, iv, ok } = s;
  const num = new Float64Array(M), den = new Float64Array(M), w = new Float64Array(M);
  for (let t = BURN; t < n; t++) {
    if (!ok[t]) continue;
    const row = t * M;
    let a = 0, b = 1 / mv[t];
    for (let i = 0; i < M; i++) {
      const z2 = r[row + i] ** 2 / (beta[i] ** 2 * mv[t] + iv[row + i]);
      w[i] = WITNESS[i] * beta[i] / iv[row + i] * (z2 > 16 ? 16 / z2 : 1);
      a += w[i] * r[row + i];
      b += w[i] * beta[i];
    }
    if ((a / b) ** 2 > 12 * mv[t]) continue; // a jump of the whole market says little about betas
    for (let i = 0; i < M; i++) {
      const bi = b - w[i] * beta[i], fi = (a - w[i] * r[row + i]) / bi;
      const limit = 4 * sqrt(beta[i] ** 2 * mv[t] + iv[row + i]), g = 1 / (iv[row + i] + beta[i] ** 2 / bi);
      num[i] += g * fi * max(-limit, min(limit, r[row + i]));
      den[i] += g * fi * fi;
    }
  }
  let mean = 0;
  for (let i = 0; i < M; i++) {
    const prior = den[i] * BETA_HOURS / max(1, s.hours);
    beta[i] = max(0.1, 0.4 * beta[i] + 0.6 * (num[i] + prior * BETA_START[i]) / (den[i] + prior));
    mean += beta[i] / M;
  }
  s.market *= mean * mean;
  for (let i = 0; i < M; i++) beta[i] /= mean;
}

/** State of the model: `push` adds one closed hour, `fit` refits levels, betas, profile and stress on all of them. */
export function createVolatility() {
  const s = {
    n: 0, hours: 0, zm: 0, hm: 1, market: 0, stressed: STRESS_START, profile: { ...PROFILE_START }, ready: false, edge: 0,
    r: new Float64Array(HOURS * M), v: new Float64Array(HOURS * M), iv: new Float64Array(HOURS * M), mv: new Float64Array(HOURS),
    hod: new Uint8Array(HOURS), ok: new Uint8Array(HOURS), stress: new Uint8Array(HOURS), shape: new Float64Array(24),
    beta: Float64Array.from(BETA_START), own: new Float64Array(M), hi: new Float64Array(M), z: new Float64Array(M),
    width: new Float64Array(HOURS), lift: new Float64Array(HOURS).fill(1), odds: new Float64Array(HOURS), liftNow: 1,
  };
  // r: log returns, v: barVariance of every symbol, edge: -1 when the pools just got thin (stress), 1 when they recovered
  s.push = (hod, r, v, ok, edge) => {
    if (s.n === HOURS) return;
    const t = s.n++;
    s.hod[t] = hod;
    s.ok[t] = ok ? 1 : 0;
    s.r.set(r, t * M);
    s.v.set(v, t * M);
    if (edge && !s.edge) s.stress.fill(edge > 0 ? 1 : 0, 0, t); // the first switch also names the state before it
    if (edge) s.edge = edge;
    s.stress[t] = s.edge < 0 ? 1 : 0;
  };
  s.fit = () => {
    const rounds = s.ready ? ROUNDS : FIRST_ROUNDS;
    if (!s.ready) start(s);
    for (let k = 0; k < rounds; k++) { filter(s); fitLevels(s); fitBetas(s); readTrendLevel(s); }
    filter(s);
  };
  return s;
}
