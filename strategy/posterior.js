// Estimate the drift posterior from the observed prefix, including a conditional stress HMM.

const { abs, exp, log, max, min, sqrt } = Math;
const PRIOR_GRID = [[0, 0.30], [3, 0.35], [6, 0.25], [10, 0.10]];

export const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
export const clip = (x, lo, hi) => min(hi, max(lo, x));
const expand = a => [a[0], a[1], a[4], a[2], a[3], a[4], a[5], a[6]];

// Conditional two-state HMM. The latest observation gets only the forward update.
function observe(h, b) {
  const prev = h[h.length - 1], y = b.y;
  let avg = 0, ss = 0;
  for (let i = 0; i < 7; i++) avg += y[i] / 7;
  for (let i = 0; i < 7; i++) ss += (y[i] - avg) ** 2;
  b.energy = 0.5 * log(max(1e-9, ss / 6));
  const change = prev ? b.depth - prev.depth : b.gap;
  const gaps = (prev ? prev.gaps : 0) + +(b.gap !== 0);
  const abrupt = gaps < 0.18 * (h.length + 1) && abs(change) > 0.087;
  b.gaps = gaps;
  b.uncertain = !!(prev && prev.uncertain) || (!b.edge && (b.gap !== 0 || abrupt));
  const step = 0.72 * change + 0.28 * b.gap;
  const evidence = clip(47 * step, -14, 14);
  b.up = 1 / (1 + 1200 * exp(evidence));
  b.down = 1 / (1 + 370 * exp(-evidence));
  if (b.edge || abrupt) {
    const error = b.edge ? 0 : 0.25 * exp(-60 * abs(change));
    b.edge = b.edge || Math.sign(change);
    b.up = b.edge < 0 ? 1 - error : error;
    b.down = 1 - b.up;
  }
  h.push(b);
}

function forward(b, last, model) {
  const { u0, e0, depth0, season24, contrast } = model;
  const seasonal = season24[b.hour];
  const u = b.u - seasonal - u0 - 0.5 * contrast;
  const e = b.energy - seasonal - e0 - 0.5 * contrast;
  const depth = clip(depth0 - b.depth - 0.15, -0.4, 0.4);
  const lr = b.ok ? 11 * clip(u, -0.5, 0.5) + 2 * clip(e, -1, 1) : 0;
  const odds = exp(lr + 2 * depth);
  const q = (1 - last) * b.up + last * (1 - b.down);
  b.pred = q;
  b.filtered = q * odds / (1 - q + q * odds);
  return b.filtered;
}

function smooth(h, n, m) {
  const r = m.regime;
  // With exact jumps, each inter-event interval has a known state after the first jump.
  if (!h[n - 1].uncertain) {
    let state = 0;
    for (let t = 0; t < n; t++) if (h[t].edge) { state = +(h[t].edge > 0); break; }
    for (let t = 0; t < n; t++) {
      if (h[t].edge) state = +(h[t].edge < 0);
      r[t] = state;
    }
    return;
  }
  let p = 0.18;
  for (let t = 0; t < n; t++) p = forward(h[t], p, m);
  r[n - 1] = p;
  for (let t = n - 2; t >= 0; t--) {
    const next = h[t + 1], a = h[t].filtered, q = next.pred;
    if (next.edge) p = next.down; // Depth changes also inform the preceding state.
    else p = a * (p * (1 - next.down) / max(q, 1e-14) + (1 - p) * next.down / max(1 - q, 1e-14));
    r[t] = p = clip(p, 0, 1);
  }
}

function levels(h, n, m) {
  const { regime, raw24, freq24, season24 } = m;
  let u = 0, e = 0, d = 0, cnt = 0, total = 0, weight = 0;
  raw24.fill(0); freq24.fill(0);
  for (let t = 0; t < n; t++) {
    const b = h[t];
    if (!b.ok) continue;
    const p = regime[t], c = 1 - p;
    cnt += c; weight += p; u += c * b.u; e += c * b.energy; d += c * b.depth;
    total += p * b.u;
    raw24[b.hour] += b.u - p * m.contrast;
    freq24[b.hour]++;
  }
  if (cnt > 1) { m.u0 = u / cnt; m.e0 = e / cnt; m.depth0 = d / cnt; }
  m.contrast = clip((total - weight * m.u0 + 8.4) / (weight + 15), 0.31, 0.82);
  for (let i = 0; i < 24; i++) season24[i] = clip((raw24[i] - freq24[i] * m.u0) / (4 + freq24[i]), -0.24, 0.24);
}

function computeObservations(h, n, regime, m) {
  const { season24, cum, trend, vol } = m;
  if (!m.ready) {
    m.contrast = 0.56; m.u0 = -5.2; m.e0 = -5.5; m.depth0 = h[0].depth;
    levels(h, n, m);
    m.u0 -= 0.12; m.e0 -= 0.12;
    m.ready = true;
  }
  smooth(h, n, m);
  levels(h, n, m);
  cum[0] = 0;
  for (let t = 0; t < n; t++) {
    const x = h[t].u - m.u0 - regime[t] * m.contrast - season24[h[t].hour];
    cum[t + 1] = cum[t] + (h[t].ok ? clip(x, -0.5, 0.5) : 0);
  }
  for (let t = 0; t < n; t++) {
    const a = max(0, t - 17), b = min(n, t + 18);
    trend[t] = clip((cum[b] - cum[a]) / (b - a), -0.14, 0.14);
    vol[t] = exp(season24[h[t].hour] + trend[t] + regime[t] * m.contrast);
  }
  return exp(m.contrast);
}

function computeCovariance(h, n, buf) {
  const { vol, second, limit, yClip, cov } = buf;
  second.fill(0);
  cov.fill(0);
  let m = 0;
  for (let t = 0; t < n; t++) {
    if (!h[t].ok) continue;
    m++;
    const invV = 1 / vol[t], yt = h[t].y;
    for (let i = 0; i < 7; i++) second[i] += (yt[i] * invV) ** 2;
  }
  const invCnt = 1 / max(m, 1);
  for (let i = 0; i < 7; i++) limit[i] = 3.25 * max(0.0009, sqrt(second[i] * invCnt));
  for (let t = 0; t < n; t++) {
    if (!h[t].ok) continue;
    const invV = 1 / vol[t], yt = h[t].y;
    for (let i = 0; i < 7; i++) yClip[i] = clip(yt[i] * invV, -limit[i], limit[i]);
    for (let i = 0; i < 7; i++) {
      const yi = yClip[i] * invCnt, row = i * 7;
      for (let j = 0; j <= i; j++) cov[row + j] += yi * yClip[j];
    }
  }
  for (let i = 0; i < 7; i++) for (let j = 0; j < i; j++) cov[j * 7 + i] = cov[i * 7 + j];
}

function fitFactorModel(buf) {
  const { cov, b, nextB, id, beta, axis, risk } = buf;
  for (let i = 0; i < 7; i++) {
    let s = 0;
    for (let j = 0; j < 7; j++) s += cov[i * 7 + j];
    b[i] = sqrt(max(1e-8, s / 7));
  }
  for (let iter = 0; iter < 8; iter++) {
    const total = dot(b, b);
    for (let i = 0; i < 7; i++) {
      let dotBC = 0;
      const row = i * 7;
      for (let j = 0; j < 7; j++) dotBC += b[j] * cov[row + j];
      const v = b[i], cii = cov[row + i];
      const est = (dotBC - v * cii) / max(total - v * v, 1e-12);
      nextB[i] = 0.5 * v + 0.5 * clip(est, 0.0005, 0.99 * sqrt(cii));
    }
    b.set(nextB);
  }
  let bSum = 0, norm = 0;
  for (let i = 0; i < 7; i++) bSum += b[i];
  const mv = bSum / 7;
  for (let i = 0; i < 7; i++) {
    const cii = cov[i * 7 + i];
    const idi = sqrt(max(0.0009 ** 2, cii - b[i] * b[i], 0.045 * cii)) * 1.09;
    id[i] = idi;
    beta[i] = b[i] / mv;
    axis[i] = beta[i] / idi;
    norm += axis[i] * axis[i];
    risk[i] = idi * idi + 0.15 * cii + 0.0009 ** 2;
  }
  return { mv, norm };
}

// Refine the precision-weighted market return once, then project robust residuals in-place.
function projectInnovation(y, invVol, id, axis, norm, z) {
  let market = 0;
  for (let i = 0; i < 7; i++) {
    z[i] = (y[i] * invVol) / id[i];
    market += axis[i] * z[i];
  }
  const raw = market / norm;
  let sw = 0, sr = 0;
  for (let i = 0; i < 7; i++) {
    const e = z[i] - raw * axis[i], w = 1 / (1 + e * e * 0.2), ai = axis[i];
    sw += w * ai * ai;
    sr += w * ai * z[i];
  }
  const mHat = sr / sw;
  let residual = 0;
  for (let i = 0; i < 7; i++) {
    const e = z[i] - mHat * axis[i];
    z[i] = e / (1 + 0.22 * e * e);
    residual += z[i] * axis[i];
  }
  const corr = residual / norm;
  for (let i = 0; i < 7; i++) z[i] -= corr * axis[i];
}

function posteriorMean(sum, square, mass, scale, id) {
  const invSc = 1 / sqrt(max(scale, 1e-10));
  const h = new Float64Array(7);
  let energy = 0;
  for (let i = 0; i < 7; i++) { h[i] = sum[i] * invSc; energy += h[i] * h[i]; }
  const n = (mass * mass) / max(1e-10, square);
  let denom = 0, numer = 0;
  for (let k = 0; k < PRIOR_GRID.length; k++) {
    const [tau, prob] = PRIOR_GRID[k];
    const v = (n * tau * tau) / 8760, shrink = v / (1 + v);
    const pPost = (prob * exp(min(200, energy * shrink * 0.5))) / (1 + v) ** 3;
    denom += pPost;
    numer += pPost * shrink;
  }
  const mult = (numer / denom) / sqrt(max(1, n));
  return expand(Array.from(h, (x, i) => x * id[i] * mult));
}

function spreadPull(h, n) {
  let spSum = 0;
  for (let t = 0; t < n; t++) spSum += h[t].spread;
  const center = spSum / n;
  let yy = 0, yd = 0, dd = 0;
  for (let t = 1; t < n; t++) {
    const x = h[t - 1].spread - center, d = h[t].spread - h[t - 1].spread;
    yy += x * x; yd += x * d; dd += d * d;
  }
  const theta = clip(-yd / (yy + 1e-9), 0.003, 0.065);
  const score = (-yd * sqrt(n - 1)) / sqrt(1e-12 + yy * dd);
  return theta * (center - h[n - 1].spread) * clip((score - 1.5) / 1.4, 0, 1);
}

function fitPrefix(h, n, regime, buf) {
  const ratio = computeObservations(h, n, regime, buf);
  computeCovariance(h, n, buf);
  const { mv, norm } = fitFactorModel(buf);
  const { vol, trend, id, beta, axis, risk, z, recSum, cov, yClip } = buf;
  recSum.fill(0);
  // Fit a robust relative drift after removing the common market component.
  let sx = 0, sx2 = 0, sw = 0, sm = 0, sm2 = 0, smx = 0, rSq = 0, rSc = 0, rM = 0;
  for (let t = 0; t < n; t++) {
    if (!h[t].ok) continue;
    const invV = 1 / vol[t], v2 = 0.5 * vol[t] * vol[t], yt = h[t].y;
    for (let i = 0; i < 7; i++) yClip[i] = yt[i] + v2 * cov[i * 7 + i];
    projectInnovation(yClip, invV, id, axis, norm, z);
    const energy = dot(z, z) / 6;
    const disc = 1 - 0.7 * regime[t], age = n - 1 - t;
    const taper = max(0.05, 1 - 0.4 * exp(-age / 36));
    const w = disc * invV * clip(1 + 6 * trend[t], 0.35, 1.7) * exp(-0.002 * age) * taper;
    for (let i = 0; i < 7; i++) recSum[i] += w * z[i];
    if (t > 0) {
      const d = h[t].spread - h[t - 1].spread, y = h[t].y;
      const market = (y[0] + y[1] + y[2] + y[3] + y[5] + y[6]) / 6;
      const k = (1 - 0.65 * regime[t]) * invV * invV * (1 + 4 * trend[t]);
      const v = k * d / (1 + (d * invV / 0.012) ** 2);
      sx += v; sx2 += v * v; sw += k;
      sm += k * market; sm2 += k * market * market; smx += v * market;
    }
    rSq += w * w; rSc += w * w * energy; rM += w * invV * disc;
  }
  const mu = posteriorMean(recSum, rSq, rM, rSc, id);
  const tilt = 0.05 * spreadPull(h, n);
  mu[2] += tilt;
  mu[5] -= tilt;
  return {
    pair: (sx - sm * smx / (sm2 + 0.001)) / max(1, sw), pairScale: sqrt(sx2 + 1e-9) / max(1, sw),
    mu, mv, beta: expand(beta), risk: expand(risk),
    trend: trend[n - 1], stress: regime[n - 1], ratio,
  };
}

function createBuffers(cap = 1024) {
  return {
    cap, regime: new Float64Array(cap), cum: new Float64Array(cap + 1),
    trend: new Float64Array(cap), vol: new Float64Array(cap),
    raw24: new Float64Array(24), freq24: new Float64Array(24), season24: new Float64Array(24),
    second: new Float64Array(7), limit: new Float64Array(7), yClip: new Float64Array(7),
    cov: new Float64Array(49), b: new Float64Array(7), nextB: new Float64Array(7),
    id: new Float64Array(7), beta: new Float64Array(7), axis: new Float64Array(7),
    risk: new Float64Array(7), z: new Float64Array(7), recSum: new Float64Array(7),
  };
}

export function createEstimator() {
  const m = createBuffers(), h = [];
  let last = 0, alarm = false, next = 0;
  return b => {
    observe(h, b);
    const n = h.length;
    if (n < 167) return null;
    const p = m.ready ? forward(b, last, m) : 0;
    const cross = b.uncertain && n >= next && (alarm ? p < 0.035 : p > 0.965);
    if (b.hour % 12 !== 0 && !b.edge && !cross) { last = p; return null; }
    if (n > m.cap) Object.assign(m, createBuffers(n * 2));
    const f = fitPrefix(h, n, m.regime, m);
    f.uncertain = b.uncertain;
    last = f.stress;
    f.edge = b.edge || (cross ? (alarm ? 1 : -1) : 0);
    f.isMid = b.hour === 0;
    alarm = last > 0.5;
    next = n + 6;
    return f;
  };
}
