// JITOSOL and SOL as a pair, read off one path. Two things differ from path to path: how much of their own shocks they
// share, and whether JITOSOL comes back to SOL, its hourly move then being -speed * (spread - level). The speed is weighed
// by the likelihood of JITOSOL's hours with the market and the shared shock taken out. The level of the spread and a drift
// of JITOSOL alone look the same in those hours, so both are one free constant.
import { SYMBOLS } from './universe.js';

const { exp, log, max, min, sqrt } = Math;
const M = SYMBOLS.length;
export const JITOSOL = SYMBOLS.indexOf('JITOSOL');
export const SOL = SYMBOLS.indexOf('SOL');
const NU = 8; // degrees of freedom of the shocks
const INFORMATION = (NU + 1) / (NU + 3);
const YEAR = 8760;
const USUAL_LINK = 0.35; // correlation of the own shocks before any hour is seen, worth LINK_HOURS of them
const LINK_HOURS = 60;
const SOL_WITNESS = 1.5; // SOL says less about the market where it moves together with JITOSOL
const IN_STRESS = 0.2; // what is left of a drift while the market is stressed
const HALF_LIVES = [[8, 0.02], [16, 0.025], [32, 0.025], [64, 0.02], [128, 0.01]]; // hours, and the share of such paths
const LEVEL_SPREAD = 0.018; // how far the spread's level lies from where the path starts
const OWN_DRIFT = 4; // annual drift of JITOSOL alone, in units of its own volatility
const AHEAD = 100; // hours over which the expected move is averaged

// Own moves of both in every whole hour, the market read from the seven others of JITOSOL, and what is left unsure of it.
function ownMoves({ n, r, iv, mv, beta, ok }) {
  const jito = new Float64Array(n), sol = new Float64Array(n), unsure = new Float64Array(n);
  let shared = USUAL_LINK * LINK_HOURS, jj = LINK_HOURS, ss = LINK_HOURS;
  for (let t = 0; t < n; t++) {
    if (!ok[t]) continue;
    const row = t * M;
    let num = 0, den = 1 / mv[t];
    for (let i = 0; i < M; i++) {
      if (i === JITOSOL) continue;
      const w = beta[i] / iv[row + i] / (i === SOL ? SOL_WITNESS : 1);
      num += w * r[row + i];
      den += w * beta[i];
    }
    jito[t] = r[row + JITOSOL] - beta[JITOSOL] * num / den;
    sol[t] = r[row + SOL] - beta[SOL] * num / den;
    unsure[t] = 1 / den;
    const x = jito[t] / sqrt(iv[row + JITOSOL]), y = sol[t] / sqrt(iv[row + SOL]), w = 6 / (4 + 0.5 * (x * x + y * y));
    shared += w * x * y;
    jj += w * x * x;
    ss += w * y * y;
  }
  return { jito, sol, unsure, link: max(0, min(0.85, shared / sqrt(jj * ss))) };
}

// Sums over the hours for the straight line "move = constant - speed * spread": x stands for the spread, d for the constant.
function sumHours({ n, r, iv, beta, ok, stress }, { jito, sol, unsure, link }, unit) {
  const q = { x: 0, d: 0, xx: 0, xd: 0, dd: 0, spread: 0 };
  for (let t = 0; t < n; t++) {
    const row = t * M, x = q.spread;
    q.spread += r[row + JITOSOL] - r[row + SOL];
    if (!ok[t]) continue;
    const k = link * sqrt(iv[row + JITOSOL] / iv[row + SOL]), y = jito[t] - k * sol[t];
    const s2 = (1 - link * link) * iv[row + JITOSOL] + (beta[JITOSOL] - k * beta[SOL]) ** 2 * unsure[t];
    const score = (NU + 1) / (NU + y * y / s2) * y / s2, d = unit * (stress[t] ? IN_STRESS : 1), w = INFORMATION / s2;
    q.x += score * x;
    q.d += score * d;
    q.xx += w * x * x;
    q.xd += w * x * d;
    q.dd += w * d * d;
  }
  return q;
}

/**
 * link: correlation of the own shocks; weight: probability that JITOSOL follows SOL; move: its expected hourly move against
 * SOL over the coming days where it does, already weighed by the probabilities of the single speeds.
 */
export function readPair(vol) {
  const own = ownMoves(vol), unit = sqrt(vol.own[JITOSOL] / YEAR), q = sumHours(vol, own, unit);
  const fit = (speed) => {
    const spread = OWN_DRIFT ** 2 + (speed * LEVEL_SPREAD / unit) ** 2, h = q.d + speed * q.xd, precision = q.dd + 1 / spread;
    return { constant: unit * h / precision, likelihood: -speed * q.x - 0.5 * speed * speed * q.xx + 0.5 * h * h / precision - 0.5 * log(1 + spread * q.dd) };
  };
  const still = fit(0).likelihood;
  let alone = 1, follows = 0, move = 0;
  for (const [half, share] of HALF_LIVES) {
    const speed = 1 - 2 ** (-1 / half), { constant, likelihood } = fit(speed), w = share * exp(min(50, likelihood - still));
    alone -= share;
    follows += w;
    move += w * (constant / speed - q.spread) * (1 - exp(-speed * AHEAD)) / AHEAD;
  }
  const all = alone + follows;
  return { link: own.link, weight: follows / all, move: move / all };
}
