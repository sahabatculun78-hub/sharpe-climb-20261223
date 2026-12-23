// A trending market swings a little wider than a calm one, and the drifts are at their strongest while it trends. Outside
// stress the variance of the whole market therefore moves between two levels, GAP above and below an unknown middle, and the
// width of the bars tells which one rules: a forward and a backward pass over blocks of hours for a row of possible middles,
// mixed by how well each explains the path. A path that shows a single level keeps even odds.
const { exp, log, max, min } = Math;
const GAP = log(1.12);
const MIDDLES = Array.from({ length: 11 }, (_, j) => (j - 5) * GAP / 3);
const BLOCK = 6; // hours read as one
const TURNING = 345; // hours: two blocks h hours apart are in the same phase with chance (1 + exp(-2 h / TURNING)) / 2
const WEIGHT = 1.5; // of one hour's squared miss: eight bars share their shocks and count like six degrees of freedom
const TRUST = 0.025; // share of the log odds that one hour hands on, since neighbouring hours repeat the same evidence
const CERTAIN = 6; // log odds beyond which more evidence changes nothing

/** Chance that the phase has changed after so many hours. */
export const turned = (hours) => 0.5 * (1 - exp(-2 * hours / TURNING));

// Blocks outside stress: first hour, length, and the log of the mean bar width against the model without the two levels.
function blocksOf({ n, stress, width, lift }) {
  const blocks = [];
  let block = null;
  for (let t = 0; t < n; t++) {
    if (stress[t]) { block = null; continue; }
    if (!block || block.hours === BLOCK) {
      block = { from: t, fresh: !block, hours: 0, read: 0, sum: 0 };
      blocks.push(block);
    }
    block.hours++;
    if (width[t] >= 0) { block.read++; block.sum += width[t] * lift[t]; }
  }
  return blocks.map((b) => ({ ...b, seen: b.read ? log(max(0.1, b.sum / b.read)) : 0 }));
}

// One middle: chance of the upper level in every block given the whole path, and the log likelihood.
function readAround(middle, blocks) {
  const n = blocks.length, up = new Float64Array(n), high = new Float64Array(n), low = new Float64Array(n);
  let chance = 0.5, total = 0;
  blocks.forEach(({ read, seen, fresh, hours }, t) => {
    const a = -WEIGHT * read * (seen - middle - GAP) ** 2, b = -WEIGHT * read * (seen - middle + GAP) ** 2, top = max(a, b);
    high[t] = exp(a - top);
    low[t] = exp(b - top);
    const s = turned(hours), before = fresh ? 0.5 : chance * (1 - s) + (1 - chance) * s;
    const sum = before * high[t] + (1 - before) * low[t];
    up[t] = chance = before * high[t] / sum;
    total += top + log(sum);
  });
  let later = 0.5; // what the blocks behind say about the upper level
  for (let t = n - 1; t >= 0; t--) {
    up[t] = up[t] * later / (up[t] * later + (1 - up[t]) * (1 - later));
    const a = later * high[t], q = a / (a + (1 - later) * low[t]), s = turned(blocks[t].hours);
    later = blocks[t].fresh ? 0.5 : q * (1 - s) + (1 - q) * s;
  }
  return { middle, up, total };
}

/** Sets for the model's next pass: lift, the variance level of every hour (mean one), and odds, the hour's share of the log
 * odds that the market trends; liftNow is the level of the last hour. `width`: bar width per unit of the model's variance. */
export function readTrendLevel(s) {
  const { n, stress, lift, odds } = s, blocks = blocksOf(s);
  lift.fill(1, 0, n);
  odds.fill(0, 0, n);
  s.liftNow = 1;
  if (!blocks.length) return;
  const passes = MIDDLES.map((middle) => readAround(middle, blocks)), top = passes.reduce((best, p) => max(best, p.total), -Infinity);
  const shares = passes.map((p) => exp(p.total - top)), all = shares.reduce((sum, x) => sum + x, 0);
  let mean = 0, hours = 0;
  const found = blocks.map((block, t) => {
    let up = 0, level = 0;
    passes.forEach((p, j) => { up += shares[j] / all * p.up[t]; level += shares[j] / all * (p.middle + (2 * p.up[t] - 1) * GAP); });
    mean += block.hours * level;
    hours += block.hours;
    return { up, level };
  });
  mean /= hours;
  blocks.forEach(({ from, hours: length }, t) => {
    const { up, level } = found[t];
    lift.fill(exp(level - mean), from, from + length);
    odds.fill(TRUST * max(-CERTAIN, min(CERTAIN, log(up / (1 - up)))), from, from + length);
  });
  if (!stress[n - 1]) s.liftNow = exp(found[found.length - 1].level - mean);
}
