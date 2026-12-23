// The signal: cross-sectional momentum (DESIGN.md "The markets": slow drifts that persist for weeks). Each symbol's
// return over the lookback, less the cross-sectional mean, weighted with its sign: the week's winners bought and its
// losers sold, dollar-neutral, the gross exactly 1 before rounding. A weekly reversal fights those drifts and pays its
// trades on top; following them earns them. Each weight is rounded toward zero on the 1e-6 grid, so the gross never
// passes 1. The name stays reversalTargets so strategy/index.js reads it as before.
const GRID = 1000000;

const towardZero = (w) => {
  const q = Math.trunc(w * GRID);
  return q === 0 ? 0 : q / GRID;
};

/** moves: [{ symbol, move }] for the symbols with a fresh return this hour. Target weights by symbol. */
export function reversalTargets(moves) {
  const targets = {};
  if (moves.length < 2) return targets;
  let total = 0;
  for (const m of moves) total += m.move;
  const centre = total / moves.length;
  let spread = 0;
  for (const m of moves) spread += Math.abs(m.move - centre);
  if (!(spread > 0)) return targets;
  for (const m of moves) {
    const w = towardZero((m.move - centre) / spread);
    if (w !== 0) targets[m.symbol] = w;
  }
  return targets;
}
