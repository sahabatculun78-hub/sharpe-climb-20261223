// A seeded pseudo-random generator for strategies that want one (the contract forbids Math.random): sfc32, 32-bit
// integer arithmetic only, so a seed gives the same draws on every host. Seed it with a constant; never with the time.
export function createPrng(seed) {
  let a = 0x9e3779b9;
  let b = 0x243f6a88;
  let c = 0xb7e15162;
  let d = seed >>> 0;
  const next32 = () => {
    const t = (((a + b) | 0) + d) | 0;
    d = (d + 1) | 0;
    a = b ^ (b >>> 9);
    b = (c + (c << 3)) | 0;
    c = (c << 21) | (c >>> 11);
    c = (c + t) | 0;
    return t >>> 0;
  };
  for (let i = 0; i < 12; i++) next32();
  return {
    /** A uniform integer in [0, 2^32). */
    next32,
    /** A uniform float in [0, 1). */
    next: () => next32() / 4294967296,
    /** A uniform integer in [0, n), n a whole number in [1, 2^32]. */
    int: (n) => Math.floor((next32() / 4294967296) * n),
  };
}
