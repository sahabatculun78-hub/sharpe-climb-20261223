// The universe of v1 (DESIGN.md "The universe"): eight pools that trade at all hours, in the order the market cut
// lists them. Every hour's bars carry every one of these symbols.
export const SYMBOLS = Object.freeze(['CBBTC', 'FARTCOIN', 'JITOSOL', 'POPCAT', 'RAY', 'SOL', 'WETH', 'WIF']);

// What one unit of traded weight costs at an open, for a strategy that wants to model it (DESIGN.md "The market
// model"): the pool's fee by its venue unless the house names one (25 bps on the five Raydium Standard AMM v4 pools,
// 4 bps on the three Orca Whirlpools), 2 bps of slippage and the impact of a $10,000 trade on a constant-product pool
// as deep as the bar's open depth, its hops in series.
export const FEE_BPS = Object.freeze({ CBBTC: 4, FARTCOIN: 25, JITOSOL: 4, POPCAT: 25, RAY: 25, SOL: 25, WETH: 4, WIF: 25 });
export const SLIPPAGE_BPS = 2;
export const REFERENCE_TRADE_USDC = 10000;
