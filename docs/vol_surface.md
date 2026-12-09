# Vol surface, 2026-12-09 snapshot

Produced by `python -m scripts.plot_vol_surface --date 2026-12-09` from the latest full cleaned
snapshot of the day per currency: BTC run 5720 and ETH run 5724, both at 00:55 UTC. Cleaning
is `src/clean/filters.py` (docs/data_notes.md, "Quote cleaning filters"), so only OTM quotes with
T >= 1 day and |ln(K/F)| / sqrt(T) <= 1.5 are used. Calculations are in `src/pricing/surface.py`.

This is **one snapshot at one moment**. Nothing here says how stable these shapes are over time.

Files in `results/`: `vol_smile.png`, `vol_atm_term.png`, `vol_rr_bf.png`,
`vol_surface_heatmap.png`, `vol_surface_metrics.csv` (per expiry numbers below),
`vol_calendar_violations.csv` (empty on this snapshot).

## Definitions
- k = ln(K/F), with F the row's own `underlying_price`. IV is the mid IV from the coin mid.
- ATM IV: the smile interpolated linearly in k at k = 0 (ATM-forward). Not the delta-neutral
  straddle strike. No extrapolation: NaN if k = 0 is not bracketed (it was for every expiry).
- 25-delta points: IV interpolated linearly in Black-76 forward delta (r = 0, each strike's delta
  at its own mid IV), using OTM calls for +0.25 and OTM puts for -0.25.
  RR25 = IV(25C) - IV(25P), BF25 = (IV(25C) + IV(25P)) / 2 - ATM IV.
- Calendar check: on the grid k = -1.0 to 1.0 step 0.05, total variance w = IV^2 T per expiry
  (linear in k, no extrapolation), compared between consecutive quoted expiries at each k.

## Per expiry (vol points)

| expiry | days | BTC ATM | BTC RR25 | BTC BF25 | ETH ATM | ETH RR25 | ETH BF25 |
|---|---|---|---|---|---|---|---|
| 10Dec26 | 1.3 | 80.5 | -14.5 | 3.7 | 82.8 | -11.3 | 4.4 |
| 11Dec26 | 2.3 | 84.3 | -16.1 | 3.6 | 86.1 | -13.8 | 3.2 |
| 12Dec26 | 3.3 | 82.8 | -15.6 | 2.6 | 84.8 | -14.1 | 3.7 |
| 18Dec26 | 9.3 | 77.0 | -14.7 | 2.3 | 81.0 | -15.0 | 3.1 |
| 25Dec26 | 16.3 | 73.2 | -16.6 | 2.2 | 77.3 | -14.4 | 2.4 |
| 29Jan27 | 51.3 | 68.1 | -14.7 | 1.4 | 72.2 | -11.6 | 1.1 |
| 26Feb27 | 79.3 | 66.2 | -14.5 | 0.8 | 71.2 | -10.7 | 0.9 |
| 26Mar27 | 107.3 | 65.3 | -14.2 | 0.6 | 70.5 | -9.7 | 0.9 |
| 25Jun27 | 198.3 | 63.0 | -13.3 | -0.1 | 69.4 | -8.0 | 0.5 |
| 24Sep27 | 289.3 | 62.3 | -12.5 | -0.6 | 69.2 | -7.6 | -0.1 |

## What the data shows
- **Skew direction: puts over calls at every expiry, both coins.** RR25 is negative at all 10
  expiries: BTC -12.5 to -16.6 vol points, ETH -7.6 to -15.0. On ETH the skew flattens steadily
  beyond 16 days (-14.4 to -7.6); on BTC it stays between -12.5 and -16.6 across the whole curve.
- **The smile minimum sits on the call side (k > 0) at every expiry, and moves further out with
  T.** The lowest quoted mid IV is at k = 0.03 (1d) rising to 0.52 (289d) for BTC, and 0.03 to
  0.53 for ETH. The put wing rises more steeply than the call wing (BTC 289d: about 95 vol at
  k = -1.2 vs about 68 at k = +1.3).
- **ATM term structure is downward sloping beyond 2 days, with a peak at the 2-day expiry.**
  BTC: 80.5 (1d), 84.3 (2d), then falling to 62.3 (289d). ETH: 82.8, 86.1, falling to 69.2. The
  1-day expiry is below the 2-day one in both coins. The data does not say why.
- **ETH ATM IV is above BTC at every expiry,** by 1.8 to 6.9 vol points; the gap is smallest at
  1 to 3 days (1.8 to 2.3) and widest at 289 days (6.9).
- **BF25 is positive and shrinks with T, turning slightly negative at the long end** (BTC 198d
  -0.1 and 289d -0.6, ETH 289d -0.1). A negative BF25 here means the two 25-delta points
  average below the ATM-forward vol, which can happen when the smile is close to linear between
  them and its minimum lies well to the right of k = 0, as it does here. It is not by itself a
  butterfly arbitrage; strike convexity was not tested in this step.
- **Calendar arbitrage: no violations.** 146 consecutive-expiry pairs checked per currency on the
  k grid; total variance is non-decreasing in T at every grid point. (Executable violations would
  also have been flagged: w_ask(T2) < w_bid(T1).)

## Limits of this view
- Single snapshot; the collector missed many slots on this day, so a time series of these
  metrics is not yet possible.
- Wings beyond |k| / sqrt(T) = 1.5 are cut by cleaning, so the short-dated smiles cover only
  about +-0.1 in k and the 25-delta points of the 1 to 3 day expiries sit close to that edge.
- Linear interpolation in k (and in delta) between quoted strikes; no parametric fit (SVI) yet.
- Butterfly (strike) arbitrage is not checked; calendar is checked only where both expiries are
  quoted at that k.
