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
  butterfly arbitrage; strike convexity is checked directly below, on every snapshot.
- **Calendar arbitrage: no violations.** 146 consecutive-expiry pairs checked per currency on the
  k grid; total variance is non-decreasing in T at every grid point. (Executable violations would
  also have been flagged: w_ask(T2) < w_bid(T1).)

## Butterfly (strike convexity) check, all clean snapshots

`python -m scripts.check_butterfly`, function `butterfly_triplets` in `src/pricing/surface.py`.
Every clean snapshot from 2026-11-28 05:55 to 2026-12-09 03:00 UTC (440 per currency), every
expiry, every triplet of neighbouring cleaned strikes.

**Method.** Call prices in USD per coin from Black-76 at each strike's mid IV (bid and ask from
bid and ask IV), at one forward per (snapshot, expiry): the median `underlying_price`, since rows
of one snapshot differ by up to 2.8 bps (docs/data_notes.md) and convexity must be tested on a
single payoff curve. r = 0. Put rows enter as the call at the same IV (put-call parity). For
K1 < K2 < K3 and lambda = (K3 - K2) / (K3 - K1), no-arbitrage requires
B = lambda C(K1) + (1 - lambda) C(K3) - C(K2) >= 0 (the second divided difference of C in K,
times a positive factor). Three levels:
- **Mid violation:** B_mid < 0.
- **Beyond tick:** B_mid < -tol_tick. Deribit quotes are on a 0.0001 coin tick below 0.005 coin
  and 0.0005 at or above (observed on every quote of 2026-12-08). If each quote is the true price
  rounded to the tick, each mid is off by at most tick/2 and B_mid by at most
  tol_tick = F (lambda t1 + t2 + (1 - lambda) t3) / 2.
- **Executable:** lambda C1_ask + (1 - lambda) C3_ask - C2_bid < 0: buy the wings at the ask,
  sell the body at the bid and still receive money. Before fees.

**Result** (`results/vol_butterfly_summary.csv`; beyond-tick and executable rows in
`results/vol_butterfly_violations.csv`):

| | BTC | ETH |
|---|---|---|
| snapshots | 440 | 440 |
| triplets checked | 157,796 | 109,992 |
| mid violations | 18,328 (11.6%) | 7,069 (6.4%) |
| beyond tick rounding | 137 (0.09%) | 10 (0.01%) |
| executable before fees | 1 (exactly zero at the quotes, see below) | 0 |

- **Mid violations are common but tiny.** Every snapshot has at least one. Median B_mid is
  -$0.17 per coin (0.16 bps of F); 99.4% are within tick rounding. 94% (BTC) and 92% (ETH) sit in
  expiries over 30 days, median |k| at the middle strike 0.53. This fits long-dated wings where
  the true butterfly value between neighbouring strikes is smaller than one tick, so rounding
  can flip its sign. That reading is consistent with the numbers, not tested further.
- **Beyond tick: 147, all small multiples of the bound** (median 1.25x, max 6.2x). BTC 137 in 104
  of 440 snapshots, mostly 26Mar27 (70) and 24Sep27 (42); ETH 10 in 6 snapshots. The largest
  in dollars is BTC 24Sep27, K = 62k/64k/65k on 2026-11-30 07:10: B_mid = -$64 (10 bps of F),
  but buying that butterfly at the quotes costs +$180.
- **No executable butterfly arbitrage.** The one flagged triplet (BTC 25Dec26, K = 78k/80k/82k,
  2026-11-30 02:40) is exactly zero at the coin quotes: 0.5 x 0.0019 + 0.5 x 0.0011 - 0.0015 = 0.
  It shows as -$0.0065 only because the check prices all strikes at one F (60,531.02 vs 60,531.66
  in one row). Any fee makes it a loss.
- **Conclusion:** the cleaned mid surface is strike-convex up to tick rounding in 99.9% of
  triplets, and convex at the quotes everywhere. Mid-based fits (SVI, Phase 2) should not treat
  sub-tick convexity breaks in long-dated wings as signal.

## Future work
- **SVI fit per expiry** (raw SVI, w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + s^2))), fitted to
  mid total variance with weights from the bid/ask width, then checked for butterfly
  (Durrleman's g(k) >= 0) and calendar arbitrage. Not built. The checks in this document are
  model-free and run on the quotes, so they are the baseline an SVI fit has to match.
- Call-spread (monotonicity) bounds -1 <= dC/dK <= 0 are not checked systematically. One mid
  case was seen while reading the worst butterflies (BTC 25Jun27, 2026-11-28 07:10: C(140k) >
  C(135k) at the mids), inside the bid/ask.

## Limits of this view
- Single snapshot; the collector missed many slots on this day, so a time series of these
  metrics is not yet possible.
- Wings beyond |k| / sqrt(T) = 1.5 are cut by cleaning, so the short-dated smiles cover only
  about +-0.1 in k and the 25-delta points of the 1 to 3 day expiries sit close to that edge.
- Linear interpolation in k (and in delta) between quoted strikes; no parametric fit (SVI) yet.
- Calendar is checked on one snapshot, and only where both expiries are quoted at that k. The
  butterfly check covers all snapshots but only cleaned strikes; strikes removed by cleaning are
  not tested.
- Executable checks ignore fees and assume the full size is available at the quote (book
  summary has no sizes).
