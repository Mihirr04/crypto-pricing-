# Phase 2, step 1: training dataset

One row per option trade. Target: our implied vol from the trade price minus a trailing ATM
baseline. No model yet.

Build: `python -m src.features.vol_dataset --start 2025-11-28 --end 2026-12-09`.
Code: `src/features/forward.py`, `src/features/vol_dataset.py`. Output:
`data/phase2/vol_dataset.parquet` (gitignored, 3.78M rows, 366 MB) and `data/phase2/stage1.parquet`
(the same rows before the trailing fits; `--reuse-stage1` reruns only the fits). Report tables in
`results/phase2_*.csv`.

**No-lookahead rule.** Every value for a trade at time t uses only data with timestamp <= t.
Futures and perpetual prices "at t" are the last bar whose *last trade* is at or before t
(`last_trade_ts_ms`), never a bar that started before t but traded after it. The trailing fits use
only trades strictly before t, so a trade never enters its own baseline.

## Population

Option trades 2025-11-28 to 2026-12-09 05:05 UTC (`results/phase2_dataset_waterfall.csv`):

| step | BTC | ETH |
|---|---|---|
| all option trades | 3,916,935 | 1,799,459 |
| block trades | -73,184 | -20,811 |
| combo legs | -38,346 | -13,303 |
| liquidations | -18,950 | -13,975 |
| after expiry | -6 | 0 |
| T < 1 day | -745,315 | -471,732 |
| ITM at our forward | -377,666 | -164,828 |
| IV did not solve | -1 | 0 |
| **kept** | **2,663,467** | **1,114,810** |

- **T >= 1 day,** with T = (expiry - t) / 365 days. Same reason as the quote filter: near expiry,
  vega is tiny and the forward and settlement noise dominate the IV.
- **OTM side only** (puts K < F, calls K >= F, F our forward at t). An ITM trade's IV is
  ill-conditioned (deep ITM vega is near zero; docs/data_notes.md, IV validation) and, unlike
  quotes, a trade has no parity twin to replace it with. So ITM trades are dropped, not converted.

## Forward F_T(t)

Data_notes decision 1, with the SYN rule decided now.
- Perpetual price perp(t), and each dated future's price F_i(t0_i), t0_i = its last trade at or
  before t.
- Log-basis of future i: b_i = ln(F_i(t0_i) / perp(t0_i)). A future is usable if it has not
  expired and t - t0_i <= 1 h.
- Anchor at tau = 0: b_0 = ln(index(t) / perp(t)), with index(t) Deribit's index carried on the
  trade itself (known at t). At expiry the forward is the index, so this pins the short end.
- For an option expiry with time to expiry tau: b(tau) linear in tau between the nearest usable
  points on each side. An expiry with its own usable future lands exactly on its point. Beyond
  the longest usable future, the last segment is extended linearly (constant carry rate).
- **F_T(t) = perp(t) exp(b(tau)).** Equivalent to F_T(t0) perp(t) / perp(t0) for an own future.

Methods used across the dataset: own future 3,040,973 rows (80.5%), interpolated 734,728, extrapolated
2,416, anchor only 160. Basis age (t - t0): median 37 s, p90 546 s, p99 2,716 s. Perpetual
price age: median 1.2 s, p99 51 s.

**Validation against Deribit's own forward** (`underlying_price` on the live quote snapshots,
2026-11-28 to 2026-12-09, one row per snapshot and expiry with T >= 1 day;
`results/phase2_forward_check.csv`):

| ccy | method | n | median err (bps) | median abs (bps) | p99 abs (bps) |
|---|---|---|---|---|---|
| BTC | own | 5,199 | 0.15 | 1.4 | 7.4 |
| BTC | interp | 180 | 1.6 | 1.7 | 4.9 |
| BTC | extrap | 27 | -8.1 | 8.3 | 14.4 |
| ETH | own | 4,635 | -0.26 | 1.6 | 9.0 |
| ETH | interp | 746 | 1.8 | 2.4 | 9.3 |
| ETH | extrap | 25 | 3.9 | 8.1 | 13.7 |

**Changed after this check:** the first version extrapolated the basis flat beyond the longest
usable future and missed by a median -146 bps (BTC) and -123 bps (ETH). Linear extension brought
that to about 8 bps. The choice was made from this forward check only, before any target was
looked at; the extrapolated rows are 0.06% of the dataset. Interpolated forwards sit about
1.7 bps above Deribit's, a small bias that is not explained here.

## Implied vol and the cross-check

sigma = `implied_vol_coin(price, F, K, T)`, r_coin = 0, Black-76 on the coin price (verified
conversion, docs/data_notes.md). Our IV vs the IV Deribit reports on each trade: median abs
difference 0.056 vol points (BTC 0.049, ETH 0.080). Deribit's value is a cross-check only, never a
feature or target.

## Baseline, target and features

Parameters fixed before computing any target (top of `src/features/vol_dataset.py`).

- **Baseline ATM IV** (per currency and expiry). Pool: population trades in [t - 1 h, t) with
  |k| / sqrt(T) <= 0.5. OLS fit sigma = a + b k; baseline = a, the fitted IV at k = 0
  (ATM-forward). Requires at least 2 pool trades with k < 0 and 2 with k >= 0, so a is an
  interpolation; otherwise **missing**. Each pool trade uses its own k and IV, computed at its own
  time. Why a line and not the two nearest trades: single trade IVs carry bid/ask bounce, and
  the fit averages it.
- **Target** = sigma_trade - baseline (decimal vol). Missing when the baseline is.
- **k = ln(K / F)**, with F our forward at t.
- **T** in years, ACT/365.
- **Trailing realized vol** of the perpetual: g = floor(t / 5 min) * 5 min, prices p_j at
  g - 5j min (last trade at or before each mark), r_j = ln(p_j / p_{j+1}) for j = 0..287 (24 h),
  RV = sqrt(365 * sum r_j^2). No mean subtracted (mean 5-minute return is negligible). Missing if
  a mark has no price: only in the first 24 h of bar data (2025-11-28 and 38 trades on
  2025-11-29, 0.44% of rows).
- **Trailing 25-delta risk reversal** (per expiry). Pool: population trades in [t - 4 h, t).
  sigma_25C = OLS fit of IV on Black-76 forward delta for OTM calls with delta in [0.10, 0.40],
  evaluated at 0.25; sigma_25P the same for OTM puts with delta in [-0.40, -0.10], at -0.25. Each
  needs at least 2 trades on each side of +-0.25. RR25 = sigma_25C - sigma_25P. The window is longer
  than for ATM because 25-delta trades are sparser and the skew is used as a slow shape feature,
  not as the target's reference.
- **Trailing smile benchmark** (step 2, parameters fixed before any evaluation). Pool:
  population trades of the same expiry in [t - 1 h, t), all moneyness. Least squares
  sigma = a + b k + c k^2 via the normal equations (window sums from cumulative sums).
  `smile_iv` = the fit at the trade's own k. Requires at least 8 pool trades, condition number of
  the 3x3 normal matrix below 1e10, and the trade's k inside [min k, max k] of the pool
  (interpolation only: a parabola extrapolated into the wings is meaningless). `smile_resid` =
  sigma_trade - smile_iv. One rule was added after looking at the fits (before any evaluation):
  33 of 3.1M fits fell outside the IV solver's bracket [0.1, 500] vol points (29 at or below 0),
  and a prediction outside it is treated as none. Rows with a smile prediction: 3,116,289 (82.5%).
- **Taker direction:** +1 if the taker bought, -1 if sold. Trade prices sit near the ask for buys
  and near the bid for sells, so this explains part of the target by itself.

Also stored (not features): trade price, amount, F, forward method, basis and perpetual age,
index, our IV, delta, n_atm (pool size of the ATM fit), sigma_25C, sigma_25P, Deribit IV.

## Tests (`tests/test_forward.py`, `tests/test_vol_dataset.py`)

- Forward: hand-computed cases for own, interpolated, anchored, extrapolated and stale futures,
  and a bar that started before t but last traded after t is not used.
- Trailing OLS and realized vol match naive loop implementations.
- **No lookahead:** for a sample of trades, the whole pipeline is rerun on inputs truncated to
  what was known at t (option trades strictly before t plus the trade itself, bars with last
  trade at or before t), and every feature and the target must match the full run exactly. Run on
  synthetic data and on a real day (ETH, 2026-06-15 12:00 to 14:00 UTC; skipped without the
  database).
- **Own-trade leakage:** changing a trade's own price changes its IV and target but not its
  baseline or RR25. Truncation alone cannot catch this, because the trade itself survives the
  truncation.
- The smile benchmark is in the same truncation and own-trade checks, and matches a naive
  `np.polyfit` loop, including NaN outside the pool's k range.
- These tests were checked to fail on planted bugs: bar prices keyed on bar start instead of
  last trade (caught by both truncation tests), a trailing ATM window that includes t (caught by
  the naive-fit and own-trade tests), and a smile window that includes t (caught by the naive
  quadratic, own-trade and real-day truncation tests).

## Results

**Rows and missing values** (`results/phase2_dataset_summary.csv`):

| | all | BTC | ETH |
|---|---|---|---|
| rows | 3,778,277 | 2,663,467 | 1,114,810 |
| missing baseline (and target) | 26.5% | 19.6% | 43.2% |
| missing RR25 | 23.9% | 18.8% | 36.2% |
| missing realized vol | 0.44% | 0.43% | 0.48% |
| rows with a target | 2,775,286 | 2,142,610 | 632,676 |

**Target distribution** (vol points):

| | median | p25 | p75 | IQR | p1 | p99 |
|---|---|---|---|---|---|---|
| all | 0.81 | -1.47 | 6.97 | 8.44 | -9.57 | 61.4 |
| BTC | 0.68 | -1.62 | 6.75 | 8.37 | -9.91 | 60.8 |
| ETH | 1.25 | -1.03 | 7.67 | 8.70 | -8.39 | 62.8 |

**By scaled moneyness k / sqrt(T)** (`results/phase2_target_by_moneyness.csv`), median and IQR
of the target in vol points:

| k / sqrt(T) | BTC n | BTC median | BTC IQR | ETH n | ETH median | ETH IQR |
|---|---|---|---|---|---|---|
| <= -1.0 | 157,318 | 29.3 | 21.7 | 61,131 | 27.0 | 21.5 |
| -1.0 to -0.5 | 240,829 | 10.9 | 6.3 | 74,011 | 8.4 | 6.4 |
| -0.5 to -0.2 | 292,836 | 3.5 | 3.2 | 77,336 | 2.4 | 3.1 |
| -0.2 to 0.2 | 604,336 | -0.51 | 1.96 | 143,711 | -0.43 | 1.84 |
| 0.2 to 0.5 | 414,959 | -2.3 | 2.4 | 106,660 | -1.4 | 2.4 |
| 0.5 to 1.0 | 280,004 | -0.62 | 5.6 | 101,894 | -0.13 | 4.8 |
| > 1.0 | 152,328 | 13.1 | 17.4 | 67,933 | 11.2 | 17.4 |

Feature ranges (p1 / median / p99): baseline ATM IV 22.7 / 45.7 / 107.0 vol points; RR25 -29.7 /
-5.6 / 4.8; realized vol 14.8 / 48.6 / 195.3; T 1.0 / 11.0 / 303 days; 52.4% of trades are taker
buys. ATM fits use a median 31 trades (p1 5, p99 372).

**What the data shows.**
- **The target is mostly the smile.** Its median by moneyness traces the same shape as the quote
  surface (docs/vol_surface.md): high in the put wing, a minimum on the call side
  (k / sqrt(T) 0.2 to 0.5), rising again in the far call wing. The near-ATM bucket is tight (IQR
  about 2 vol points). The wide right tail (p99 61) is the far wings.
- **Missing baseline is not random.** ETH misses more than BTC (43% vs 20%), every month, and the
  share rises in quieter months (BTC 15% in Jan to Feb 2026, 23 to 26% from Jul to Nov; ETH up to
  57% in Jul 2026). Wing buckets miss more than near-ATM ones for ETH. Dropping rows without a
  target therefore over-weights busy periods and BTC.

**Baseline coverage sensitivity** (`results/phase2_baseline_coverage.csv`; share missing, the
fixed choice in bold):

| window | min trades each side | BTC | ETH | all |
|---|---|---|---|---|
| **1 h** | **2** | **19.6%** | **43.2%** | **26.5%** |
| 1 h | 1 | 11.2% | 28.4% | 16.3% |
| 2 h | 2 | 8.1% | 25.4% | 13.2% |
| 2 h | 1 | 4.2% | 15.0% | 7.4% |
| 4 h | 2 | 2.7% | 12.2% | 5.5% |
| 4 h | 1 | 1.3% | 6.6% | 2.9% |

The 1 h window was kept as fixed in advance. A longer window keeps more rows but lets the baseline
lag the ATM level, which moves into the target. Not tuned on the target.

## Step 2: evaluation harness and non-ML benchmarks

`python -m src.models.evaluation` (`src/models/evaluation.py`, tests in `tests/test_evaluation.py`).
Tables: `results/phase2_eval_{overall,by_currency,by_moneyness,by_expiry,by_month,coverage}.csv`.

**Protocol.**
- **Models predict the trade's IV** (decimal; NaN = no prediction). Benchmarks: `flat_atm`
  (sigma_hat = trailing ATM baseline) and `trailing_smile` (sigma_hat = smile_iv). Neither is
  fitted; the harness still builds the splits so a trained model plugs in unchanged.
- **Splits:** expanding walk-forward by calendar month (UTC). Test month m = rows with t in m;
  train = rows with t < start(m) - 1 day. The 1-day embargo covers the longest trailing input
  (24 h realized vol). The first month (2025-11) is never tested; test months 2025-12 to 2026-12.
- **Errors, prediction minus market:** vol points (sigma_hat - sigma) x 100; coin, Black-76 price
  at sigma_hat with our F, T, K (r = 0) divided by F, minus the trade price; USD = coin error x F.
  MAE, median absolute error and mean error (bias).
- **Common rows only:** models are compared on test rows where every model has a prediction.
  Coverage per model is reported separately.

**Coverage** (share of 3,749,566 test rows with a prediction):

| | flat_atm | trailing_smile | both (compared) |
|---|---|---|---|
| BTC | 80.5% | 86.6% | 75.0% (1,984,309 rows) |
| ETH | 56.8% | 72.8% | 51.3% (566,720 rows) |

**Overall, on the 2,551,029 common rows:**

| model | MAE (vp) | median abs (vp) | bias (vp) | MAE (1e-4 coin) | median abs (1e-4 coin) | BTC MAE (USD) | ETH MAE (USD) |
|---|---|---|---|---|---|---|---|
| flat_atm | 6.69 | 2.71 | -4.47 | 17.6 | 9.3 | 128.0 | 2.84 |
| trailing_smile | 1.57 | 0.76 | -0.19 | 5.8 | 2.8 | 40.8 | 1.09 |

By currency (vp, MAE / median abs): BTC flat 6.68 / 2.75, smile 1.53 / 0.73; ETH flat 6.73 / 2.54,
smile 1.71 / 0.87. USD errors are only comparable within a currency (BTC is about 30 times ETH in
price).

**By moneyness** (k / sqrt(T); MAE in vol points, flat -> smile):

| bucket | BTC | ETH |
|---|---|---|
| <= -1.0 | 36.4 -> 3.81 | 31.2 -> 3.50 |
| -1.0 to -0.5 | 11.5 -> 1.81 | 9.22 -> 1.74 |
| -0.5 to -0.2 | 3.98 -> 1.19 | 3.21 -> 1.35 |
| -0.2 to 0.2 | 1.40 -> 1.01 | 1.46 -> 1.33 |
| 0.2 to 0.5 | 2.76 -> 1.10 | 2.25 -> 1.24 |
| 0.5 to 1.0 | 4.02 -> 1.59 | 3.53 -> 1.47 |
| > 1.0 | 17.8 -> 3.35 | 15.6 -> 2.99 |

**By expiry** (MAE in vol points, flat -> smile; MAE in 1e-4 coin for the smile):

| T (days) | BTC vp | BTC smile coin | ETH vp | ETH smile coin |
|---|---|---|---|---|
| 1 to 7 | 8.08 -> 2.12 | 4.0 | 7.81 -> 2.19 | 4.1 |
| 7 to 30 | 6.15 -> 1.42 | 6.5 | 5.63 -> 1.23 | 5.8 |
| 30 to 90 | 5.87 -> 0.99 | 7.7 | 4.84 -> 0.81 | 6.7 |
| over 90 | 4.31 -> 0.65 | 9.8 | 3.67 -> 0.66 | 11.4 |

**By test month** (both currencies; smile MAE in vol points): 2025-12 1.16, 2026-01 0.99, 02 2.36,
03 1.36, 04 1.05, 05 0.97, 06 1.55, 07 0.89, 08 1.56, 09 1.27, 10 1.31, 11 2.06, 12 5.16. The
flat baseline is worse than the smile in every month.

**What the results show.**
- **The trailing smile beats the flat baseline in every currency, moneyness bucket, expiry bucket
  and month,** by 4.3x in MAE overall. Expected, since the flat baseline's error contains the
  whole smile (its bias is -4.5 vp: wing IVs sit above ATM, and the wings dominate its MAE).
- **Near the money the two are close** (BTC 1.40 vs 1.01, ETH 1.46 vs 1.33 MAE). That is the bucket
  where any model gains least, and the most traded one.
- **In vol points the smile is worst at short expiries; in price it is the opposite.** Short-dated
  vega is small, so a given price error is many vol points. Errors in the long expiries are under
  0.7 vp but about 10e-4 coin. A model ranked on vol points and one ranked on price can disagree.
- **The smile is unbiased overall (-0.19 vp) but low in the put wing beyond k / sqrt(T) = -0.5
  and the call wing beyond 1.0** (-1.0 to -1.8 vp; the 0.5 to 1.0 call bucket is near 0): a
  parabola fitted over a 1 h pool is too flat for the far-wing curvature.
- **December 2026 (1st to 9th) is the worst month, 5.16 vp,** and the reason is in the data, not
  the pipeline. 3 to 5 December was a volatility event: daily median 24 h realized vol went from
  52 to 238, median ATM IV from 46 to 102, and the trade count was 3 to 6 times normal. Data
  quality held (median gap between our IV and Deribit's 0.10 to 0.15 vp, perpetual price age
  p99 at most 5 s). The daily smile MAE was 3.7, 7.9 and 6.9 vp on those days; a 1 h trailing fit
  lags a surface that moves that fast. 2026-11-21 shows the same on a smaller scale (5.0 vp).
- **The error floor is unknown.** A trade's price includes the spread, and there are no
  historical quotes to measure it, so part of the smile's 0.76 vp median error (2.8e-4 coin) is
  bid/ask bounce no model can remove.

**Bar for a neural network:** beat `trailing_smile` on the common rows: MAE 1.57 vp, median
0.76 vp, 5.8e-4 coin, and show where (by bucket and month), not only overall.

## Weak points (as an interviewer would see them)
- **The flat-ATM target is mostly the smile shape.** Step 2 makes this concrete: a trailing
  parabola removes 76% of the flat baseline's MAE. A neural network should be judged against the
  trailing smile, and the smile residual (`smile_resid`) is the more honest target for a
  "correction" model. Which target to train on is a Phase 2 step 3 decision.
- **Trade prices carry the bid/ask spread.** Taker direction captures its sign, not its size.
- **The OTM filter uses our own F,** so near the money a forward error can move a trade across
  the ATM line (a 2 bps error moves k by 0.0002).
- **Interpolated forwards have a 1.7 bps upward bias** vs Deribit's (validated only on the 11 days
  of live quotes, where SYN expiries are few: 926 snapshot-expiries).
- **Realized vol uses the perpetual,** not the index; the two differ by the funding-driven basis.
- **Missing targets are concentrated** in ETH, wings and quiet months (above).
