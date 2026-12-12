# Phase 2: training dataset, benchmarks, MLP vol correction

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

## Step 3: noise floor, ridge and MLP

**Decisions (2026-12-09).** Primary target: `smile_resid`; the models predict a correction to
the trailing smile, sigma_hat = smile_iv + f(x). Secondary: an MLP on raw IV without the smile
(`mlp_only`).

### Noise floor (`python -m scripts.noise_floor`, `results/phase2_noise_floor.csv`)

Half the quoted spread, h = (ask IV - bid IV) / 2, for clean OTM quotes of the live period
(2026-11-28 05:55 to 2026-12-09, 312,627 quotes). A trade at the bid or the ask sits about h from
the mid IV, so no model of the mid can beat h on such trades. Compared with the smile's absolute
error on trades (median, vol points):

| bucket | BTC h | BTC smile, live | BTC smile, year | ETH h | ETH smile, live | ETH smile, year |
|---|---|---|---|---|---|---|
| k/sqrt(T) <= -1.0 | 1.14 | 5.05 | 1.87 | 1.19 | 4.03 | 1.58 |
| -1.0 to -0.5 | 0.66 | 2.35 | 0.98 | 0.89 | 2.10 | 0.87 |
| -0.5 to -0.2 | 0.40 | 1.76 | 0.66 | 0.45 | 1.79 | 0.69 |
| -0.2 to 0.2 | 0.34 | 1.41 | 0.51 | 0.42 | 1.42 | 0.74 |
| 0.2 to 0.5 | 0.33 | 1.09 | 0.55 | 0.38 | 0.97 | 0.59 |
| 0.5 to 1.0 | 0.46 | 1.73 | 0.76 | 0.48 | 1.07 | 0.67 |
| > 1.0 | 0.80 | 3.31 | 1.37 | 0.75 | 2.66 | 1.00 |
| T 1 to 7 days | 1.17 | 3.68 | 1.16 | 1.44 | 2.88 | 1.22 |
| T 7 to 30 days | 0.62 | 2.75 | 0.69 | 0.68 | 1.45 | 0.54 |
| T 30 to 90 days | 0.40 | 1.13 | 0.39 | 0.46 | 0.63 | 0.33 |
| T over 90 days | 0.34 | 0.98 | 0.21 | 0.42 | 0.63 | 0.21 |

- **Over the live period the smile's median error is 1.4 to 4.4 times the median half-spread
  in every bucket** (lowest for ETH 30 to 90 days, 1.4; highest for the BTC far put wing, 4.4). The live period contains the 3 to 5
  December volatility event, so this is a stressed sample.
- **Over the whole year the smile's median error is 0.5 to 1.7 times the live half-spreads,**
  closest near ATM and lowest at long expiries (0.2 vp vs 0.34 to 0.42). But the spreads are from
  11 days only and the errors from 12 months; spreads were not observed outside the live period,
  so the year comparison is indicative only. Taken together: outside stress, a trade-level model
  has little room near ATM and at long expiries before it hits bid/ask bounce; most room is in
  the wings, short expiries and fast markets.
- Quotes and trades are different samples (every strike per snapshot vs where trading happens).

### Models and fixed hyperparameters (`src/models/vol_models.py`)

All fixed on 2026-12-09 before any step 3 test result was computed.

- **Inputs** (14): k, k/sqrt(T), T, baseline ATM IV, smile coefficients a, b, c (sigma = a + b k
  + c k^2, stored by the dataset build), 24 h realized vol, RR25, taker direction, ETH flag, and
  missing flags for baseline, RR25 and realized vol. `mlp_only` drops a, b, c (11 inputs).
- **Scaling:** mean and std per input from the training rows only; z = (x - mean) / std, missing
  -> 0 (the training mean), clipped to +-10 (a near-degenerate parabola gives extreme
  coefficients).
- **Targets in vol points.** Residual models: y = smile_resid x 100, prediction smile_iv + y_hat,
  trained on rows with a smile, NaN where there is no smile. `mlp_only`: y = IV x 100.
- **Ridge (`smile_ridge`):** beta = (Z'Z + alpha I)^-1 Z'(y - mean y), alpha = 1.0 on
  standardized inputs (n is 10^4 to 10^6, so close to OLS). Fitted on the whole training fold.
- **MLP (`smile_mlp`, `mlp_only`):** 3 hidden layers 64-64-32, SiLU, linear output; Huber loss
  with delta = 1 vol point on y - mean(y); AdamW, learning rate 1e-3, weight decay 1e-4; batch
  4096; at most 30 epochs; early stopping with patience 3 on the validation Huber loss, best
  weights restored. Validation = the last 10% of the training fold by time; the MLP trains on
  the first 90%. Seeds 0, 1, 2 for every fold (initial weights and shuffling).
- **Seed variation and the MLP-vs-ridge test:** metrics are reported as mean and std over the 3
  seeds. The MLP's gain over ridge is said to exceed seed variation only if every seed beats
  ridge and the mean gain is more than 2 seed standard deviations. Checked overall, by currency,
  by month and by currency and moneyness, for MAE (vp), median abs error (vp) and MAE (coin).
- **Harness:** unchanged protocol (monthly expanding walk-forward, 1-day embargo, common rows,
  coverage separately). December 2026 is also reported on its own.

Tests (`tests/test_vol_models.py`): design columns and flags; scaling uses training statistics
only and clips; changing every test row (features and targets) leaves a fitted ridge and MLP
unchanged; ridge recovers a linear residual; residual models give NaN without a smile; the MLP
learns a nonlinear residual, is identical for the same seed, and validates on the latest 10% by
time even when rows arrive shuffled.

### Running step 3 (`python -u -m src.models.step3`)

The first full run (2026-12-09) ran out of memory while fitting June 2026, after six test
months, and saved nothing. The run was rebuilt to bound memory and to resume; **no
hyperparameter and no part of the protocol changed.**

- **Cache:** the 14 inputs as one float32 matrix, plus t, smile_resid, iv, smile_iv, all rows
  sorted by t (stable sort), written once per dataset version to `data/phase2/step3/`. Targets
  stay float64 (30 MB each) so fits are bit-identical to the in-process code.
- **Folds are slices.** With rows sorted by t, train = the prefix with t < month start - 1 day
  and the test month is a contiguous block, so both are views of a memory-mapped file. The one
  full-size copy per fit is the scaled training window (float32); MLP batches index into it.
  Ridge sums Z'Z and Z'y over row chunks instead of building a float64 Z.
- **One subprocess per (month, model, seed)**, so all memory goes back to the OS after each
  fit. Each finished fit is saved at once (predictions, then a metadata file as the completion
  marker); a rerun skips finished fits. The save folder is keyed on the hyperparameters, the
  dataset version, the embargo and the training cap, so saved fits are never reused under
  other settings.
- **Peak memory per fit** is logged and written to `results/phase2_step3_fits.csv` with
  epochs, validation loss and training rows.
- **Checks.** `tests/test_step3.py`: the array path gives the same epochs, validation loss and
  predictions as the DataFrame path on time-shuffled data; folds match `monthly_splits`; resume
  logic. Rerunning 2025-12 `smile_mlp_s0` reproduced the failed run's log (6 epochs, validation
  loss 0.3778); 2026-01 gave 6 epochs and 0.3760 vs 0.3761 logged (the model file was edited
  after that run, so exact identity with it cannot be confirmed).
- **Memory:** a probe of the largest fold (2026-12, 3.63M training rows, one epoch) peaked at
  1.17 GB for the MLPs and 0.9 GB for ridge. **No training cap is applied**: every fold trains
  on its full expanding window. (`--max-train-rows N` exists, to train every model on the N
  most recent rows of each window if memory ever requires it; it was not used.)
- **Run record** (`results/phase2_step3_fits.csv`): 91 fits (13 test months x ridge + 3
  `smile_mlp` + 3 `mlp_only`). Peak memory 0.51 to 1.21 GB. MLP early stopping at 4 to 30 epochs
  (median 13 for `smile_mlp`, 11 for `mlp_only`); one fit (2026-02 `smile_mlp_s2`) hit the
  30-epoch cap. Wall-clock seconds are not comparable across fits (one 2026-07 fit logs 13.6 h,
  which reflects the machine pausing, not compute).

### Step 3 results

Same protocol as step 2: 13 monthly test folds (2025-12 to 2026-12, December 1 to 9 only),
common rows only (2,551,029 trades where every model has a prediction). MLP numbers are the
mean over seeds 0, 1, 2, with the seed std in brackets. Files: `results/phase2_eval_*_seedagg.csv`
(seed-aggregated), `results/phase2_eval_*.csv` (per seed), `results/phase2_eval_mlp_vs_ridge.csv`,
`results/phase2_eval_december*.csv`.

**Overall**

| model | MAE (vp) | median (vp) | bias (vp) | MAE (coin) | MAE (USD) |
|---|---|---|---|---|---|
| flat_atm | 6.69 | 2.71 | -4.47 | 1.76e-3 | 100.2 |
| trailing_smile | 1.57 | 0.76 | -0.19 | 5.84e-4 | 32.0 |
| smile_ridge | 1.58 | 0.78 | -0.05 | 5.98e-4 | 32.8 |
| smile_mlp | **1.45** (0.02) | **0.70** (0.004) | -0.09 | **5.51e-4** (9e-6) | **29.3** |
| mlp_only | 2.53 (0.25) | 1.12 (0.02) | -0.02 | 1.06e-3 | 58.9 |

- **`smile_mlp` beats the step 2 bar** (the trailing smile) by 0.12 vp MAE (7.8%), 0.06 vp median
  (8.0%) and 3.3e-5 coin (5.7%). Every seed beats the smile and ridge overall, and the gain over
  ridge exceeds the seed-noise rule (mean gain more than 2 seed std, every seed positive) for all
  three metrics.
- **The gain is small next to the problem's scale.** It is 0.06 vp at the median, while the median
  half-spread is 0.33 to 0.46 vp near ATM (noise floor above). The MLP closes a fraction of the
  smile-to-spread gap, not most of it.
- **Ridge does not help.** A linear correction on the same inputs removes most of the smile's
  bias (-0.19 to -0.05 vp) but its MAE is slightly worse than the smile's. Whatever the MLP adds is
  nonlinear (interactions of k, T and the smile coefficients) or comes from the robust Huber loss
  (ridge is fitted by least squares and is pulled by wing outliers). This step does not separate
  the two; a linear model with Huber loss would.
- **`mlp_only` does not replace the smile.** Without the smile coefficients the MLP is 61% worse
  than the trailing smile on MAE, with large seed variation (2.28 to 2.78 vp). It is still 62%
  better than the flat baseline, so it learns a smile from k, T and RR25, but not as well as a
  parabola fitted to the last trades. Its first fold (2025-12, 23k training rows) is 7.4 vp.

**By month (MAE vp; "pass" = every seed beats the reference and the mean gain exceeds 2 seed std)**

| month | smile | ridge | smile_mlp | gain vs smile | pass vs smile | pass vs ridge |
|---|---|---|---|---|---|---|
| 2025-12 | 1.16 | 1.17 | 1.16 | 0.00 | no | yes |
| 2026-01 | 0.99 | 1.00 | 0.97 | 0.02 | no | no |
| 2026-02 | 2.36 | 2.37 | 2.35 | 0.00 | no | no |
| 2026-03 | 1.36 | 1.40 | 1.07 | 0.30 | yes | yes |
| 2026-04 | 1.05 | 1.05 | 0.91 | 0.14 | yes | yes |
| 2026-05 | 0.97 | 0.97 | 0.84 | 0.14 | yes | yes |
| 2026-06 | 1.55 | 1.55 | 1.20 | 0.35 | yes | yes |
| 2026-07 | 0.89 | 0.91 | 0.75 | 0.14 | yes | yes |
| 2026-08 | 1.56 | 1.57 | 1.37 | 0.20 | yes | yes |
| 2026-09 | 1.27 | 1.27 | 1.12 | 0.15 | yes | yes |
| 2026-10 | 1.31 | 1.31 | 1.13 | 0.18 | yes | yes |
| 2026-11 | 2.06 | 2.07 | 1.77 | 0.29 | yes | yes |
| 2026-12 | 5.16 | 5.15 | 5.62 | **-0.47** | no | no |

The "vs smile" column applies the same rule as the pre-registered ridge test, computed from
`results/phase2_eval_by_month.csv`; it was not part of the plan fixed on 2026-12-09.

- **No gain in the first three folds** (training windows of 23k to 719k rows). From 2026-03 on
  (1.16M+ rows) the MLP beats the smile in every month by 0.14 to 0.35 vp MAE, consistently across
  seeds, and on the median and coin MAE too (median fails only in 2026-09).
- **December 2026 is a clear failure.** The MLP is worse than the smile by 0.47 vp MAE and 0.27
  vp median, and its seeds disagree (std 0.21 vp vs about 0.005 in calm months). The month
  contains the 3 to 5 December vol event, and every model's error is 2.5 to 3 times its usual
  level.

**December 2026 by currency (MAE vp / median vp)**

| | smile | ridge | smile_mlp | bias smile | bias smile_mlp |
|---|---|---|---|---|---|
| BTC (82,865 trades) | 5.18 / 2.38 | 5.18 / 2.39 | 5.79 / 2.77 | -0.92 | -2.43 |
| ETH (19,324 trades) | 5.04 / 2.19 | 5.01 / 2.18 | 4.91 / 2.03 | -1.34 | -1.44 |

The failure is BTC. The BTC MLP has a -2.4 vp bias (bias = prediction minus market, so it predicts IV too low, where the smile is
-0.9) and is worse than the
smile in the near-ATM and put buckets (BTC k/sqrt(T) in (-0.2, 0.2]: 4.47 vs 3.48 vp MAE). A
reading, not tested: the MLP applies corrections learned in calm months (e.g. as a function of
24 h realized vol or RR25) to inputs far outside their training range, while the smile, refitted
on the last trades, adapts. The inputs are clipped at +-10 std, which bounds but does not prevent
this. ETH in December is slightly better than the smile.

**By bucket (all months, MAE vp)**

- **BTC:** the MLP beats ridge in every moneyness bucket, by 0.06 to 0.23 vp, and passes the
  seed rule in all seven. Largest gains on OTM calls (0.2 to 1.0: 0.18 to 0.23 vp).
- **ETH:** smaller gains (0.03 to 0.20 vp) and three of seven buckets fail the seed rule
  ((-1.0, -0.5], (-0.5, -0.2], (0.5, 1.0]). On coin MAE the ETH gain overall fails the rule.
- **Coin MAE by bucket:** the gain in coin terms is in BTC near ATM and OTM calls and ETH near
  ATM and (0.2, 0.5]. In the far wings the MLP is no better or slightly worse in coin than ridge,
  though better in vol points: wing vega is small, so vol-point gains there are worth little in
  price.
- **By expiry:** gains are largest at 1 to 30 days (BTC 0.15 to 0.18 vp vs smile) and close to
  zero beyond 90 days, where the MLP is worse than the smile on the median (BTC 0.275 vs 0.246).
  This matches the noise floor: little room at long expiries.

**Conclusion for step 3.** On the full walk-forward test the smile-residual MLP beats both the
trailing smile and a ridge correction, by about 8% in MAE and median vol error and 6% in coin, and
the gain is larger than seed variation. The gain appears only once the training window passes
about 1M trades, is concentrated in BTC, short expiries and OTM calls, and reverses in the one
stressed month in the sample. A desk would not trust this correction in a vol event without a
regime guard (fall back to the smile when inputs leave their training range). Raw-IV MLP
(`mlp_only`) is not competitive.

## Step 4: ablation and fallback guard (added 2026-12-10, after the step 3 results)

Both were specified after the step 3 results were seen. Same harness, same common rows
(2,551,029 trades; adding the models changed no existing number). Run: `python -u -m
src.models.step3` (resumes; the 91 step 3 fits were reused, 39 new fits). Files:
`results/phase2_eval_mlp_vs_huberlin.csv`, `results/phase2_eval_huberlin_vs_ridge.csv`,
`results/phase2_guard_thresholds.csv`, and new rows in every `results/phase2_eval_*.csv`.

### Ablation: smile + linear model with Huber loss (`smile_huberlin`)

**Question.** `smile_mlp` beat `smile_ridge`, but they differ in two ways: the MLP is nonlinear
and is trained with Huber loss (by AdamW, with early stopping), ridge is linear least squares.
Which one gives the gain?

**Model** (`vol_models.ablation_models`): the step 3 MLP with no hidden layers,
y_hat = y0 + w'z + b, minimizing mean Huber_1vp(y - y_hat). Everything else is identical to
`smile_mlp`: the 14 inputs, training-only scaling, AdamW (lr 1e-3, weight decay 1e-4), batch
4096, at most 30 epochs, patience 3 on the last 10% by time, seeds 0, 1, 2. So `smile_mlp` vs
`smile_huberlin` isolates the nonlinearity, and `smile_huberlin` vs `smile_ridge` isolates the
loss (plus the optimizer, early stopping and weight decay that come with it).

**Seed rule with seeds on both sides** (`evaluation.gain_vs`): every MLP seed must beat every
linear seed, and the mean gain must exceed 2 x sqrt(sd_mlp^2 + sd_lin^2), the seed std of one
seed-vs-seed difference. With a single-seed reference (ridge) this is exactly the step 3 rule.

**Fits.** Early stopping at 4 to 30 epochs (median 7). In the first fold (2025-12, 19k training
rows, about 5 optimizer steps per epoch) two of three seeds hit the 30-epoch cap, so that fold is
probably underfit: its MAE is 1.21 vp vs 1.17 for ridge. Every other fold stopped early.

| model | MAE (vp) | median (vp) | MAE (coin) |
|---|---|---|---|
| trailing_smile | 1.573 | 0.762 | 5.84e-4 |
| smile_ridge | 1.581 | 0.780 | 5.98e-4 |
| smile_huberlin | 1.576 (0.003) | 0.768 (0.003) | 5.87e-4 |
| smile_mlp | 1.450 (0.021) | 0.701 (0.004) | 5.51e-4 |

| comparison | gain MAE (vp) | passes | gain median (vp) | passes | gain coin | passes |
|---|---|---|---|---|---|---|
| smile_mlp vs smile_huberlin | 0.125 | yes | 0.067 | yes | 3.7e-5 | yes |
| smile_huberlin vs smile_ridge | 0.006 | no | 0.012 | yes | 1.0e-5 | yes |
| (step 3) smile_mlp vs smile_ridge | 0.131 | yes | 0.079 | yes | 4.7e-5 | yes |

- **The gain is the nonlinearity.** Of the MLP's 0.131 vp MAE gain over ridge, 0.006 vp (about
  4%) comes with the Huber loss and 0.125 vp with the hidden layers. The MLP vs Huber-linear gain
  passes the seed rule overall, for BTC and ETH in vol points, and in coin for BTC (ETH coin
  fails, as it did vs ridge).
- **No linear correction helps.** Least squares or Huber, a linear function of these 14 inputs
  added to the smile is within 0.01 vp of the smile itself. The Huber version does slightly
  better than ridge near ATM and on near OTM calls and slightly worse in the far wings (the
  Huber loss down-weights large wing errors), which nets to almost nothing.
- **By month,** MLP vs Huber-linear passes in exactly the months MLP vs smile passed:
  2026-03 to 2026-11 on MAE and coin (median fails in 2026-09); not in the first three folds and
  not in December (gain -0.47 vp).
- **By bucket,** the MLP beats Huber-linear on MAE in every BTC moneyness bucket (0.08 to 0.24
  vp) and in 4 of 7 ETH buckets; in coin the gain passes only in BTC (-0.5, 0.5].

### Fallback guard (`src/models/guard.py`, `smile_mlp_guard`)

**Not an out-of-sample test.** The guard was designed on 2026-12-10, after the step 3 results
showed the MLP failing in December 2026. Its December numbers measure how well a rule chosen
with knowledge of December fits December. The rest of the sample was also seen before the guard
was chosen (step 3 reported all months), so no month here is a clean test of the guard.

**Rule.** Per fold, q_rv and q_atm are the 99th percentiles of `rv_24h` and `baseline_atm_iv`
over the fold's training rows with a target (BTC and ETH pooled, as the MLP is). A test trade
uses the trailing smile if rv_24h > q_rv or baseline_atm_iv > q_atm, else `smile_mlp`. Missing
inputs never fire it. Both inputs are trailing features known at trade time, so there is no
lookahead. One setting only: the 99th percentile was not tuned. Post-processing, no refit; one
guarded series per MLP seed.

**When it fires** (share of test trades with a smile, `results/phase2_guard_thresholds.csv`):

| test month | q_rv | q_atm | BTC | ETH |
|---|---|---|---|---|
| 2025-12 | 0.58 | 0.69 | 19% | 74% |
| 2026-01 | 1.05 | 0.78 | 0% | 2% |
| 2026-02 | 0.97 | 0.75 | 26% | 47% |
| 2026-03 to 2026-10 | 1.63 to 1.68 | 0.91 to 1.12 | 0% | 0% |
| 2026-11 | 1.63 | 0.90 | 1% | 3% |
| 2026-12 | 1.63 | 0.92 | 49% | 25% |

The early thresholds come from short, calm training windows (about 2 days of trades for 2025-12), so the guard
fires on much of the next month. Once the February 2026 move is in the training window
(from 2026-03 on) the thresholds jump and the guard fires only beyond February's levels. Pooling
the currencies makes it fire more on ETH in the early folds (ETH ATM vol is higher).

**Results (MAE vp / median vp; seed std of MAE in brackets)**

| | trailing_smile | smile_mlp | smile_mlp_guard |
|---|---|---|---|
| all months | 1.573 / 0.762 | 1.450 (0.021) / 0.701 | **1.394** (0.002) / **0.695** |
| all months, coin MAE | 5.84e-4 | 5.51e-4 | **5.15e-4** |
| 2026-02 | 2.357 / 1.238 | 2.354 / 1.184 | **2.093** / **1.092** |
| 2026-11 | 2.058 / 1.022 | **1.771** / **0.832** | 1.784 / 0.833 |
| 2026-12 BTC | 5.183 / 2.378 | 5.789 (0.317) / 2.765 | **5.082** (0.030) / 2.382 |
| 2026-12 ETH | 5.040 / 2.190 | 4.913 (0.026) / 2.027 | **4.849** (0.015) / **2.004** |

- **The guard removes the December failure** on these numbers: BTC goes from 0.61 vp worse than
  the smile to 0.10 vp better, the -2.4 vp bias returns to the smile's -0.95, and the seed spread
  shrinks tenfold. Not out of sample (above).
- **It also helps in February 2026,** where it beats both its parts: on the trades where it fires
  the smile beats the MLP, and on the rest the MLP beats the smile. February did not motivate the
  rule, but it was seen before the rule was chosen.
- **Elsewhere it changes almost nothing:** it never fires from March to October, costs 0.013 vp
  in November, and in 2025-12 and 2026-01 the MLP was about equal to the smile anyway.
- **Overall gain over the unguarded MLP is 0.056 vp MAE,** almost all from February and
  December. A fair forward test needs stressed months after 2026-12-10, with the rule frozen
  as it is now.

## Step 5: Deribit's strictly-prior mark as a benchmark (added 2026-12-11, evaluation only)

Added after Phase 4 found that quoting off Deribit's mark loses less than quoting off the
smile or the MLP. Evaluation only: no model is refitted or changed, the saved step 3
predictions are scored. Development data only (test months 2025-12 to 2026-12-09); nothing after
2026-12-10 is read. Run: `python -m scripts.phase2_vs_mark`; files
`results/phase2_vs_mark_{overall,by_month,by_moneyness,by_currency,by_age,by_side}.csv`.

**Benchmark.** `mark_prior` = Deribit's mark IV of the latest trade of the same (currency,
expiry, strike) strictly before the trade and at most 1 hour old (the Phase 4 mark strategy's fair
value, `src.mm.data.prior_mark`). The mark IV is the mark price in that earlier trade's record,
solved with Black-76 at that trade's forward. Median age 0.95 min, 90th percentile 28.5 min.
Also shown, as a reference and not a predictor: `mark_at_t`, the mark in the trade's own record.

**Rows.** The 2,551,029 step 3 common rows, restricted to trades with a prior mark:
2,046,490 (BTC 81.5%, ETH 75.8% of their common rows). Busy strikes are over-represented, since
the prior mark needs a recent trade at the same strike.

**Comparison.** Error e = prediction - trade IV, vol points. Paired gain over the mark
d = |e_mark| - |e_model| (positive = model better), mean with a standard error clustered by UTC
day. `smile_mlp` is the mean of the 3 seed predictions (side-specific: it sees the taker
direction; the mark does not).

| predictor | MAE (vp) | median (vp) | bias (vp) | MAE (coin) | gain vs mark_prior (SE) |
|---|---|---|---|---|---|
| trailing_smile | 1.582 | 0.759 | -0.16 | 6.09e-4 | -0.685 (0.070) |
| smile_mlp | 1.451 | 0.689 | -0.07 | 5.68e-4 | -0.554 (0.092) |
| smile_mlp_guard (not out of sample) | 1.397 | 0.684 | -0.09 | 5.33e-4 | -0.500 (0.071) |
| **mark_prior** | **0.897** | **0.449** | -0.02 | **2.99e-4** | |
| mark_at_t (reference, known at t) | 0.718 | 0.376 | +0.01 | 2.26e-4 | |

**By month** (MAE vp; gain of `smile_mlp` over the mark, SE in brackets):

| month | smile | smile_mlp | mark_prior | gain smile_mlp |
|---|---|---|---|---|
| 2025-12 | 1.15 | 1.15 | 0.78 | -0.38 (0.05) |
| 2026-01 | 0.99 | 0.95 | 0.79 | -0.16 (0.06) |
| 2026-02 | 2.35 | 2.30 | 1.11 | -1.19 (0.29) |
| 2026-03 | 1.35 | 1.05 | 0.84 | -0.21 (0.03) |
| 2026-04 | 1.00 | 0.85 | 0.78 | -0.08 (0.01) |
| 2026-05 | 0.91 | 0.76 | 0.63 | -0.13 (0.02) |
| 2026-06 | 1.54 | 1.16 | 0.76 | -0.39 (0.07) |
| 2026-07 | 0.84 | 0.69 | 0.58 | -0.12 (0.02) |
| 2026-08 | 1.59 | 1.36 | 0.88 | -0.48 (0.12) |
| 2026-09 | 1.27 | 1.11 | 0.81 | -0.30 (0.05) |
| 2026-10 | 1.28 | 1.11 | 0.81 | -0.30 (0.07) |
| 2026-11 | 2.05 | 1.78 | 0.96 | -0.82 (0.28) |
| 2026-12 (1 to 9) | 5.32 | 5.78 | 2.39 | -3.40 (1.02) |

**By moneyness** (k / sqrt(T); MAE vp, median in brackets):

| bucket | n | smile | smile_mlp | mark_prior | gain smile_mlp (SE) |
|---|---|---|---|---|---|
| <= -1.0 | 139,834 | 3.68 (2.00) | 3.49 (1.98) | 2.04 (1.09) | -1.45 (0.29) |
| (-1.0, -0.5] | 223,677 | 1.81 (1.04) | 1.63 (0.94) | 0.81 (0.51) | -0.82 (0.11) |
| (-0.5, -0.2] | 279,050 | 1.26 (0.70) | 1.17 (0.63) | 0.63 (0.37) | -0.54 (0.07) |
| (-0.2, 0.2] | 594,886 | 1.08 (0.58) | 0.99 (0.52) | 0.60 (0.32) | -0.39 (0.05) |
| (0.2, 0.5] | 401,820 | 1.16 (0.62) | 0.97 (0.53) | 0.63 (0.39) | -0.35 (0.05) |
| (0.5, 1.0] | 267,832 | 1.57 (0.84) | 1.44 (0.78) | 0.91 (0.54) | -0.53 (0.11) |
| > 1.0 | 139,391 | 3.15 (1.50) | 3.01 (1.44) | 2.43 (1.23) | -0.58 (0.26) |

By currency: BTC mark 0.82 vs MLP 1.42 vp MAE, ETH 1.19 vs 1.58. By age of the prior mark the
MLP's deficit shrinks but stays: -0.66 vp (mark under 1 min old), -0.69 (1 to 5 min), -0.52
(5 to 15), -0.19 (0.03) (15 to 60 min).

Reading, stated plainly:
- **Deribit's mark, known before the trade, beats every Phase 2 model in every month, every
  moneyness bucket and both currencies**, by 0.08 to 3.4 vp MAE by month (6 to 10 day-clustered
  SEs overall). The MLP's 0.13 vp gain over the smile is a quarter of the gap to the mark
  (0.55 vp). The guard does not change this.
- **The mark wins although it ignores the side.** Its bias is -0.24 vp on taker buys and +0.23
  vp on taker sells (trades print about a quarter of a vol point through the mark, as a
  half-spread would), while the MLP is side-aware and unbiased by side (-0.07 on both). Even so
  the mark's MAE is 0.55 vp lower. Its edge is the level: the mark is built by Deribit from the
  live order book and index, while our smile is a parabola through trades of the last hour.
- **Staleness is not the issue.** A mark 15 to 60 minutes old still beats the MLP. The mark at
  t (not a legitimate predictor) is better again by 0.18 vp, so recency adds a little, but most
  of the gap is information the trade-only features do not have: the book.
- **Consequence for Phase 4.** This is the same finding as the Phase 4 vol markouts
  (`docs/phase4_results.md` section 6a): our fair values sit on the wrong side of the market's
  mark, and the mark strategy is the only one that makes money in development. A Phase 2 model
  that wants to add value has to start from the mark (predict the trade IV minus the prior mark
  IV), not from a trailing smile. That would be a new model and is not done here.
- **Caveat.** Rows need a same-strike trade in the prior hour (80% of the common rows), so this
  is the liquid part of the sample. On the other 20% the mark benchmark has nothing to say.

## Weak points (as an interviewer would see them)
- **The flat-ATM target is mostly the smile shape.** Step 2 makes this concrete: a trailing
  parabola removes 76% of the flat baseline's MAE. A neural network should be judged against the
  trailing smile, and the smile residual (`smile_resid`) is the more honest target for a
  "correction" model. Step 3 trains on `smile_resid` for this reason.
- **The step 3 gain is small and fails in stress (without the guard).** About 0.06 vp at the median, well inside
  the 0.3 to 0.5 vp half-spread near ATM, and negative in December 2026. Only one stressed month
  is in the test sample, so the stress result rests on 9 days.
- **The MLP-vs-smile seed test per month was added after the results were seen** (the
  pre-registered test was MLP vs ridge). It uses the same rule, but it is post hoc.
- **The ablation and the guard were both specified after seeing the step 3 results.** The
  ablation's conclusion (the gain is nonlinear) does not depend on that; the guard's numbers do,
  and none of them is an out-of-sample test.
- **The first Huber-linear fold is probably underfit** (30-epoch cap on 19k rows). It is one of
  13 months and does not change the ablation's conclusion.
- **Trade prices carry the bid/ask spread.** Taker direction captures its sign, not its size.
- **The OTM filter uses our own F,** so near the money a forward error can move a trade across
  the ATM line (a 2 bps error moves k by 0.0002).
- **Interpolated forwards have a 1.7 bps upward bias** vs Deribit's (validated only on the 11 days
  of live quotes, where SYN expiries are few: 926 snapshot-expiries).
- **Realized vol uses the perpetual,** not the index; the two differ by the funding-driven basis.
- **Missing targets are concentrated** in ETH, wings and quiet months (above).
