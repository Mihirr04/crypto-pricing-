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
- These tests were checked to fail on two planted bugs: bar prices keyed on bar start instead of
  last trade (caught by both truncation tests), and a trailing window that includes t (caught by
  the naive-fit and own-trade tests).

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

## Weak points (as an interviewer would see them)
- **The baseline is ATM-only, so the target is mostly the smile shape,** which k and RR25 can
  largely explain without a neural network. A model that beats "baseline + a smile fit" would be
  the real test. A stronger baseline (a trailing per-expiry smile fit, or SVI from the quotes where
  they exist) would make the target a correction rather than the smile itself. Not done here.
- **Trade prices carry the bid/ask spread.** Taker direction captures its sign, not its size.
- **The OTM filter uses our own F,** so near the money a forward error can move a trade across
  the ATM line (a 2 bps error moves k by 0.0002).
- **Interpolated forwards have a 1.7 bps upward bias** vs Deribit's (validated only on the 11 days
  of live quotes, where SYN expiries are few: 926 snapshot-expiries).
- **Realized vol uses the perpetual,** not the index; the two differ by the funding-driven basis.
- **Missing targets are concentrated** in ETH, wings and quiet months (above).
