# Phase 3, step 1: toxic-flow dataset

One row per option trade: markout labels at 10 s, 60 s and 5 min, and features known strictly
before the trade. No model yet.

Build: `python -m src.features.toxic_dataset` (`src/features/toxic_dataset.py`, tests in
`tests/test_toxic_dataset.py`). Inputs: the database (option trades, 1-second futures and
perpetual bars), `data/phase2/vol_dataset.parquet` (pool for the ATM IV feature),
`results/phase3_halfspread_table.csv` and `data/phase3/no_trade_windows.csv`. Output:
`data/phase3/toxic_dataset.parquet` (gitignored). Reports: `results/phase3_*.csv`.

All parameters below were fixed on 2026-12-10, before any label was computed.

## Population and filters

Option trades 2025-11-28 00:00 UTC to 2026-12-09 05:05:56 UTC (the end of the Phase 2 data, so the
ATM IV pool covers every trade). Filters, in order, each row counted against the first it fails:

1. **Block trades, combo legs, liquidations, trades after expiry** (data_notes.md, decision 5).
   These are also excluded from every feature: the features see the on-book trade stream only.
2. **T < 1 day.** Same reason as Phases 1 and 2: vega is tiny and settlement noise dominates.
3. **No forward** (no perpetual price before t).
4. **Basis stale: t - t0 > 600 s** (below). Anchor-only forwards (no dated future traded in the
   last hour) count as stale.
5. **IV did not solve** at our forward (mostly ITM trades below intrinsic).
6. **Per horizon N:** the label is dropped (NaN) if [t, t + N] overlaps a halt, or if t + N is
   past the last perpetual bar loaded. The row stays if its other horizons are labelled.

**ITM trades are kept** (unlike Phase 2, which needed a well-conditioned IV as its target). The
markout of an ITM option is mostly delta times the forward move, which does not depend much on
an imprecise IV. A column `otm` marks them; see the weak points for the threshold.

**Halts** (`data/phase3/no_trade_windows.csv`): `no_trade_windows` from `src/clean/audit.py`
rerun over the full range, perpetual gaps over 10 min with every market silent for at least
80% of the gap. 55 halt gaps (27 BTC, 28 ETH), the same as the 12-month audit: no halt after
2026-11-27. The windows of both currencies are pooled (27 of 28 halt events hit both).

## Forward and labels

t- = t - 1 ms. Nothing at or after the trade's own millisecond enters F0 or any feature.

- **F0 = F_T(t-),** the Phase 2 forward (`src/features/forward.py`): the option's own dated future's
  basis to the perpetual, measured when the future last traded (t0), applied to the perpetual
  price at t-; interpolated in time to expiry between futures for expiries without one.
- **Basis staleness = t - t0** (for an interpolated forward, the older of the two futures).
  **Limit 600 s, fixed now.** Dated futures trade with a median gap of 9 to 12 s and a p90 of
  about 130 s (docs/data_audit.md), so 10 min is about 5 times the p90 gap. Only F's level depends
  on the basis (the horizon move uses the perpetual ratio), so the limit protects k, vega and the
  half-spread more than the markout itself. Sensitivity of the kept share to the cutoff:
  `results/phase3_staleness_sensitivity.csv`.
- **F_N = F0 * perp(t + N) / perp(t-).** The agreed construction (data_notes.md, "Phase 3
  markouts"): basis held constant over the horizon, the perpetual supplies the move.
  perp(x) = last price of the perpetual bar with last trade at or before x.
- **sigma = the trade's own IV,** solved from its coin price at (F0, K, T0) by the Phase 1 solver.
- **V(t) = B76(F0, K, T0, sigma) / F0,** which equals the trade price (tested to 1e-8).
  **V_N = B76(F_N, K, T0 - N, sigma) / F_N.** Time to expiry shrinks by N, so V_N includes theta
  (for a 1-day ATM option at 60 vol, about 0.5 sigma phi(0) / sqrt(T) x 5 min = 2e-5 coin over
  5 min, against a half-spread of about 3e-4 coin; much less at longer expiries). Theta lowers a
  buyer's markout and raises a seller's.
- **markout_N = s * (V_N - V(t)),** coin per contract (1 coin of notional), s = +1 for a taker buy,
  -1 for a taker sell. Positive = the taker gained.
- **Half-spread in coin = h_vp / 100 * vega / F0,** vega / F0 = phi(d1) sqrt(T0) (coin per contract
  per 1.00 of vol), at the trade's F0, T0 and sigma. h_vp from the table below.
- **toxic_N = markout_N > half-spread (coin).**

**Why the half-spread is the right threshold.** With sigma held at the trade's own IV, the markout
measures only the repricing from the forward move (data_notes.md). If the taker traded at the
touch, they paid h relative to mid, so the maker's P&L against mid at t + N is h - markout. The
maker loses net of the spread exactly when markout > h. This assumes trades happen at the touch
(not inside the spread, not walking the book).

### Half-spread table (`scripts/halfspread_table.py`, `results/phase3_halfspread_table.csv`)

Fixed before any label was computed. Clean OTM live quotes with both bid and ask IV (300,267 quotes,
2026-11-28 to 2026-12-09), h = (ask IV - bid IV) / 2 in vol points, median per currency x
k/sqrt(T) bucket x T bucket (edges as in Phase 2). A cell with fewer than 200 quotes uses the
currency x T-bucket median: 2 of 56 cells (BTC k/sqrt(T) <= -1.0 at 30 to 90 and 90+ days).

| BTC, h (vp) | 1-7 d | 7-30 d | 30-90 d | 90+ d |
|---|---|---|---|---|
| <= -1.0 | 1.25 | 0.85 | 0.39* | 0.34* |
| -1.0 to -0.5 | 1.08 | 0.81 | 0.52 | 0.40 |
| -0.5 to -0.2 | 1.28 | 0.60 | 0.36 | 0.30 |
| -0.2 to 0.2 | 1.25 | 0.55 | 0.31 | 0.29 |
| 0.2 to 0.5 | 1.04 | 0.61 | 0.33 | 0.28 |
| 0.5 to 1.0 | 1.07 | 0.58 | 0.48 | 0.37 |
| > 1.0 | 1.41 | 0.92 | 0.86 | 0.70 |

| ETH, h (vp) | 1-7 d | 7-30 d | 30-90 d | 90+ d |
|---|---|---|---|---|
| <= -1.0 | 1.54 | 0.99 | 0.93 | 0.84 |
| -1.0 to -0.5 | 1.53 | 0.89 | 0.50 | 0.55 |
| -0.5 to -0.2 | 1.46 | 0.60 | 0.37 | 0.38 |
| -0.2 to 0.2 | 1.37 | 0.56 | 0.34 | 0.35 |
| 0.2 to 0.5 | 1.36 | 0.58 | 0.34 | 0.34 |
| 0.5 to 1.0 | 1.29 | 0.77 | 0.49 | 0.39 |
| > 1.0 | 1.67 | 0.82 | 0.81 | 0.69 |

\* expiry fallback. Trades are bucketed by their own k = ln(K / F0), ITM included (Black-76 vega
and the IV spread of a strike are the same for the call and the put).

## Features (strictly before t)

Computed on the on-book trade stream of the same currency (step 1 filters only: all expiries,
ITM and T < 1 day included), and on bars whose last trade is at or before t-.

| feature | math |
|---|---|
| `size_ratio` | amount / median(amount) over on-book trades in [t - 7 d, t) in the same currency, k/sqrt(T) bucket and T bucket. NaN if fewer than 20 such trades. Normalises for the 19x activity growth (data_notes.md, decision 4). |
| `side` | s = +1 taker buy, -1 taker sell. |
| `secs_since_last` | t minus the last on-book trade in the same instrument strictly before t, seconds. NaN if none since 2025-11-28. |
| `perp_ret_1m`, `perp_ret_5m` | ln(perp(t-) / perp(t - W)), W = 1 or 5 min. |
| `flow_imb_1m`, `flow_imb_5m` | sum(s_i amount_i) / sum(amount_i) over on-book trades in [t - W, t), all instruments of the currency; 0 if there are none. In [-1, 1]. |
| `d_atm_iv_1h` | ATM(t) - ATM(t - 1 h), ATM(x) = the Phase 2 trailing ATM fit of the trade's expiry (OLS of IV on k over trades in [x - 1 h, x) with abs(k)/sqrt(T) <= 0.5, at least 2 trades each side of k = 0, value at k = 0). Pool: the Phase 2 population. NaN if either fit is missing. |
| `k` | ln(K / F0). |
| `T` | (expiry - t) / 365 days. |
| `is_eth` | currency flag. |

Trades in the same millisecond as t (often fills of one order across several levels) are not
"before t", so they are not in any feature.

## Tests (`tests/test_toxic_dataset.py`)

- Exclusion order; halt overlap; halt file units (regression test, see below).
- Labels against a direct computation: V(t) = price, markout, half-spread, toxic flag.
- A halt drops the 60 s and 5 min labels of trades before it but keeps the 10 s label.
- Flow imbalance, seconds since last trade and size ratio against naive loops.
- **No lookahead** (as in Phase 2): for sampled trades, rerun the pipeline on inputs truncated
  to option trades strictly before t plus the trade itself and bars with last trade at or
  before t - 1 ms; every feature, F0, IV, staleness and half-spread must be identical. On
  synthetic data (including trades sharing a millisecond) and on 3 real hours of ETH.
- **Own trade never enters its features:** flipping a trade's side and multiplying its size by
  50 changes only its own size ratio (by exactly 50x), not its flow, gap or ATM features.
- **Planted bugs:** a perp return that peeks 1 min past t makes the truncation check fail; a flow
  window that includes the trade's own millisecond makes the own-trade check fail. So both
  checks are shown to catch the bug they target.

## Results

### Rows and filters (`results/phase3_dataset_waterfall.csv`)

| step | BTC | ETH | share of all |
|---|---|---|---|
| all option trades | 3,916,934 | 1,799,459 | 100% |
| block trades | -73,184 | -20,811 | 1.6% |
| combo legs | -38,346 | -13,303 | 0.9% |
| liquidations | -18,950 | -13,975 | 0.6% |
| after expiry | -6 | 0 | 0.0% |
| T < 1 day | -745,314 | -471,732 | 21.3% |
| no forward | 0 | 0 | 0% |
| basis stale (> 600 s) | -207,023 | -179,042 | 6.8% |
| IV did not solve | -3,850 | -1,599 | 0.1% |
| **population** | **2,830,261** | **1,098,997** | **68.7%** |
| label dropped, halt: 10 s / 60 s / 5 min | 141 / 342 / 1,278 | 30 / 97 / 513 | |
| label dropped, beyond data | 0 | 0 | |

3,929,258 rows; 87% OTM. Forward: own future 81%, interpolated 19%, extrapolated 1,762 rows.
Basis staleness of kept rows: median 26 s, p90 253 s, p99 539 s.

**Staleness cutoff sensitivity** (share of on-book T >= 1 day trades kept;
`results/phase3_staleness_sensitivity.csv`):

| cutoff | 60 s | 300 s | **600 s** | 1,800 s | 3,600 s |
|---|---|---|---|---|---|
| BTC | 61.9% | 86.6% | **93.2%** | 98.2% | 100.0% |
| ETH | 53.8% | 78.0% | **86.0%** | 95.5% | 100.0% |

The limit costs ETH more, whose back-month futures trade less.

### Toxic base rate (`results/phase3_toxic_rate.csv`)

| horizon | all | BTC | ETH | OTM | ITM |
|---|---|---|---|---|---|
| 10 s | 5.0% | 4.5% | 6.4% | 3.1% | 18.0% |
| 60 s | 10.1% | 9.4% | 11.8% | 7.7% | 26.6% |
| 5 min | 18.2% | 17.6% | 19.8% | 15.7% | 35.0% |

- **The base rate grows with the horizon** because the forward moves more over a longer window,
  while the threshold (the half-spread) is fixed. Under a driftless random walk a fixed
  threshold is crossed more often at longer horizons, so the 5 min rate is not by itself
  evidence of more information; it has to be compared with the rate for random sides.
- **Classes are imbalanced** at 10 s (5%); a classifier must be judged on ranking metrics
  (AUC, precision at k) and calibration, not accuracy.
- **ITM rates are 3 to 6 times the OTM rates.** See weak points: the vega-based threshold is
  probably too small for ITM options.

### Markout distribution (`results/phase3_markout_distribution.csv`, coin per contract)

| horizon | mean | p5 | p25 | median | p75 | p95 | std | mean half-spread |
|---|---|---|---|---|---|---|---|---|
| 10 s | 4.8e-5 | -1.8e-4 | -8e-6 | 7e-7 | 6.1e-5 | 4.0e-4 | 3.2e-4 | 3.4e-4 |
| 60 s | 4.9e-5 | -4.9e-4 | -5.6e-5 | 3.0e-6 | 1.1e-4 | 7.0e-4 | 6.1e-4 | 3.4e-4 |
| 5 min | 4.8e-5 | -1.1e-3 | -1.5e-4 | 2.4e-6 | 2.0e-4 | 1.3e-3 | 1.1e-3 | 3.4e-4 |

- **The mean markout is positive and about constant across horizons** (4.8e-5 coin, about 14% of
  the mean half-spread): takers gain on average from the forward move, and the gain is in place
  within 10 s.
- **Theta-only windows.** In 14.9% of 10 s windows the perpetual did not trade, so F_N = F0 and
  the markout is pure theta: positive for every sell, negative for every buy, never toxic. This
  is why sells look better than buys at 10 s in the raw counts (67% vs 53% positive). It falls to
  2.3% at 60 s and 0.4% at 5 min.
- **When the forward moved, 61% of 10 s markouts are positive** (buys 61.3%, sells 60.4%),
  54.7% at 60 s and 51.8% at 5 min. Takers trade in the direction of the prior 1 min perpetual
  move 60% of the time (calls bought or puts sold after a rise), and those trades are positive
  more often at 10 s (62% vs 55%). Short-horizon continuation after the trade, decaying by 5 min.
  This was checked against perpetual staleness (the share positive is highest when the perpetual
  traded less than 2 s before t, not when it is stale), so it is not a stale-price artifact.
  Descriptive only; no model was fitted.

### Feature coverage

Missing shares: `d_atm_iv_1h` 41.5% (needs an ATM fit in both hours; the Phase 2 ATM baseline
alone is missing for 20% of BTC and 43% of ETH trades), `secs_since_last` 0.7%, `size_ratio`
0.03%, the rest 0%.

## Weak points (as an interviewer would see them)

- **The half-spread threshold for ITM options is probably too small.** It is the IV half-spread
  of OTM quotes times vega. ITM coin spreads on Deribit are often set by the coin tick and by
  hedging cost rather than by the IV spread, and deep ITM vega is small while the markout is
  driven by delta. So ITM trades are labelled toxic far more often (18% vs 3% at 10 s). Check
  before Phase 3 modelling: compare vega x h with the quoted coin half-spread of ITM options
  on the live quotes, or model OTM trades only.
- **The half-spread table comes from 11 days of quotes,** including the 3 to 5 December vol
  event, and is applied to 12 months. If spreads were tighter in calm months, the threshold is
  too high there and toxic rates are understated.
- **Trades are assumed to happen at the touch.** A trade inside the spread or walking the book
  breaks the maker-P&L reading of the label.
- **IV is held at the trade's IV,** so vol moves are ignored (data_notes.md). A trade that is toxic
  because it anticipated a vol move scores as neutral. The validation against snapshot IVs on the
  live period (data_notes.md, "Validation plan") is not done yet.
- **No perpetual-coverage filter at t + N.** data_notes.md planned one; this step stores the
  perpetual's age at t + N (`perp_age_end_<N>_ms`) but does not filter on it. The theta-only
  windows above are the visible effect at 10 s.
- **Flow imbalance is signed by taker side only,** not by delta. Buying a put and buying a call
  both count as +1, though they are opposite bets on the forward, which is what these markouts
  measure. A delta-signed flow feature is the obvious next candidate.
- **Same-millisecond fills are separate rows.** One aggressive order that fills several levels
  produces several rows with the same t and very similar labels (18% of rows share their
  millisecond with another trade); they are not independent
  samples, and a random split would leak. Walk-forward splits by time (as in Phase 2) avoid
  that, but the effective sample size is smaller than the row count.

## Bugs found while building

- **Halt windows in 1970.** The first full build dropped no label for halts. pandas parsed the
  halt timestamps at microsecond resolution and the code divided by 10^6 assuming nanoseconds,
  so every halt was placed in January 1970. Fixed with an explicit unit and a regression test;
  the dataset was rebuilt. The first build's summary tables (base rates, markout quantiles) were
  seen before the fix; no parameter was changed because of them.
