# Phase 3, step 1: toxic-flow dataset

The trade-level dataset is described first; the v1 modelling tables built from it (OTM only,
perp-trade filter, order-level rows, walk-forward splits) are in "v1 modelling dataset" below.
**The labels used for modelling are the per-fold labels** in "Per-fold labels, final holdout and
folds" at the end. The quote-table labels (`toxic_N` in the parquet files, and every base rate
reported before that section) are superseded: their threshold used quotes from the end of the
sample and assumed trades at the touch.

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
  driven by delta. So ITM trades are labelled toxic far more often (18% vs 3% at 10 s).
  **v1 decision: model OTM trades only** (below); ITM rows are kept aside, the threshold is
  unchanged and still unvalidated for ITM.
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
  windows above are the visible effect at 10 s. **v1: filtered** (below).
- **Flow imbalance is signed by taker side only,** not by delta. Buying a put and buying a call
  both count as +1, though they are opposite bets on the forward, which is what these markouts
  measure. A delta-signed flow feature is the obvious next candidate.
- **Same-millisecond fills are separate rows.** One aggressive order that fills several levels
  produces several rows with the same t and very similar labels (18% of rows share their
  millisecond with another trade); they are not independent
  samples, and a random split would leak. Walk-forward splits by time (as in Phase 2) avoid
  that, but the effective sample size is smaller than the row count. **v1: grouped into
  order-level rows** (below).

## Bugs found while building

- **Halt windows in 1970.** The first full build dropped no label for halts. pandas parsed the
  halt timestamps at microsecond resolution and the code divided by 10^6 assuming nanoseconds,
  so every halt was placed in January 1970. Fixed with an explicit unit and a regression test;
  the dataset was rebuilt. The first build's summary tables (base rates, markout quantiles) were
  seen before the fix; no parameter was changed because of them.

## v1 modelling dataset (decisions of 2026-12-10, after reviewing step 1)

Build: `python -m src.features.toxic_orders` (`src/features/toxic_orders.py`, tests in
`tests/test_toxic_orders.py`), from `data/phase3/toxic_dataset.parquet` and the per-currency build
files (for the order-size pool). No database access, no new parameters on the labels. Outputs
(gitignored): `data/phase3/toxic_orders_otm.parquet` (the modelling table) and
`data/phase3/toxic_orders_itm.parquet` (kept, unused). Reports: `results/phase3_v1_*.csv`.

**These decisions were made after seeing the step 1 base rates** (they respond to the weak points
above), so they are post-hoc filters, not pre-registered ones. None of them changes the label
definition, the half-spread table or the staleness limit. No model has been fitted.

### Decisions and reasons

1. **OTM only** (call K >= F0, put K < F0, F0 at t-; one function, `is_otm`, used by the build and
   the split). Reason: the threshold (IV half-spread x vega) was measured on OTM quotes, and for
   ITM options it is probably too small (ITM toxic rate 18% vs 3% at 10 s), so ITM labels mix
   information with a mis-sized threshold. ITM rows go to a separate table, unused until the
   threshold is checked against quoted ITM coin spreads. The threshold itself is not changed.
2. **Perp-trade filter.** Per horizon, a label is kept only if the perpetual traded in [t, t + N]:
   tau_N = last perpetual trade at or before t + N (the price F_N uses), kept iff tau_N >= t, i.e.
   `perp_age_end_N_ms <= N`. Reason: without a perpetual trade F_N = F0 and the markout is theta
   only, positive for every sell and negative for every buy. Such a label says nothing about
   information. A window where the perpetual traded at an unchanged price is kept (that is a real
   observation of no move); this is why the loss below (10.2% at 10 s) is smaller than the 14.9%
   "F_N = F0" share reported above.
3. **Primary horizon 60 s; 10 s and 5 min are robustness checks.** Reason: 10 s loses 10% of its
   labels to the filter (14% for ETH) and is closest to the trade-time noise (same-ms fills,
   1 s bar granularity); 5 min carries the most forward noise relative to the fixed threshold
   (base rate 16% under a random-walk-like widening). 60 s keeps 99.5% of labels and is the
   horizon a market maker would re-quote over.
4. **Order-level rows.** Deribit's public trades carry no order id, so an order is the set of
   trades with the same (currency, instrument, t to the ms, taker side). Reason: fills of one
   aggressive order share t, features and label window; as separate rows they inflate the sample
   and overweight sweeps. Verified on the data: within every multi-fill group all features, F0, k,
   T, label availability and half-spread are identical; only the fill IV differs (sweeps through
   several price levels, 11,210 of 246,009 groups in the full population). Order row:
   - amount A = sum a_i; price = VWAP; markout_N = sum a_i m_i / A and half-spread
     = sum a_i h_i / A (fill-weighted, coin per contract); toxic_N = markout_N > half-spread.
     This is the trade-level rule applied to the order as a whole; an order can be toxic while its
     largest fill alone is not (tested).
   - size_ratio = A / median order amount over [t - 7 d, t), same currency x moneyness x expiry
     bucket, at least 20 orders; pool = every on-book order with T >= 1 day (as in step 1, but
     orders instead of fills, so a 5-fill order is not compared with fill sizes). Orders in the
     same ms do not see each other (window closed on the left; tested).
   - Every other feature is taken from the first fill (identical across fills).
5. **Walk-forward splits, group-aware, with a gap** (`walk_forward_splits`). Expanding monthly
   folds as in Phase 2: test = calendar month m (UTC), train = orders with t < start(m) - 5 min.
   The 5 min gap is the longest label horizon, so every training label window
   [t, t + N] ends before the first test trade; orders in the gap belong to neither side. Each
   group is placed by its earliest t, so all its rows are on the same side of every boundary
   (trivially true for order rows, which have one t, and tested on groups that straddle a month
   end). No random splits. The Phase 2 1-day embargo is not needed here: it covered a 24 h
   trailing feature on the *training* side, while here every feature is computed strictly before
   its own t and only the label looks forward.

### Results

**OTM restriction** (trade level, before the perp filter; `results/phase3_v1_base_rates.csv`):
3,430,729 OTM rows (87.3% of the population; BTC 2,476,857, ETH 953,872) and 498,529 ITM rows
set aside.

| toxic rate, OTM trades | all | BTC | ETH |
|---|---|---|---|
| 10 s | 3.13% | 2.76% | 4.11% |
| **60 s** | **7.69%** | **7.17%** | **9.04%** |
| 5 min | 15.72% | 15.20% | 17.10% |

(ITM, unused: 18.0% / 26.6% / 35.0%.)

**Perp-trade filter** (OTM trades; `results/phase3_v1_perp_filter.csv`):

| horizon | labels before | lost: no perp trade | share lost (BTC / ETH) | toxic rate of lost | toxic rate after |
|---|---|---|---|---|---|
| 10 s | 3,430,568 | 348,327 | 10.15% (8.68% / 13.97%) | 0 | 3.49% (BTC 3.02%, ETH 4.78%) |
| **60 s** | 3,430,353 | 17,973 | 0.52% (0.37% / 0.92%) | 0 | **7.73% (BTC 7.20%, ETH 9.12%)** |
| 5 min | 3,429,194 | 135 | 0.004% | 0 | 15.72% (BTC 15.20%, ETH 17.10%) |

Every dropped label was non-toxic (theta only cannot exceed the half-spread), so the filter
raises the base rate, most at 10 s.

**Order grouping and effective sample size** (`results/phase3_v1_sample_size.csv`):

| | all | BTC | ETH |
|---|---|---|---|
| OTM trades | 3,430,729 | 2,476,857 | 953,872 |
| **OTM orders (rows of the modelling table)** | **3,053,350** | **2,174,445** | **878,905** |
| orders with more than one fill | 227,038 | 180,768 | 46,270 |
| labelled orders, 10 s / **60 s** / 5 min | 2,742,066 / **3,036,959** / 3,051,872 | 1,986,082 / 2,166,183 / 2,173,453 | 755,984 / 870,776 / 878,419 |
| toxic rate at 60 s | 7.87% | 7.35% | 9.17% |
| distinct 60 s windows with a labelled order | 426,550 | 382,421 | 242,114 |

Grouping removes 11% of rows (17.6% of OTM trades were in multi-fill orders; median 1 fill,
p99 4, max 163). Order-level base rates: 10 s 3.59%, 60 s 7.87%, 5 min 15.86%.

The effective sample size is the order count, 3.05 million, **as an upper bound**. Orders inside
the same 60 s window share most of their perpetual path, so their labels are correlated: there
are only 426,550 distinct (non-overlapping, clock-aligned) 60 s windows with a labelled order.
The number of independent outcomes is somewhere between these two figures; standard errors from
a model must be clustered by time (for example by window or by day), not computed per row.

**Splits** (`results/phase3_v1_splits.csv`): 13 folds, test months 2025-12 to 2026-12. In every
fold the last training order is at least 5 min before the month start (e.g. 2025-11-30
23:54:57 for December) and the first test order is at or after it. The first fold trains on 3
days (24,260 orders) and the last on 2.94 million. Test-month 60 s toxic rates range from 3.8%
(2026-07) to 16.8% (2026-12, the vol event month), so a model must be evaluated per fold as well
as pooled.

### Tests (`tests/test_toxic_orders.py`)

- OTM rule at the boundary (K = F: OTM call, ITM put); `split_otm` partitions rows and agrees
  with the pipeline's `otm` flag.
- Perp filter boundaries (age = N kept, N + 1 ms dropped); on synthetic data with a sparse
  perpetual, the filter equals a naive scan of the raw bars for a trade in [t, t + N] at every
  horizon, and dropped windows have F_N = F0. **Planted bug:** a filter that checks the perp's
  age before t instead of the label window fails the naive comparison.
- Fill-weighted order label (an order toxic though its largest fill is not); order size ratio
  strictly trailing (needs 20 earlier orders; same-ms orders do not see each other).
- Group-aware splits: a group straddling a month end stays on one side; training ends 5 min
  before the test month; folds expand. A row-wise split of the same data is shown to split the
  group. On the real order table: one row per order, and every fold has the gap.

### Weak points of v1

- **Post-hoc filters** (see above). The OTM restriction and the perp filter are reasonable on
  first principles but were chosen after seeing labels; the 60 s choice was made before any
  model.
- **The half-spread table was measured on 2026-11-28 to 2026-12-09 quotes,** the end of the
  sample and inside the last test month. It is a fixed constant in the label, not a feature, but
  it is still information from the end of the sample applied to every month. **Fixed: per-fold
  tables (below).**
- **Order grouping is a proxy.** A parent order sweeping several strikes, or arriving over
  several milliseconds, stays as several rows; two independent takers hitting the same
  instrument in the same ms and direction are merged.
- **`d_atm_iv_1h` is missing for 42.4% of OTM orders.** A model must handle missing values
  (XGBoost does natively; the logistic baseline needs an indicator and a fill value).

## Per-fold labels, final holdout and folds (2026-12-10, third round)

Build: `python -m src.features.toxic_folds` (`src/features/toxic_folds.py`, tests in
`tests/test_toxic_folds.py`). Reports: `results/phase3_folds.csv` (one row per month),
`results/phase3_halfspread_folds.csv` (every fold's table). Labels are not stored: a fold's labels
are `fold_labels(orders, table)`, computed from the order table and that fold's table.

All rules below were fixed before any per-fold label was computed. No model has been fitted.

### 1. Half-spread leakage: per-fold tables from trades

**Problem.** The step 1 table came from live quotes of 2026-11-28 to 2026-12-09: the end of the
sample, inside the holdout and the last test month, applied to every month's labels.

**The quote table cannot be rebuilt per fold:** live quote collection started 2026-11-28, so no
fold (and not the holdout) has any quote data before its test period. Every fold would be
unusable.

**What exists for every month:** each trade's Deribit mark price (present for 100% of trades).
The per-fold table therefore uses the **effective half-spread**,
h = s (price - mark) / vega_coin x 100 (vol points), what the taker paid over the mid proxy.

- **Mark is a good mid proxy.** On 328,953 live quote snapshots (2026-12-01 to 12-09, after the
  holdout), (mark - mid) / quoted half-spread has median 0.00 (BTC) and 0.02 (ETH), interquartile
  range about +-0.14; mark is outside the touch 2.3% of the time.
- **Trades happen well inside the quoted spread.** On the same days, the median effective
  half-spread per cell is 0.39 times the quoted half-spread (cell range -0.5 to 1.2). So the step
  1 assumption "trades happen at the touch" was wrong, and the quote-based threshold was about
  2.5 times too large.
- **The effective spread is the right threshold for this label anyway.** With sigma held at the
  trade's IV, the maker's P&L against mid at t + N is (half-spread the trade actually paid) -
  markout. The trade's own distance from mid is the effective half-spread, not the touch.

Rules (constants in `toxic_folds.py`):
- Fold cutoff c = test-month start - 5 min. Table trades: OTM population trades with t in
  [c - 30 days, c). Trailing 30 days rather than expanding, because spreads move with activity
  (monthly BTC median h from 0.07 to 0.16 vp).
- Cell = currency x k/sqrt(T) bucket x T bucket (as before). Median h if the cell has at least
  200 trades and a positive median; else the currency x T-bucket median under the same rule;
  else the cell has no threshold and its orders have no label in that fold.
- Labels of fold f, train and test rows alike: half_spread_coin = h_f / 100 x vega_coin_w
  (fill-weighted vega, so the order threshold equals the fill-weighted trade-level one);
  toxic_N = markout_N > half_spread_coin. Markouts are unchanged.
- A fold is **unusable** if fewer than 99% of its labelled test orders get a threshold.

**Result: 2026-08 is unusable.** Its table has 3 BTC cells beyond 90 days with no threshold: their
medians are about zero, and the BTC 90+ day fallback median is -0.002 vp (16,636 trades). Long
dated BTC options traded at mark in July. 92.2% of August's test orders get a threshold.

**Per fold, 60 s toxic rate on the test month, quote table vs per-fold table:**

| test month | train days | train orders | test orders | labelled 60 s | old (quote table) | new (fold table) | new BTC / ETH | mean h, vp (old -> new) | usable |
|---|---|---|---|---|---|---|---|---|---|
| 2026-01 | 34 | 353,632 | 292,806 | 291,011 | 7.1% | 31.6% | 32.7% / 29.0% | 0.83 -> 0.23 | yes |
| 2026-02 | 65 | 646,391 | 389,811 | 389,087 | 12.8% | 34.9% | 36.1% / 31.6% | 0.85 -> 0.28 | yes |
| 2026-03 | 93 | 1,036,236 | 337,017 | 336,241 | 8.1% | 29.6% | 31.0% / 26.5% | 0.85 -> 0.29 | yes |
| 2026-04 | 124 | 1,373,268 | 234,980 | 233,426 | 5.6% | 25.5% | 28.5% / 19.3% | 0.83 -> 0.27 | yes |
| 2026-05 | 154 | 1,608,248 | 195,969 | 193,303 | 4.0% | 21.6% | 23.6% / 17.0% | 0.82 -> 0.29 | yes |
| 2026-06 | 185 | 1,804,222 | 253,297 | 252,606 | 9.3% | 32.7% | 34.3% / 27.1% | 0.76 -> 0.31 | yes |
| 2026-07 | 215 | 2,057,521 | 200,043 | 197,121 | 3.8% | 24.0% | 25.6% / 18.1% | 0.77 -> 0.25 | yes |
| 2026-08 | 246 | 2,257,559 | 179,743 | 163,689 | 5.7% | 29.9% | 29.9% / 30.0% | 0.77 -> 0.24 | **no** (92.2% coverage) |
| 2026-09 | 277 | 2,437,307 | 146,841 | 146,585 | 5.3% | 30.9% | 31.3% / 30.0% | 0.88 -> 0.26 | yes |
| 2026-10 | 307 | 2,584,146 | 154,106 | 153,871 | 5.1% | 29.3% | 29.9% / 28.1% | 0.86 -> 0.25 | yes |

Pooled over the 9 usable folds (2,193,251 labelled test orders): 7.5% -> 29.6%. At 10 s the
fold rates are 15.7% to 31.1% (old 1.8% to 5.9%); at 5 min 30.8% to 40.1% (old 9.3% to 22.8%).

**What this means.** The threshold fell by about 70% (0.76 to 0.88 vp -> 0.23 to 0.31 vp), so
about 30% of OTM orders are now toxic at 60 s instead of about 8%. The class imbalance is much
milder. In back-month cells the threshold is often only 0.01 to 0.05 vp, so there the label is
close to "the taker's position gained at all", which mixes noise into it. The new rates also
vary less across months (21.6% to 34.9%, against 3.8% to 12.8% before).

### 2. Final holdout

**November 2026** (the last full month, 205,161 OTM orders) is the final holdout. It is in no
walk-forward fold (no fold trains or tests on it; the last fold's training data ends
2026-09-30 23:55), no fold's half-spread table window, and none of the analysis in this section
(the d_atm_iv_1h study uses pre-holdout orders only). Only its size has been computed; no label
rate or statistic of it. Its own half-spread table (trades of 2026-10-01 to 10-31 23:55) is
stored with role `holdout`. **It will be evaluated once, after the model, features and
thresholds are final; nothing is changed after seeing that result.**

December 2026 (1 to 9, 109,935 OTM orders) comes after the holdout. It is not used for training or
evaluation.

**Disclosure.** Decisions made before this round looked at full-sample statistics, which
included November: the OTM restriction, the perp-trade filter, the 60 s primary horizon and the
step 1 diagnostics. They were not tuned to November, but the holdout is clean only from this
round on. The mark-vs-mid check above used 2026-12-01 to 12-09 quotes (after the holdout).

### 3. Fold structure

Expanding monthly walk-forward; test month m; train = orders with t < start(m) - 5 min; at least
30 days of data before the cutoff (`MIN_TRAIN_DAYS`). Dropped: 2025-11 (0 days) and 2025-12
(3 days). **10 walk-forward folds (2026-01 to 2026-10), 9 usable** (2026-08 unusable, above).
Train size, test size and 60 s base rate per fold: table above.

### 4. Missing d_atm_iv_1h (`scripts/datm_missing.py`, pre-holdout orders only)

Missing for 42.3% of the 2,738,254 pre-holdout OTM orders (BTC 33.3%, ETH 64.3%).
Recounting the ATM fit's inputs for every order, the first failing reason
(`results/phase3_datm_missing_reasons.csv`):

| reason | share of missing |
|---|---|
| one-sided: ATM trades in the hour, but fewer than 2 on one side of k = 0 | 81.7% |
| empty hour: no ATM trade at all in [t - 1 h, t) or [t - 2 h, t - 1 h) | 17.0% |
| young expiry: first trade in the expiry less than 2 h before t | 1.2% |
| expiry absent from the Phase 2 pool | 0% |

Which fit fails: only ATM(t - 1 h) 476k, only ATM(t) 244k, both 438k.

- **It is not data gaps or collector outages.** Option trades come from the history API (complete);
  no day has 100% missing (daily missing share p5 / p50 / p95 = 26% / 48% / 81%).
- **It is market activity.** Missing share by UTC hour: BTC 17% at 15 to 16 h (US/EU overlap),
  48% at 22 to 23 h. By tenor: BTC 24% at 7 to 30 days, 63% beyond 90 days; ETH 58% to 94%. By
  expiry age: 84% to 92% within 2 h of the first trade, 30% to 65% after a week. The rule
  (2 ATM trades on each side of k = 0, twice, in consecutive hours) is demanding for a quiet expiry.
- **Missingness is related to the label.** 60 s toxic rate with the fold labels, usable test folds:
  **present 31.9% (1,273,602 orders) vs missing 26.3% (919,649)**. Within currency x tenor the
  missing rows are 2.6 to 8.0 points less toxic; reweighted to the same cell mix, -4.9 points.
  Missing means a quiet expiry, and quiet markets are less toxic.

**Recommendation (not applied): keep the feature with a missing indicator.** Dropping it loses a
feature that is present for 58% of orders. Dropping the rows biases the sample towards busy
markets and throws away a label-relevant signal (missing = quiet, -4.9 points). Fixing the
source is possible only by redefining the feature (a longer window, fewer trades per side, or a
cross-expiry ATM). That is a post-hoc change made after seeing labels, and it would still leave
gaps for young and quiet expiries. The indicator is known at t (it depends only on trades
before t), so it is not leakage. XGBoost handles the NaN natively; the logistic baseline needs
the indicator plus a fill value (0, no change).

### 5. Evaluation harness (`src/models/toxic_eval.py`, code only)

Per fold and pooled: PR-AUC (average precision; tied scores are one block), PR-AUC / base rate,
and, at fixed score thresholds (default 0.2 to 0.6), flagged share, precision, recall and lift
(precision / the fold's base rate). Standard errors clustered by clock-aligned 60 s window:
- linearised cluster-robust SE for precision, recall and base rate (ratios of sums);
- delta method on ln(lift) for lift;
- cluster bootstrap (resampling whole windows, 200 draws) for PR-AUC.

Every order and every sweep has one t, so each lies in exactly one cluster. Tests check AP
against hand examples, tie handling, weights against duplication, that the SE equals the
binomial SE when every row is its own cluster, and that it doubles when every row is copied 4
times within a cluster. They also check the lift SE against a cluster bootstrap on correlated
data, and that a random score gives AP equal to the base rate.

**Sweep-level grouping.** `group_ids(df, "sweep")` groups by (currency, t, taker side) across all
instruments. Fold masks take a `groups` argument and place each group by its earliest t, so a
sweep never straddles a boundary. On the OTM orders it merges **21,220 orders** (0.7%):
3,053,350 orders -> 3,032,130 sweeps; 16,496 sweeps contain 2 or more orders (37,716 orders);
the largest has 41 (`results/phase3_v1_sweeps.csv`).

### Tests (`tests/test_toxic_folds.py`, `tests/test_toxic_eval.py`)

- **Per-fold tables use no test-period data:** setting every trade at or after the cutoff, and
  every trade before the 30-day window, to 1e6 leaves the table unchanged. A planted leaky table
  (window extended into the test month) changes under the same poisoning, so the check catches
  it. Cell medians match a direct computation; fallback, no-threshold and non-positive rules;
  per-fold label math. On the real tables: each cutoff is the test start - 5 min, each window
  is 30 days, and no walk-forward table reaches the holdout.
- **Holdout exclusion:** the project calendar gives roles dropped (2025-11, 2025-12), fold (2026-01
  to 2026-10), holdout (2026-11), unused (2026-12). No fold's train or test mask contains a holdout
  row or anything after it, and every table cutoff is before the holdout.
- **Minimum training window:** 29.999 days of data drops the fold, 30.0 keeps it. Train ends 5 min
  before every test month.
- Group-aware masks keep a group straddling a month end whole; sweep ids merge across instruments.

### Weak points of this round

- **The label definition changed materially** (touch -> effective spread, 7.5% -> 29.6% at 60 s).
  It is better founded, but it rests on Deribit's mark being an unbiased mid, which was checked
  only on 9 days of December quotes.
- **Thresholds near zero in back months.** BTC beyond 90 days has effective spreads of about 0.0
  to 0.1 vp, which makes those labels mostly sign-of-markout. A floor (for example a tick or the
  fee) would be a principled fix, but it was not part of the rules fixed in advance.
- **One unusable fold** (2026-08) leaves a one-month hole in the walk-forward sequence.
- **Taker fees are not in the threshold.** A maker earns the effective spread plus or minus fees.
  Deribit's maker rebate and taker fee would shift the break-even; to be added with the Phase 4
  fee schedule.

## Fee-inclusive break-even threshold (fourth round, rule written 2026-12-10 before any label was recomputed)

**Status: post-hoc correction for economic reasons.** It responds to two problems found in the
third round: thresholds near zero in back-month cells, and fees missing from the break-even. It
was not chosen from model results (no model had been fitted when it was written). The rule below
was committed to this file before any label under it was computed.

### Fee schedule (Deribit options, BTC and ETH)

| item | value | source |
|---|---|---|
| maker fee | 0.03% of the underlying = 0.0003 coin per contract (1 contract = 1 coin) | Deribit API `public/get_instruments`, field `maker_commission` = 0.0003 on all 41,861 BTC and ETH options seen 2026-11-28 to 2026-12-10 (`instruments` table) |
| taker fee | 0.0003 coin per contract | same, `taker_commission` = 0.0003 |
| cap | fee per contract = min(0.0003, 0.125 x option price), maker and taker alike | **Primary (verified by the author on 2026-12-11):** Deribit's official fee schedule, [support.deribit.com article 25944746248989](https://support.deribit.com/hc/en-us/articles/25944746248989), and [insights.deribit.com](https://insights.deribit.com): Standard tier options 3 bps maker, 3 bps taker, 12.5% premium cap. These match the values used, so no label was recomputed. (Before the check: secondary sources only, e.g. [Cryptohead](https://cryptohead.io/deribit-review/); the official page refused automated access, HTTP 403.) |
| maker rebate | none for regular accounts (no source mentions one; VIP tiers lower the maker fee) | as above |
| delivery fee | about 0.015% at expiry (secondary sources) | not relevant to a 60 s markout |
| tick | 0.0001 coin; 0.0005 coin for prices >= 0.005 coin | `instruments.tick_size`, `tick_size_steps` (`above_price` 0.005), identical for every BTC and ETH option |

Assumptions: **the label uses Standard-tier fees.** A real market maker would be on a VIP tier
with a lower fee and a lower cap (e.g. VIP1 about 2.5 bps with a cap of about 10.42% of the
premium). The Standard fee is the largest, so it gives the lowest threshold and the most toxic
labels; a VIP1 sensitivity is reported in the final round and does not change the label. The API rates were observed only from 2026-11-28
and are assumed to hold for the whole sample. Block and combo fees are irrelevant (those trades
are excluded).

### Rule

Per order (coin per contract), with fold f's table value h_f (vol points):
- effective half-spread earned by the maker: H = h_f / 100 x vega_coin_w
- maker fee: fee = min(0.0003, 0.125 x price), price = the order's VWAP
- tick: tick = 0.0005 if price >= 0.005 else 0.0001
- **threshold = max(H - fee, tick)**, the maker's break-even markout; in vol points,
  threshold / vega_coin_w x 100
- toxic_N = markout_N > threshold

**Reason.** The maker sold (or bought) H away from mid and paid the fee, so against mid at
t + N their P&L is H - fee - markout: they lose exactly when markout > H - fee. Fees the maker
pays lower the break-even (with no rebate the formula is H - fee; a rebate would be added). The
tick floor stops the threshold from going to zero or below. A price move smaller than one tick
is not a loss the maker can avoid by quoting differently, and a non-positive break-even only
means the maker's edge did not cover the fee.

**Fold rules** (as before): table from OTM trades in [cutoff - 30 d, cutoff); a cell needs 200
trades, else the currency x T-bucket median (200 trades), else no threshold, and its orders are
unlabelled in that fold. A fold is usable if at least 99% of its labelled test orders get a
threshold. **One rule changes:** the median no longer has to be positive. That requirement
existed only to avoid zero or negative thresholds, which the tick floor now prevents. This is
the change that can make 2026-08 usable.

**Approximation.** The fee and tick are evaluated at the order's VWAP. That is exact whenever all
fills are on the same side of the cap and tick boundaries, which holds for nearly all orders
(fills of one order differ by at most a few ticks).

### Results (recomputed 2026-12-10 after the rule above was committed in a8e3488)

`python -m src.features.toxic_folds` writes `results/phase3_folds.csv` (both rules per fold) and
`results/phase3_halfspread_folds.csv` (tables for both rules, column `rule`).

| test month | 60 s old (effective) | 60 s new (break-even) | BTC new | ETH new | usable | floor binds |
|---|---|---|---|---|---|---|
| 2026-01 | 31.6% | 7.7% | 6.9% | 9.6% | yes | 99.98% |
| 2026-02 | 34.9% | 11.7% | 11.2% | 13.1% | yes | 100% |
| 2026-03 | 29.6% | 7.9% | 7.0% | 9.7% | yes | 100% |
| 2026-04 | 25.5% | 5.8% | 5.1% | 7.4% | yes | 100% |
| 2026-05 | 21.6% | 5.2% | 4.7% | 6.3% | yes | 100% |
| 2026-06 | 32.7% | 9.1% | 8.4% | 11.4% | yes | 99.96% |
| 2026-07 | 24.0% | 4.8% | 4.3% | 6.8% | yes | 99.91% |
| 2026-08 | 29.9% | 6.5% | 5.8% | 9.0% | **yes (was no, 92.2%)** | 99.83% |
| 2026-09 | 30.9% | 7.0% | 6.4% | 8.6% | yes | 100% |
| 2026-10 | 29.3% | 6.5% | 5.4% | 9.0% | yes | 100% |

- August is usable: with non-positive medians allowed, every cell has a table value (100%
  coverage in every fold). All 10 folds are usable.
- **The tick floor binds for 99.8 to 100% of test orders.** The effective half-spread (mean
  0.23 to 0.31 vp) is about the size of the fee, so H - fee is below one tick almost always. In
  practice the label is "markout > one tick" (0.0005 coin above a price of 0.005), and the
  half-spread tables barely matter. Mean threshold 1.0 to 1.45 vp, median 0.64 to 0.86 vp.
- Pooled 60 s rate over the 10 folds: 7.7%. 10 s: 2.6 to 5.1%, 5 min: 10.6 to 21.2%.

### Sensitivity (`scripts/label_sensitivity.py`, reporting only, the label is unchanged)

Threshold scaled (usable folds, test months, 60 s):

| scale | pooled rate | mean of folds | std of folds | min | max | max / min |
|---|---|---|---|---|---|---|
| 0.5 | 16.1% | 15.4% | 3.0 pp | 11.9% | 21.6% | 1.8 |
| 1.0 | 7.7% | 7.2% | 2.0 pp | 4.8% | 11.7% | 2.4 |
| 1.5 | 4.3% | 4.0% | 1.3 pp | 2.5% | 6.9% | 2.8 |
| 2.0 | 2.6% | 2.5% | 0.8 pp | 1.5% | 4.3% | 2.9 |

The rate roughly halves for each 1.5x to 2x step, and the fold ranking is the same at every
scale (February highest, July lowest). Relative fold-to-fold spread grows with the threshold.

Mark vs quoted mid, 2026-12-01 to 12-09 (after the holdout, the holdout is not read). Only 761
OTM trades have a quote snapshot of the same instrument at most 5 min earlier (snapshots are
sparse because the laptop was in standby), so every cell uses the fallback or nothing. Median h:
trade mark 0.110 vp, snapshot mid 0.158 vp, snapshot mark 0.017 vp. Under the break-even rule the
floor binds for 100% of the 21,448 December orders with any reference, so the rate is 17.1% for
all three. Under the old rule mark and mid agree (28.45% vs 28.47%). Weak: the sample is small,
and the snapshot mark result (h near 0) is not explained.

### Missing indicator for d_atm_iv_1h (approved)

`d_atm_missing = 1[d_atm_iv_1h is NaN]`, and d_atm_iv_1h := 0 where missing
(`src/models/toxic_baselines.add_missing_indicator`). Both use only the row's own feature, which
is built from data before t.

### Baselines (`src/models/toxic_baselines.py`)

Protocol: 60 s label, the 10 usable folds, labels from each fold's own table, train = labelled
orders with t < cutoff, test = labelled orders in the test month. Rows from 2026-11-01 on are
dropped before anything else, so the holdout is never read.

- Base rate: every test order scores the fold's training rate.
- Logistic regression on the 11 step 1 features plus d_atm_missing. ln(size_ratio) and
  ln(1 + secs_since_last) (heavy tails). Remaining NaNs (size_ratio 0.04%, secs_since_last 0.5%,
  perp_ret_5m 30 orders) take the training median. Inputs standardized with training mean and
  SD. Newton-Raphson maximum likelihood with ridge lambda = 1 on the slopes (numerical safety
  only; with 0.6 to 2.6 M rows it changes nothing material).
- Ablation: the same model without d_atm_iv_1h and d_atm_missing.
- Paired comparison: each bootstrap draw resamples 60 s clusters once and scores both models on
  the same weighted sample (`toxic_eval.bootstrap_ap_diff`, 200 draws).
- Top q%: the ceil(q n) highest scores, ties broken at random with a fixed seed (a constant
  score flags a random q%: lift 1).

| fold | n test | base rate | PR-AUC base | PR-AUC LR (SE) | LR - base (z) | top 10% P / R / lift | top 20% P / R / lift |
|---|---|---|---|---|---|---|---|
| 2026-01 | 291,011 | 7.7% | 0.077 | 0.117 (0.006) | +0.040 (8.8) | 14.1% / 18.3% / 1.83 | 12.0% / 31.1% / 1.56 |
| 2026-02 | 389,087 | 11.7% | 0.117 | 0.153 (0.004) | +0.036 (12.5) | 17.9% / 15.3% / 1.53 | 16.2% / 27.7% / 1.38 |
| 2026-03 | 336,241 | 7.9% | 0.079 | 0.102 (0.004) | +0.024 (7.4) | 11.7% / 14.9% / 1.49 | 10.7% / 27.4% / 1.37 |
| 2026-04 | 233,426 | 5.8% | 0.058 | 0.089 (0.004) | +0.031 (10.3) | 10.4% / 17.9% / 1.79 | 9.0% / 30.7% / 1.54 |
| 2026-05 | 193,303 | 5.2% | 0.052 | 0.078 (0.004) | +0.026 (9.1) | 9.5% / 18.3% / 1.83 | 8.2% / 31.3% / 1.57 |
| 2026-06 | 252,606 | 9.1% | 0.091 | 0.141 (0.006) | +0.050 (11.1) | 17.0% / 18.7% / 1.87 | 14.5% / 31.9% / 1.59 |
| 2026-07 | 197,121 | 4.8% | 0.048 | 0.076 (0.006) | +0.028 (6.7) | 9.2% / 19.2% / 1.92 | 7.8% / 32.4% / 1.62 |
| 2026-08 | 177,451 | 6.5% | 0.065 | 0.116 (0.010) | +0.051 (6.4) | 13.6% / 21.0% / 2.10 | 11.2% / 34.4% / 1.72 |
| 2026-09 | 146,585 | 7.0% | 0.070 | 0.102 (0.005) | +0.032 (10.1) | 12.7% / 18.1% / 1.81 | 10.9% / 31.1% / 1.55 |
| 2026-10 | 153,871 | 6.5% | 0.065 | 0.101 (0.004) | +0.036 (11.7) | 12.5% / 19.3% / 1.93 | 10.3% / 31.7% / 1.58 |
| pooled | 2,370,702 | 7.7% | 0.072 | 0.113 (0.002) | +0.041 (28.5) | 13.6% / 17.6% / 1.76 | 11.7% / 30.4% / 1.52 |

The base-rate predictor has PR-AUC = base rate and lift 1 in each fold, as it should. Pooled,
its PR-AUC is 0.072, below the 7.7% pooled base rate, because its score changes between folds.
LR beats it by more than 2 paired SE in 10 of 10 folds. The gain is real but modest: lift 1.5
to 2.1 at the top 10%.

d_atm_iv_1h with its indicator: pooled PR-AUC +0.008 (SE 0.0009, z 9.4) over the ablation. Above
2 SE in 5 of 10 folds (Feb, Apr, Jun, Aug, Oct). Zero to slightly negative in the rest (March
-0.003, z -1.7). Keep it; the effect is small and unstable by month.

LR coefficients (standardized), top 10 by |mean| over folds, all with the same sign in every fold:
is_eth +0.169, secs_since_last -0.167, d_atm_missing -0.151, T -0.140, perp_ret_1m +0.112,
k -0.087, d_atm_iv_1h +0.084, perp_ret_5m -0.066, flow_imb_5m +0.035, size_ratio +0.032
(`results/phase3_baselines_coefs_summary.csv`).

### Tests (fourth round)

- `tests/test_toxic_folds.py`: fee cap (min(0.0003, 12.5% of price)), tick step at 0.005, six
  break-even threshold cases (no floor, 0.0005 floor, 0.0001 floor, capped fee, negative h, NaN),
  floor flag and scale, and non-positive medians kept under the new rule.
- `tests/test_toxic_baselines.py`: missing indicator, training-only transform statistics, and
  logistic coefficients recovered on simulated data.
- `tests/test_toxic_eval.py`: sort-once bootstrap equals the direct weighted AP, top-fraction
  flags and the constant-score null, paired AP difference.
- `tests/test_health.py`: alert channels per platform, webhook payload, email, and a failing
  channel being logged, not raised.

### Weak points of this round

- The label is effectively a one-tick rule. The fee-inclusive formula is economically right, but
  with H close to the fee it reduces to the floor, so the per-fold table work barely affects the
  label. An Optiver or SIG interviewer would ask why not state the label as "markout > 1 tick" directly.
- The fee cap comes from secondary sources. The official fee page returned 403. It binds only
  below a price of 0.0024 coin.
- perp_ret and flow_imb are not signed by the taker's direction (side x sign(delta)). A linear
  model cannot express "the taker trades with the move". Signed versions should come before the
  XGBoost comparison, or LR is handicapped.
- The mark vs mid check has 761 trades. It is underpowered.

## Fifth round (2026-12-11)

### 1. What the label is in practice

**The label is "the 60 s markout against the maker is more than one tick".** The fee-inclusive
break-even threshold max(H - fee, tick) equals the tick for 99.8 to 100% of test orders in every
fold. Of 2,370,702 labelled test orders in the 10 usable folds, H - fee is above the tick for
0.00% of BTC orders and 0.1% of ETH orders. By tenor and by moneyness bucket, the largest share
is 0.8% (ETH, k/sqrt(T) > 1).

**Why.** The maker's edge after fees, H - fee, is negative for the typical order, not merely
small. The fourth-round wording "H is about the size of the fee" was too loose:

| currency | T bucket (days) | orders | share H - fee > tick | median H (vp) | median fee (vp) | median tick (vp) | median fee / H |
|---|---|---|---|---|---|---|---|
| BTC | [1, 7) | 614,877 | 0.00% | 0.29 | 1.13 | 1.31 | 3.9 |
| BTC | [7, 30) | 529,606 | 0.00% | 0.09 | 0.55 | 0.73 | 4.8 |
| BTC | [30, 90) | 364,672 | 0.00% | 0.05 | 0.29 | 0.42 | 5.6 |
| BTC | [90, inf) | 206,197 | 0.00% | 0.03 | 0.16 | 0.25 | 5.1 |
| ETH | [1, 7) | 314,231 | 0.00% | 0.60 | 1.27 | 1.45 | 2.2 |
| ETH | [7, 30) | 195,331 | 0.00% | 0.23 | 0.53 | 0.78 | 3.1 |
| ETH | [30, 90) | 93,872 | 0.40% | 0.13 | 0.31 | 0.46 | 2.4 |
| ETH | [90, inf) | 51,916 | 0.52% | 0.03 | 0.16 | 0.27 | 2.8 |

(`scripts/floor_share.py`, `results/phase3_floor_share_by_tenor.csv` and `_by_moneyness.csv`.)
The effective half-spread measured against the mark is 2 to 6 times smaller than the fee, and
the fee is itself close to one tick. So H - fee < 0 < tick, and the floor decides. Two caveats:
H is measured against the mark, which on traded instruments sits toward the side the taker hits
(section 2), so H against the true mid is larger; and the fee is 0.0003 coin per contract, which
in vol points is large for short-dated options with small vega.

**Consequence.** The per-fold half-spread tables do not change the label. They are kept because
they are cheap, tested and would matter under a different fee tier (e.g. a VIP maker rate) or a
different reference price. The label can be stated plainly as markout_60s > tick(price).

Folds: `results/phase3_folds.csv` has 10 distinct walk-forward folds (2026-01 to 2026-10), each
once, all usable. The tables in this document list each month once.

### 2. Why the snapshot mark gave a median half-spread of 0.017 vp vs 0.158 vp from mid

Data: the 761 December OTM trades with a book-summary snapshot of the same instrument at most
5 min earlier (`scripts/label_sensitivity.py`).

Checks:
- **Units.** All references are coin prices from the same pipeline (IV solved at the snapshot's
  underlying price, repriced at the trade's F0). Not the cause.
- **Which mark.** option_quotes.mark_price is the book summary's mark_price (collector
  `option_quote_row`); the trade mark is the trade record's mark_price. On these trades they
  agree to 0.04 to 0.12 quoted half-spreads (median, side-signed). Not the cause.
- **Timestamp alignment and staleness.** The snapshot is matched backward on its
  creation_timestamp, never after the trade. Median age 104 s. The gap is not a staleness
  effect: it is largest for the freshest snapshots (age <= 30 s, 135 trades), where the median
  side-signed s (mid - mark) is -0.67 quoted half-spreads.
- **Repricing.** Moving the snapshot reference from (snapshot underlying, snapshot T) to the
  trade's (F0, T) shifts each h by a median 0.26 vp in absolute value (F0 / snapshot underlying
  - 1: p10 -20 bp, p90 +17 bp). It lowers both mid and mark h by a similar amount (raw, unrepriced
  medians: mid 0.34 vp, snapshot mark 0.23 vp, trade mark 0.11 vp). It adds noise but does not
  create the mid vs mark gap.

**Cause.** Deribit's mark is a model (volatility surface) price, not the book mid. On traded
instruments it is off mid by a median 0.41 quoted half-spreads, and **toward the side the taker
hits**: for taker buys the mark is above mid (median +0.40 half-spreads), for taker sells close
to or below it. So s (price - mark) is smaller than s (price - mid). Takers buy options whose
book is cheap relative to the surface and sell those that are rich. Measured against mark the
maker seems to earn little spread; measured against mid it earns more. The earlier finding that
mark is close to mid (round 3, median (mark - mid) / half-spread of 0.00 to 0.02) was over all
quoted instruments, not traded ones, and is unsigned: the side-signed deviation on traded
instruments is what matters.

**Implication (no change made).** H from trade marks understates the maker's edge against mid by
roughly 0.1 to 0.2 vp. With the fee at 0.3 to 1.3 vp the floor still binds, so the label is
unaffected. The economic check (section 5) uses edge against mark and is therefore
conservative for the maker. The sample is 761 trades from 9 days; a check on Nov 28 to Dec 9 with
complete 5-minute snapshots (once the collector runs reliably) would settle the size of the bias.

### 3. Signed features (`src/models/toxic_baselines.py`)

Taker direction d = side x sign(delta): +1 for a call buy or put sell (the taker gains if the
underlying rises), -1 for a put buy or call sell. New features x_signed = d x x for
perp_ret_1m, perp_ret_5m and flow_imb_5m; the unsigned versions stay. For a return,
x_signed > 0 means the taker trades with the move (bets on continuation). flow_imb_5m is net
option buying over all options of the currency (calls and puts together), so its signed version
is "the taker's direction agrees with recent net option buying", not a direction of the
underlying. A delta-weighted flow (sum of d x amount) would be the cleaner directional flow; not
built here. All inputs use data before t, as before.

Logistic regression with the signed features (`lr_signed`) vs the fourth-round LR (`lr`), 60 s,
paired cluster-bootstrap z on PR-AUC:

| fold | PR-AUC lr | PR-AUC lr_signed | difference | z |
|---|---|---|---|---|
| 2026-01 | 0.117 | 0.131 | +0.014 | 2.0 |
| 2026-02 | 0.153 | 0.159 | +0.006 | 2.4 |
| 2026-03 | 0.102 | 0.114 | +0.012 | 2.9 |
| 2026-04 | 0.089 | 0.094 | +0.005 | 2.2 |
| 2026-05 | 0.078 | 0.088 | +0.010 | 2.1 |
| 2026-06 | 0.141 | 0.144 | +0.004 | 1.1 |
| 2026-07 | 0.076 | 0.083 | +0.008 | 1.2 |
| 2026-08 | 0.116 | 0.123 | +0.007 | 0.8 |
| 2026-09 | 0.102 | 0.112 | +0.009 | 2.0 |
| 2026-10 | 0.101 | 0.103 | +0.002 | 0.7 |
| pooled | 0.113 | 0.122 | +0.009 | 5.5 |

Positive in all 10 folds, above 2 SE in 6. Top 10 lr_signed coefficients (standardized inputs,
mean over folds, all with the same sign in every fold): secs_since_last -0.166, is_eth +0.160,
d_atm_missing -0.147, perp_ret_1m_signed +0.146, T -0.145, perp_ret_1m +0.090, k -0.084,
d_atm_iv_1h +0.083, perp_ret_5m -0.061, flow_imb_5m +0.034. The signed 1-minute return enters
with the expected sign: takers who trade with the last minute's move are more often toxic.

### 4. LightGBM (`src/models/toxic_gbm.py`)

LightGBM 4.7.0 (added to requirements.txt), on the lr_signed features (16 columns; NaNs left to
the trees). Per fold:
- **Inner validation split** (`toxic_folds.inner_split`): the last 20% of the fold's training
  period [t0, cutoff) is validation; inner train is the training rows with t < validation start
  - 5 min. Validation ends before the cutoff, so tuning never sees the test month.
- **Grid** (small, as asked): learning rate {0.05, 0.1} x max depth {4, 6} x min child samples
  {200, 2000}, num_leaves = min(2^depth - 1, 63), up to 1000 trees, early stopping after 100
  rounds on validation average precision. The best config is refitted on the whole training
  set with its best number of trees. Chosen: depth 6 in 8 of 10 folds, learning rate 0.05 in 7,
  106 to 550 trees.

| fold | base rate | PR-AUC lr_signed | PR-AUC gbm (SE) | gbm - lr_signed (z) | gbm top 10%: P / R / lift | gbm top 20%: P / R / lift | lr_signed lift top 10% / 20% |
|---|---|---|---|---|---|---|---|
| 2026-01 | 7.7% | 0.131 | 0.242 (0.011) | +0.111 (10.3) | 27.0% / 35.0% / 3.50 | 22.2% / 57.5% / 2.88 | 2.20 / 1.74 |
| 2026-02 | 11.7% | 0.159 | 0.258 (0.005) | +0.099 (20.8) | 30.0% / 25.6% / 2.56 | 26.5% / 45.2% / 2.26 | 1.64 / 1.43 |
| 2026-03 | 7.9% | 0.114 | 0.222 (0.008) | +0.108 (13.2) | 25.5% / 32.4% / 3.24 | 21.1% / 53.9% / 2.69 | 1.71 / 1.46 |
| 2026-04 | 5.8% | 0.094 | 0.187 (0.007) | +0.092 (17.0) | 21.0% / 36.1% / 3.60 | 17.2% / 59.0% / 2.95 | 1.95 / 1.64 |
| 2026-05 | 5.2% | 0.088 | 0.192 (0.012) | +0.104 (11.6) | 20.2% / 38.8% / 3.88 | 16.0% / 61.4% / 3.07 | 2.07 / 1.68 |
| 2026-06 | 9.1% | 0.144 | 0.233 (0.008) | +0.089 (13.9) | 26.6% / 29.3% / 2.93 | 23.3% / 51.4% / 2.57 | 1.92 / 1.68 |
| 2026-07 | 4.8% | 0.083 | 0.185 (0.015) | +0.102 (10.7) | 19.9% / 41.5% / 4.15 | 15.3% / 63.7% / 3.19 | 2.07 / 1.64 |
| 2026-08 | 6.5% | 0.123 | 0.232 (0.013) | +0.109 (9.3) | 24.5% / 37.7% / 3.76 | 19.6% / 60.3% / 3.02 | 2.29 / 1.81 |
| 2026-09 | 7.0% | 0.112 | 0.212 (0.010) | +0.100 (12.9) | 24.2% / 34.5% / 3.45 | 19.5% / 55.7% / 2.78 | 2.00 / 1.63 |
| 2026-10 | 6.5% | 0.103 | 0.232 (0.013) | +0.129 (11.4) | 24.2% / 37.3% / 3.73 | 19.1% / 58.9% / 2.95 | 1.98 / 1.64 |
| pooled | 7.7% | 0.122 | 0.227 (0.003) | +0.105 (40.7) | 25.8% / 33.5% / 3.35 | 21.3% / 55.4% / 2.77 | 1.95 / 1.62 |

(Lift SEs 0.05 to 0.15 per fold; all in `results/phase3_gbm_metrics.csv`.)

**Calibration** (`results/phase3_gbm_calibration.csv`, reliability bins in
`phase3_gbm_reliability.csv`). Brier score per fold, lr_signed -> gbm: 0.070 -> 0.064,
0.103 -> 0.096, 0.072 -> 0.066, 0.055 -> 0.051, 0.050 -> 0.046, 0.081 -> 0.075,
0.046 -> 0.042, 0.060 -> 0.055, 0.064 -> 0.060, 0.060 -> 0.055; pooled 0.0701 -> 0.0646.
ECE (10 equal-count bins) lr_signed 0.007 to 0.036, gbm 0.004 to 0.027. The largest errors are
level shifts from base-rate drift: in 2026-02 both models predict about 8 to 9% against an
observed 11.7%; in 2026-04, 05 and 07 they over-predict. Neither model is recalibrated per
month.

**Importance** (mean over folds; `results/phase3_gbm_importance.csv`):

| feature | gain share | permutation AP drop (min to max over folds) |
|---|---|---|
| k | 0.369 | 0.090 (0.079 to 0.099) |
| perp_ret_1m_signed | 0.217 | 0.026 (0.022 to 0.034) |
| perp_ret_5m_signed | 0.188 | 0.031 (0.018 to 0.048) |
| T | 0.072 | 0.021 (0.011 to 0.034) |
| d_atm_iv_1h | 0.031 | 0.003 |
| perp_ret_5m | 0.027 | 0.001 |
| perp_ret_1m | 0.018 | 0.001 |
| flow_imb_1m | 0.017 | 0.003 |
| is_eth | 0.017 | 0.008 |
| flow_imb_5m | 0.014 | 0.002 |

By permutation, the top 10 are k, perp_ret_5m_signed, perp_ret_1m_signed, T, is_eth,
d_atm_iv_1h, flow_imb_1m, flow_imb_5m, secs_since_last, perp_ret_5m. flow_imb_5m_signed, side,
size_ratio and d_atm_missing contribute almost nothing.

**Is the gain the label's tick geometry?** (`scripts/gbm_diagnostics.py`) The label is
markout > tick, and tick / vega in vol points depends strongly on k, T and price. A tree can learn
where one tick is small relative to typical markouts, which says nothing about the trader. Two
checks:
- Adding log(tick / vega x 100) and 1[price < 0.005] to lr_signed (both known to the maker at the
  fill) closes 21 to 40% of the GBM - LR gap. GBM still beats this LR by 0.060 to 0.086 PR-AUC
  (z 6.7 to 13.9) in every fold.
- Within quintiles of the threshold in vp, GBM's PR-AUC is 1.6 to 2.5 times lr_signed's.
So part of the gain is threshold geometry, and most is non-linear structure in k, T and the
signed perpetual returns (e.g. momentum effects that differ by moneyness).

### 5. Economic check (`scripts/toxic_economics.py`, reporting only)

Maker P&L of a test order (coin, a contracts): a (e - fee - m). e is the fill-weighted
s (price - mark) (the maker's edge against mark), fee = min(0.0003, 0.125 price) per contract,
m is the 60 s markout. This is a 60 s mark-to-market against mid holding the trade's vol gap to
mark fixed. A maker skips the top q of orders by score; change = minus the P&L of the skipped
orders. **Assumptions:** the maker would have filled every order and skipping one changes
nothing else (no queue position, no effect on other fills, no inventory, hedging or capital
cost); mark is the mid proxy (section 2: e understates the edge against mid); P&L is not
realized.

Totals over all 2.37 M test orders (10 folds): BTC edge +265, fee -727, markout -72, P&L -534
BTC; ETH +2,877, -4,831, -826, P&L -2,780 ETH (-45.3 M USD at F0). Per contract (1e-4 coin):
BTC edge 0.88, fee 2.41, markout 0.24; ETH 1.52, 2.56, 0.44. **Quoting every trade loses money,
and the loss is mostly the fee exceeding the edge measured against mark, not markouts.** These
totals are dominated by size (the top 1% of orders by |P&L| carry 33% (BTC) and 37% (ETH) of it)
and by the mark bias, so the absolute level is not a realistic maker P&L.

Because the average order loses, skipping any 10% of orders at random already "gains" 10% of
the loss. What a model adds is the change beyond random:

| model | q | USD change | beyond random | markout avoided (USD) | random skip markout avoided |
|---|---|---|---|---|---|
| lr_signed | 10% | +7.36 M | +2.82 M | 1.41 M | 0.70 M |
| lr_signed | 20% | +15.03 M | +5.96 M | 2.29 M | 1.40 M |
| gbm | 10% | +4.81 M | +0.27 M | 2.31 M | 0.70 M |
| gbm | 20% | +10.42 M | +1.35 M | 3.69 M | 1.40 M |

Per 1,000 orders the pooled change is BTC +0.028 (gbm, 10%), +0.065 (gbm, 20%), +0.040 and
+0.092 (lr_signed) coin; ETH +0.88, +1.48, +1.66, +2.42 coin. Per fold
(`results/phase3_economics_by_fold.csv`) lr_signed beats random in 10/10 folds at both q; gbm in
4/10 at 10% and 9/10 at 20%.

**Reading.** Decomposition of the 10% skip beyond random (pooled, M USD; positive helps the
maker):

| model | markout avoided | edge kept (not given up) | fee saved | total beyond random |
|---|---|---|---|---|
| lr_signed | +0.71 | +1.11 | +1.00 | +2.82 |
| gbm | +1.61 | -1.26 | -0.08 | +0.27 |

GBM finds markout best, as its PR-AUC says. Its top 10% are near-ATM (median |k| 0.02),
short-dated (3.7 days) and higher-priced (median 0.0145 coin) orders. On those the maker also
earned a wide edge, so skipping them gives up almost as much edge as it saves in markout. Toxic
flow there already pays for itself, at least against mark. lr_signed's gain is mostly not
toxicity: its top 10% are 61% ETH (vs 28% of all orders) and 24% fee-capped cheap options, where
edge is thin and the fee large, so skipping them saves fee and loses little edge. Both
components depend on the mark bias (section 2) and the fee tier. With equal-weight 0/1 labels
the classifier ranks orders by toxicity, not by P&L; an economically targeted model would
predict a (e - fee - m) directly or weight rows by size. This check is not a simulation: Phase 4
will model quotes, fills and hedging.

### 6. Tests (fifth round)

- `tests/test_toxic_baselines.py`: taker direction for the four call or put, buy or sell cases;
  signed features on a hand-built example (perp up 1%: call buyer and put seller +0.01, put
  buyer and call seller -0.01); feature list and frame.
- `tests/test_toxic_folds.py`: inner split has no overlap with validation or the test month,
  ends before the cutoff, respects the 5 min gap and takes the last 20% of the period.
- `tests/test_toxic_gbm.py`: Brier and ECE for calibrated and 2x overconfident scores;
  num_leaves cap.

### 7. Weak points of this round

- The label is a one-tick rule, and the edge against mark is below the fee. Both make the
  label and the P&L sensitive to the mark bias (section 2) and to the fee tier.
- Part of GBM's gain is label geometry (21 to 40% of the gap closes with the threshold as an
  LR input).
- Ranking metrics and P&L disagree (GBM wins on PR-AUC and markout avoided, LR on P&L change
  beyond random), because toxic orders near the money also pay the widest edge and the label
  ignores edge, fee and size.
- Calibration drifts with the monthly base rate.
- Tuning is a small grid on one inner split per fold.

## Final round (2026-12-11)

### Holdout procedure (frozen before November was read)

Written and committed before `src/models/toxic_holdout.py` was run. The script refuses to run
a second time (marker file `results/phase3_holdout_RUN.txt`).
- Test: 2026-11-01 to 2026-12-01 UTC. Cutoff = test start - 5 min. Train: every labelled OTM
  order with t < cutoff. Data from 2026-12-01 on is not read.
- Label: Standard-tier break-even rule, the half-spread table from OTM trades in
  [cutoff - 30 d, cutoff).
- Models, each fitted once on the whole training set with the procedure used on the folds:
  lr_signed (logistic regression on the 16 signed-model features), gbm (LightGBM classifier,
  hyperparameters chosen by the same inner split and grid), gbm_pnl (LightGBM Huber regression of
  a (e - fee - m), same inner split and grid).
- Metrics: PR-AUC with cluster-bootstrap SE, precision, recall and lift at the top 10% and 20%,
  paired PR-AUC difference gbm - lr_signed, Brier score and ECE, skip economics beyond a random
  skip (markout, edge and fee parts).
- **No change of any kind is made after the November results are seen.** Whatever they are,
  they are reported as they come out.

### VIP1 fee sensitivity (`scripts/fee_tier_sensitivity.py`, reporting only)

VIP1: maker fee min(0.00025, 0.1042 x price) per contract vs Standard min(0.0003, 0.125 x price).
- **60 s toxic base rate: unchanged**, 7.68% pooled and identical in every fold to four
  decimals. The tick floor binds for 99.8 to 100% of orders at either tier, because H - fee stays
  below the tick when the fee falls by 17%.
- **Skip economics** (same Standard-trained scores, fees at VIP1). The total maker P&L over the
  10 test months goes from -45.3 M to -34.7 M USD (fees -64.2 M -> -53.5 M USD; BTC -534 -> -413
  coin, ETH -2,780 -> -1,975 coin). It is still negative: even at VIP1 the fee exceeds the edge
  measured against mark. Beyond-random value of the skips: lr_signed +2.82 M -> +2.66 M (10%),
  +5.96 M -> +5.53 M (20%); gbm +0.27 M -> +0.28 M, +1.35 M -> +1.37 M; gbm_pnl +31.3 M -> +25.9 M,
  +32.8 M -> +27.1 M. Only the fee part changes; the ranking of the three models does not.

### P&L regression (`src/models/toxic_pnl.py`)

LightGBM with Huber loss on y = a (e - fee - m), coin per order, Standard fees, mark as the mid
proxy. **The mark-as-mid choice understates the maker's edge**: on traded instruments the mark
sits toward the side the taker hits (fifth round, section 2; 761 December trades, so tentative).
Huber delta = 90th percentile of |y| on the inner training rows (0.0033 to 0.0035 coin). Same
folds, inner split and grid as the classifier. Features: the classifier's 16 plus ln(amount) and
the fill price (known at the fill; P&L scales with them). Ranking for the skip: predicted P&L x
F0 (USD), lowest first.

- Correlation of prediction and realized P&L on the test months: 0.35 to 0.50.
- **Tuning budget binds**: every fold chose the largest config (learning rate 0.1, depth 6, min
  child samples 200) and all 1,000 trees, i.e. validation loss was still falling. The budget was
  kept as specified; a larger grid would likely do better.
- Gain share: ln(amount) 0.48, secs_since_last 0.22, price 0.16, perp_ret_1m_signed 0.03, the
  rest below 0.03.

Skip economics, all three models, pooled over the 10 folds (USD, beyond a random skip of the same
size; positive helps the maker):

| model | q | change | beyond random | markout avoided | edge kept | fee saved | beyond random per 1,000 orders, BTC / ETH coin |
|---|---|---|---|---|---|---|---|
| lr_signed | 10% | +7.36 M | +2.82 M | +0.71 M | +1.11 M | +1.00 M | +0.009 / +1.23 |
| lr_signed | 20% | +15.03 M | +5.96 M | +0.89 M | +2.49 M | +2.58 M | +0.030 / +1.57 |
| gbm | 10% | +4.81 M | +0.27 M | +1.61 M | -1.26 M | -0.08 M | -0.003 / +0.46 |
| gbm | 20% | +10.42 M | +1.35 M | +2.29 M | -0.81 M | -0.13 M | +0.003 / +0.63 |
| gbm_pnl | 10% | +35.82 M | +31.28 M | +3.50 M | -4.34 M | +32.12 M | +0.217 / +2.75 |
| gbm_pnl | 20% | +41.91 M | +32.84 M | +3.98 M | -5.32 M | +34.18 M | +0.224 / +3.19 |

Per fold (`results/phase3_economics_by_fold.csv`), gbm_pnl beats random in 10/10 folds at both q
(+2.3 M to +4.5 M USD at 10%). It also avoids the most markout (+0.17 M to +0.52 M per fold).

**Reading.** The P&L model's value is almost all fees saved: it skips the largest orders, whose
fee exceeds their edge against mark. That part follows from order size and the fee schedule,
not from information about the trader. It is also exactly the part that depends on the
mark-as-mid bias: if the true edge against mid is larger, those orders lose less than measured.
Its markout avoided (+3.5 M at 10%, twice the classifier's +1.6 M) is the part that is about
toxicity, and it comes with a size weighting the 0/1 classifier lacks. The ranking of the three
models by beyond-random P&L is the same at Standard and VIP1 fees.

### Holdout results (November 2026, run once on 2026-12-11 06:22 UTC; nothing changed afterwards)

Training: 2,722,014 labelled orders before the cutoff (toxic rate 7.70%). Holdout: 205,010
labelled November orders, threshold coverage 100%, **toxic rate 9.58%** (higher than any
training month except February). Chosen hyperparameters: gbm learning rate 0.1, depth 6, min child
samples 2000, 97 trees; gbm_pnl learning rate 0.1, depth 6, min child samples 200, 1,000 trees
(the tree cap again, as on every fold).

| model | PR-AUC (SE) | top 10%: precision / recall / lift (SE) | top 20%: precision / recall / lift (SE) | Brier | ECE | mean prediction |
|---|---|---|---|---|---|---|
| lr_signed | 0.145 (0.009) | 18.3% / 19.1% / 1.91 (0.09) | 15.6% / 32.5% / 1.62 (0.04) | 0.0859 | 0.019 | 7.7% |
| gbm | 0.255 (0.008) | 29.3% / 30.5% / 3.05 (0.06) | 24.6% / 51.4% / 2.57 (0.04) | 0.0785 | 0.010 | 8.7% |

gbm - lr_signed PR-AUC: +0.110 (paired SE 0.008, z 13.2). Both models under-predict November's
level (mean prediction 7.7% and 8.7% vs 9.6% observed): the same base-rate drift seen across
folds. The ranking holds: PR-AUC relative to the base rate is 1.5 (lr_signed) and 2.7 (gbm),
in line with the folds (1.6 and 3.0 pooled).

Skip economics on November (USD; maker P&L over all holdout orders -6.14 M; BTC -80.8 coin,
ETH -392.1 coin; fee 110.0 / 556.0 coin vs edge against mark 40.2 / 269.5 coin):

| model | q | change | beyond random | markout avoided | edge kept | fee saved | beyond random per 1,000 orders, BTC / ETH coin |
|---|---|---|---|---|---|---|---|
| lr_signed | 10% | +0.89 M | +0.28 M | +0.15 M | +0.22 M | -0.08 M | +0.021 / +0.80 |
| lr_signed | 20% | +1.84 M | +0.61 M | +0.13 M | +0.39 M | +0.10 M | +0.044 / +1.57 |
| gbm | 10% | +0.88 M | +0.27 M | +0.20 M | -0.02 M | +0.08 M | +0.023 / +0.54 |
| gbm | 20% | +1.69 M | +0.46 M | +0.29 M | +0.03 M | +0.14 M | +0.041 / +0.68 |
| gbm_pnl | 10% | +4.62 M | +4.00 M | +0.45 M | -0.65 M | +4.20 M | +0.395 / +1.81 |
| gbm_pnl | 20% | +5.44 M | +4.21 M | +0.49 M | -0.93 M | +4.64 M | +0.405 / +2.67 |

On November the two classifiers add about the same beyond random at 10% (+0.28 M and +0.27 M).
The gbm classifier avoids more markout and lr_signed keeps more edge. The P&L regression again
adds the most, mostly as fees saved on large orders, and avoids the most markout.

## Phase 3 conclusion

What the evidence supports, with its limits:

1. **The label is "60 s markout against the maker > one tick".** With Standard-tier fees
   (official schedule: 3 bps, 12.5% premium cap) the maker's median edge after fees is negative:
   the fee is 2.2 to 5.6 times the median effective half-spread measured against mark. So the
   break-even threshold max(H - fee, tick) is the tick for 99.8 to 100% of orders. At VIP1 fees
   nothing changes (base rate 7.68% at both tiers). The per-fold half-spread tables, built to
   avoid leakage, do not affect the label.
2. **Toxic flow is predictable, and non-linearly.** On 10 walk-forward folds LightGBM roughly
   doubles PR-AUC over logistic regression with the same signed features (pooled 0.227 vs 0.122,
   base rate 0.077, paired z 41), and on the November holdout 0.255 vs 0.145 (base rate 0.096,
   z 13). The key inputs are moneyness, tenor and the perpetual's last 1 and 5 minutes signed by
   the taker's direction: takers who trade with the move are more often toxic. Part of the GBM
   gain is the label's tick geometry (tick / vega varies with k, T and price): giving the LR the
   threshold itself closes 21 to 40% of the gap, but GBM still wins in every fold, and within
   quintiles of the threshold it keeps 1.6 to 2.5 times the LR's PR-AUC. Most of the gain
   survives with the threshold held roughly fixed.
3. **Toxicity ranking is not P&L ranking.** GBM finds toxic flow better (it avoids the most
   markout of the two classifiers), but its top scores are near-ATM, short-dated orders that also
   pay the widest edge, so skipping them gives up much of what it saves. Logistic regression earns
   more beyond random on the folds by skipping fee-heavy, thin-edge orders (mostly ETH and cheap,
   fee-capped options), not because it detects toxicity better. On November the two are about
   equal (+0.28 M and +0.27 M USD beyond random at 10%). A model trained on the P&L itself
   (Huber regression of a (e - fee - m)) adds the most (+31 M over the 10 folds, +4.0 M on
   November at 10%), mostly by skipping large orders whose fee exceeds their edge against mark,
   and it also avoids the most markout.
4. **The mark-as-mid bias is real but tentative.** On 761 December trades the mark sits toward
   the side the taker hits (median 0.41 quoted half-spreads off mid), so the edge against mark
   understates the maker's edge against mid by about 0.1 to 0.2 vp. It does not change the label
   (the floor binds), but it inflates the measured losses and the fee-driven part of every P&L
   number above, especially the P&L regression's. The negative total maker P&L (-45 M USD over
   10 months at Standard fees, -35 M at VIP1) is a property of this measurement, not a realistic
   market-maker P&L.
5. **November is not a perfectly clean holdout.** It was excluded from every table, threshold,
   fit and hyperparameter choice and evaluated once with frozen code. But earlier choices were
   made from statistics over the full sample with November in it: the step 1 dataset and its
   pooled half-spread table, and the second-round choices (OTM only, the perpetual-traded label
   filter, order-level grouping, the 60 s primary horizon), whose base rates and losses were
   computed on all data before the holdout was set aside. Its role was protected, not perfect. **Data after 2026-12-10 is the clean test set** for any later claim; none of it has
   been used.

Weak points carried into Phase 4: equal-weight 0/1 labels that ignore size, edge and fee;
calibration that drifts with the monthly base rate; a small tuning grid that binds for the P&L
regression (always the largest config and 1,000 trees); the mark as mid proxy; and a P&L that is
a 60 s mark-to-market with no queue, fill, inventory or hedging model.
