# Crypto Options Pricing and Market-Making Simulator

A UMass Math Directed Reading Program project on BTC and ETH options from Deribit's public API.
The plan has four phases, built in order:

| Phase | Content | Status |
|---|---|---|
| 1 | Black-76 baseline and data quality: pricing, Greeks, IV solver, cleaning, vol surface | **Done** (SVI fit deferred) |
| 2 | Neural network vol correction: PyTorch MLP on market IV minus baseline IV | **Done** |
| 3 | Toxic-flow classifier: markout labels, XGBoost vs logistic regression, SHAP | Planned |
| 4 | Market-making simulator: event-driven replay, toxic-flow spread widening, delta hedging, fees | Planned |

Methodology rules for every phase: no lookahead (a feature at time t uses only data with timestamp
<= t), walk-forward splits only, Deribit's published fees and real bid/ask spreads, every assumption
stated in code and docs, and weak or negative results reported as they are.

## Conventions
- Timestamps UTC. Raw tables keep Deribit millisecond epochs; analysis uses timezone-aware pandas.
- T in years, ACT/365, from expiration minus observation timestamp.
- Option prices kept in coin, as Deribit quotes them. Vols are decimals in code (0.65 = 65 vol).
- Pricing is Black-76 off the forward F = Deribit's `underlying_price`, not spot Black-Scholes.
  r = 0 (Deribit's `interest_rate` is 0.0 in every row).

## Phase 1

### 1. Data pipeline
Details: `docs/data_collection.md`, `docs/data_audit.md`, `docs/data_notes.md`.

- **Storage:** PostgreSQL, schema with per-column units in `src/db/schema.sql`.
- **Live collector** (`src/collect/collector.py`), every 5 minutes for BTC and ETH: instruments,
  option and future quotes (`get_book_summary_by_currency`), trades, and the index. Each job
  writes one row to `collector_runs`, so every gap is visible. Option trades are stored raw;
  futures and perpetual trades as 1-second bars.
- **Historical backfill** (`src/collect/backfill.py`) from history.deribit.com: 12 months of
  option trades and futures/perpetual 1-second bars (2025-11-28 to 2026-11-27), plus a daily
  task that refills the last 14 days.
- **Audit of the backfill** (`src/clean/audit.py`): 0 `trade_seq` gaps in 5.48M option trades and
  in every dated-future and perpetual day. The perpetual sequence check across 730 day boundaries
  accounts for all 88.8M trades to within 10. Two thresholds fail: perpetual staleness (p99 gap
  between 1-second bars is 31 s for BTC, 49 s for ETH) and 6 BTC option trades after expiry.
- **Monitoring:** a health check every 15 minutes (`src/collect/health.py`) and a one-line status
  at the start of every work session (`src/collect/status.py`).

**Quote coverage is the binding data limit.** The history API serves no quotes, so bid/ask
snapshots exist only where the live collector ran. As of 2026-12-09 03:00 UTC: 439 of 3,133
five-minute slots covered per currency (14.0%) since 2026-11-28. The largest hole is an
8-day collector outage (2026-11-30 17:50 to 2026-12-08 22:15 UTC, 2,357 slots) caused by a
database credentials change; most other gaps are laptop sleep. Trades and bars for those periods were
recovered from the history API; quotes cannot be.

### 2. Black-76 pricing and Greeks
`src/pricing/black76.py`, NumPy-vectorized (scalars or arrays).

    C = D [F N(d1) - K N(d2)],  P = D [K N(-d2) - F N(-d1)],  D = exp(-r T)
    d1 = [ln(F/K) + sigma^2 T / 2] / (sigma sqrt T),  d2 = d1 - sigma sqrt T

Tests (`tests/test_black76.py`): known value (ATM call, F = K = 100, T = 1, sigma = 0.2:
7.9656), put-call parity, every Greek against finite differences on a grid of moneyness,
expiry, vol and rate, zero-vol and zero-time limits equal to (discounted) intrinsic, vectorized equals
scalar, and bad inputs rejected.

**Inverse option conversion** (`scripts/check_inverse_conversion.py`,
`results/inverse_conversion_2026-12-08.csv`). Deribit options are quoted and settled in the coin.
The claim: coin price = Black-76 USD price / F, with F = `underlying_price`. This is exact, not a
convention: the payoff (S_T - K)+ / S_T coin is (S_T - K)+ USD, and covered interest parity gives
V_coin = e^(-r_coin T) B76(F) / F. Test: price every quote of 2026-12-08 at Deribit's mark IV and
compare with Deribit's mark price, for two candidate divisors.

| ccy | divisor | n | median abs err (coin) | median err (bps of mark) |
|---|---|---|---|---|
| BTC | forward F | 22,680 | 7.1e-6 | 1.4 |
| BTC | spot index | 22,680 | 1.1e-4 | 18.6 |
| ETH | forward F | 16,190 | 1.35e-5 | 2.4 |
| ETH | spot index | 16,190 | 1.2e-4 | 26.8 |

Dividing by spot is wrong by the basis. A residual of about 5e-5 coin remains with the forward,
even for deep ITM options. A likely cause: within one snapshot, F differs between rows by up to
2.8 bps (median 0.27), since each row is stamped at its own instant. Not proven.

### 3. Implied vol solver
`src/pricing/implied_vol.py`: safeguarded Newton with bisection fallback, vectorized, bracket
0.1 to 500 vol points, with a reason code for every option (`ok`, `below_intrinsic`,
`above_max`, `no_convergence`). Round trip recovers sigma to 1e-8 in tests, including hard cases
that need bisection.

Validation (`scripts/check_implied_vol.py`, `results/implied_vol_check_2026-12-09.csv`): our IV
from Deribit's mark price vs Deribit's mark IV, 16,668 quotes of 2026-12-09, 16,417 solved.

| \|delta\| | n | median abs err (vol pts) | p99 abs err (vol pts) |
|---|---|---|---|
| 0 to 0.05 | 3,279 | 0.009 | 0.53 |
| 0.05 to 0.25 | 3,022 | 0.006 | 0.32 |
| 0.25 to 0.75 | 4,066 | 0.013 | 0.60 |
| 0.75 to 0.95 | 3,021 | 0.056 | 2.7 |
| 0.95 to 1 | 3,280 | 0.86 | 63.5 |

Median signed error is about 0 in every bucket. The deep ITM errors are not a solver error: vega
is near zero there, so the 5e-5 coin residual above becomes tens of vol points. The 251 unsolved
quotes have a Deribit mark below intrinsic (median 8 hours to expiry). Consequence: **all IV work
uses OTM quotes only**, which carry the same information through parity.

### 4. Quote cleaning
`src/clean/filters.py`. Thresholds fixed before running on data; reasons in `docs/data_notes.md`.
Waterfall for 2026-12-09 UTC, 22 snapshots (`results/clean_waterfall_2026-12-09.csv`), each row
counted against the first filter it fails:

| filter | rule | BTC | ETH |
|---|---|---|---|
| rows in | | 11,880 | 8,492 |
| quotes_valid | bid and ask present, 0 < bid < ask | -590 | -464 |
| min_expiry | T >= 1 day | -441 | -514 |
| otm | puts K < F, calls K >= F | -5,654 | -3,916 |
| moneyness | \|ln(K/F)\| / sqrt(T) <= 1.5 | -1,287 | -991 |
| rel_spread | (ask - bid) / mid <= 0.5 | 0 | 0 |
| parity | mid parity deviation <= average half-spread | 0 | 0 |
| iv_ok | mid IV solves | 0 | 0 |
| rows out | | 3,908 | 2,607 |

The spread and parity filters removed nothing on this day. This was checked: wide spreads occur
only in wings the moneyness band already removes, and the largest parity deviation is 0.65 of
the tolerance. Tightening rel_spread to 0.3 removes nothing more; at 0.2 it removes 2.3% (BTC)
and 1.5% (ETH) of clean rows, almost all with |delta| < 0.1. Mid IV vs mark IV on clean rows:
median abs 0.09 vol points, p99 abs 1.3.

### 5. Vol surface
`src/pricing/surface.py`, `scripts/plot_vol_surface.py`, `scripts/check_strike_arbitrage.py`. Full write-up:
`docs/vol_surface.md`. Plots in `results/`: `vol_smile.png`, `vol_atm_term.png`, `vol_rr_bf.png`,
`vol_surface_heatmap.png`.

Shape, from one snapshot per currency (2026-12-09 00:55 UTC):
- **Skew:** the 25-delta risk reversal is negative at all 10 expiries in both coins (puts above
  calls): BTC -12.5 to -16.6 vol points, ETH -7.6 to -15.0, flattening with T for ETH.
- **Smile minimum** is on the call side (k > 0) at every expiry and moves out with T.
- **ATM term structure** peaks at the 2-day expiry (BTC 84.3, ETH 86.1) and falls to 62.3 and
  69.2 at 289 days. ETH ATM IV is above BTC at every expiry, by 1.8 to 6.9 vol points.
- **25-delta butterfly** is positive and shrinks with T, slightly negative at the long end.

No-arbitrage checks, model-free, on the quotes:
- **Calendar:** total variance sigma^2 T non-decreasing in T at fixed k. 0 violations on the
  snapshot above (146 expiry pairs per currency on a k grid).
- **Strike checks** on every clean snapshot (458 per currency, 2026-11-28 to 2026-12-09), at
  three levels: at the mids, beyond what tick rounding of the quotes can explain, and executable
  at the bid/ask (before fees).
  - **Monotonicity** (call prices non-increasing in strike), 288,344 neighbouring pairs: ETH has
    no violation; BTC has 342 at the mids (0.2%), of which 314 are two strikes quoted at the same
    coin price. 2 go beyond tick rounding (1.5x and 2.0x the bound). None is executable.
  - **Butterfly** (call prices convex in strike), 277,601 triplets: 11.7% (BTC) and 6.4% (ETH)
    break convexity at the mids, but 99.4% of those are within tick rounding (median size $0.18
    per coin, 0.16 bps of F). 148 go beyond, at most 6.2x the bound. The single "executable"
    case is exactly zero at the coin quotes.
  - So the cleaned surface is arbitrage-free in strike at the quotes, and at the mids up to tick
    rounding in all but 150 of 566,945 checks.

### Limitations of Phase 1
- **Quote coverage is 14%** of 5-minute slots since collection began, with an 8-day hole. The
  vol surface shape is one snapshot; nothing here says how stable it is over time.
- **Book summary data has no sizes and no bid/ask IV.** Bid/ask IVs are our own; "executable"
  checks assume the full size is available at the quote and ignore fees.
- **Snapshots are not simultaneous.** Rows of one snapshot are stamped milliseconds apart and F
  moves between them (up to 2.8 bps). The 5e-5 coin mark residual is not fully explained.
- **Deep ITM and sub-1-day options are excluded** from IV work (ill-conditioned or dominated by
  forward noise). Wings beyond 1.5 scaled moneyness are cut.
- **Linear interpolation** in k and delta, no parametric fit. SVI is future work
  (`docs/vol_surface.md`).
- Strike checks cover only cleaned strikes, and the lower call-spread bound (slope >= -1) is
  not checked.
- The forward for options without a listed future (daily and weekly expiries) is Deribit's
  synthetic underlying, taken as given.

## Phase 2: neural network vol correction

Full write-up, with every table: `docs/phase2_dataset.md`. Code: `src/features/`, `src/models/`.

**Task.** Predict the implied vol of each option trade (our Black-76 IV from the trade price,
OTM only) from information available before the trade. Dataset: 3.78M BTC and ETH trades,
2025-11-28 to 2026-12-09. Evaluation: expanding walk-forward by calendar month with a 1-day
embargo, 13 test months (2025-12 to 2026-12, December 1 to 9 only), all models compared on the
same 2,551,029 trades where every model has a prediction. Errors in vol points (vp), and in coin
via Black-76 at the predicted vol.

**Models**
- `flat_atm`: the trailing 1-hour ATM IV of the expiry, flat across strikes.
- `trailing_smile`: a parabola in k = ln(K/F) fitted to the same expiry's trades in the last
  hour, evaluated at the trade's k. Not fitted on the training folds. This is the bar.
- `smile_ridge`, `smile_huberlin`, `smile_mlp`: the smile plus a learned correction from 14
  inputs (moneyness, T, ATM IV, the smile's coefficients, 24 h realized vol, 25-delta risk
  reversal, taker direction, currency, missing flags). Ridge is least squares; `smile_huberlin`
  is linear with Huber loss; `smile_mlp` has 3 hidden layers (64-64-32) with Huber loss. Both
  Huber models are trained identically (AdamW, early stopping on the last 10% of the training
  window by time, seeds 0, 1, 2). Hyperparameters fixed before any test result.
- `mlp_only`: the same MLP on raw IV without the smile.
- `smile_mlp_guard`: `smile_mlp`, falling back to the smile when 24 h realized vol or ATM IV is
  above the 99th percentile of that fold's training data. **Designed after seeing the December
  2026 result; its numbers are not out of sample.**

**Results (all 13 months; MLP rows are the mean over 3 seeds)**

| model | MAE (vp) | median abs error (vp) | MAE (coin) |
|---|---|---|---|
| flat_atm | 6.69 | 2.71 | 1.76e-3 |
| trailing_smile | 1.57 | 0.76 | 5.84e-4 |
| smile_ridge | 1.58 | 0.78 | 5.98e-4 |
| smile_huberlin | 1.58 | 0.77 | 5.87e-4 |
| smile_mlp | 1.45 | 0.70 | 5.51e-4 |
| mlp_only | 2.53 | 1.12 | 1.06e-3 |
| smile_mlp_guard (not out of sample) | 1.39 | 0.70 | 5.15e-4 |

- **A trailing smile does most of the work.** It cuts the flat-ATM error by 76%.
- **The MLP beats the smile by about 8%** in MAE and median vol error (6% in coin). A gain
  "exceeds seed variation" only if every seed wins and the mean gain is more than 2 seed std;
  the MLP's gain over ridge and over the Huber-linear model passes this overall and for both
  currencies in vol points.
- **The gain is nonlinear.** Linear corrections, by least squares or Huber loss, are within
  0.01 vp of the smile. Of the MLP's 0.131 vp gain over ridge, 0.006 vp comes with the Huber
  loss and 0.125 vp with the hidden layers.
- **The gain is small and not uniform.** At the median it is 0.06 vp, while half the bid/ask
  spread near ATM is 0.3 to 0.5 vp (live quotes, 2026-11-28 to 2026-12-09). It appears only
  once the training window passes about 1M trades (from March 2026), is larger for BTC than
  ETH, and in coin terms is concentrated near the money.
- **It fails in stress.** In December 2026 (the 3 to 5 December vol event) the BTC MLP is worse
  than the smile, 5.79 vs 5.18 vp MAE, with a -2.4 vp bias. The guard brings BTC December to
  5.08 vp, but it was designed with that month in view.
- **Without the smile the MLP is not competitive** (`mlp_only`, 61% worse than the smile).

**Limitations of Phase 2**
- One stressed month in the test sample, and only 9 days of it; the guard needs a forward test.
- Trade IVs carry bid/ask bounce; the target is noisy at the scale of the gain.
- The ablation, the guard and a per-month MLP-vs-smile test were all specified after the step 3
  results were seen (the pre-registered test was MLP vs ridge).
- Coverage: models are compared on 75% of BTC and 51% of ETH test trades (where a trailing
  smile and ATM baseline exist); quiet periods and wings are under-represented.

## Phase 3: toxic-flow classifier
Details, every decision and its reason: `docs/phase3_dataset.md`.

**Data and label.** 3.05 M OTM BTC and ETH option orders (fills grouped by instrument, time and
side), Jan to Oct 2026 for walk-forward folds (expanding, monthly, 5 min gap), November 2026 as
the holdout (evaluated once), data after 2026-12-10 untouched. Label: the taker's 60 s markout
s (V_60 - V_0) at the trade's IV exceeds the maker's break-even, max(H - fee, tick), with H the
per-fold effective half-spread against mark and Standard-tier fees (official schedule: 3 bps,
12.5% premium cap). The median maker edge after fees is negative (fee 2 to 6 times H), so the
threshold is the tick for 99.8 to 100% of orders: **in practice the label is "markout > one
tick"**. Base rate 7.7% on the folds, 9.6% in November; unchanged at VIP1 fees.

**Models** (60 s, 10 folds; pooled, then November):

| model | PR-AUC folds | PR-AUC November | lift top 10%, folds / November |
|---|---|---|---|
| base rate | 0.077 | 0.096 | 1.0 / 1.0 |
| logistic regression (signed features) | 0.122 | 0.145 | 1.95 / 1.91 |
| LightGBM classifier | 0.227 | 0.255 | 3.35 / 3.05 |

LightGBM beats LR in every fold (paired cluster-bootstrap z 9 to 21) and in November (z 13). The
strongest inputs are moneyness, tenor and the perpetual's 1 and 5 minute returns signed by the
taker's direction (takers trading with the move are more toxic). Holding the label's tick
threshold roughly fixed (quintiles of tick / vega), most of the GBM gain remains.

**Toxicity is not P&L.** Skipping the top-scored 10% of orders, measured beyond a random skip of
the same size (USD, 60 s mark-to-market, mark as mid): GBM avoids the most markout but gives up
edge, because toxic orders near the money also pay the widest spread; LR gains more on the folds
(+2.8 M vs +0.3 M) by skipping fee-heavy, thin-edge orders; on November they are equal (+0.28 M,
+0.27 M). A LightGBM regression of the maker's P&L adds the most (+31 M folds, +4.0 M November),
mostly by skipping large orders whose fee exceeds their edge against mark.

**Limitations.** The mark sits toward the side the taker hits (761 trades, tentative), so edge
against mark understates the edge against mid; it inflates the fee-driven losses (the total
maker P&L is negative at both fee tiers) but not the label. November was protected (no fits,
tables or tuning) but earlier choices were made with it in the data, so it is not a perfectly
clean holdout; data after 2026-12-10 is the clean test set. Labels ignore size, calibration
drifts with the monthly base rate, and the tuning grid binds for the P&L regression.

## Phase 4: market-making replay (current phase)
Design: `docs/phase4_design.md` (reviewed 2026-12-11, settings fixed before results). Engine:
`src/mm/` (trade-driven replay, Black-76 quotes, fill rule, delta and vega limits, perpetual delta
hedging in a band, inverse-contract accounting, expiry settlement, P&L decomposition). Results of
the base run on 2025-12 to 2026-10: `docs/phase4_results.md`.

Base run, in short: all nine strategy and overlay combinations lose money in every month
(-6.2M to -14.0M USD over 11 months). Spread capture exceeds adverse selection and option fees
(+0.4M to +1.6M), but perpetual hedging of a large short-gamma book (-5.5M to -10.1M) and the
inventory residual dominate.

Iteration 1 (reservation-price skew, gamma limit and size ramp, Whalley-Wilmott band, funding,
residual split, random-skip control): losses fall to -1.2M to -6.3M, mostly through 5x to 25x less
hedged notional, but every run still loses. The residual is dominated by IV re-marking of the
inventory (-0.4M to -6.1M); funding is small. The overlay beats a random skip of the same orders
for two of three strategies (+0.12M, +0.29M), never through the 60 s adverse-selection line.

## Repository layout
    src/collect/   collector, backfill, health check, coverage and status
    src/db/        schema and connection helpers
    src/clean/     backfill audit, quote cleaning filters
    src/pricing/   Black-76, implied vol, vol surface diagnostics
    src/features/  Phase 2 forward, trade-IV dataset, trailing features; Phase 3 dataset, orders, folds
    src/models/    Phase 2 harness and models; Phase 3 evaluation, baselines, LightGBM, P&L model, holdout
    scripts/       validation and plotting scripts that write results/
    tests/         pytest (pricing, Greeks, solver, cleaning, surface, collector helpers, Phases 2 and 3)
    docs/          data collection, audit, data notes, vol surface, Phases 2 and 3
    results/       tables and plots referenced above

## Reproduce
Windows, Python 3.11+, PostgreSQL on localhost. From the repo root:

    python -m venv .venv
    .venv\Scripts\pip install -r requirements.txt
    .venv\Scripts\python.exe src\db\init_db.py           # creates the database, writes .env
    .venv\Scripts\python.exe -m src.db.apply_schema
    .venv\Scripts\python.exe -m src.collect.collector    # one collection pass (scheduled every 5 min)
    .venv\Scripts\python.exe -m pytest -q

Phase 1 results:

    .venv\Scripts\python.exe -m scripts.check_inverse_conversion --date 2026-12-08
    .venv\Scripts\python.exe -m scripts.check_implied_vol --date 2026-12-09
    .venv\Scripts\python.exe -m src.clean.filters --date 2026-12-09
    .venv\Scripts\python.exe -m scripts.plot_vol_surface --date 2026-12-09
    .venv\Scripts\python.exe -m scripts.check_strike_arbitrage

Phase 2 results (the dataset build reads the backfilled trades and bars):

    .venv\Scripts\python.exe -m src.features.vol_dataset --start 2025-11-28 --end 2026-12-09
    .venv\Scripts\python.exe -m scripts.noise_floor
    .venv\Scripts\python.exe -u -m src.models.step3     # walk-forward fits (resumable), guard, evaluation

Results depend on the quotes in your own database, since quotes cannot be backfilled.

Phase 3 results (in order; the holdout script runs once):

    .venv\Scripts\python.exe -m src.features.toxic_dataset
    .venv\Scripts\python.exe -m src.features.toxic_orders
    .venv\Scripts\python.exe -m src.features.toxic_folds
    .venv\Scripts\python.exe -m src.models.toxic_baselines
    .venv\Scripts\python.exe -m src.models.toxic_gbm
    .venv\Scripts\python.exe -m src.models.toxic_pnl
    .venv\Scripts\python.exe -m scripts.toxic_economics
    .venv\Scripts\python.exe -m scripts.fee_tier_sensitivity
    .venv\Scripts\python.exe -m src.models.toxic_holdout
