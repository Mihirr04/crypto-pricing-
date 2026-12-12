# Phase 4 design: market-making replay (step 1, design only)

Status 2026-12-11: reviewed. The decisions below were made by the author before any
replay result existed; the rest of this document is the proposal as reviewed. Items marked
**Decision needed** are resolved here.

## Review decisions and fixed settings (2026-12-11, before any result)

1. **Strategy 3 fair value: option (a).** The Phase 2 `smile_mlp` is refitted once per month
   with the frozen Phase 2 procedure (same cache, folds, 1-day embargo, hyperparameters, seeds
   0 to 2), saving weights (`src/models/fv_refit.py`, `data/phase4/fv_refit/`). Side-neutral fair
   IV = mean over the 3 seeds of (prediction at direction +1 + prediction at direction -1) / 2,
   with the Phase 2 guard (smile where it fires). The refits are checked against the saved
   Phase 2 predictions before use (`results/phase4_fv_refit_check.csv`).
2. **Phase 3 overlay: option (a).** The classifier and the P&L model are refitted on the same
   folds with the frozen procedure, without size_ratio, ln(amount) and the fill price
   (`src/models/toxic_quote_time.py`). The drop in PR-AUC and skip economics against the
   size-aware versions is reported as a result.
3. **Settings, fixed:** quote size 1 BTC / 10 ETH contracts per side; delta limit 5 BTC /
   50 ETH; vega limit 20,000 / 10,000 USD per vol point; hedge band 0.5 BTC / 5 ETH; final-test
   end date 2027-01-31. Fixed with them for the base run (chosen here, before any result):
   half-spread 1 vol point; fill haircut 100%; Standard fees; overlay = quote-time GBM classifier
   score in the top 10% of the previous month's scores, widen = half-spread x 2 on that side,
   skip = no quote on that side.
4. **Perpetual fees, primary source:** Deribit's official fee post
   ([insights.deribit.com/?p=116325](https://insights.deribit.com/?p=116325)), verified by the
   author: Standard perpetuals and futures 1.5 bps maker / 3.5 bps taker; VIP1 0 maker / 3 bps
   taker. Hedges are taker trades, so the base run uses 3.5 bps (VIP1 sensitivity: 3 bps). This
   matches the API's `maker_commission` / `taker_commission` (0.00015 / 0.00035).

Data available (all UTC, Deribit, BTC and ETH):
- Option trades 2025-11-28 to 2026-12-09 (backfilled, complete), each with price, amount, side,
  index price and Deribit mark price at the trade.
- Perpetual and dated-future trades and 1 s bars for the same period (Phase 2 forward).
- Option quote snapshots (book summary, top of book, every 5 min) only from 2026-11-28, with gaps
  when the laptop was in standby. There is **no historical order book**: the replay must be
  trade-driven.
- Out-of-sample model outputs: Phase 2 per-trade predictions for test months 2025-12 to 2026-12
  (3 seeds, `data/phase2/step3/runs/`; predictions only, no saved weights); Phase 3 per-order
  scores for 2026-01 to 2026-10 (walk-forward) and 2026-11 (holdout, evaluated once).

## 1. Event model

**Replay unit.** One event per taker order in the Phase 3 sense: on-book option fills grouped by
(currency, instrument, t, side). Block trades and combos are excluded, as in Phases 2 and 3.
Events are processed in time order; perpetual bars and trades drive hedging and marking between
events.

**Universe.** OTM options with T >= 1 day (the Phase 3 population, where the scores exist).
ITM options are not quoted: they trade rarely and have no Phase 3 score. Stated as a scope limit.

**Our quotes.** At each event, for the event's instrument, quotes are computed from information
with timestamp < t (strictly before the order):
- fair value FV in coin, from the strategy (section 2), priced off the forward F(t-) (Phase 2
  forward at t - 1 ms) with Black-76, coin price = B76 / F;
- half-spread in coin: h_coin = h_vp / 100 x vega_coin(t-), with h_vp in vol points;
- ask = ceil_to_tick(FV + h_coin), bid = floor_to_tick(FV - h_coin), with the Deribit tick at
  that price (0.0001 coin, 0.0005 from a price of 0.005). No bid if it would be below one tick.
- quoted size per side: a fixed number of contracts per currency (proposal: 1 BTC, 10 ETH,
  about 2 to 5 times the median order size of 0.2 BTC and 3 ETH), reduced or set to 0 by the
  inventory limits (section 3) and by Phase 3 skipping.
Quotes are assumed to be live at every event (continuous requoting with zero latency). A latency
sensitivity (quotes from information at or before t - 1 s) is in section 5.

**Fill rule.** A real taker buy order with VWAP price p_buy fills our ask a if a <= p_buy (at or
through); a taker sell fills our bid b if b >= p_sell. The fill is at our quote price (a or b),
for min(our quoted size, the order's amount) contracts. One fill per event per side (the taker
order is one event). The real order still happened as it did; we assume our quote does not
change whether or when the taker trades.

Math of one fill (taker buy, we sell q contracts at a): coin cash +q a minus maker fee
q x min(rate, cap x a); option position -q.

## 2. Strategies

All three use the same quoting, fill, inventory, hedging and fee logic; they differ only in FV.

1. **Deribit mark.** FV = the Deribit mark price of the instrument. Historically the mark is
   known only from trade records: each trade carries the mark at its timestamp. Primary: the mark
   in the event's own trade record (timestamp t, allowed by the "<= t" rule; Deribit computes the
   mark from the book and index, not from this trade, but it is contemporaneous and is flagged).
   Strict variant for sensitivity: the most recent mark of the same instrument strictly before
   t (earlier trades or quote snapshots), repriced to F(t-) at its own mark IV, at most 5 min
   old, else no quote.
2. **Black-76 with the trailing smile.** FV = B76(F(t-), K, T, smile_iv) / F(t-), smile_iv
   from the Phase 2 trailing smile (quadratic in k over the same expiry's trades in [t - 1 h, t),
   at least 8 trades, interpolation only). Already stored per trade in `vol_dataset.parquet`.
   No smile, no quote.
3. **Smile + MLP with the guard.** FV IV = the Phase 2 `smile_mlp_guard` prediction (smile_iv +
   MLP residual; the smile alone when the guard fires), mean over the 3 seeds.
   **Decision needed (side).** The MLP's inputs include the taker direction of the trade, and its
   target is the trade's IV, so the saved prediction for a buy is an estimate of where buyers
   trade (near the ask), not of mid. Adding a half-spread on top double-counts. Options:
   (a) recommended: refit `smile_mlp` once per month with the frozen Phase 2 procedure and
   hyperparameters, saving weights, and use FV = the mean of the predictions at direction +1 and
   -1 (side-neutral); (b) use the saved side-specific prediction as the quote for that side
   and add only an extra h_vp >= 0 (cheaper, no refit, but the "spread" is then partly
   learned). Until decided, strategy 3 is specified as (a).

**Phase 3 overlay** (on any of the three): widen or skip a side using a Phase 3 score.
- Widening: h_vp' = h_vp x (1 + w) when the side's score is in the top q of the reference
  distribution (proposal q = 10% and 20%, w = 1); skipping: quoted size 0 on that side.
- **Reference distribution, no lookahead.** Only test-month predictions were saved, so the top-q
  threshold for month m is the q quantile of the out-of-sample scores of month m - 1 (never of
  month m itself). The first Phase 3 month (2026-01) has no prior month and gets no overlay.
- **Decision needed (size).** The saved Phase 3 scores use the order's own size (size_ratio; and
  amount for the P&L model). A passive quote is posted before the order arrives, and Deribit has
  no last look, so a score that knows the order size cannot be used to change the quote it
  hits. Side is fine (the ask is only hit by buyers, so a side-specific score is legitimate).
  Options: (a) recommended: refit the Phase 3 classifier and P&L model on the same folds with
  the frozen procedure, dropping size_ratio, amount and price, and use those quote-time scores;
  (b) use the saved scores and label every result as a "last look" upper bound.

**How predictions join to events (no lookahead).**
- Phase 2: by trade_id (the first fill of the event's order; all fills share t and the
  instrument, so their FV inputs are identical). The prediction comes from the fold whose test
  month contains t; that fold was trained on trades with t < month start - 1 day. Each trade is
  in exactly one test month, so the join is unique.
- Phase 3: by the order key (currency, instrument, t, side), via the `row` index saved in
  `data/phase3/gbm_preds/<month>.parquet`. The fold was trained on orders with t < month start -
  5 min, and its labels used markouts up to t + 5 min < month start, so no training label
  overlaps the test month.
- The engine asserts, for every event, train_end(model) < t and that the event's month equals
  the prediction's fold month, and fails otherwise.
- Coverage: strategies 1 and 2 run on all months; strategy 3 on months with Phase 2
  predictions; the overlay on 2026-02 to 2026-11 (Phase 3 predictions plus a prior month).
  Comparisons between strategies use common events only, and coverage is reported.

## 3. Inventory, hedging, fees, accounting

**Units.** Each currency (BTC, ETH) has its own account in coin: cash balance, option positions
(contracts; 1 contract = 1 coin of underlying), perpetual position (USD contracts). USD values use
the index price at the time. Reported P&L is in USD, with coin holdings tracked and reported.

**USD delta of the book** (per currency, in coin of underlying), with the inverse correction:
- an option position of n contracts worth V_c coin each has USD value n V_c F = n B76(F), so its
  USD delta is n Delta_B76 (the Black-76 forward delta);
- coin cash C has USD value C x F, so USD delta C. Premium received in coin is therefore delta:
  selling a call for V_c coin adds -Delta_B76 + V_c, which is Deribit's premium-adjusted
  ("inverse") delta;
- a long inverse perpetual of N USD (BTC: 10 USD per contract, ETH: 1 USD) has coin P&L
  N (1 / F0 - 1 / F), whose USD value is N (F / F0 - 1): USD delta N / F0.
Total USD delta D = sum n Delta_B76 + C + sum N / F0 (plus the coin P&L held in the perpetual).
Vega V = sum n x vega_B76 in USD per vol point.

**Limits** (proposal, per currency; fixed before development runs): |D| <= 5 BTC / 50 ETH after
hedging, |V| <= 20,000 / 10,000 USD per vol point. A side whose fill would breach a limit is
quoted at size 0 (we stop quoting the side that adds exposure; the other side stays live).

**Delta hedging.** With the perpetual, inside a band: after each fill and at every 1-minute
mark, if |D| > band (proposal 0.5 BTC / 5 ETH), trade the perpetual to bring D to 0. Execution:
taker, at the first perpetual trade at or after t + 100 ms, plus one tick against us (BTC 0.5
USD, ETH 0.05 USD: the perpetual's quoted spread is usually one tick, and no perpetual book
history exists), rounded to whole contracts. Funding: the hedge position pays or receives the
perpetual's funding; historical funding comes from Deribit's public funding-rate history
(to be backfilled; until then funding is reported as a separate, excluded line).

**Fees.**
- Options: Standard tier, maker, min(0.0003 coin, 12.5% of the option price) per contract
  (official schedule: [support.deribit.com article 25944746248989](https://support.deribit.com/hc/en-us/articles/25944746248989),
  [insights.deribit.com](https://insights.deribit.com), verified by the author 2026-12-11).
  Delivery fee for options held to expiry: about 0.015% of the underlying, same cap (secondary
  sources; to be verified on the official page).
- Perpetual: Deribit's API reports `maker_commission` = 0.00015 and `taker_commission` =
  0.00035 (fractions of notional) for BTC-PERPETUAL and ETH-PERPETUAL (collector `instruments`
  table, 2026-11-28 to 2026-12-10). Secondary sources disagree (a 0.025% maker rebate and
  0.075% taker in an older [Deribit Medium post](https://medium.com/deribitofficial/deribit-general-user-information-8d7d0235b68a);
  0.00% / 0.05% in [FXEmpire](https://www.fxempire.com/exchanges/deribit)). The official fee
  page ([support.deribit.com article 25944746248989](https://support.deribit.com/hc/en-us/articles/25944746248989))
  refuses automated access. *Resolved 2026-12-11:* the official fee post
  ([insights.deribit.com/?p=116325](https://insights.deribit.com/?p=116325)) is the primary
  source: Standard 1.5 bps maker / 3.5 bps taker, VIP1 0 / 3 bps (see "Review decisions").

**Mark-to-market.** Daily at 00:00 UTC (for daily P&L, Sharpe and drawdown) and at the end of
the replay. Options: Black-76 at F(t) with the strategy-independent trailing smile IV of the
expiry (strategy 2's model), falling back to the last observed Deribit mark of the instrument
repriced at F(t) and its mark IV, then to the last trade IV. One marking model for all
strategies, so differences between strategies do not come from marking. Perpetual: last trade.
Coin balances: index price.

**Expiry settlement.** Deribit options are European, cash-settled in coin at 08:00 UTC on expiry
at the delivery price (30-minute TWAP of the index before 08:00). Payoff per long contract:
max(S - K, 0) / S (call), max(K - S, 0) / S (put), in coin. The delivery price is reconstructed
as the mean of the index prices carried by trades in [07:30, 08:00) (approximation, checked
against Deribit's published delivery prices for a sample of expiries before use).

## 4. P&L decomposition and metrics

Per fill (q contracts, sign s = +1 if we sold), in USD at the fill:
- **Spread capture:** s q (fill price - FV(t-)) x F. What we charged over our own fair value.
  Also reported against Deribit mark (comparable across strategies).
- **Adverse selection:** -s q (FV_mid(t + 60 s) - FV_mid(t)) x F with FV_mid the marking model
  of section 3, minus what the delta hedge would earn over the same 60 s (the option's
  Black-76 delta times the forward move). The same horizon as the Phase 3 label.
- **Hedging cost:** perpetual half-spread paid (one tick per hedge trade) plus perpetual fees
  plus funding.
- **Fees:** option maker fees and delivery fees.
- **Residual:** everything else (inventory P&L after 60 s: gamma, vega, theta; marking changes;
  settlement), defined as total - the four lines above, so the decomposition adds up exactly.

Metrics per strategy and overlay: total P&L (USD, and per currency in coin); daily P&L series
(00:00 UTC marks); daily Sharpe = mean / std x sqrt(365); maximum drawdown of cumulative daily
P&L; inventory over time (USD delta, vega, gross contracts, number of open instruments); fills,
fill rate (filled events / events with a quote), P&L per fill and per 1,000 events; share of time
at a limit.

## 5. Sensitivity plan (fixed before any run)

- **Fill haircut:** filled size = 100%, 50%, 25% of min(our size, order amount). Models queue
  position at our price and competition we cannot see.
- **Must beat by one tick:** fill only if the trade printed at least one tick through our quote
  (a <= p_buy - tick, b >= p_sell + tick), i.e. we would have been strictly the best price.
- **Half-spread levels:** h_vp in {0.5, 1, 2, 4} vol points (fixed grid; the level used in the
  final test is chosen on development months only, section 6).
- **Fees:** Standard vs VIP1 (options VIP1: about 2.5 bps, cap about 10.42%; perpetual VIP1 from
  the official page, to be verified). VIP1 is granted on account equity (100k USDC or 250k
  equity, Deribit's fee post), not on trading volume; every VIP1 result is shown next to the
  Standard-fee result.
- **Mark strictness (strategy 1):** contemporaneous trade mark vs strictly prior mark.
- **Latency:** quotes from information at t - 1 ms (primary) vs t - 1 s.

## 6. Development and final test

- **Development:** 2025-12 to 2026-10. All design and parameter choices (h_vp level, overlay q
  and w, limits, band) are made on these months. November 2026 is replayed and reported, but
  not used for any choice (it was already used once as the Phase 3 holdout).
- **Final test:** all data after 2026-12-10, used once (pre-registered in section 6a, which
  replaces the end date below with 2026-12-31). Before it is run: the end date is fixed
  in advance (proposal: 2027-01-31, about 7 weeks), trades are backfilled so the period is
  complete despite collector standby gaps, and the models are frozen and refitted on data before
  2026-12-10 with their frozen procedures (Phase 2 smile_mlp with saved weights, the guard
  thresholds from that training window; Phase 3 quote-time classifier at cutoff 2026-12-10 -
  5 min). The strategy parameters, engine code and refits are committed before the run; the run
  script refuses to run twice, as the Phase 3 holdout did.

## 6a. Final test pre-registration (recorded 2026-12-11, before any test-window data is loaded)

Committed before any trade, bar, quote or funding record after 2026-12-10 is backfilled or read
by analysis code. The frozen configuration is `config/phase4_frozen.json` (commit 75532fa); no
setting, rule or line of engine code changes between this commit and the run, except the data
plumbing listed under "Procedure", which is written and committed before the backfill.

**Change to section 6, decided now:** the test window is **2026-12-11 00:00 to 2027-01-01 00:00
UTC** (21 days), not to 2027-01-31. 2026-12-10 is not used: it is the 1-day embargo between the
model training cutoff and the test. The window is short; see "Power" below.

**Procedure (once, in early January 2027):**
1. Backfill option trades (with Deribit's mark price per trade), perpetual and dated-future
   trades and 1 s bars, and hourly funding for 2026-11-28 to 2026-12-31 from history.deribit.com,
   with the existing backfill code. Run the Phase 1 audit (`trade_seq` gaps, staleness) on the
   window and report it. Gaps are reported, not repaired by hand, and do not stop the run.
2. Build the Phase 2 dataset, the Phase 3 orders and the Phase 4 inputs (trade-level mark IV,
   strictly-prior mark, trailing smiles, risk parameters, delivery prices) for the window with
   the committed code. Trailing features may read data from before 2026-12-11 (they always look
   back); nothing reads data after the event.
3. Refit, with the frozen procedures and hyperparameters: Phase 2 `smile_mlp` (3 seeds, weights
   saved) on all trades with t < 2026-12-10 00:00 UTC, guard thresholds from that training
   window; Phase 3 quote-time GBM on orders with t < 2026-12-10 00:00 UTC - 5 min. Overlay
   threshold: the 90% quantile of the out-of-sample quote-time scores of November 2026 (the 2026-11
   fold model scoring November orders; scores only, no November label is read), as in the
   development rule "previous month's scores".
4. Event population and engine as in development: Phase 3 OTM orders with T >= 1 day that have a
   trailing smile, an MLP fair IV and a mark; the book starts flat at 2026-12-11 00:00 UTC; the
   replay ends 2027-01-01 00:00 UTC; positions open at the end are marked with the marking model
   and their value is reported as its own line.
5. Run script `scripts/mm_final.py`: asserts that the frozen config file is unchanged (git blob
   id `29da451686f17092cda4c9dfc4a189c747fef55a`, `git hash-object config/phase4_frozen.json`),
   writes `results/phase4_final_RUN.txt` and refuses to run if that file exists, like the
   Phase 3 holdout.

**Runs (all with every frozen setting; only the named field differs):**

| role | strategy | overlay | fees |
|---|---|---|---|
| **primary** | mark | none | VIP1 (frozen) |
| primary, conservative fee reading | mark | none | Standard |
| secondary | smile, mlp | none | VIP1 and Standard |
| secondary, overlay | mark, smile, mlp | skip | VIP1 |
| secondary, control | mark, smile, mlp | random skip, seeds 0, 1, 2 | VIP1 |

**Reported for every run:** total P&L (USD), the P&L split (spread, adverse, hedging, fees,
funding, residual and its split, end-of-window open-position value), fills and fill rate,
daily P&L at 00:00 UTC marks (21 days), daily Sharpe = mean / sd x sqrt(365) with a 95% bootstrap
CI, maximum drawdown and worst day. Overlay: skip minus random skip (mean and range over seeds).

**Bootstrap, fixed now:** resample the 21 daily P&Ls with replacement (iid days), 10,000
resamples, `numpy.random.default_rng(0)`, percentile 95% interval for the Sharpe and for the
total. Iid days ignore autocorrelation; with 21 days a block bootstrap has too few blocks to help,
which is stated with the result.

**Power, stated before the result.** The frozen configuration made +27k USD in 11 development
months (about +1.7k per 3 weeks, daily Sharpe about 0). A 21-day test cannot distinguish that
from zero: the CI will almost surely include 0. What the test can show: a loss far outside the
development daily distribution (the configuration breaks out of sample), and whether the
ordering (mark loses least; widening and skipping help) and the decomposition (residual and model
gap drive the losses of the model fair values) hold on unseen data. No claim of profitability
will be made from this window.

**After the run:** results are reported as they are, in `docs/phase4_results.md` and the README,
including a loss. Nothing is retuned on the test window. Any later change makes every later
number a development result, labelled as such.

## 7. Assumptions an Optiver or SIG interviewer would attack

| assumption | why it is attackable | how it is handled |
|---|---|---|
| A trade at or through our quote fills us | Queue priority; at our price we would be behind resting size; our quote might not have been the best | Haircuts 50% and 25%; must-beat-by-one-tick rule; results reported for all |
| Our quote does not change the flow | A better quote attracts trades that did not happen and changes who trades | Stated; we only ever take fills from trades that happened (no invented volume). Cannot be tested without a book |
| No historical book, quotes not checked against the best bid and offer | We may quote inside a wide spread the real makers chose for a reason | One-tick rule; half-spread grid; spread capture reported against mark |
| Zero latency, continuous requoting | Real quotes lag; fast takers pick off stale quotes | Latency sensitivity (1 s); hedges execute 100 ms after the fill |
| Fair value models | Mark is contemporaneous; MLP prediction is side-conditional | Strict-prior mark variant; side-neutral MLP refit (decision needed) |
| Phase 3 scores know the order size | No last look on Deribit | Quote-time refit without size (decision needed) or labelled as upper bound |
| Top-q thresholds | Using the test month's quantiles is lookahead | Previous month's out-of-sample quantiles |
| Hedge execution and cost | No perpetual book; slippage on large hedges | One tick plus taker fee per hedge; hedge sizes reported; funding as its own line |
| Marking illiquid options | Daily P&L, Sharpe and drawdown depend on the mark | One strategy-independent marking model; settlement removes marking risk for expired positions; end-of-test inventory reported separately |
| Settlement price | Delivery TWAP reconstructed from trade index prices | Checked against published delivery prices on a sample |
| Fees and tier | A real maker is VIP; the tier depends on account equity (VIP1: 100k USDC or 250k equity), which the replay does not model | Frozen config assumes VIP1; Standard shown next to every VIP1 result; sources stated |
| Margin and capital | Deribit portfolio margin limits the book; returns need a capital base | Not modelled; peak gross delta, vega and premium reported; limits are explicit |
| Overfitting the strategy | Many knobs chosen on the same data | Fixed grid, choices on development months only, one final test after 2026-12-10 |
| Seen data | November and 2026-12-01 to 12-09 were looked at in earlier phases | Not used for choices; the clean test is after 2026-12-10 |
| Sample and regime | 12 months, one stressed episode (Feb 2026), 7-week final test | Results by month; drawdown and worst day reported; no claim beyond the sample |
| Inverse contracts | Coin premium and coin P&L carry delta; perpetual is inverse | Premium-adjusted delta, inverse perpetual delta N / F0, USD and coin both reported |
| Mark as mid in Phase 3 economics | Mark sits toward the taker's side (761 trades) | Phase 4 measures spread capture against our own FV and against mark, and the replay fills at our own prices, so it does not rely on mark as mid |

## Review checklist (decisions before the engine is written)

1. Strategy 3 fair value: refit the Phase 2 MLP with saved weights for a side-neutral FV (a),
   or quote at the side-specific prediction plus an extra spread (b)?
2. Phase 3 overlay: refit quote-time scores without size features (a), or use the saved scores
   as a last-look upper bound (b)?
3. Proposed settings: quote size, limits, hedge band, half-spread grid, final-test end date.
4. Perpetual fee rates (Standard and VIP1) from the official page.
