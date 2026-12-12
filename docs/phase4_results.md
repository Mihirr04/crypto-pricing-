# Phase 4 results: base run (development months 2025-12 to 2026-10)

Status 2026-12-11: base run (sections 1 to 3, settings fixed before any result,
`docs/phase4_design.md` "Review decisions"), iteration 1 (sections 4 and 5), iteration 2 with
the grid and the freeze (section 6) and the conclusion (section 7). November 2026 and the final
test period are not used; the final test is pre-registered and pending. All numbers in USD
unless stated.

Reproduce:
```
.venv\Scripts\python.exe -u -m src.models.fv_refit              # Phase 2 MLP refit with weights
.venv\Scripts\python.exe -m src.models.fv_refit assemble         # check + side-neutral fair IV
.venv\Scripts\python.exe -u -m src.models.toxic_quote_time        # Phase 3 refit without size
.venv\Scripts\python.exe -m src.models.toxic_quote_time compare   # size-aware vs quote time
.venv\Scripts\python.exe -u -m scripts.mm_base_run                # 9 replays
.venv\Scripts\python.exe -m scripts.mm_base_run report
```

## 1. Fair-value refit (decision 1)

The Phase 2 `smile_mlp` refit (13 months x 3 seeds, frozen procedure, weights saved in
`data/phase4/fv_refit/`) reproduces the saved Phase 2 predictions exactly: maximum absolute
difference 0 vol points in all 39 units, identical epoch counts
(`results/phase4_fv_refit_check.csv`). Training is deterministic on this machine, so the saved
weights are the Phase 2 models.

Side dependence of the MLP (prediction at direction +1 minus at -1, seed 0, all test rows):
median 0.13 vp, 10th to 90th percentile -0.07 to 0.69 vp. The side-neutral fair value moves
the quote by about half of that against the side-specific prediction: small next to the 1 vp
half-spread, but not zero.

## 2. Quote-time Phase 3 scores (decision 2)

Same folds (2026-01 to 2026-10), labels and procedure; inputs without size_ratio, ln(amount)
and the fill price (`results/phase4_quote_time_pr_auc.csv`, `..._skip.csv`). 2,370,702 test
orders, base rate 7.68%.

| model | pooled PR-AUC (SE) | change vs size-aware (paired SE) |
|---|---|---|
| signed LR, size-aware | 0.1216 (0.0025) | |
| signed LR, quote time | 0.1216 (0.0025) | 0.0000 (0.0001) |
| GBM, size-aware | 0.2270 (0.0029) | |
| GBM, quote time | 0.2265 (0.0029) | -0.0004 (0.0003) |

Skip economics, USD beyond a random skip of the same share, pooled over folds (millions):

| model | skip 10% | of which fee saved | skip 20% |
|---|---|---|---|
| GBM classifier, size-aware | 0.27 | -0.08 | 1.35 |
| GBM classifier, quote time | 0.03 | -0.32 | 1.13 |
| signed LR, size-aware | 2.82 | 1.00 | 5.96 |
| signed LR, quote time | 0.46 | -1.26 | 2.83 |
| GBM P&L model, size-aware | 31.28 | 32.12 | 32.84 |
| GBM P&L model, quote time | 11.17 | 4.67 | 13.81 |

Reading: the classifiers' ranking of toxic orders does not depend on size (PR-AUC unchanged).
The economic value of skipping does: most of the size-aware P&L model's 31M came from fees
saved, i.e. from finding large orders (the fee and the P&L both scale with the contracts), which
a quote posted before the order cannot do. Without size the P&L model is still the most
valuable ranking (11.2M beyond random at 10%, mainly edge kept, 6.5M), the classifiers add
little. The quote-time numbers are the honest ones for a passive quote.

## 3. Base replays

Events: 2,275,853 Phase 3 orders (OTM, T >= 1 day) with a trailing smile, a Deribit mark and the
MLP fair IV, common to all strategies; 84% of the development orders (the rest have no smile).
The no-lookahead assertions pass for every event (Phase 2 fold = event month, trained before
the month minus 1 day; Phase 3 fold = event month, trained before the month; overlay threshold
from the previous month). Overlay active from 2026-02. Delivery prices reconstructed from trade
index prices match Deribit's published ones within 0.3 bps at the median, at most 27 bps
(98 expiries per currency, `results/phase4_delivery_check.csv`).

Whole period, 2025-12-01 to 2026-11-01 (`results/phase4_base_summary.csv`), thousands USD:

| strategy | overlay | fills | spread | adverse | hedging | fees | residual | total | daily Sharpe | max DD |
|---|---|---|---|---|---|---|---|---|---|---|
| mark | none | 319,306 | 2,116 | -138 | -5,486 | -1,542 | -1,148 | -6,199 | -8 | -6,199 |
| mark | widen | 293,258 | 1,888 | -125 | -5,483 | -1,365 | -797 | -5,883 | -8 | -5,883 |
| mark | skip | 281,015 | 1,715 | -113 | -5,488 | -1,292 | -702 | -5,880 | -9 | -5,880 |
| smile | none | 399,770 | 4,616 | -538 | -10,149 | -2,499 | -5,394 | -13,964 | -8 | -14,009 |
| smile | widen | 384,762 | 4,564 | -520 | -10,002 | -2,402 | -5,133 | -13,492 | -8 | -13,533 |
| smile | skip | 363,114 | 4,189 | -478 | -9,365 | -2,269 | -4,284 | -12,208 | -7 | -12,233 |
| mlp | none | 392,735 | 4,237 | -486 | -6,450 | -2,379 | -5,820 | -10,898 | -8 | -10,923 |
| mlp | widen | 376,543 | 4,153 | -469 | -6,205 | -2,270 | -5,544 | -10,336 | -8 | -10,356 |
| mlp | skip | 354,471 | 3,776 | -423 | -5,717 | -2,128 | -4,637 | -9,128 | -8 | -9,134 |

2026-02 to 2026-10 only (overlay active in every month): `results/phase4_base_feb_oct.csv`;
same ranking, skip improves the total by 0.3M (mark), 1.8M (smile), 1.8M (mlp).
Monthly lines: `results/phase4_base_monthly.csv`. Every strategy loses money in every month.

### What the decomposition says

1. **The quoting itself makes money; the book does not.** Spread capture minus adverse
   selection minus option fees is positive for every run (smile, no overlay: 4.62 - 0.54 - 2.50
   = +1.58M; mlp +1.37M; mark +0.44M). The 60 s adverse selection after the delta hedge is
   small, 12% of spread capture for the model strategies and 7% for mark.
2. **Hedging cost dominates.** 250,000 to 360,000 perpetual hedges, 22 to 28 USD each (3.5 bps
   taker fee plus one tick on about 0.8 to 1 BTC of notional). Cause: the book is large and short gamma.
   Quoting 1 BTC / 10 ETH to every taker accumulates a median of 3,000 BTC contracts gross
   (smile; mlp 1,900; mark 800) across 360 instruments, mostly short OTM options sold to buyers.
   The vega limit binds (53,539 blocked smile fills) but does not limit gamma, and a 0.5 BTC band
   on a short-gamma book is crossed every few minutes.
3. **The residual is the inventory.** -5.4M (smile) is P&L beyond 60 s on that inventory: gamma
   between hedges, vega, theta, settlement, the price drift during hedge latency and coin-USD
   conversion. It is not split further yet. It is not a marking artifact for the smile strategy
   (its fair value is the marking model).
4. **Strategies.** The mark strategy loses least because it fills least and carries the smallest
   inventory (median BTC vega 2,700 USD/vp vs 13,300 smile), not because it prices better: its
   spread capture is lower. The MLP fair value beats the smile (-10.9M vs -14.0M), almost all
   of it through lower hedging cost (-6.4M vs -10.1M) with a smaller book.
5. **Overlay.** Skipping the top 10% quote-time scores improves every strategy, widening less so.
   The adverse-selection line barely moves (smile: -538k to -478k); the gain comes from fewer
   fills, so less inventory, hedging and residual. A random skip of the same share has not been
   run, so this is not yet evidence that the score selects anything beyond "quote less".

Inventory (`results/phase4_base_inventory.csv`, daily 00:00 marks, before the minute hedge):
BTC delta median |D| 0.5 to 2.4 BTC, maximum 34 BTC (smile). The 5 BTC delta limit is checked only
at fills; between minute hedges gamma and the daily IV refresh at the mark move D beyond it.

### Weak points of this result (stated, not fixed)

- Base settings are not tuned and no sensitivity was run. The result says this book design
  loses money, not that market making on Deribit loses money.
- Missing risk control: no gamma limit, and limits block fills but never reduce inventory.
- Funding is not modelled, and it is not small: the perpetual hedge position at the daily marks
  has a median of 13.6M USD (BTC, smile; mark 3.0M, mlp 5.7M), maximum 81M. At a funding rate
  of 10% a year that is of the order of 1M USD a year either way. Funding history must be
  backfilled before any sensitivity run is read.
- The residual line is large and not decomposed.
- The overlay comparison needs a random-skip control.
- Fills assume we are first in the queue at our price (haircut 100%).

## 4. Iteration 1: changes after the review (recorded 2026-12-11, before the rerun)

Development-period iteration on 2025-12 to 2026-10 only. The final test window (from
2026-12-11) and the November holdout are not touched. Every constant below was fixed before the
iteration-1 rerun. A one-week smoke run (2026-02-01 to 02-08, smile, no overlay) was used only
to check runtime and that the P&L attribution adds up; no setting was chosen from its P&L.
Code: `src/mm/engine.py` (`Settings` defaults are iteration 1; `BASE0` holds the switches of the
first base run), `src/mm/data.py` (`risk_params`), `src/mm/funding.py`.

Notation: P perpetual price; for option i, Delta_i, Gamma_i (Black-76, per USD of forward),
vega nu_i (USD per vol point), V_c,i coin price, r_i = F_i / P. Book: D = dW/dP (coin), Gp =
dD/dP = sum n Gamma r (coin per USD), G1 = 0.01 P Gp (coin of delta per 1% move), V = sum n
nu / r (USD per vol point).

**Daily risk inputs** (`data.risk_params`, per currency and day d, from data before d 00:00):
s2 = daily variance of perpetual log returns (sum of squared 5-minute returns / days, trailing
30 days); volvol2 = daily variance of ATM IV changes in vol points^2 = (1.4826 x MAD)^2 of
day-on-day changes of each expiry's daily median smile level (IV at k = 0), expiries 7 to 90
days, trailing 30 days. Robust because a few bad smile fits make the plain standard deviation
meaningless (ETH 16 vp/day plain vs 1.8 robust); hourly changes were tried first and rejected
before any replay (fit noise times 24 gave 16 to 46 vp/day). Medians over the period: BTC 40%
annualised vol and 1.2 vp/day vol of vol, ETH 55% and 1.65 vp/day. Data start on 2025-11-28,
so the first days of December use 1 to 3 days of history.

1. **Inventory skew (reservation price).** Reason: the base book piled up short OTM options
   because quotes ignored inventory. Multi-asset Avellaneda-Stoikov (Gueant form): quote
   around r_i = FV_i - shift_i, shift_i = gamma x Cov(dV_i, dW_book) over tau = 1 day, in USD
   then / P to coin:
   Cov = (Delta_i - V_c,i) D P^2 s2 tau + 1/2 Gamma_i r_i Gp P^4 s2^2 tau^2 + (nu_i / r_i) V volvol2 tau
   (price and vol shocks independent, normal returns, so Var(rho^2) = 2 (s2 tau)^2).
   **Rule for gamma, fixed:** gamma = 1 / (vega limit x volvol2 x tau). At full vega-limit usage
   the vega term moves any option's reservation price by exactly one half-spread (1 vol point
   of its vega); the delta and gamma terms use the same gamma. The shift is clipped to +-2
   half-spreads (never more than one half-spread through fair value). The spread line is still
   measured against the unskewed fair value, so the cost of skewing shows up as less spread.
2. **Risk limits.** Reason: no gamma limit, and limits only hard-blocked fills.
   - Gamma limit |G1| <= 5 BTC / 50 ETH (rule: a 1% move must not move delta by more than the
     delta limit). Blocks only the risk-adding side, like the others.
   - Linear size ramp: a fill that adds to |exposure| in delta, gamma or vega gets size x
     min over the three of clip((1 - |usage|) / (1 - 0.5), 0, 1), usage = exposure / limit before
     the fill: full size below 50% usage, zero at 100%. Size rounded down to the Deribit option
     lot (0.1 BTC, 1 ETH); zero means no quote on that side. Hard limits stay as a backstop.
   - Delta checked at every event (each order in that currency, whether or not it fills), not
     only at fills and minute ticks: D is carried between minute recomputes by
     D(P) = D_ref + Gp (P - P_ref) and hedged when outside the band.
3. **Hedge band (Whalley-Wilmott 1997).** Reason: a fixed 0.5 BTC band on a short-gamma book
   was crossed every few minutes. Half-width H = (3 lam P Gp^2 / (2 gamma))^(1/3), lam = taker
   fee 3.5 bps + one tick / P, gamma as in item 1 (one risk aversion for the book), trade back to
   the nearest band edge (not to zero). Clipped to [0.1 BTC / 1 ETH, 0.5 x delta limit = 2.5 BTC
   / 25 ETH]; the cap keeps a hedged book at or below 50% delta usage, where the size ramp
   starts. Recomputed every minute and after each fill. Note: volatility cancels in the
   leading-order WW band (the rate of reaching the band and the risk inside it both scale with
   sigma^2), so the band scales with gamma only; vol enters through the Greeks.
4. **Funding.** Reason: perpetual hedge positions of 3 to 14M USD median. Deribit public
   `get_funding_rate_history`, hourly, BTC-PERPETUAL and ETH-PERPETUAL, 2025-11-30 to 2026-11-02,
   8,088 hours each, no gaps (`data/phase4/funding_<ccy>.parquet`). Charged per minute: a long
   of N USD pays N / P x interest_1h / 60 coin (positive rate: longs pay). Own P&L line. Mean
   rate over the period +2.4% a year (BTC) and +1.5% (ETH), 58% / 52% of hours positive, much
   smaller than the 10% assumed in section 3.
5. **Residual split.** Reason: -5.4M (smile) was unexplained. Total = spread + adverse +
   hedging + fees + funding + residual, residual = model gap + delta + gamma + theta + vega +
   vega convexity + basis + settlement + unexplained:
   - model gap: q (marking-model value - fair value) at the fill (the book marks a new position
     with the marking model, not the strategy's fair value; zero for smile);
   - delta: D x dP; gamma: 1/2 Gp_s dP^2; theta: Th_s dt, on segments between minute ticks and
     book changes;
   - vega: nu x dIV at each IV re-mark (first order); vega convexity: exact IV revaluation minus
     that; basis: exact revaluation for the change in each expiry's forward / perpetual ratio;
   - settlement: payoff at the delivery price minus intrinsic value at the marked forward;
   - Greeks pieces use seasoned positions only (fills older than 60 s): the first 60 s of a
     fill are the adverse line, so they are not counted twice.
   The convexity line was added after the smoke run showed the first-order vega term left most
   of the re-mark P&L unexplained (accounting only, no setting changed).
6. **Overlay control.** Random skip: in each (month, currency) skip exactly as many orders as
   the overlay flags there, chosen uniformly with `numpy.random.default_rng(seed)`, seeds 0, 1, 2
   (the three-seed policy of the Phase 2 refit). Reported as overlay minus random, mean and range
   over seeds.

Other changes in the same rerun: IV and basis re-mark every 5 minutes (was only at 00:00 and at
fills, so Greeks used up to a day-old IV); the minute tick recomputes all exposures. 5 minutes and
not 1 for runtime (the smile coefficients change only when a same-expiry trade prints).

## 5. Iteration 1 results (development months 2025-12 to 2026-10)

18 runs: 3 strategies x {none, widen, skip} plus random skip with seeds 0, 1, 2 per strategy,
same 2,275,853 events, 2 processes at a time (`results/phase4_iter1_summary.csv`, `..._monthly.csv`,
`..._inventory.csv`, `..._overlay_vs_random.csv`; runs in `data/phase4/runs_iter1/`).
Reproduce: `python -u -m scripts.mm_base_run`, then `python -m scripts.mm_base_run report`.

Whole period, thousands USD (base run of section 3 in brackets):

| run | fills | spread | adverse | hedging | fees | funding | residual | total | daily Sharpe | hedges |
|---|---|---|---|---|---|---|---|---|---|---|
| mark none | 347,571 | 1,453 | -85 | -224 | -1,810 | -12 | -964 | **-1,642** (-6,199) | -6.6 | 113,021 |
| mark widen | 324,259 | 1,327 | -86 | -204 | -1,665 | 3 | -732 | -1,357 (-5,883) | -5.9 | 104,354 |
| mark skip | 308,959 | 1,169 | -80 | -183 | -1,568 | 11 | -542 | -1,195 (-5,880) | -6.2 | 96,782 |
| smile none | 514,819 | 2,246 | -425 | -1,840 | -3,206 | 116 | -3,189 | **-6,297** (-13,964) | -4.0 | 236,391 |
| smile widen | 498,516 | 2,295 | -420 | -1,843 | -3,103 | 116 | -3,141 | -6,096 (-13,492) | -4.0 | 233,362 |
| smile skip | 474,385 | 2,096 | -397 | -1,852 | -2,982 | 117 | -2,751 | -5,770 (-12,208) | -3.7 | 229,055 |
| mlp none | 458,120 | 2,654 | -391 | -912 | -2,760 | -8 | -3,389 | **-4,806** (-10,898) | -4.3 | 190,332 |
| mlp widen | 439,860 | 2,638 | -383 | -890 | -2,651 | -8 | -3,277 | -4,571 (-10,336) | -4.2 | 186,450 |
| mlp skip | 420,297 | 2,434 | -361 | -885 | -2,557 | -9 | -2,898 | -4,276 (-9,128) | -3.9 | 182,154 |

Random-skip controls (mean of 3 seeds, range of totals): mark -1,485 (-1,512 to -1,450), smile
-5,696 (-5,719 to -5,675), mlp -4,399 (-4,412 to -4,391).

Residual split, thousands USD (no overlay; full table in the summary CSV):

| run | residual | model gap | delta | gamma | theta | vega | vega convexity | basis | settlement | unexplained |
|---|---|---|---|---|---|---|---|---|---|---|
| mark | -964 | -836 | -179 | 198 | 191 | -231 | -162 | 20 | 20 | 15 |
| smile | -3,189 | 0 | -294 | -290 | 3,642 | 8,773 | -14,888 | -422 | 94 | 196 |
| mlp | -3,389 | -89 | -287 | -369 | 1,113 | 1,682 | -5,432 | -219 | 30 | 183 |

Book size (daily 00:00 marks, median / max): BTC gross contracts mark 840 / 2,507, smile
3,204 / 8,543, mlp 1,990 / 5,620 (base: 804, 3,027, 1,925 medians); BTC |vega| median USD/vp
mark 884, smile 4,743, mlp 3,754 (base 2,704, 13,345, 9,516); BTC perpetual median |N| 0.6M,
12.0M, 4.4M USD. WW band median 0.5 to 1.6 BTC and 10 to 19 ETH.

Overlay minus its random-skip control (same strategy, same number of skipped orders per month
and currency), total P&L, thousands USD, mean over seeds (range):

| strategy | skip - random | widen - random | none - random | adverse line, skip - random |
|---|---|---|---|---|
| mark | +290 (+255 to +317) | +127 | -158 | +0.2 |
| smile | -74 (-95 to -50) | -400 | -602 | -2 |
| mlp | +123 (+115 to +136) | -172 | -407 | 0.0 |

### Reading

1. **Losses fell by 55 to 75%, but every run still loses** (all strategies, every month except
   May 2026 for smile and mlp). The improvement is almost all hedging cost: smile -10.1M to
   -1.8M, mark -5.5M to -0.2M. Hedged notional fell about 5.5x for smile and 24x for mark
   (from the hedging cost at 3.6 bps per USD traded: smile about 28 to 5.1 billion USD; hedging
   back to the WW band edge instead of to zero, band 0.5 to 2.5 BTC instead of 0.5). The extra delta risk that buys (delta line -0.2 to -0.3M) is small.
2. **The quoting is no longer profitable on its own.** Spread + adverse + fees: mark -0.44M,
   smile -1.39M, mlp -0.50M (base: +0.44M, +1.58M, +1.37M). The skew fills more risk-reducing
   orders at less edge against the unskewed fair value (smile: 515k fills vs 400k, spread 2.2M
   vs 4.6M), while option fees scale with fills. Measured against the reservation price the
   edge is the same; the spread line now carries the cost of inventory control.
3. **The skew controls vega, not size.** Median BTC |vega| fell 3x to 3.5x (smile 13.3k to
   4.7k USD/vp) while gross contracts did not shrink (smile 3,204 vs 3,027): the book is now
   balanced long and short rather than smaller. The gamma limit barely bound (2 blocked fills;
   the ramp did the work, 43,698 smile quotes cut to zero size), but it does not cap gamma that
   grows on its own as positions near expiry: BTC |G1| reached 51 BTC per 1% (smile) against a
   limit of 5, and |D| at an event reached 31 BTC before the hedge. Limits still only stop new
   fills; nothing unwinds inventory.
4. **The residual is IV re-marking.** vega + vega convexity (the exact IV revaluation) is
   -6.1M for smile, -3.8M mlp, -0.4M mark; theta +3.6M (smile) does not cover it, gamma is small.
   The first-order vega line alone is misleading (+8.8M) because 5-minute re-marks move IVs by
   large steps (the marking smile is refitted from each new trade pool), so convexity is not a
   second-order detail here. Either the book keeps buying options whose marks fall later
   (adverse selection beyond 60 s, in vol) or the marking model is noisy and its noise is
   correlated with our fills; this run cannot separate the two. For mark, the model gap (-0.8M)
   is the difference between Deribit's mark at the fill and our marking model.
5. **Funding is small**: -12k to +119k over 11 months. The realised rate averaged 2.4% (BTC) and
   1.5% (ETH) a year, not the 10% assumed in section 3, and the perpetual position changes sign.
6. **Overlay vs random.** Skip beats a random skip of the same orders for mark (+0.29M) and mlp
   (+0.12M) and loses for smile (-0.07M); widen beats random only for mark. The adverse-selection
   line is identical to random in every case (differences under 3k), so whatever the score
   selects, it is not 60-second toxicity: the gain appears in the inventory lines. "None minus
   random" is negative for every strategy, i.e. quoting less helps even at random, because the
   average fill loses money. The seed range (about 60k) is narrow because all seeds share the
   same market path; it understates the real uncertainty, so the mlp +0.12M is weak evidence.

### Weak points (stated, not fixed)
- Settings untuned, no sensitivity run; fill haircut 100% (first in queue).
- Gamma grows past the limit without new fills; no unwind logic.
- The IV-re-mark loss is not yet split into adverse selection vs marking noise (e.g. by marking
  with a smoothed or trade-weighted smile, or re-marking only on liquid strikes).
- Funding uses the hourly rate times the position at each minute, not Deribit's exact
  continuous accrual on mark price.
- Unexplained remainder 15k to 197k (about 6% of the smile residual): second-order cross terms,
  the Taylor delta between minute recomputes, re-marks of positions younger than 60 s, and the
  price drift during hedge latency.

## 6. Iteration 2: changes, diagnosis and selection rule (recorded 2026-12-11, before the runs)

Last development iteration; settings are frozen after it. Development months only; the final
test window (from 2026-12-11) is untouched. Code: `src/mm/engine.py` (`Settings` defaults are
iteration 2; `ITER1` reproduces iteration 1), `scripts/mm_iter2.py`.

**Diagnosis of the IV re-mark loss** (smile and mlp, iteration-1 settings, no overlay; reruns
with daily position snapshots, which must reproduce the committed iteration-1 totals):
- Revaluation: the same books (same trades) marked each 00:00 with Deribit's trade-level mark
  IV instead of our smile. Mark IV = the mark price of each Phase 2 population trade solved with
  that trade's forward, K, T (Black-76 on the forward, r = 0); a position takes the latest such
  mark of the same expiry and strike at or before the mark time (calls and puts share it), our IV
  if the strike never traded; forward = our forward ratio x perpetual. Report total and residual
  under both. Note fixed in advance: for a fixed set of trades every closed position settles at
  delivery, so the two totals can differ only by the valuation of positions still open on
  2026-11-01; the marking changes the daily path and the attribution, not the realised loss.
- Vol markouts per fill, vol points, signed so negative = bad for us:
  sign(q) x (IV_later - fill IV), fill IV = our fill price solved at the order's forward;
  IV_later = Deribit mark IV of the latest same-strike trade in (t, t + h] for h = 5 min, 1 h,
  1 day (missing if none), and, for comparison, our marking smile at t + h. Also the edge at the
  fill against the order's own Deribit mark. By strategy and |delta| bucket (<0.10, 0.10-0.25,
  0.25-0.40, >=0.40), day-clustered standard errors.
- Reading rule, fixed in advance: marking noise predicts Deribit-mark markouts near zero at
  1 h and 1 day while our smile-based markouts are negative; longer-horizon vol adverse
  selection predicts Deribit-mark markouts that are negative and grow with the horizon.

**Risk unwinding** (reason: in iteration 1 gamma grew to 10 times its limit with no new fills and
nothing reduced it).
- Breach: |exposure| > limit for delta, gamma (per 1% move) or vega. If a quote side would add to
  any breached exposure it is not quoted. A side that reduces a breached exposure is improved by
  k ticks toward the taker (bid up, ask down), k = ceil((|usage| - 1) / 0.1) for the worst
  breached exposure it reduces, at least 1, at most 10: one tick per 10% of the limit beyond it.
  The tick is the option tick at the quote price. The skew and the size ramp still apply.
- No fill that opens or adds to a position in an expiry with T < 3 days (reducing is allowed).
- The gamma limit stays (5 BTC / 50 ETH per 1%).

**Sensitivity grid**: mlp strategy, overlay none and skip, half-spread 0.5 / 1 / 2 / 4 vol points
x fee tier Standard (option maker 0.0003 coin capped at 12.5% of the price, perpetual taker
3.5 bps) and VIP1 (0.00025 coin capped at 10.42%, perpetual taker 3 bps; official schedule,
section 2 of the design). 16 runs, every other setting at the iteration-2 defaults. Reported per
cell: total, quoting (spread + adverse + fees), hedging, residual, funding, fills.

**Selection rule, fixed now**: among the 16 cells, keep those whose total P&L over 2025-12 to
2026-09 is not below the median of the 16; pick the one with the highest total P&L in 2026-10.
Then all settings are frozen in `config/phase4_frozen.json` and not changed again before the
final test. Caveats stated in advance: the fee tier is a property of the account's volume, not
a parameter we choose, so a VIP1 selection would mean the frozen config assumes VIP1 volume
(*corrected after the grid: VIP1 depends on account equity, not volume; see section 6d*); one
month (October) is a noisy basis for the final pick.

### 6a. Result of the re-mark diagnosis: vol adverse selection, not marking noise

Reruns of iteration 1 (smile, mlp, no overlay) reproduce the committed fills and totals exactly
(`ITER1` switches off every iteration-2 rule). Files: `results/phase4_iter2_mark_reval.csv`,
`results/phase4_iter2_vol_markouts.csv`. Trade-level mark IV solved for 3,430,118 of 3,778,277
population trades (91%).

| | smile | mlp |
|---|---|---|
| total, our smile marks | -6.30M | -4.81M |
| total, Deribit trade-level mark IV | -6.34M | -4.82M |
| residual, ours / Deribit | -3.19M / -3.23M | -3.39M / -3.40M |
| daily P&L sd, ours / Deribit | 90k / 61k | 64k / 43k |
| correlation of daily P&L | 0.5 | 0.6 |

Marking with Deribit's marks leaves the loss unchanged (as it must for settled trades); our
marks add day-to-day noise (sd 47% higher, correlation 0.5) but the noise is not the loss.

Signed vol markouts of our fills, vol points, negative = bad for us (day-clustered SE about 0.1):

| | edge vs Deribit mark at the fill | Deribit mark 5 min | 1 h | 1 day | our smile 5 min | 1 h | 1 day |
|---|---|---|---|---|---|---|---|
| smile, all | -0.53 | -0.58 | -0.78 | -1.06 | +0.48 | -0.24 | -0.26 |
| smile, abs delta < 0.10 | -0.71 | -0.65 | -0.91 | -1.72 | +0.63 | -0.11 | -0.58 |
| mlp, all | -0.21 | -0.28 | -0.50 | -0.47 | +0.66 | -0.18 | -0.06 |
| mlp, abs delta < 0.10 | -0.22 | -0.15 | -0.42 | -0.56 | +0.91 | +0.06 | +0.06 |

Reading (rule fixed in section 6): the data support **longer-horizon vol adverse selection**.
- We already fill at a worse IV than Deribit's mark at the moment of the fill: -0.53 vp
  (smile), -0.21 vp (mlp). Takers trade with us when our fair value is on the wrong side of
  the market's mark.
- Against Deribit's mark the markouts get worse with the horizon, to -1.06 vp (smile) and
  -0.47 vp (mlp) after one day; worst in the far OTM wings (abs delta < 0.10, -1.72 vp for smile).
- The trailing smile lags the market: against our own smile the 5-minute markout is positive
  (+0.48 / +0.66 vp), because the smile we mark with has not yet moved. Markouts measured with
  our own model therefore hid the problem, and so did the 60 s adverse-selection line, which
  uses the same marking model.
- The problem is the fair value, not the inventory handling. This is consistent with the mark
  strategy losing least in every run.

### 6b. Mark strategy fix (recorded before the iteration-2 runs)

Check requested in the review: the mark strategy quoted off `mark`, the Deribit mark price in
the record of the order's own first fill. That is the trade's own mark, not one known strictly
before the order. Fixed: fair value = Deribit mark IV of the latest same-strike trade strictly
before the order (`data.prior_mark`, `merge_asof` without exact matches, at most 1 hour old,
calls and puts share a strike's mark IV), priced at the order's forward and T. Without such a
mark the mark strategy does not quote the order: 84.5% of the 2,275,853 events have one (median
age 0.7 min, 90th percentile 27.8 min). Effect reported by `d_mark_iter1_prior` (iteration-1
settings) against the iteration-1 mark run. The grid is extended to the mark strategy (32 runs:
mark and mlp) and the recorded selection rule is applied across both strategies.

### 6c. Mark-fix comparison (iteration-1 settings, no overlay)

| | mark, trade's own mark (iteration 1) | mark, strictly-prior mark |
|---|---|---|
| fills | 347,571 | 309,993 |
| total | -1,642k | -1,821k |
| spread | 1,453k | 1,685k |
| adverse | -85k | -100k |
| fees | -1,810k | -1,679k |
| hedging | -224k | -197k |
| residual | -964k | -1,511k |
| of which model_gap | -836k | -940k |

Quoting off the trade's own mark was a small lookahead advantage: with the mark known strictly
before the order the strategy loses 178k more (11%) on 11% fewer fills (15.5% of orders have
no mark in the prior hour and are not quoted). The conclusion of earlier iterations does not
change: mark still loses least of the three strategies under the base settings, and the residual
is the line that grew. All iteration-2 mark runs use the strictly-prior mark.

### 6d. Sensitivity grid (2025-12 to 2026-10, thousands USD; Oct in thousands with one decimal)

Quoting = spread + adverse + fees. Iteration-2 settings (unwind, T < 3 days rule, gamma limit).
The last 9 mlp cells were run by the user in a separate PowerShell window with the same driver
(the Claude Code memory guard stopped background runs); results are produced by the same code.

| strategy | overlay | h (vp) | fee | fills | total | quoting | hedging | residual | funding | Dec-Sep | Oct | eligible |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mark | none | 0.5 | std | 343,602 | -2,660 | -343 | -399 | -1,871 | -47 | -2,526 | -133.2 | no |
| mark | none | 0.5 | vip1 | 342,176 | -2,252 | 48 | -353 | -1,901 | -46 | -2,148 | -103.5 | no |
| mark | none | 1 | std | 163,605 | -969 | 255 | -116 | -1,091 | -17 | -951 | -18.4 | yes |
| mark | none | 1 | vip1 | 162,800 | -795 | 410 | -104 | -1,086 | -16 | -778 | -17.2 | yes |
| mark | none | 2 | std | 53,825 | -179 | 279 | -29 | -428 | -1 | -178 | -1.0 | yes |
| mark | none | 2 | vip1 | 53,756 | -140 | 317 | -25 | -434 | 2 | -141 | 0.3 | yes |
| mark | none | 4 | std | 14,345 | 20 | 109 | -8 | -84 | 3 | 19 | 0.8 | yes |
| mark | none | 4 | vip1 | 14,348 | 27 | 115 | -7 | -84 | 3 | 25 | 1.0 | yes **selected** |
| mark | skip | 0.5 | std | 314,346 | -2,179 | -392 | -360 | -1,401 | -26 | -2,075 | -103.7 | no |
| mark | skip | 0.5 | vip1 | 313,991 | -1,803 | -58 | -315 | -1,406 | -23 | -1,713 | -89.2 | no |
| mark | skip | 1 | std | 147,934 | -764 | 167 | -103 | -826 | -3 | -747 | -17.3 | yes |
| mark | skip | 1 | vip1 | 147,653 | -617 | 305 | -90 | -832 | -0 | -603 | -14.2 | yes |
| mark | skip | 2 | std | 48,929 | -105 | 216 | -24 | -300 | 3 | -105 | 0.7 | yes |
| mark | skip | 2 | vip1 | 48,934 | -81 | 247 | -22 | -310 | 4 | -82 | 0.9 | yes |
| mark | skip | 4 | std | 13,335 | 25 | 82 | -6 | -55 | 4 | 25 | 0.3 | yes |
| mark | skip | 4 | vip1 | 13,341 | 30 | 86 | -5 | -55 | 4 | 30 | 0.6 | yes |
| mlp | none | 0.5 | std | 487,887 | -8,255 | -3,247 | -1,127 | -3,740 | -141 | -7,434 | -821.2 | no |
| mlp | none | 0.5 | vip1 | 486,653 | -7,547 | -2,688 | -980 | -3,748 | -130 | -6,765 | -781.6 | no |
| mlp | none | 1 | std | 298,242 | -4,908 | -1,292 | -714 | -2,854 | -48 | -4,475 | -433.2 | no |
| mlp | none | 1 | vip1 | 297,042 | -4,443 | -910 | -631 | -2,859 | -42 | -4,067 | -375.7 | no |
| mlp | none | 2 | std | 124,494 | -1,600 | 416 | -293 | -1,704 | -19 | -1,561 | -39.4 | no |
| mlp | none | 2 | vip1 | 124,254 | -1,429 | 534 | -259 | -1,691 | -14 | -1,396 | -33.4 | no |
| mlp | none | 4 | std | 34,309 | -361 | 462 | -73 | -740 | -11 | -358 | -3.6 | yes |
| mlp | none | 4 | vip1 | 34,241 | -330 | 485 | -64 | -740 | -11 | -327 | -2.6 | yes |
| mlp | skip | 0.5 | std | 457,157 | -7,754 | -3,145 | -1,093 | -3,365 | -150 | -7,024 | -730.1 | no |
| mlp | skip | 0.5 | vip1 | 456,591 | -7,103 | -2,636 | -961 | -3,371 | -136 | -6,404 | -699.4 | no |
| mlp | skip | 1 | std | 279,638 | -4,508 | -1,229 | -703 | -2,535 | -41 | -4,118 | -390.3 | no |
| mlp | skip | 1 | vip1 | 278,544 | -4,064 | -874 | -620 | -2,531 | -39 | -3,705 | -358.9 | no |
| mlp | skip | 2 | std | 115,902 | -1,439 | 330 | -288 | -1,466 | -15 | -1,403 | -36.1 | no |
| mlp | skip | 2 | vip1 | 115,797 | -1,279 | 443 | -256 | -1,456 | -10 | -1,252 | -26.7 | no |
| mlp | skip | 4 | std | 31,484 | -289 | 408 | -71 | -617 | -8 | -285 | -4.2 | yes |
| mlp | skip | 4 | vip1 | 31,423 | -256 | 432 | -63 | -617 | -8 | -253 | -3.0 | yes |

Selection (rule of section 6): grid median of the Dec-Sep total = -1,102k; 16 cells are not below
it; the highest October total among them is **mark, overlay none, h = 4 vp, VIP1 fees** (+1.0k in
October, +25.5k Dec-Sep, +26.5k total, 14,348 fills; at Standard fees +0.8k, +18.8k, +19.6k,
14,345 fills). Frozen in `config/phase4_frozen.json`.

Readings, stated plainly:
- Only the widest half-spread (4 vp) with the mark strategy makes money in development, and
  barely: +27k over 11 months on 14k fills, daily Sharpe about 0. Every mlp cell loses; every
  half-spread of 2 vp or less loses for both strategies.
- Widening the spread helps monotonically: the residual (vol re-mark plus model gap) shrinks
  faster than the spread captured, consistent with the vol adverse selection of section 6a:
  quoting less often and further from the mark is the only defence the current fair values have.
- The October pick is decided by small differences (1.0k vs 0.9k vs 0.8k); October alone is a noisy
  tiebreak, as noted in advance. The VIP1 and Standard versions of the chosen cell differ by 7k
  over 11 months.
- The fee tier is a property of the account, not a choice: the frozen config assumes VIP1 fees.
  *Corrected 2026-12-11:* VIP1 is granted on account equity (100k USDC or 250k equity, per
  Deribit's fee post, [insights.deribit.com/?p=116325](https://insights.deribit.com/?p=116325)),
  not on trading volume as this bullet and the section 6 caveat first said. So the question is
  whether the account holds that capital, not whether 1,300 fills a month reach a volume
  threshold. The Standard-fee result is shown next to VIP1 everywhere from here on: **+26.5k
  (VIP1) / +19.6k (Standard)** for the selected configuration.
- The overlay (skip) raises the total in every pair: mlp by 72k to 501k, mark by 3k to 481k
  (largest at tight spreads, where there are most fills to skip). Its gain over random skipping was
  small in iteration 1 and is not re-measured here; the rule still picked overlay none by October.
- An interviewer would read this as: the market-making layer works mechanically (inventory,
  hedging and limits are controlled), but neither fair value beats Deribit's own mark, so the
  only profitable setting is to quote wide and trade rarely.

## 7. Conclusion (development period; final test pending)

Status 2026-12-11: settings frozen (`config/phase4_frozen.json`, commit 75532fa); final test
pre-registered (`docs/phase4_design.md` section 6a) and not yet run. Everything below is
development data (2025-12 to 2026-10).

1. **Selected configuration:** mark strategy (Deribit mark IV strictly before the order), no
   overlay, half-spread 4 vol points. Development total **+26.5k USD at VIP1 fees, +19.6k at
   Standard fees**, on 14,348 fills over 11 months, daily Sharpe 0.5 (VIP1) / 0.4 (Standard).
   That is indistinguishable from zero, and it was picked from 32 cells, so it is an upper
   estimate.
2. **Why the model fair values lose.** Our fills are on the wrong side of Deribit's mark at the
   fill and get worse with the horizon (section 6a). The Phase 2 benchmark check confirms it from
   the pricing side: as a predictor of trade IV, Deribit's mark known strictly before the trade
   beats smile + MLP in every month and moneyness bucket, 0.90 vs 1.45 vp MAE
   ([`docs/phase2_dataset.md`, step 5](phase2_dataset.md#step-5-deribits-strictly-prior-mark-as-a-benchmark-added-2026-12-11-evaluation-only)).
   A trade-only model does not see the order book; the mark does.
3. **What works mechanically:** inventory skew, gamma limit and size ramp, Whalley-Wilmott band,
   unwind rule and funding together cut losses at 1 vp from -6.2 to -14.0M (base) to -1.2 to -6.3M (iteration 1), and
   the attribution adds up (unexplained remainder under 6% of the residual).
4. **What would be next** (not done, would be new development): a fair value that starts from
   the prior mark and predicts the deviation of trades from it; a queue and book model for fills.
5. **Fees.** VIP1 depends on account equity (100k USDC or 250k equity, Deribit's fee post), not
   on volume; the frozen config assumes an account that qualifies. Standard is shown next to it.
