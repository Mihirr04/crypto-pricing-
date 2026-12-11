# Phase 4 results: base run (development months 2025-12 to 2026-10)

Status 2026-12-11. Base settings only (fixed before any result, `docs/phase4_design.md`
"Review decisions"). No sensitivity runs yet. November 2026 and the final test period are not
used. All numbers in USD unless stated.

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
