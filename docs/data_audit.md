# Data audit: 12-month backfill

Window: 2025-11-28 to 2026-11-27 (UTC days, 365 per currency). Audited 2026-11-29.
Reproduce: `.venv\Scripts\python.exe -m src.clean.audit` (about 12 minutes). Numbers come from
`results/audit_metrics.json`; plots are `results/audit_daily_trades.png` and `results/audit_perp_seq.png`.

## Summary

The trade data is complete. Every check that could detect a missing trade found none: 0
`trade_seq` gaps in 5.48M option trades, 0 in any dated-future or perpetual day, and the
perpetual `trade_seq` check across all 730 day boundaries explains every one of 88.8M trades to
within 10. The 10x rise in BTC-PERPETUAL activity is real market activity, not a history API artifact.

Two thresholds fail:
- **Perpetual staleness:** p99 gap between consecutive 1s bars is 31 s (BTC) and 49 s (ETH)
  against a 10 s threshold.
- **Option trades after expiry:** 6 BTC trades (threshold 0).

**What limits Phases 2 to 4:**
1. **No historical quotes or order book.** history.deribit.com serves trades only. Bid/ask, book
   depth and quote-level mark IV exist only from the live collector, which started 2026-11-28.
   Phase 4 (spreads, fills, replay) has about a day of quotes today. Phase 2 can use the mark IV
   and mark price on every historical option trade (IV null rate 0%), but that is a surface
   sampled where trades happen, not a full surface.
2. **Perpetual staleness limits 1 s markouts (Phase 3).** Only 28% (BTC) and 19% (ETH) of
   seconds contain a perpetual trade. The median gap is 2 s, so a 1 s markout usually reads a
   price older than the horizon. 10 s or longer is defensible; 1 s needs quote data.
3. **Dated-future basis is often minutes stale (Phase 3).** The median gap between dated-future
   trades is 9 to 12 s, p90 about 130 s and p99 14 to 17 minutes. The stored basis staleness `t - t0`
   (data_notes.md) will be large for a real share of markouts and must be filtered.
4. **28 exchange-wide halts, 18.3 hours in total (Phases 3 and 4).** Markout horizons and
   simulator replays that span a halt must be dropped, not filled with the pre-halt price.
5. **Non-stationary activity (Phases 3 and 4).** Perpetual trades per day rose about 19x from
   mid-August to November 2026. Walk-forward splits will cross this regime change; activity
   features need normalising (e.g. by trailing volume), not raw counts.
6. **Block trades and combo legs are up to 3.9% (BTC) and 2.6% (ETH) of option trades.** They are negotiated, not on-book,
   and must be excluded or flagged for toxic-flow labels (Phase 3) and fill modelling (Phase 4).

## Checks and thresholds

Thresholds were fixed before the results were seen (`TH` in `src/clean/audit.py`), except the
perpetual running-total tolerance (±20), which was set after seeing the day-boundary effect.

| Check | Threshold | BTC | ETH | Result |
|---|---|---|---|---|
| Backfill day-jobs ok, 3 jobs | 365 each, 0 truncated | 365/365/365, 0 | 365/365/365, 0 | PASS |
| Option `trade_seq` missing / trades | < 0.1% | 0 / 3,741,761 | 0 / 1,737,796 | PASS |
| Option duplicate `trade_seq` | 0 | 0 | 0 | PASS |
| Option trades after expiry / before listing | 0 | 6 / 0 | 0 / 0 | **FAIL** (6) |
| Non-positive price or amount (trades, bars) | 0 | 0 | 0 | PASS |
| Option trades without IV | < 1% | 0.00% | 0.00% | PASS |
| Dated futures within-day seq gaps (logs) | 0 | 0 on 365 days | 0 on 365 days | PASS |
| Perpetual within-day seq gaps (logs) | 0 | 0 on 365 days | 0 on 365 days | PASS |
| Perpetual seq vs trades served, across midnights | running total within ±20 | max 10 | max 5 | PASS |
| Perpetual 1s log return > 2% | <= 10 per year | 1 | 1 | PASS (both span a halt) |
| Perpetual staleness p99 | <= 10 s | 31 s | 49 s | **FAIL** |
| Dated future vs perp, same second, abs(F/P - 1) > 10% | < 0.01% of pairs | 0 of 3,491,955 | 0 of 2,565,133 | PASS |

**Option trades after expiry.** All six are BTC-15JUL26 calls (strikes 64500 to 66500), traded 119 to
155 s after the 08:00 UTC expiry on 2026-07-15. The BTC perpetual also had a 30-minute gap that
morning while other markets traded (below). This looks like a delayed expiry on Deribit's side,
not a data error, but it is unverified. Cleaning rule for Phase 1: drop option trades with
`exchange_ts_ms > expiration_ts_ms`.

## Completeness: the trade_seq tests

`trade_seq` is assigned by the exchange, +1 per trade on an instrument, so a missing trade shows
up as a jump. Within each day the backfill logged the number of missing seqs: 0 on every day for
both perpetuals and all dated futures. For options the audit recomputes it over the whole year
per instrument: 0 missing.

**Across midnights (perpetuals).** With `s(d)` = `trade_seq` of the first trade at or after
00:00 UTC on day d (one history request per day), `s(d+1) - s(d)` must equal the trades served
for day d. It differs on 161 (BTC) and 170 (ETH) of 365 days, always by at most 10, and the
differences cancel on adjacent days (e.g. 2026-08-17 +10, 2026-08-18 -10). A few trades near
midnight have seq order and timestamp order disagreeing, so they land on the other day. A
lost trade would not cancel. The running total never exceeds 10 (BTC) or 5 (ETH) and ends at
+8 and -3 out of 60.2M and 28.6M trades. These end offsets are the same boundary effect at the
first and last midnight.

**Independent source.** The live collector's perpetual trades come from the main API, not
history. From 2026-11-28 05:50 to 2026-11-29 08:45 UTC: 419,845 BTC-PERPETUAL trades with
419,845 distinct, contiguous seqs (ETH: 153,595, also contiguous).

**Blind spots.** No check can see trades missing before an instrument's first observed trade in
the window or after its last. Dated futures were not checked across midnights. Bars do not store
`trade_seq`, so the dated-future checks rely on the backfill logs, not the database.

## BTC-PERPETUAL volume jump: real

| Month | BTC trades/day | BTC USD volume/day | USD per trade | ETH trades/day |
|---|---|---|---|---|
| 2025-11 (3 days) | 66,626 | $489M | 7,339 | 45,056 |
| 2026-02 | 143,707 | $716M | 4,979 | 115,657 |
| 2026-07 | 71,243 | $248M | 3,477 | 36,695 |
| 2026-08 | 75,253 | $288M | 3,831 | 50,298 |
| 2026-10 | 316,857 | $1,239M | 3,912 | 97,726 |
| 2026-11 | 656,718 | $2,029M | 3,090 | 190,536 |

(Counts are on-book trades from the 1s bars; block trades and combo legs are excluded.)

- **The exchange's own counter moved the same way.** The `trade_seq` advance per day (top panel of
  `audit_perp_seq.png`) tracks the served counts to within 10 trades all year. If history were
  dropping trades in earlier months, seq would have advanced by more than history served. It did not.
- **USD volume rose too,** from about $0.29bn/day in August to $2.0bn/day in November 2026 (7x), so
  this is not only the same volume split into smaller trades. Mean trade size fell only from
  $3,800 to $3,100.
- **Largest step changes** (geometric mean of the next 14 days over the previous 14):
  BTC 2026-08-19 3.3x, 2026-09-19 2.2x, 2026-01-29 2.2x; ETH 2026-08-17 3.1x,
  2026-01-25 2.6x, 2026-02-10 0.42x. The rise is a few steps plus a steady climb from September.
- **Correction to the premise:** the 3 days of November 2025 in the window average 66.6k
  BTC-PERPETUAL trades per day, not 37k. The ~35 to 40k/day level is mid-August 2026 (14-day
  geometric mean 34.9k before the 08-19 step), so the trough-to-November rise is about 19x.

Cause is not established from this data (market conditions, fee or API changes, new participants).
Under the trade_seq evidence it is real activity either way.

## Exchange halts and quiet periods

73 perpetual gaps are longer than 10 minutes. For each one, the audit finds the longest stretch inside
it in which no market traded (any option, any future, either currency). Gaps where that stretch
covers at least 80% are classified as halts:

- **Halts:** 55 gaps, grouped into 28 events (27 hit BTC and ETH together), 18.3 hours in total,
  lasting 10 to 134 minutes. 20 of 28 start between 08:58 and 09:03 UTC and 13 are on Tuesdays. That
  pattern fits scheduled maintenance, but it was not checked against Deribit announcements.
  Longest: 2026-11-20 from 19:17 UTC (134 min), and 2026-07-07 and 2026-08-18 from 09:00 (89 min each).
- **Perpetual-only quiet periods:** 18 gaps (BTC 7, ETH 11), 10 to 34 minutes, mostly on the
  weekend of 2026-08-15/16, which was the activity low point. 2026-03-31 09:00 (silent share
  0.72) is probably a halt with a little activity at the edges.
- **Anomaly:** 2026-07-15 08:12 to 08:42 UTC, BTC-PERPETUAL had no trades while options and dated
  futures traded (silent share 0.02). Within-day seq gaps are 0, so no trades are missing:
  the perpetual itself did not trade. That is the same expiry morning as the 6 post-expiry option trades.

The two perpetual returns over 2% (ETH +4.6%, BTC +2.1% at 2026-03-23 11:10 UTC) are the first
trades after the 33-minute halt. Between bars one second apart, the largest move is 1.56%
(ETH 2026-07-27 14:30).

## Staleness

Gap between consecutive 1s bars of the same instrument, in seconds:

| | p50 | p90 | p99 | p99.9 | max |
|---|---|---|---|---|---|
| BTC-PERPETUAL | 2 | 7 | 31 | 80 | 7,750 (halt) |
| ETH-PERPETUAL | 2 | 12 | 49 | 118 | 8,047 (halt) |
| BTC dated futures | 9 | 133 | 844 | | 122,748 |
| ETH dated futures | 12 | 130 | 1,040 | | 236,834 |

Share of seconds with at least one perpetual trade, by month: BTC 18% to 58% (lowest Nov 2025 and
Jul 2026, highest Nov 2026); ETH 10% (May 2026) to 45% (Nov 2026).

**Basis sanity.** Over 3.5M (BTC) and 2.6M (ETH) same-second pairs of a dated future and the
perpetual: median F/P - 1 is +0.25% (BTC) and +0.20% (ETH), 1st to 99th percentile -0.06% to
+4.6% (BTC) and -0.06% to +3.6% (ETH). None exceed 10%. The upper tail comes from long-dated
contracts, whose basis is naturally larger.

## Option trades

| | BTC | ETH |
|---|---|---|
| Trades (12 months) | 3,741,761 | 1,737,796 |
| Trades per day: min / median / max | 2,016 / 9,289 / 62,417 | 1,002 / 4,228 / 17,658 |
| Block trades | 1.86% | 1.18% |
| Combo legs | 2.02% | 1.46% |
| Liquidations | 0.24% | 0.55% |
| IV missing | 0.00% | 0.00% |
| Taker buys, by count | 51.4% | 51.5% |
| Taker buys, by amount | 51.1% | 51.3% |

The aggressor side is close to balanced, so buy and sell markouts will have similar sample sizes.
Block trades and combo legs can overlap, so their shares are not additive.

## Daily trade counts

![Daily trade counts](../results/audit_daily_trades.png)

Dated futures (sum of on-book 1s bars): BTC median 25,499/day (3,687 to 270,444), ETH median
21,900/day (1,485 to 132,940). Perpetuals: BTC median 108,284/day (15,584 to 1,030,846), ETH
median 66,466/day (7,878 to 389,081).

![Perpetual trade_seq and trade size](../results/audit_perp_seq.png)

## Rows and disk per table

As of 2026-11-29 08:45 UTC; the live tables grow every 5 minutes.

| Table | Rows | Disk (incl. indexes) |
|---|---|---|
| futures_bars_1s | 23,645,474 | 2,784 MB |
| trades | 6,091,960 | 1,628 MB |
| option_quotes | 523,420 | 140 MB |
| instruments | 40,810 | 22 MB |
| future_quotes | 8,568 | 2 MB |
| collector_runs | 4,643 | 1 MB |
| index_prices | 612 | 0.1 MB |
| **Database total** | | **4,587 MB** |

`trades` and `option_quotes` keep growing from the live collector. option_quotes is about
137 MB/day, so it will overtake the backfill tables within a month.

## Not checked
- Prices of option trades against their own mark price (a Phase 1 cleaning step).
- Dated futures across midnights, which needs one request per contract per day.
- Whether the halts match Deribit maintenance announcements.
