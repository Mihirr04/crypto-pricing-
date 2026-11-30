# Data collection

Raw Deribit data for BTC and ETH, stored in PostgreSQL (database `deribit`).
Schema with per-column units: `src/db/schema.sql`. Collector: `src/collect/collector.py`.

## What is collected, every 5 minutes, per currency
| Job | Endpoint | Table |
|---|---|---|
| instruments | `public/get_instruments` (option, future) | `instruments` |
| quotes | `public/get_book_summary_by_currency` (option, future) | `option_quotes`, `future_quotes` |
| trades | `public/get_last_trades_by_currency_and_time` (option, future) | options: `trades` (raw); futures and perpetuals: `futures_bars_1s` (1s bars, from 2026-11-30) |
| index | `public/get_index_price` | `index_prices` |

Each job execution writes one row to `collector_runs`.

## Assumptions
- **Cadence:** 5-minute grid, `scheduled_ts_ms = floor(now / 300000) * 300000`. One run per (job, currency, slot).
- **Quote source:** book summary only. It has no top-of-book sizes and no bid/ask IV, so
  `bid_amount`, `ask_amount`, `bid_iv_pct`, `ask_iv_pct` are NULL. Our own IV solver computes
  bid/ask IV from bid/ask prices and `underlying_price`.
- **Snapshots are not simultaneous:** each row has its own `exchange_ts_ms`. Option and future
  rows of one run come from two requests, typically under 2 s apart.
- **Timestamps:** BIGINT ms epochs, UTC. A row is known at `recv_ts_ms` (no-lookahead rule).
  `index_prices` has no exchange timestamp; `recv_ts_ms` is accurate to within request latency.
- **Units:** as Deribit returns them. Option prices in coin, futures prices in USD, IV in percent,
  option amounts in coin, futures amounts and futures open interest in USD.
- **Missing quotes** are NULL, never 0.
- **Forward:** `option_quotes.underlying_price` is the forward F for Black-76. `underlying_index`
  names its source (a listed future, or `SYN.` for a synthetic forward).
- **Instruments are never deleted.** Anything missing from the active list gets `is_active = FALSE`.
- **Fees:** `maker_commission`/`taker_commission` are stored as a cross-check only. Simulation
  fees come from Deribit's published fee schedule.

## Gap detection
1. Missing or failed slots: compare the expected 5-minute grid with `collector_runs`
   (`status` not in `ok`/`partial`, or `status = 'running'` with `finished_ts_ms` NULL after a crash).
2. Truncated trade windows: `collector_runs.trades_truncated = TRUE`.
3. Missed individual trades: jumps in `trades.trade_seq` within one instrument.

The trades window starts 60 s before the previous run's end (rounded down to a whole second), so
late-published trades are caught. Option trades: `trade_id` is the primary key, so the overlap does
not create duplicates. Futures trades are not stored raw (the history API can always serve them);
each pass rebuilds and overwrites the 1s bar of every second in its window, which also completes
the possibly partial last bar of the previous pass. Raw futures rows written before 2026-11-30 are
kept. If a window is truncated (100-page cap), `trades_to_ts_ms` records how far it got and the
next pass resumes there; the daily backfill rebuilds whole days of bars regardless.

## Known limitation for Phase 3 (toxic-flow markouts)
5-minute option snapshots cannot give short-horizon markouts directly. The plan and its
assumptions are in `docs/data_notes.md`.
