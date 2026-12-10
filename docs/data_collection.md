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
4. Trades windows beyond live retention: `job = 'trades'`, `status = 'partial'` and `error` starting
   "window exceeds live API retention". The covered range is filled by the daily backfill.

The trades window starts 60 s before the previous run's end (rounded down to a whole second), so
late-published trades are caught. Option trades: `trade_id` is the primary key, so the overlap does
not create duplicates. Futures trades are not stored raw (the history API can always serve them);
each pass rebuilds and overwrites the 1s bar of every second in its window, which also completes
the possibly partial last bar of the previous pass. Raw futures rows written before 2026-11-30
(1,058,819 rows, 2026-11-28 05:50 to 2026-11-30 03:00 UTC) were verified against the history API
and the bars, then deleted on 2026-12-08; `trades` now holds option trades only. If a window is
truncated (100-page cap), `trades_to_ts_ms` records how far it got and the next pass resumes there;
the daily backfill rebuilds whole days of bars regardless.

## Live API retention (observed 2026-12-08)
The live trades endpoint serves only about the last 24 hours. After the 8-day outage
(docs/data_notes.md), a catch-up window starting 2026-11-30 got trades only from 2026-12-07 22:14,
24 h before the request. So any outage longer than about a day leaves a hole that only the history
backfill can fill. A trades run whose window starts more than 23 h before the run
(`LIVE_TRADES_RETENTION_MS`) is recorded as `partial` with `error` =
"window exceeds live API retention, needs backfill: ...". It still advances `trades_to_ts_ms`;
otherwise every later pass would restart from the same unreachable point.

## Daily backfill
Task `\CryptoPricing\DailyBackfill`, daily at 06:00 local (11:00 UTC in winter), runs
`python -m src.collect.backfill --last-days 14` with all three jobs (option trades, dated futures
bars, perpetual bars). Days already 'ok' are skipped and failed or partial ones are redone, so it
self-heals after outages of up to 14 days. A missed start runs as soon as possible afterwards
(StartWhenAvailable); a second start while one is running is ignored; time limit 12 h. Like the
collector, it runs only while the user is logged on.

## Scheduling, missed slots and the health check (diagnosed 2026-12-10)
Task `\CryptoPricing\DeribitCollector` starts a pass every 5 minutes at :30 s past the slot
(`pythonw.exe -m src.collect.collector`), time limit 4 min, a start while a pass runs is skipped
(IgnoreNew), runs only while the user is logged on.

On 2026-12-10 the session-start status showed 229/287 BTC and 233/287 ETH quote slots missed in
24 h. Root cause, from the logs, `collector_runs` and the Windows power log:
1. **The laptop was in Modern Standby (S0 low-power idle) or off.** No pass started at all, so no
   `collector_runs` row exists for those slots (19 of the 24 hours had 12/12 missed). Not rate
   limits (0 request errors in 24 h), not auth (public API), not the scheduler (last result 0).
2. **Catch-up passes were killed.** After a long sleep, the first trades job pages through hours
   of futures trades (100 pages, 1.5 to 3.5 min). The pass then hit the 4-minute task limit and
   Windows killed it mid-run, leaving `status = 'running'` rows (11 in two days) and losing the
   jobs after it, including ETH quotes, plus the slots skipped by IgnoreNew. In the hour after
   the wake-up (16:00 UTC) BTC missed 4/12 and ETH 7/12 while the machine was awake.
3. One `ChunkedEncodingError` (connection reset mid-response) in 7 days was not retried.

Fixes:
- Pass order: instruments, quotes and index for both currencies first, trades last
  (`pass_plan`). Quotes are unrecoverable; trades come back from the history backfill.
- Trades paging budget: stop after the page that crosses pass start + 150 s
  (`PASS_BUDGET_MS`), always at least one page per kind; the window resumes next pass.
- `ChunkedEncodingError` is retried like a dropped connection.
- The task now has WakeToRun = True. With this power plan, wake timers are enabled on AC and
  disabled on battery, so a plugged-in laptop wakes for each pass; on battery it does not
  (deliberately, a wake every 5 minutes in a bag drains it).

**What the fixes cannot do:** a laptop that is off, on battery in standby, or with the network
down still misses slots. Complete quote coverage needs an always-on host. Trades and futures bars
are not affected: the daily backfill restores them from the history API.

**Health check** (`src/collect/health.py`, task `\CryptoPricing\CollectorHealth`, every 15 min):
- Alerts if no `ok` quotes run in the last 15 minutes (unchanged).
- Logs one `HOUR` line per completed UTC hour since the last check with missed slots per currency
  (expected 5-minute slots minus slots with an `ok` quotes run), in `logs/health_YYYYMMDD.log`.
  The last hour logged is kept in `logs/health_state.json`, so each hour is logged and alerted
  once; the first check after a long sleep reports up to 24 missed hours.
- Alerts (Windows notification) if any newly logged hour misses more than 10% of its slots for
  either currency, i.e. 2 or more of 12.

## Verification
`python -m scripts.verify_bars_vs_raw --start D1 --end D2` rebuilds every 1s bar from the history
API's on-book trades (independently of `src/collect/bars.py`) and compares count, volume, last
price and last trade time with `futures_bars_1s`. It also compares any raw futures rows in `trades`
with the bars. Exit code 0 means everything matched. 2026-11-28 to 2026-11-30, run 2026-12-08:
88 of 88 instrument-days matched exactly. Every raw-vs-bars difference was a combo/block trade
(excluded from bars by design) or one of two raw collection edges.


## Known limitation for Phase 3 (toxic-flow markouts)
5-minute option snapshots cannot give short-horizon markouts directly. The plan and its
assumptions are in `docs/data_notes.md`.
