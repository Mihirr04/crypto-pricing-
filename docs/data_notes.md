# Data notes

## Phase 3 markouts (planned, not built)
Markouts need an option's fair value at t+N after each trade (e.g. N = 1 s, 10 s, 60 s).
Option quotes are only 5-minute snapshots, so fair value at t+N is rebuilt from futures data.

**Forward at t+N.** The option's own dated future (matching `underlying_index`) sets the basis
level; the perpetual, which trades almost continuously, supplies the move over the horizon:

    F_T(t+N) = F_T(t) * perp(t+N) / perp(t)

- `F_T(t)`: last price of the dated future from `futures_bars_1s` at or before t.
- `perp(t)`, `perp(t+N)`: last perpetual price at or before t and t+N.

**Assumption (explicit): the basis F_T / perp is constant over the horizon N.** Over seconds to a
minute this is a small error; it would not hold over hours or around funding events.

**Implementation detail:** dated futures trade in only part of all seconds, so `F_T(t)` can be
stale. The basis must be measured with both prices at the same moment: take t0 = the time of the
dated future's last trade at or before t (`last_trade_ts_ms`), and use
`F_T(t0) * perp(t+N) / perp(t0)`. Mixing a stale F_T with a fresh perp would corrupt the basis.

**Required output column:** every markout row must store the basis staleness `t - t0` (ms).
Back-month futures can go minutes without a trade, so a markout built on an old basis is less
reliable. Storing `t - t0` lets stale-basis markouts be filtered or down-weighted, and lets us
report how sensitive results are to the staleness cutoff.

**IV:** held at the latest option snapshot at or before t (no lookahead).
**Fair value at t+N:** Black-76 with that forward and that IV.

**Limitation:** with IV held constant, markouts capture toxicity from forward moves but not from
vol moves.

**Data dependency:** this needs perpetual prices. The live collector stores raw perpetual trades
going forward. A historical perpetual backfill is not decided yet.

## Backfill data quality caveats
- **Gap-check blind spot.** The `trade_seq` check counts missing sequence numbers between an
  instrument's first and last trade in the checked window. Trades missing before the first or
  after the last observed trade cannot be detected. Checking consecutive days together covers
  day boundaries, but not the start of the first day or the end of the last.
- **`collector_runs.n_rows` on redone days.** When a backfill day is redone, `n_rows` counts only
  rows that were new in that attempt (trades already present are skipped by the primary key),
  not the day's total. For day totals, count rows in `trades` or `futures_bars_1s` directly.
- **`scheduled_ts_ms` is UTC midnight.** Convert with `to_timestamp(ms / 1000.0) AT TIME ZONE 'UTC'`.
  A plain `to_timestamp(...)::date` uses the session time zone (EST here) and shows the previous day.
- **Page cap.** The first full run used the live collector's 100-page cap; BTC 2026-02-05 dated
  futures (270k trades) hit it and was marked partial. The backfill now streams with a 5000-page
  cap per stream and day.

## History API outage (perpetual backfill, 2026-11-28)
During the first overnight perpetual run, 116 of 730 day-jobs failed with HTTP 400
`-32602 Invalid params (reason: wrong format, param: instrument_name)` for `BTC-PERPETUAL` and
`ETH-PERPETUAL`, the same requests that had succeeded on every earlier day. All failures started
within about 30 seconds, each after 1 to 2 requests, so the failing days cascaded through the
outage in half a minute. Rerunning 2026-02-15 succeeded with seq_gaps=0, so the errors were
spurious, not bad requests.

- **Recovery:** rerun the same backfill command. Days marked ok are skipped; failed days are
  redone from scratch in one transaction (bars deleted and rebuilt), so no partial data survives.
- **Prevention:** the history client now retries an HTTP 400 after 5, 15, 45 and 135 s (200 s total),
  but only if the same request shape (method plus every param except the time window) already
  succeeded earlier in the run. A request that has never succeeded, e.g. a misspelled
  instrument_name, still fails on the first 400. Error messages now include the method and all
  params, so a failed request can be reproduced exactly.
- **Not handled:** an outage longer than about 3 minutes still fails days, one per ~3.5 minutes
  instead of one per second; the rerun recovers them the same way.

## Concurrency (live collector + backfill)
The first full run hit one deadlock (BTC options, 2026-11-14 UTC). Cause: the instruments upsert
had `instrument_name` (UNIQUE) in its `ON CONFLICT DO UPDATE SET` list, so Postgres locked each
row `FOR UPDATE`. That conflicts with the `FOR KEY SHARE` lock every FK check takes when trades are
inserted. The backfill's day transaction held KEY SHARE on many instruments while inserting trades
in trade order, so lock ordering could not prevent a cycle. Fix: unique and key columns are never
in the SET list, so the upsert takes `FOR NO KEY UPDATE`, which is compatible with KEY SHARE
(verified on a scratch table). Remaining rare cycles (two instrument writers touching the same
rows) are handled by redoing the day up to 3 times on `DeadlockDetected`.

## Possible later upgrade (not built)
Deribit's WebSocket mark price channel (`markprice.options.<index_name>`) streams option mark
prices and mark IV continuously. Recording it would remove the constant-IV assumption.
