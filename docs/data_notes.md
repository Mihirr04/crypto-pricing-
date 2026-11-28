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

## Possible later upgrade (not built)
Deribit's WebSocket mark price channel (`markprice.options.<index_name>`) streams option mark
prices and mark IV continuously. Recording it would remove the constant-IV assumption.
