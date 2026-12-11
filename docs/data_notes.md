# Data notes

## Decisions after the 12-month audit (2026-11-29)
Evidence for each is in `docs/data_audit.md`.

1. **Phase 2 target is our own Black-76 IV, recomputed from each trade's price.** Not mark IV
   (Deribit's model output, never a training target), and not Deribit's `trades.iv_pct` either.
   - Forward at trade time t: the option's dated-future basis applied to the perpetual,
     `F_T(t) = F_T(t0) * perp(t) / perp(t0)`. Here t0 is the dated future's last trade at or before t,
     and `perp(t)` is the last perpetual price at or before t (same construction as the markout
     forward below, no lookahead).
   - Expiries without a usable dated future (Deribit's `SYN.<coin>-<expiry>`, or a future whose
     last trade is over 1 h old): log-basis ln(F/perp) interpolated linearly in time to expiry
     between the usable futures, anchored at ln(index/perp) at tau = 0, extended linearly past the
     longest. Decided 2026-12-09; details and validation in `docs/phase2_dataset.md`.
   - Inversion: Black-76 on the coin price. The option price in USD is `price * F` for Deribit's
     inverse options, with F = underlying_price (verified 2026-12-08, see "Inverse option
     conversion" below).
   - Deribit's `trades.iv_pct` is a cross-check only. The disagreement (ours minus Deribit's, in vol
     points) is logged as a data-quality metric, by expiry bucket and over time.
   - Trade prices are noisy (a trade at the bid vs at the ask), so taker `direction` is a feature.
2. **Phase 4 depends on live quotes collected from 2026-11-28 onward.** The history API has no
   quotes or order book, so the scheduled collector must keep running. Any gap in
   `collector_runs` (job 'quotes') is a permanent hole in the Phase 4 data. The health check
   (`src/collect/health.py`, task `\CryptoPricing\CollectorHealth`, every 15 min) alerts when no
   quotes run succeeded in the last 15 minutes, and logs missed slots per UTC day to
   `logs/health_YYYYMMDD.log`.
   - Known hole: 2026-11-29 08:50 to 22:10 UTC (159 slots) plus 17 slots earlier that morning.
     The laptop was in sleep or Modern Standby (Windows Kernel-Power events). The battery (DC)
     sleep timeout was 3 minutes. The health check cannot alert while the machine is asleep; it
     reports the hole on the first check after waking.
   - Deliberate hole: 2026-11-29 22:55 and 23:00 UTC (2 slots), collector disabled to test the alert.
   - Known hole: 2026-11-30 17:50 to 2026-12-08 22:15 UTC (about 2,360 slots per currency), database
     unreachable. See "Collector outage 2026-11-30 to 2026-12-08" below.
3. **Markout horizons: 10 s, 60 s, 5 min.** 1 s is dropped: the perpetual trades in only 28% (BTC)
   and 19% (ETH) of seconds, with p99 staleness of 31 to 49 s. Markout windows are dropped if they
   span a detected halt (`no_trade_windows` in `src/clean/audit.py`, silent share >= 0.8). They are
   also filtered by basis staleness `t - t0` and by perpetual bar coverage around the window.
   Cutoffs are to be set in Phase 3 and reported with a sensitivity table.
4. **Non-stationarity:** perpetual activity rose about 19x from August to November 2026. So:
   expanding-window walk-forward splits, results reported per period (not only pooled), and size
   or activity features normalised by their trailing median (computed from data at or before t).
5. **Excluded from markouts and training:** block trades (`block_trade_id` set), combo legs
   (`combo_id` set), liquidations (`liquidation` set) and option trades after expiry
   (`exchange_ts_ms > expiration_ts_ms`). They stay in the raw tables; exclusion happens in
   cleaning.

## Inverse option conversion (verified 2026-12-08)
**Rule:** coin price = Black-76 USD price / F, with F = `underlying_price` and the undiscounted
Black-76 formula (Deribit's `interest_rate` is 0.0 in every row).

**Why this is the arbitrage-free price, not just a Deribit convention.** A BTC option pays
`(S_T - K)+ / S_T` coin at expiry, which is exactly `(S_T - K)+` USD. So its USD value today is
`D_usd * B76(F)`, where `B76` is the undiscounted Black formula, F the USD forward and
`D_usd = e^(-r_usd T)`. Convert to coin at spot S. Covered interest parity gives
`F = S * e^((r_usd - r_coin) T)`, so

    V_coin = D_usd * B76(F) / S = e^(-r_coin T) * B76(F) / F

Dividing by F is therefore exact when the coin's own rate r_coin is ~0. Dividing by spot S (the
index) is wrong by the factor F/S, i.e. by the basis.

**Evidence** (`python -m scripts.check_inverse_conversion --date 2026-12-08`, table in
`results/inverse_conversion_2026-12-08.csv`). Every quote of the day priced at Deribit's mark_iv,
divided by each candidate, compared with mark_price:

| ccy | divisor | n | median abs err (coin) | p99 abs err (coin) | median err (bps of mark) |
|---|---|---|---|---|---|
| BTC | underlying_price | 22,680 | 7.1e-6 | 4.5e-4 | 1.4 |
| BTC | index_price | 22,680 | 1.1e-4 | 0.043 | 18.6 |
| ETH | underlying_price | 16,190 | 1.35e-5 | 5.4e-4 | 2.4 |
| ETH | index_price | 16,190 | 1.2e-4 | 0.056 | 26.8 |

F / index - 1 that day: median 8.9 bps, range -8.3 to 250 bps.

**Unexplained residual (untested).** The forward divisor is close but not exact:
- Deep ITM options (|delta| > 0.97, 5,918 rows), which have almost no vega, still miss by a median
  of about 5e-5 coin (4.6e-5). So the error is not in vol; it looks like a small mismatch in F
  (deep ITM coin value is about 1 - K/F, so 5e-5 coin is about 0.5 to 1 bp of F).
- For 0.1 < |delta| < 0.9, the gap in implied vol is 0.012 vol points at the median, 0.13 at p90
  and 0.62 at p99. Rounding mark_iv to 0.01 vol points explains at most 0.005, and only about 29%
  of all rows fall within that.
- **Hypothesis, not tested:** `get_book_summary` does not snapshot `mark_price` and
  `underlying_price` at the same instant, so the F in the row differs slightly from the F Deribit
  used for the mark. Test: repeat the check on `source = 'ticker'` rows (one instrument, one
  consistent snapshot), which do not exist in the data yet. Until tested, treat about 5e-5 coin
  (about 1 to 2 bps of mark at the median) as the noise floor of mark_price versus our model.
- **Supporting evidence (2026-12-09):** solving our IV from mark_price, 251 of 16,668 quotes were
  `below_intrinsic`: Deribit's mark is below intrinsic computed with the row's own F. They are
  short-dated (median 8 hours to expiry) and the shortfall is a median 6.6e-5 coin, the same size
  as the deep ITM residual. This fits mark_price having been computed with a slightly different F.
  Still not a test of the hypothesis.

## Implied vol solver validation (2026-12-09)
`python -m scripts.check_implied_vol --date 2026-12-09`, table in
`results/implied_vol_check_2026-12-09.csv`. Our IV from mark_price vs Deribit's mark_iv,
16,668 quotes, 16,417 solved (`ok`), 251 `below_intrinsic`:

| \|delta\| | n | median abs err (vol pts) | p99 abs err (vol pts) |
|---|---|---|---|
| all | 16,668 | 0.025 | 26.1 |
| 0 to 0.05 | 3,279 | 0.009 | 0.53 |
| 0.05 to 0.25 | 3,022 | 0.006 | 0.32 |
| 0.25 to 0.75 | 4,066 | 0.013 | 0.60 |
| 0.75 to 0.95 | 3,021 | 0.056 | 2.7 |
| 0.95 to 1 | 3,280 | 0.86 | 63.5 |

Median signed error is ~0 in every bucket (no bias). The solver itself is verified by round trip
to 1e-8 (tests/test_implied_vol.py).

**Finding 1: deep ITM IV is ill-conditioned, not a solver error.** Vega is near zero for
|delta| > 0.95, so the ~5e-5 coin residual above becomes tens of vol points (worst ~125).
**Finding 2:** the 251 `below_intrinsic` rows (see the residual note above).

**Rule for all IV-based work: OTM quotes only** (puts for K < F, calls for K >= F). The OTM option
at each strike carries the same information as the ITM one (parity) but its price is all time
value, so this removes the deep ITM conditioning problem while keeping every strike.

## Quote cleaning filters (src/clean/filters.py)
Fixed 2026-12-09 before running on data. Applied in this order; the waterfall counts each row
against the first filter it fails.

1. **quotes_valid:** bid and ask present, bid > 0, bid < ask. A one-sided or crossed/locked book
   has no usable mid.
2. **min_expiry: T >= 1.0 day.** Below a day vega is near zero, IV is dominated by the mark/forward
   noise found above (the 251 below-intrinsic marks had median 8 h to expiry), and settlement is a
   30-minute index TWAP, not the forward.
3. **otm:** puts with K < F, calls with K >= F (rule above).
4. **moneyness: |ln(K/F)| / sqrt(T) <= 1.5** (T in years). Scaling by sqrt(T) makes the band a
   number of standard deviations: 1.5 is about 3 sd at 50 vol, so 1-day options keep about
   +-8% around F and 1-year options about K/F in [0.22, 4.5]. Further out, quotes are mostly
   minimum-tick placeholders.
5. **rel_spread: (ask - bid) / mid <= 0.5,** i.e. bid >= 0.6 * ask. Wider than that, the mid is
   not an informative price.
6. **parity: |(C_mid - P_mid) - (F - K)/F| <= (spread_C + spread_P) / 2,** coin units, r_coin = 0,
   for strikes where both call and put have valid two-sided quotes. Exceeding this is exactly an
   arbitrage executable at the quotes (before fees and the future's spread), so one side is
   stale; both rows of the strike are dropped. Strikes with only one valid side pass unchecked.
   Computed on the full snapshot, since it needs the ITM counterpart.
7. **iv_ok:** `implied_vol_coin` on the mid returns reason `ok`. Bid and ask IVs are also
   reported but may be NaN (e.g. a bid below intrinsic) without removing the row.

**Waterfall, 2026-12-09 UTC** (22 snapshots, `results/clean_waterfall_2026-12-09.csv`):

| | BTC | ETH |
|---|---|---|
| rows in | 11,880 | 8,492 |
| quotes_valid | -590 | -464 |
| min_expiry | -441 | -514 |
| otm | -5,654 | -3,916 |
| moneyness | -1,287 | -991 |
| rel_spread | 0 | 0 |
| parity | 0 | 0 |
| iv_ok | 0 | 0 |
| rows out | 3,908 | 2,607 |

About 296 clean rows per snapshot (median). Mid IV vs mark IV on clean rows: median -0.02 vol
pts, median abs 0.09, p99 abs 1.3.

- **rel_spread and parity removed nothing; checked, not a bug.** Spreads above 0.5 exist (3.5%
  of valid rows) but only in far wings the moneyness band already removed; before the spread
  filter the widest surviving spread is 0.29. Over 9,132 call/put pairs the largest
  |dev| / tol is 0.65 (median 0.09): Deribit's book is parity-consistent at the quotes. Both
  filters stay as guards; they may bind on other days.
- **rel_spread sensitivity (threshold stays fixed at 0.5).** Rows of the clean output that a
  tighter threshold would also remove, 2026-12-09 UTC, 24 snapshots to 00:55 (two more than the
  waterfall above):

  | threshold | BTC (of 4,263 clean) | ETH (of 2,844 clean) |
  |---|---|---|
  | 0.5 (fixed) | 0 | 0 |
  | 0.3 | 0 | 0 |
  | 0.2 | 96 (2.3%) | 42 (1.5%) |

  At 0.2, 96 of 96 BTC rows and 41 of 42 ETH rows are wings with |delta| < 0.1. So on this day
  the choice between 0.2 and 0.5 only changes the far wings, never the body of the smile.
- **Within one snapshot, F is not constant per expiry.** Every (snapshot, expiry) has more than
  one distinct `underlying_price` across its instruments: range median 0.27 bps, p90 1.4 bps,
  max 2.8 bps, with exchange timestamps 12 to 36 ms apart. So each book_summary row is stamped at
  its own instant, and F moves between rows. This is direct evidence for the snapshot-timing
  hypothesis above (and of the right size for the deep ITM residual), though it still does not
  show that mark_price and underlying_price within one row are out of step. Consequence: always
  use each row's own F; for parity the pair's two Fs are averaged.

Greeks in the clean table are Black-76 USD Greeks of F * V_coin at mid IV. **Caveat:** that is
the USD value marked with F, not the true USD value S * V_coin; for hedging a coin-settled option
in Phase 4 the delta needs the inverse-option correction.

## Quote coverage is partial by design (decided 2026-11-30)
The laptop stays the only live collector; no cloud server (docs/cloud_collector_plan.md is kept as
a future option only). The collector stops whenever the laptop sleeps, so the 5-minute quote
snapshots have gaps, and those gaps are permanent (the history API serves no quotes).

- **Tracking:** every gap is derived from `collector_runs` by the views `quote_slots`,
  `quote_gaps` (one row per maximal run of missed slots, per currency) and `quote_coverage_daily`
  (src/db/schema.sql). A slot counts as covered only if its 'quotes' run has status 'ok'.
  `python -m src.collect.coverage` prints total coverage, daily coverage and every gap. As of
  2026-11-30 03:10 UTC: 344 of 543 due slots covered (63.4%) per currency, 7 gaps, the longest
  159 slots (2026-11-29 08:55 to 22:10 UTC).
- **Phase 4 runs only on contiguous stretches** of covered slots (both currencies covered) of at
  least a stated minimum length. The minimum is fixed before any Phase 4 result is computed and
  reported with the results; stretches shorter than it are not used, and no gap is ever
  interpolated or forward-filled across.
  *Superseded 2026-12-11 (`docs/phase4_design.md`):* the proposed replay is driven by the
  backfilled trades, which are complete, not by quote snapshots, which exist only from
  2026-11-28. Quote snapshots are used only where a design item says so (the strict-prior mark
  variant), and the gap rule above still applies to them.
- **The README will report total quote coverage** (covered / due slots per currency, the date
  range, and the hours usable after the minimum-stretch filter), from the views above.
- Trades and 1s bars are not affected: the daily backfill rebuilds them from the history API.

## Phase 3 markouts (planned, not built)
Markouts need an option's fair value at t+N after each trade (N = 10 s, 60 s, 5 min; see Decisions).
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

**IV (decided 2026-11-29):** the trade's own recomputed Black-76 IV (Decision 1), held constant
over the horizon. Snapshot IV is not used, because snapshots exist only from 2026-11-28 and the
12-month history has none. At t this makes fair value equal the trade price (up to the forward
construction), so the markout measures the option's repricing from the forward move alone.
**Limitation:** vega moves are ignored. A trade that is toxic because it anticipated a vol move
scores as neutral.
**Validation plan:** on the live-quote period (from 2026-11-28), compute markouts both ways:
trade IV held constant and IV from the latest snapshot at or before t+N. Report their
disagreement (distribution and correlation, per horizon) before trusting the 12-month markouts.
**Fair value at t+N:** Black-76 with that forward and that IV.

**Data dependency:** this needs perpetual prices: 12 months of 1s bars are backfilled
(`backfill_perp_bars`), and the live collector writes 1s bars going forward (from 2026-11-30).
The raw perpetual and futures trades collected before that were deleted on 2026-12-08, after
verification (docs/data_collection.md, Verification); the bars and the history API hold the same data.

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

## Collector outage 2026-11-30 to 2026-12-08
- **What:** every collector pass from 2026-11-30 17:50 UTC to 2026-12-08 22:10 UTC aborted before
  writing anything. The last ok pass was 17:45. The first passes failed with "password
  authentication failed for user postgres". From 18:35 every pass failed with "failed to resolve
  host": the DATABASE_URL in .env no longer parsed, and part of it was read as the hostname.
- **Cause:** a database credentials change that the collector's .env did not match, then a
  malformed connection string. Fixed 2026-12-08: passwordless URL with trust authentication on
  localhost. The first pass after the fix (22:15 UTC) succeeded.
- **Detection failed in practice:** the health check also could not connect. It logged ALERT
  and raised a Windows notification every 15 minutes for 8 days, and nothing was done.
  A local alert is not enough on its own. Since 2026-12-08 a Claude Code SessionStart hook (local
  `.claude/settings.json`, not committed) runs `python -m src.collect.status --hook` at the start of
  every session. It prints the age of the last ok quotes run and the missed slots in the last 24 h,
  and a WARNING line if that age is over 15 minutes or the database is unreachable.
- **Permanent loss:** option and future quote snapshots and index prices for the whole period,
  about 2,360 five-minute slots per currency. The history API has no quotes, so Phase 4 cannot use
  this stretch (see "Quote coverage is partial by design").
- **Recovered:** option trades and futures and perpetual 1s bars for 2026-11-30 to 2026-12-07 were
  backfilled (all 48 day-jobs ok, seq_gaps = 0). 2026-12-08 is covered by the next daily backfill.
- **Found on recovery:** the live trades endpoint serves only about 24 h, so the collector's own
  catch-up could not fill the gap (docs/data_collection.md, Live API retention). Such runs are now
  marked partial, and a daily 14-day backfill task fills these holes automatically.
- **Earlier raw gap (closed):** live run 4671 (2026-11-29) caught up 13 hours, hit the 100-page cap
  partway through one millisecond, and the code of that time marked the whole window covered. So
  raw BTC futures trades were missing from 2026-11-29 11:55:07 to 22:10:29 UTC. Fixed in 59ecdab
  (truncated windows resume). The bars for that day come from the backfill and are complete, and
  the raw rows have since been deleted.

## Possible later upgrade (not built)
Deribit's WebSocket mark price channel (`markprice.options.<index_name>`) streams option mark
prices and mark IV continuously. Recording it would remove the constant-IV assumption.
