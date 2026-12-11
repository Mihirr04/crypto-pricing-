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

## 70-minute gap on 2026-12-11 (Windows Update restart)
No pass ran from 13:35 to 14:40 UTC. The Windows System log shows Windows Update installing
network drivers (Intel, Realtek) at 13:35:40 UTC, during a pass that then never logged a job,
followed by two restarts initiated by TrustedInstaller ("Operating System: Upgrade (Planned)",
13:37 and 13:42 UTC) for the December security update. Windows Update active hours were
12:00 to 05:00 local, so 08:35 local was outside them. The machine was back up at 13:43, but
the tasks were registered as "run only when user is logged on", so nothing ran until the next
logon at about 14:40. Fix: `scripts/collector_task_s4u.ps1` (run once, elevated) switches
`DeribitCollector` and `DailyBackfill` to S4U ("run whether user is logged on or not", no stored
password). A restart now costs one or two slots instead of everything until the next logon.
`CollectorHealth` stays Interactive because its toasts need the desktop session.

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

**Status 2026-12-11 05:00 UTC (final Phase 3 round).** Decision: the laptop stays the collector;
no cloud move. The Task Scheduler history log still reads disabled
(`Get-WinEvent -ListLog Microsoft-Windows-TaskScheduler/Operational`: IsEnabled False, no
records), so the change did not take effect. Enable it from an admin shell with
`wevtutil sl Microsoft-Windows-TaskScheduler/Operational /e:true` (or Task Scheduler, Action, Enable
All Tasks History) and confirm IsEnabled is True. Since 01:00 UTC: the laptop went into standby
at 01:54 (lid closed, on battery), hibernated at 04:14 ("Standby Battery Budget Exceeded"),
and resumed at 04:19; 29 slots (01:55 to 04:15) were missed while it slept. The first trigger
after the resume (04:20:30) was again not run; the next pass started at 04:25:46. That is the
third post-resume miss (00:05, 00:35, 04:20). Wake-to-run has still not fired: every night so
far has been on battery, where wake timers are disabled. The next post-resume miss will be
diagnosed from the history log once it records.

**Status 2026-12-11 01:15 UTC (fifth round).** `powercfg /lastwake`: no wake source; there
has been no night on AC since WakeToRun was set, so wake-to-run has not fired yet. The
standby at 00:29 UTC was a lid close ("Reason: Lid", then "Austerity Battery Drain Budget
Exceeded", i.e. on battery, where wake timers are disabled). **The 00:35 slot.** The laptop
left standby at 00:33:43 (lid opened). Triggers fire at :x0:30 and :x5:30 (StartBoundary has a
30 s offset), so the 00:35:30 trigger fell while the laptop was awake, yet no process started:
the collector writes "pass start" before anything else and there is no such line, and no row
in collector_runs. The same happened after the 00:06 resume: the 00:05 catch-up never ran and
the 00:10 pass started 2 min late (00:12:43). So after each resume one trigger was lost or
delayed. Likely cause: Task Scheduler's handling right after resume (the StartWhenAvailable
catch-up, with MultipleInstances = IgnoreNew, can swallow the next trigger), but it is not
proven: the Task Scheduler history log (Microsoft-Windows-TaskScheduler/Operational) is
disabled. Enabling it (admin: `wevtutil sl Microsoft-Windows-TaskScheduler/Operational /e:true`)
would show whether the trigger was launched, queued or ignored.

**Status 2026-12-11 01:00 UTC.** From the fix (22:50 UTC) to 01:00 UTC: 26 slots per currency.
Slots while the laptop was awake: 24, missed 1 (00:35: Task Scheduler never started it, two
minutes after a standby exit; no log line). Slots during Modern Standby: 2 (00:05, 00:30), both
missed. The 211/215 missed slots in the 24 h status are almost all from before the fix, during
standby (01:00 to 14:28 UTC on 2026-12-10). Wake-to-run has not fired: `powercfg /lastwake` lists
no wake source, and no night on AC has passed since WakeToRun was set.

**Status 2026-12-10 23:20 UTC.** Since the fix (22:47 UTC): 22:00 hour 12/12 BTC and 12/12 ETH,
23:00 hour every due slot collected, no stuck `running` rows. Wake-to-run has **not fired yet**:
the System log shows no standby or wake event since the change, so it is still unverified. Check
after the first night on AC power: `powercfg /lastwake` and the `HOUR` lines in
`logs/health_YYYYMMDD.log` for the hours the laptop was asleep.

## Moving the collector to an always-on Linux server (guide, not done)
The laptop cannot give complete quote coverage (see above). A small cloud VM can. Nothing in
the collector is Windows-specific except the health alert and the scheduler.

1. **Host.** Ubuntu 24.04 LTS, 2 vCPU, 4 GB RAM, 100 GB disk (option quotes add about 86,000
   rows a day; 1-second futures bars and trades add more; size the disk for a year and alert at
   80%). Region near Deribit's servers (London or Amsterdam) keeps latency low; any region works
   for 5-minute snapshots. Set the clock to UTC and keep NTP on (`timedatectl set-ntp true`):
   `recv_ts_ms` comes from this clock.
2. **Access and security.** SSH keys only, password login off, firewall allowing SSH only
   (`ufw allow OpenSSH; ufw enable`). PostgreSQL listens on localhost only; never open port 5432.
3. **Software.** PostgreSQL 18 from the PGDG apt repository (Ubuntu 24.04 ships 16), Python
   3.11+, git. Clone the repo to `/opt/crypto-pricing` with a read-only deploy key, create
   `.venv` and `pip install -r requirements.txt`. Create the database and `.env` with
   `python src/db/init_db.py` (interactive; writes `DATABASE_URL` to `.env`), then
   `python -m src.db.apply_schema`. Then `chmod 600 .env`, owned by the service user; never
   commit it.
4. **Schedule with systemd timers** (preferred over cron: a oneshot service never runs twice
   at once, `Persistent=true` catches up a missed start, logs go to journald). One service and
   timer per job, run as an unprivileged user:
   ```ini
   # /etc/systemd/system/deribit-collector.service
   [Service]
   Type=oneshot
   User=collector
   WorkingDirectory=/opt/crypto-pricing
   ExecStart=/opt/crypto-pricing/.venv/bin/python -m src.collect.collector
   TimeoutStartSec=240

   # /etc/systemd/system/deribit-collector.timer
   [Timer]
   OnCalendar=*:0/5:30
   AccuracySec=1s
   Persistent=true
   [Install]
   WantedBy=timers.target
   ```
   Same pattern for the health check (`OnCalendar=*:0/15`) and the daily backfill
   (`OnCalendar=*-*-* 11:00:00`, `TimeoutStartSec=12h`). Enable with
   `systemctl enable --now deribit-collector.timer`; inspect with `systemctl list-timers` and
   `journalctl -u deribit-collector`. Cron alternative:
   `*/5 * * * * sleep 30 && cd /opt/crypto-pricing && flock -n /tmp/collector.lock timeout 240 .venv/bin/python -m src.collect.collector`.
5. **Alerts.** `health.notify` is cross-platform (2026-12-11). It always writes an ERROR log
   line `ALERT NOTIFY ...`; on Windows it also shows a toast. On any platform it can also POST
   JSON `{"title", "message", "text"}` to `HEALTH_WEBHOOK_URL` (ntfy, Slack and most chat
   webhooks) and send one email through `HEALTH_SMTP_HOST`, `HEALTH_SMTP_PORT` (default 587,
   STARTTLS), `HEALTH_SMTP_USER`, `HEALTH_SMTP_PASSWORD`, `HEALTH_EMAIL_FROM`, `HEALTH_EMAIL_TO`,
   all read from `.env`. A failing channel is logged and never crashes the health check. On Linux,
   set at least the webhook or the email, otherwise the log line is the only alert.
6. **Where the data lives.** PostgreSQL on the VM disk (`/var/lib/postgresql/18/main`), logs in
   `/opt/crypto-pricing/logs`. Nightly `pg_dump -Fc deribit` to object storage (keep 14 days)
   so a lost VM costs at most a day.
7. **Getting the data back to the laptop.** Two options, both over SSH:
   - Read remotely: `ssh -N -L 5433:localhost:5432 collector@<vm>` and point a second
     connection string at `localhost:5433`. Simple, but analysis then needs the VM online.
   - Copy incrementally (recommended for research): a nightly script on the laptop exports rows
     newer than the last synced timestamp from each table
     (`COPY (SELECT ... WHERE exchange_ts_ms > :last) TO STDOUT`) through the tunnel and inserts
     them locally with `ON CONFLICT DO NOTHING` (every table has a natural primary key, so a
     rerun is harmless). `collector_runs` and `instruments` are copied whole (small).
8. **Cutover.** Run the VM for a few days alongside the laptop; compare per-slot quote counts
   for the same slots; then disable the laptop tasks (`Disable-ScheduledTask DeribitCollector`,
   `CollectorHealth`) and keep `DailyBackfill` until the VM backfill has run cleanly for a week.
   Rows already on the laptop stay there; the sync script merges the VM's rows into the same
   tables.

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
