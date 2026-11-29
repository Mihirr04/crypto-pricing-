"""Historical backfill from history.deribit.com.

Jobs, one UTC day at a time, per currency (BTC, ETH):
- backfill_option_trades: every option trade of the day into `trades`.
- backfill_futures_bars:  1-second bars of every DATED future alive that day into `futures_bars_1s`.
- backfill_perp_bars:     1-second bars of <currency>-PERPETUAL into `futures_bars_1s`, streamed.
                          Not in the default job list: run it explicitly with --jobs.

Usage, from the repo root (dates are UTC, inclusive):
    .venv\\Scripts\\python.exe -m src.collect.backfill --start 2026-11-25 --end 2026-11-26
    .venv\\Scripts\\python.exe -m src.collect.backfill            # options + dated futures, 365 days
    .venv\\Scripts\\python.exe -m src.collect.backfill --jobs backfill_perp_bars

Guarantees and assumptions:
- One transaction per (day, currency, job), logged as one collector_runs row with
  scheduled_ts_ms = day start. Ctrl+C or a crash loses at most the day in progress.
- Resumable: days whose row has status 'ok' are skipped; any other state is redone.
- Idempotent: trades insert with ON CONFLICT DO NOTHING; a day's bars are deleted and rebuilt
  inside the same transaction.
- Rate limit: at most 5 requests/s (min 0.2 s between requests). Deribit's published default for
  non-matching-engine requests is 20 requests/s sustained, burst 100
  (https://docs.deribit.com/articles/rate-limits.md). No separate limit is published for
  history.deribit.com, so the margin is deliberate.
- Days are processed newest first, so recent data is usable before the backfill finishes.
- Every job streams its trades page by page (memory is one page plus the day's bars), with a
  cap of MAX_PAGES_PER_DAY pages per stream. Hitting the cap marks the day 'partial'.
- A day aborted by a Postgres deadlock is rolled back and redone up to DEADLOCK_ATTEMPTS times.
- Circuit breaker: after MAX_CONSECUTIVE_FAILURES failed day-jobs in a row the run stops with
  exit code 3 (1 = aborted by an unexpected error, 130 = Ctrl+C).
"""
import argparse
import datetime as dt
import logging
import sys
import time
from array import array
from typing import Any, Callable, Iterable

import psycopg

from src.collect.collector import (
    TRADE_COLS, TRADE_PAGE_SIZE, JobResult, code_version, finish_run, insert_many,
    instrument_row, resolve_ids, setup_logging, trade_row, upsert_instruments,
)
from src.collect.deribit_client import BASE_URL, HISTORY_URL, DeribitClient, RequestStats, now_ms
from src.db.connection import connect

DAY_MS = 86_400_000
MIN_INTERVAL_S = 0.2  # 5 requests/s
CURRENCIES = ("BTC", "ETH")
JOB_OPTIONS = "backfill_option_trades"
JOB_FUTURES = "backfill_futures_bars"
JOB_PERP = "backfill_perp_bars"
# Page cap per request stream and day (per instrument for bars, per currency for options).
# 5000 pages = 5M trades. Measured maxima: BTC-PERPETUAL ~770 pages (2026-11-27), one BTC dated
# future >100 pages (2026-02-05, which truncated under the collector's 100-page cap).
MAX_PAGES_PER_DAY = 5000
DEADLOCK_ATTEMPTS = 3  # a day that deadlocks is rolled back and redone, then marked failed
MAX_CONSECUTIVE_FAILURES = 3  # circuit breaker: stop the run, the API is likely down
EXIT_CIRCUIT_BREAKER = 3
BAR_COLS = ("instrument_id", "bar_start_ms", "last_price", "last_trade_ts_ms", "volume_usd",
            "n_trades", "run_id")

log = logging.getLogger("collector")  # same logger as the collector, file prefix 'backfill'


# ---------------------------------------------------------------- pure helpers (unit tested)

def day_start_ms(d: dt.date) -> int:
    """00:00:00 UTC of date d, in ms since epoch."""
    return int(dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc).timestamp() * 1000)


def seq_gaps_of(seqs: Iterable[int]) -> int:
    """Number of sequence values missing between the smallest and largest of ONE instrument.

    Sorted unique seqs s_1 < ... < s_n: gaps = sum over i of (s_{i+1} - s_i - 1).
    Blind spot: trades missing before s_1 or after s_n cannot be detected.
    """
    s = sorted(set(seqs))
    return sum(b - a - 1 for a, b in zip(s, s[1:]))



class BarAccumulator:
    """1-second bars built incrementally from deduplicated trades of ONE instrument.

    Bar s covers s <= timestamp < s + 1000. The bar's last trade is the one with the largest
    (timestamp, trade_seq), so the result does not depend on input order or on how pages split
    a second. Block trades and combo legs are excluded (negotiated prices, not on-book).
    """

    def __init__(self) -> None:
        self._bars: dict[int, list] = {}  # s -> [(ts, seq) of last trade, last price, volume, count]

    def add(self, trades: Iterable[dict[str, Any]]) -> None:
        for t in trades:
            if t.get("block_trade_id") or t.get("combo_id"):
                continue
            key = (t["timestamp"], t["trade_seq"])
            s = t["timestamp"] - t["timestamp"] % 1000
            b = self._bars.get(s)
            if b is None:
                self._bars[s] = [key, t["price"], t["amount"], 1]
            else:
                if key > b[0]:
                    b[0], b[1] = key, t["price"]
                b[2] += t["amount"]
                b[3] += 1

    def rows(self) -> list[tuple[int, float, int, float, int]]:
        """Sorted (bar_start_ms, last_price, last_trade_ts_ms, volume_usd, n_trades)."""
        return [(s, b[1], b[0][0], b[2], b[3]) for s, b in sorted(self._bars.items())]


def bars_1s(trades: list[dict[str, Any]]) -> list[tuple[int, float, int, float, int]]:
    """1-second bars from a complete list of deduplicated trades of ONE instrument."""
    acc = BarAccumulator()
    acc.add(trades)
    return acc.rows()


def stream_trades(client: DeribitClient, stats: RequestStats, method: str, from_ms: int, to_ms: int,
                  max_pages: int, on_page: Callable[[list[dict[str, Any]]], None],
                  **params: Any) -> tuple[int, bool]:
    """Page through a time-paged trades endpoint oldest first, passing each page's NEW trades to
    on_page. Returns (unique trades seen, truncated). Memory use is one page.

    Pages restart at the last trade's timestamp (inclusive), so no same-millisecond trade is
    skipped. The only possible repeats are trades at exactly that restart millisecond, so only
    their trade_ids are remembered for dedupe.
    """
    start, boundary_ids, n = from_ms, set(), 0
    for _ in range(max_pages):
        result, _ = client.get(method, stats, start_timestamp=start, end_timestamp=to_ms,
                               count=TRADE_PAGE_SIZE, sorting="asc", **params)
        batch = result["trades"]
        new = [t for t in batch if t["trade_id"] not in boundary_ids]
        n += len(new)
        if new:
            on_page(new)
        if not result["has_more"] or not batch:
            return n, False
        last = batch[-1]["timestamp"]
        if last <= start:  # a full page inside one millisecond: cannot advance without skipping
            return n, True
        boundary_ids = {t["trade_id"] for t in batch if t["timestamp"] == last}
        start = last
    return n, True


# ---------------------------------------------------------------- instruments

def load_instruments(conn: psycopg.Connection, hist: DeribitClient, live: DeribitClient,
                     currency: str, from_ms: int, to_ms: int) -> int:
    """Upsert every option and future that was alive at some point in [from_ms, to_ms]:
    expired ones from history.deribit.com, active ones from the live API. Never deletes."""
    stats = RequestStats()
    seen = now_ms()
    rows = []
    for kind in ("option", "future"):
        records, _ = hist.get("get_instruments", stats, currency=currency, kind=kind, expired="true")
        active, _ = live.get("get_instruments", stats, currency=currency, kind=kind)
        for i in records + active:
            if i["creation_timestamp"] <= to_ms and i["expiration_timestamp"] >= from_ms:
                rows.append(instrument_row(i, seen))
    n = upsert_instruments(conn, rows)
    conn.commit()
    return n


# ---------------------------------------------------------------- jobs (one UTC day each)

def job_option_trades(conn: psycopg.Connection, client: DeribitClient, currency: str,
                      day_ms: int, run_id: int, stats: RequestStats) -> JobResult:
    """Every option trade of the day, streamed and inserted page by page (same transaction)."""
    end = day_ms + DAY_MS - 1  # endpoint bounds are inclusive
    ids: dict[str, int] = {}
    n_new = skipped = 0

    def on_page(trades: list[dict[str, Any]]) -> None:
        nonlocal n_new, skipped
        names = {t["instrument_name"] for t in trades}
        if not names <= ids.keys():
            ids.update(resolve_ids(conn, client, stats, sorted(names)))
        rows = [trade_row(t, ids[t["instrument_name"]], run_id) for t in trades if t["instrument_name"] in ids]
        skipped += len(trades) - len(rows)
        n_new += insert_many(conn, "trades", TRADE_COLS, rows)

    n_trades, truncated = stream_trades(client, stats, "get_last_trades_by_currency_and_time", day_ms, end,
                                        MAX_PAGES_PER_DAY, on_page, currency=currency, kind="option")
    return JobResult(n_rows=n_new, partial=truncated or skipped > 0, trades_from_ts_ms=day_ms,
                     trades_to_ts_ms=end, trades_truncated=truncated,
                     note=f"{n_trades} unique trades, {n_new} new, {skipped} skipped")


def job_futures_bars(conn: psycopg.Connection, client: DeribitClient, currency: str,
                     day_ms: int, run_id: int, stats: RequestStats) -> JobResult:
    end = day_ms + DAY_MS - 1
    instruments = conn.execute(
        "SELECT instrument_id, instrument_name FROM instruments "
        "WHERE kind = 'future' AND settlement_period <> 'perpetual' AND base_currency = %s "
        "AND creation_ts_ms <= %s AND expiration_ts_ms >= %s ORDER BY instrument_name",
        (currency, end, day_ms),
    ).fetchall()
    rows: list[tuple] = []
    n_trades = gaps = 0
    truncated = False
    for iid, name in instruments:
        acc, seqs = BarAccumulator(), array("q")

        def on_page(trades: list[dict[str, Any]]) -> None:  # called within this iteration only
            acc.add(trades)
            seqs.extend(t["trade_seq"] for t in trades)

        n, trunc = stream_trades(client, stats, "get_last_trades_by_instrument_and_time",
                                 day_ms, end, MAX_PAGES_PER_DAY, on_page, instrument_name=name)
        truncated = truncated or trunc
        n_trades += n
        gaps += seq_gaps_of(seqs)
        rows += [(iid, *bar, run_id) for bar in acc.rows()]
    # Rebuild the whole day: delete then insert, in this job's transaction.
    conn.execute(
        "DELETE FROM futures_bars_1s WHERE instrument_id = ANY(%s) AND bar_start_ms BETWEEN %s AND %s",
        ([iid for iid, _ in instruments], day_ms, end),
    )
    n = insert_many(conn, "futures_bars_1s", BAR_COLS, rows)
    return JobResult(n_rows=n, partial=truncated, trades_from_ts_ms=day_ms, trades_to_ts_ms=end,
                     trades_truncated=truncated,
                     note=f"{len(instruments)} dated futures, {n_trades} trades, seq_gaps={gaps}")


def job_perp_bars(conn: psycopg.Connection, client: DeribitClient, currency: str,
                  day_ms: int, run_id: int, stats: RequestStats) -> JobResult:
    """1-second bars of <currency>-PERPETUAL for one day, streamed page by page.

    A BTC perpetual day is ~770k trades (~770 requests), too many to hold in memory as dicts,
    so pages are aggregated as they arrive. trade_seq values are kept in a compact int array
    (8 bytes each) for the gap check.
    """
    end = day_ms + DAY_MS - 1
    name = f"{currency}-PERPETUAL"
    row = conn.execute("SELECT instrument_id FROM instruments WHERE instrument_name = %s", (name,)).fetchone()
    if row is None:
        raise RuntimeError(f"{name} not in instruments")
    iid = row[0]
    acc, seqs = BarAccumulator(), array("q")

    def on_page(trades: list[dict[str, Any]]) -> None:
        acc.add(trades)
        seqs.extend(t["trade_seq"] for t in trades)

    n_trades, truncated = stream_trades(client, stats, "get_last_trades_by_instrument_and_time",
                                        day_ms, end, MAX_PAGES_PER_DAY, on_page, instrument_name=name)
    gaps = seq_gaps_of(seqs)
    rows = [(iid, *bar, run_id) for bar in acc.rows()]
    conn.execute(
        "DELETE FROM futures_bars_1s WHERE instrument_id = %s AND bar_start_ms BETWEEN %s AND %s",
        (iid, day_ms, end),
    )
    n = insert_many(conn, "futures_bars_1s", BAR_COLS, rows)
    return JobResult(n_rows=n, partial=truncated, trades_from_ts_ms=day_ms, trades_to_ts_ms=end,
                     trades_truncated=truncated,
                     note=f"{name}, {n_trades} trades, seq_gaps={gaps}")


JOBS = {JOB_OPTIONS: job_option_trades, JOB_FUTURES: job_futures_bars, JOB_PERP: job_perp_bars}
DEFAULT_JOBS = [JOB_OPTIONS, JOB_FUTURES]  # perpetual bars only when asked for with --jobs


# ---------------------------------------------------------------- run bookkeeping

def retry_on_deadlock(conn: psycopg.Connection, fn: Callable[[], Any], what: str,
                      attempts: int = DEADLOCK_ATTEMPTS) -> Any:
    """Run fn() and commit. On DeadlockDetected, roll back and rerun, up to `attempts` times.

    Postgres aborts one transaction of a deadlock; the other proceeds, so a rerun succeeds once
    that one commits. Safe because every job is idempotent within its own transaction.
    """
    for attempt in range(1, attempts + 1):
        try:
            result = fn()
            conn.commit()
            return result
        except psycopg.errors.DeadlockDetected:
            conn.rollback()
            if attempt == attempts:
                raise
            log.warning("%s: deadlock detected, retrying (attempt %d of %d)", what, attempt + 1, attempts)
            time.sleep(attempt)

def claim_day(conn: psycopg.Connection, job: str, currency: str, day_ms: int,
              version: str | None) -> int | None:
    """Return a run_id to (re)process this day, or None if it already finished 'ok'.

    A previous non-ok row is reused (reset to 'running'), so the UNIQUE (job, currency,
    scheduled_ts_ms) key holds and rows that attempt committed keep a valid run_id.
    """
    row = conn.execute(
        "SELECT run_id, status FROM collector_runs WHERE job = %s AND currency = %s AND scheduled_ts_ms = %s",
        (job, currency, day_ms),
    ).fetchone()
    if row is not None and row[1] == "ok":
        return None
    if row is not None:
        conn.execute(
            "UPDATE collector_runs SET started_ts_ms = %s, finished_ts_ms = NULL, status = 'running', "
            "n_requests = 0, n_errors = 0, n_rows = 0, error = NULL, code_version = %s WHERE run_id = %s",
            (now_ms(), version, row[0]),
        )
        run_id = row[0]
    else:
        run_id = conn.execute(
            "INSERT INTO collector_runs (job, currency, scheduled_ts_ms, started_ts_ms, status, code_version) "
            "VALUES (%s, %s, %s, %s, 'running', %s) RETURNING run_id",
            (job, currency, day_ms, now_ms(), version),
        ).fetchone()[0]
    conn.commit()
    return run_id


class CircuitBreaker:
    """Trips after `limit` consecutive failed day-jobs.

    ok and partial reset the count; skipped days (already ok) leave it unchanged, so a resumed
    run that skips many days still trips on a failure streak around them.
    """

    def __init__(self, limit: int = MAX_CONSECUTIVE_FAILURES) -> None:
        self.limit, self.streak = limit, 0

    def record(self, status: str) -> bool:
        """Record one day-job status; return True if the breaker has tripped."""
        if status == "failed":
            self.streak += 1
        elif status in ("ok", "partial"):
            self.streak = 0
        return self.streak >= self.limit


def run_day(conn: psycopg.Connection, client: DeribitClient, job: str, currency: str,
            day: dt.date, version: str | None) -> tuple[str, str | None]:
    """Process one day-job. Returns (status, error): status is 'skipped', 'ok', 'partial' or 'failed'."""
    day_ms = day_start_ms(day)
    run_id = claim_day(conn, job, currency, day_ms, version)
    if run_id is None:
        log.info("%s %s %-22s skipped: already ok", day, currency, job)
        return "skipped", None
    stats = RequestStats()
    try:
        res = retry_on_deadlock(conn, lambda: JOBS[job](conn, client, currency, day_ms, run_id, stats),
                                f"{day} {currency} {job}")
        status, error = ("partial" if res.partial else "ok"), None
    except KeyboardInterrupt:
        conn.rollback()  # row stays 'running'; the next start redoes this day
        raise
    except Exception as exc:  # record and move on to the next day
        conn.rollback()
        res, status, error = JobResult(n_rows=0), "failed", f"{type(exc).__name__}: {exc}"
    finish_run(conn, run_id, status, stats, res, error)
    log.log(logging.ERROR if status == "failed" else logging.INFO,
            "%s %s %-22s %-7s rows=%-7d requests=%d errors=%d %s%s", day, currency, job, status,
            res.n_rows, stats.n_requests, stats.n_errors, res.note, f" {error}" if error else "")
    return status, error


def parse_args(argv: list[str]) -> argparse.Namespace:
    yesterday = dt.datetime.now(dt.timezone.utc).date() - dt.timedelta(days=1)
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--start", type=dt.date.fromisoformat, default=yesterday - dt.timedelta(days=364))
    p.add_argument("--end", type=dt.date.fromisoformat, default=yesterday)
    p.add_argument("--currencies", nargs="+", default=list(CURRENCIES), choices=CURRENCIES)
    p.add_argument("--jobs", nargs="+", default=DEFAULT_JOBS, choices=list(JOBS))
    args = p.parse_args(argv)
    if args.end < args.start:
        p.error("--end is before --start")
    if args.end >= dt.datetime.now(dt.timezone.utc).date():
        p.error("--end must be a completed UTC day (yesterday or earlier)")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    setup_logging("backfill")
    hist = DeribitClient(base_url=HISTORY_URL, timeout_s=60.0, max_retries=5, min_interval_s=MIN_INTERVAL_S,
                         retry_seen_400=True)
    live = DeribitClient(base_url=BASE_URL, min_interval_s=MIN_INTERVAL_S)
    version = code_version()
    days = [args.end - dt.timedelta(days=k) for k in range((args.end - args.start).days + 1)]
    log.info("backfill %s to %s (%d days), currencies=%s, jobs=%s, max_pages=%d",
             args.start, args.end, len(days), args.currencies, args.jobs, MAX_PAGES_PER_DAY)
    try:
        with connect() as conn:
            for cur in args.currencies:
                n = retry_on_deadlock(conn, lambda: load_instruments(
                    conn, hist, live, cur, day_start_ms(args.start), day_start_ms(args.end) + DAY_MS - 1),
                    f"{cur} instruments")
                log.info("%s instruments upserted: %d", cur, n)
            breaker = CircuitBreaker()
            for day in days:
                for cur in args.currencies:
                    for job in args.jobs:
                        status, error = run_day(conn, hist, job, cur, day, version)
                        if breaker.record(status):
                            log.error("circuit breaker: %d consecutive failed day-jobs, stopping. "
                                      "Last: %s %s %s: %s. Rerun the same command once the API "
                                      "recovers; failed days are redone.",
                                      breaker.streak, day, cur, job, error)
                            return EXIT_CIRCUIT_BREAKER
    except KeyboardInterrupt:
        log.warning("interrupted; rerun the same command to resume")
        return 130
    except Exception:
        log.exception("backfill aborted")
        return 1
    log.info("backfill done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
