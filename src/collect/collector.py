"""Deribit snapshot collector: one pass of every job for BTC and ETH.

Run once from the repo root:
    .venv\\Scripts\\python.exe -m src.collect.collector

Assumptions (stated explicitly, see docs/data_collection.md):
- Cadence: 5-minute grid. scheduled_ts_ms = floor(now / 300_000) * 300_000.
- Quotes come from public/get_book_summary_by_currency only. That endpoint has no top-of-book
  sizes and no bid/ask IV, so those columns are NULL with source = 'book_summary'.
- Trades window is [prev_to - 60 s, now], start rounded down to a whole second. The overlap
  catches trades published late. Option trades are stored raw (the trade_id primary key drops
  duplicates); futures and perpetual trades are stored only as 1-second bars, rebuilt and
  overwritten for every second in the window (raw futures trades are recoverable from history).
- A truncated trades window records how far it got (trades_to_ts_ms), so the next pass resumes there.
- The live trades endpoint serves only about the last 24 hours. A window starting more than
  LIVE_TRADES_RETENTION_MS ago (after an outage) is marked partial with RETENTION_REASON in
  collector_runs.error; the daily history backfill fills it.
- Job order per pass: instruments, quotes and index for every currency first, then trades.
  Quote snapshots cannot be recovered later; trades can (history API, daily backfill). So a slow
  trades catch-up after the machine was asleep can no longer cost a quote snapshot.
- Time budget: trades paging stops after the page that crosses pass start + PASS_BUDGET_MS (at
  least one page per kind, so the window always advances), and the window resumes next pass.
  The scheduled task kills a pass at 4 minutes; before this budget, catch-up passes after a long
  sleep paged for up to 4 minutes, were killed, and lost the remaining jobs (found 2026-12-10).
- Instruments are never deleted. Anything absent from the active list is set is_active = FALSE.
- Values are stored in Deribit's units (coin for option prices, USD for futures, IV in percent).
"""
import functools
import json
import logging
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import psycopg
import requests

from src.collect.bars import BarAccumulator, dedupe_by_id, upsert_bars
from src.collect.deribit_client import DeribitClient, RequestStats, now_ms
from src.db.connection import REPO_ROOT, connect

CURRENCIES = ("BTC", "ETH")
INDEX_NAMES = {"BTC": "btc_usd", "ETH": "eth_usd"}
SLOT_MS = 5 * 60 * 1000
TRADE_OVERLAP_MS = 60_000
FIRST_TRADE_LOOKBACK_MS = SLOT_MS  # first ever trades run covers the last 5 minutes
TRADE_PAGE_SIZE = 1000             # Deribit maximum
MAX_TRADE_PAGES = 100              # per kind per run; beyond this the window is marked truncated
# Task Scheduler limit is 4 min (PT4M). Paging stops after the page that crosses 150 s from pass
# start; the rest (one page in flight, DB writes, the other currency's first page) fits in 90 s.
PASS_BUDGET_MS = 150_000
# Live trades retention. Observed 2026-12-08: after an 8-day outage, a window starting 2026-11-30
# returned trades only from about 24 h before the request. 23 h leaves a margin. A longer window
# cannot be complete from the live API, so the run is marked partial for the backfill to fill.
LIVE_TRADES_RETENTION_MS = 23 * 3600 * 1000
RETENTION_REASON = "window exceeds live API retention, needs backfill"
LOG_DIR = REPO_ROOT / "logs"

log = logging.getLogger("collector")


@dataclass
class JobResult:
    n_rows: int
    partial: bool = False
    trades_from_ts_ms: int | None = None
    trades_to_ts_ms: int | None = None
    trades_truncated: bool | None = None
    note: str = ""
    reason: str | None = None  # why a run is partial; stored in collector_runs.error


def slot_start(ts_ms: int) -> int:
    """Start of the 5-minute grid slot containing ts_ms (ms, UTC)."""
    return ts_ms - ts_ms % SLOT_MS


UNKNOWN_VERSION = "unknown"
_SHA_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")  # SHA-1 or SHA-256 object names


def code_version(repo_root: Path = REPO_ROOT) -> str:
    """Short commit hash of HEAD (7 hex chars), or 'unknown' if it cannot be read.

    Reads git's files directly instead of running git: no child process that a task time limit or
    sleep can cut off, and nothing is written, so no .git/index.lock can be left behind (the old
    `git status` call refreshed the index under that lock). Resolution, as git stores it:
    .git/HEAD holds 'ref: <ref>' or a detached hash; a ref is read from the loose file .git/<ref>,
    else from .git/packed-refs. A linked worktree's .git is a file 'gitdir: <path>', whose refs
    live in the common dir named by <path>/commondir.
    Limitation: uncommitted changes are not detected (that needs the index comparison git status
    does), so the value identifies the commit only.
    """
    try:
        git_dir = repo_root / ".git"
        if git_dir.is_file():
            git_dir = (repo_root / git_dir.read_text().split(":", 1)[1].strip()).resolve()
        common = git_dir
        if (git_dir / "commondir").is_file():
            common = (git_dir / (git_dir / "commondir").read_text().strip()).resolve()
        head = (git_dir / "HEAD").read_text().strip()
        if head.startswith("ref:"):
            ref = head[4:].strip()
            loose = common / ref
            if loose.is_file():
                sha = loose.read_text().strip()
            else:
                sha = next(parts[0] for line in (common / "packed-refs").read_text().splitlines()
                           if line and line[0] not in "#^" and len(parts := line.split()) == 2
                           and parts[1] == ref)
        else:
            sha = head
        return sha[:7] if _SHA_RE.fullmatch(sha) else UNKNOWN_VERSION
    except (OSError, ValueError, IndexError, StopIteration):
        return UNKNOWN_VERSION


def insert_many(conn: psycopg.Connection, table: str, cols: tuple[str, ...], rows: list[tuple]) -> int:
    """INSERT ... ON CONFLICT DO NOTHING. Returns rows actually inserted.

    table and cols are module constants, never user input, so f-string SQL is safe here.
    Rows are written in order of their first two columns (the leading primary-key columns of
    every table that uses this), so concurrent writers (live collector and backfill) take
    row locks in the same order and cannot deadlock each other.
    """
    if not rows:
        return 0
    rows = sorted(rows, key=lambda r: r[:2])
    sql = (
        f"INSERT INTO {table} ({', '.join(cols)}) "
        f"VALUES ({', '.join(['%s'] * len(cols))}) ON CONFLICT DO NOTHING"
    )
    with conn.cursor() as cur:
        cur.executemany(sql, rows)
        return cur.rowcount


# ---------------------------------------------------------------- instruments

INSTRUMENT_COLS = (
    "instrument_id", "instrument_name", "kind", "base_currency", "settlement_currency",
    "instrument_type", "option_type", "strike", "expiration_ts_ms", "settlement_period",
    "creation_ts_ms", "tick_size", "tick_size_steps", "contract_size", "min_trade_amount",
    "maker_commission", "taker_commission", "price_index", "is_active",
    "first_seen_ts_ms", "last_seen_ts_ms",
)


def instrument_type_of(i: dict[str, Any]) -> str:
    """'reversed' (inverse) or 'linear'.

    Live records carry instrument_type. history.deribit.com records do not: futures carry the
    older future_type (same meaning), options carry neither. Assumption for that case: a contract
    settled in its own base coin is inverse ('reversed'); otherwise (e.g. USDC-settled) 'linear'.
    """
    explicit = i.get("instrument_type") or i.get("future_type")
    if explicit:
        return explicit
    return "reversed" if i["settlement_currency"] == i["base_currency"] else "linear"


def instrument_row(i: dict[str, Any], seen_ms: int) -> tuple:
    """Map a get_instruments / get_instrument record to an instruments row (order = INSTRUMENT_COLS)."""
    steps = i.get("tick_size_steps")
    return (
        i["instrument_id"], i["instrument_name"], i["kind"], i["base_currency"],
        i["settlement_currency"], instrument_type_of(i), i.get("option_type"), i.get("strike"),
        i["expiration_timestamp"], i["settlement_period"], i["creation_timestamp"], i["tick_size"],
        json.dumps(steps) if steps is not None else None, i["contract_size"], i["min_trade_amount"],
        i.get("maker_commission"), i.get("taker_commission"), i["price_index"], i["is_active"],
        seen_ms, seen_ms,
    )


def upsert_instruments(conn: psycopg.Connection, rows: list[tuple]) -> int:
    """Insert new instruments; refresh specs, is_active and last_seen on existing ones.

    first_seen_ts_ms is never overwritten. Rows are never deleted.
    Written in instrument_id order so concurrent upserts lock rows in the same order (no deadlock).

    instrument_name is not in the SET list. It is UNIQUE, and an ON CONFLICT DO UPDATE whose SET
    names a unique column takes FOR UPDATE on the row, which blocks the FOR KEY SHARE lock every
    FK check on trades/quotes takes. That caused a deadlock with the backfill (2026-11-28).
    Without key columns in SET the lock is FOR NO KEY UPDATE, compatible with KEY SHARE.
    Assumption: Deribit never renames an instrument_id (names encode expiry and strike).
    """
    rows = sorted(rows, key=lambda r: r[0])
    update_cols = [c for c in INSTRUMENT_COLS
                   if c not in ("instrument_id", "instrument_name", "first_seen_ts_ms")]
    sql = (
        f"INSERT INTO instruments ({', '.join(INSTRUMENT_COLS)}) "
        f"VALUES ({', '.join(['%s'] * len(INSTRUMENT_COLS))}) "
        f"ON CONFLICT (instrument_id) DO UPDATE SET "
        + ", ".join(f"{c} = EXCLUDED.{c}" for c in update_cols)
    )
    with conn.cursor() as cur:
        cur.executemany(sql, rows)
        return cur.rowcount


def job_instruments(conn: psycopg.Connection, client: DeribitClient, currency: str,
                    run_id: int, stats: RequestStats) -> JobResult:
    seen = now_ms()
    rows: list[tuple] = []
    for kind in ("option", "future"):
        result, _ = client.get("get_instruments", stats, currency=currency, kind=kind)
        rows += [instrument_row(i, seen) for i in result]
    if not rows:
        # Guard: an empty response must not mark every instrument inactive.
        raise RuntimeError("empty instrument list; refusing to deactivate instruments")
    n = upsert_instruments(conn, rows)
    deactivated = conn.execute(
        "UPDATE instruments SET is_active = FALSE "
        "WHERE base_currency = %s AND is_active AND NOT (instrument_id = ANY(%s))",
        (currency, [r[0] for r in rows]),
    ).rowcount
    return JobResult(n_rows=n, note=f"{deactivated} marked inactive")


def resolve_ids(conn: psycopg.Connection, client: DeribitClient, stats: RequestStats,
                names: list[str]) -> dict[str, int]:
    """Map instrument_name -> instrument_id. Unknown names (e.g. just expired) are fetched
    one by one with public/get_instrument and upserted. Names that still fail are left out."""
    ids: dict[str, int] = dict(conn.execute("SELECT instrument_name, instrument_id FROM instruments").fetchall())
    new_rows = []
    for name in sorted(set(names) - ids.keys()):
        try:
            i, _ = client.get("get_instrument", stats, instrument_name=name)
        except (requests.RequestException, RuntimeError):
            continue
        if i.get("kind") in ("option", "future"):
            new_rows.append(instrument_row(i, now_ms()))
    if new_rows:
        upsert_instruments(conn, new_rows)
        ids.update({r[1]: r[0] for r in new_rows})
    return ids


# ---------------------------------------------------------------- quotes

OPTION_QUOTE_COLS = (
    "run_id", "instrument_id", "exchange_ts_ms", "recv_ts_ms", "bid_price", "ask_price",
    "bid_amount", "ask_amount", "mark_price", "mark_iv_pct", "bid_iv_pct", "ask_iv_pct",
    "underlying_price", "underlying_index", "index_price", "interest_rate", "open_interest",
    "volume_24h", "volume_24h_usd", "last_price", "source",
)
FUTURE_QUOTE_COLS = (
    "run_id", "instrument_id", "exchange_ts_ms", "recv_ts_ms", "bid_price", "ask_price",
    "bid_amount", "ask_amount", "mark_price", "index_price", "open_interest", "volume_24h",
    "volume_24h_usd", "funding_8h", "current_funding", "last_price", "source",
)


def option_quote_row(r: dict[str, Any], instrument_id: int, run_id: int, recv_ms: int) -> tuple:
    """Book summary option record -> option_quotes row. Sizes and bid/ask IV are not in book summary: NULL."""
    return (
        run_id, instrument_id, r["creation_timestamp"], recv_ms, r.get("bid_price"), r.get("ask_price"),
        None, None, r.get("mark_price"), r.get("mark_iv"), None, None,
        r.get("underlying_price"), r.get("underlying_index"), r.get("estimated_delivery_price"),
        r.get("interest_rate"), r.get("open_interest"), r.get("volume"), r.get("volume_usd"),
        r.get("last"), "book_summary",
    )


def future_quote_row(r: dict[str, Any], instrument_id: int, run_id: int, recv_ms: int) -> tuple:
    """Book summary future record -> future_quotes row. Funding fields exist only for perpetuals."""
    return (
        run_id, instrument_id, r["creation_timestamp"], recv_ms, r.get("bid_price"), r.get("ask_price"),
        None, None, r.get("mark_price"), r.get("estimated_delivery_price"), r.get("open_interest"),
        r.get("volume"), r.get("volume_usd"), r.get("funding_8h"), r.get("current_funding"),
        r.get("last"), "book_summary",
    )


def job_quotes(conn: psycopg.Connection, client: DeribitClient, currency: str,
               run_id: int, stats: RequestStats) -> JobResult:
    opts, recv_o = client.get("get_book_summary_by_currency", stats, currency=currency, kind="option")
    futs, recv_f = client.get("get_book_summary_by_currency", stats, currency=currency, kind="future")
    ids = resolve_ids(conn, client, stats, [r["instrument_name"] for r in opts + futs])
    opt_rows = [option_quote_row(r, ids[r["instrument_name"]], run_id, recv_o)
                for r in opts if r["instrument_name"] in ids]
    fut_rows = [future_quote_row(r, ids[r["instrument_name"]], run_id, recv_f)
                for r in futs if r["instrument_name"] in ids]
    skipped = len(opts) + len(futs) - len(opt_rows) - len(fut_rows)
    n = insert_many(conn, "option_quotes", OPTION_QUOTE_COLS, opt_rows)
    n += insert_many(conn, "future_quotes", FUTURE_QUOTE_COLS, fut_rows)
    return JobResult(n_rows=n, partial=skipped > 0,
                     note=f"{len(opt_rows)} options, {len(fut_rows)} futures, {skipped} skipped")


# ---------------------------------------------------------------- trades

TRADE_COLS = (
    "trade_id", "trade_seq", "instrument_id", "exchange_ts_ms", "price", "amount", "direction",
    "mark_price", "index_price", "iv_pct", "tick_direction", "liquidation", "block_trade_id",
    "combo_id", "run_id",
)


def trade_row(t: dict[str, Any], instrument_id: int, run_id: int) -> tuple:
    """Trade record -> trades row. liquidation, block_trade_id, combo_id appear only when set."""
    return (
        t["trade_id"], t["trade_seq"], instrument_id, t["timestamp"], t["price"], t["amount"],
        t["direction"], t.get("mark_price"), t.get("index_price"), t.get("iv"),
        t.get("tick_direction"), t.get("liquidation"), t.get("block_trade_id"), t.get("combo_id"),
        run_id,
    )


def fetch_trades(client: DeribitClient, stats: RequestStats, currency: str, kind: str,
                 from_ms: int, to_ms: int, deadline_ms: int | None = None) -> tuple[list[dict[str, Any]], bool]:
    """All trades of one currency and kind with from_ms <= timestamp <= to_ms. See fetch_paged."""
    return fetch_paged(client, stats, "get_last_trades_by_currency_and_time", from_ms, to_ms,
                       deadline_ms=deadline_ms, currency=currency, kind=kind)


def fetch_paged(client: DeribitClient, stats: RequestStats, method: str, from_ms: int, to_ms: int,
                deadline_ms: int | None = None, **params: Any) -> tuple[list[dict[str, Any]], bool]:
    """All trades from a time-paged trades endpoint, oldest first. Returns (trades, truncated).

    Each page restarts at the last trade's timestamp (inclusive), so trades sharing that
    millisecond are refetched rather than skipped. The result can therefore contain repeated
    trade_ids: the trades primary key drops them, other consumers must dedupe.
    deadline_ms: stop with truncated=True after the first page that ends at or past this clock
    time (ms) while more pages remain. At least one page is always fetched.
    """
    out: list[dict[str, Any]] = []
    start = from_ms
    for page_no in range(MAX_TRADE_PAGES):
        if page_no > 0 and deadline_ms is not None and now_ms() >= deadline_ms:
            return out, True
        result, _ = client.get(
            method, stats, start_timestamp=start, end_timestamp=to_ms,
            count=TRADE_PAGE_SIZE, sorting="asc", **params,
        )
        batch = result["trades"]
        out += batch
        if not result["has_more"] or not batch:
            return out, False
        last = batch[-1]["timestamp"]
        if last <= start:  # a full page inside one millisecond: cannot advance without skipping
            return out, True
        start = last
    return out, True


def covered_to(trades: list[dict[str, Any]], truncated: bool, from_ms: int, to_ms: int) -> int:
    """Last ms up to which a fetched window is known complete.

    Not truncated: to_ms. Truncated: one ms before the last fetched trade's timestamp (trades at
    that ms may be cut off mid-page), so the next pass resumes from there instead of leaving a
    hole. If that would not advance past from_ms (a full page inside one millisecond), give up on
    the rest of the window and return to_ms, as the window is then unrecoverable live anyway.
    """
    if not truncated:
        return to_ms
    last = max((t["timestamp"] for t in trades), default=from_ms)
    return last - 1 if last - 1 > from_ms else to_ms


def future_bar_rows(trades: list[dict[str, Any]], ids: dict[str, int], run_id: int) -> list[tuple]:
    """1-second bars per futures instrument from one window's trades (deduplicated here)."""
    accs: dict[int, BarAccumulator] = {}
    for t in dedupe_by_id(trades):
        iid = ids.get(t["instrument_name"])
        if iid is not None:
            accs.setdefault(iid, BarAccumulator()).add([t])
    return [(iid, *bar, run_id) for iid, acc in accs.items() for bar in acc.rows()]


def job_trades(conn: psycopg.Connection, client: DeribitClient, currency: str,
               run_id: int, stats: RequestStats, deadline_ms: int | None = None) -> JobResult:
    """Option trades stored raw in `trades`; futures trades (dated and perpetual) stored only as
    1-second bars in `futures_bars_1s` (raw futures trades are recoverable from the history API).

    Window [w0, w1]: w1 = now, w0 = (previous covered end - 60 s) rounded down to a whole second.
    Every bar with bar_start >= w0 is rebuilt from all of its trades in the window and overwrites
    the stored bar. The bar containing w1 may be incomplete; the next pass starts at least 60 s
    earlier, so it is rebuilt in full then.
    If w1 - w0 > LIVE_TRADES_RETENTION_MS, the live API cannot serve the start of the window: the
    run is partial with RETENTION_REASON, and still advances trades_to_ts_ms as usual (otherwise
    every later pass would restart from the same unreachable point).
    """
    prev_to = conn.execute(
        "SELECT max(trades_to_ts_ms) FROM collector_runs "
        "WHERE job = 'trades' AND currency = %s AND status IN ('ok', 'partial')",
        (currency,),
    ).fetchone()[0]
    to_ms = now_ms()
    start = prev_to - TRADE_OVERLAP_MS if prev_to is not None else to_ms - FIRST_TRADE_LOOKBACK_MS
    from_ms = start - start % 1000  # whole seconds, so the first bar is complete
    beyond_retention = to_ms - from_ms > LIVE_TRADES_RETENTION_MS
    opts, trunc_o = fetch_trades(client, stats, currency, "option", from_ms, to_ms, deadline_ms)
    futs, trunc_f = fetch_trades(client, stats, currency, "future", from_ms, to_ms, deadline_ms)
    truncated = trunc_o or trunc_f
    covered = min(covered_to(opts, trunc_o, from_ms, to_ms), covered_to(futs, trunc_f, from_ms, to_ms))
    ids = resolve_ids(conn, client, stats, [t["instrument_name"] for t in opts + futs])
    opt_rows = [trade_row(t, ids[t["instrument_name"]], run_id) for t in opts if t["instrument_name"] in ids]
    bar_rows = future_bar_rows(futs, ids, run_id)
    skipped = len(opts) - len(opt_rows) + sum(t["instrument_name"] not in ids for t in futs)
    n_opt = insert_many(conn, "trades", TRADE_COLS, opt_rows)
    n_bars = upsert_bars(conn, bar_rows)
    reason = (f"{RETENTION_REASON}: window starts {(to_ms - from_ms) / 3_600_000:.1f} h before the run"
              if beyond_retention else None)
    return JobResult(n_rows=n_opt + n_bars, partial=truncated or skipped > 0 or beyond_retention,
                     trades_from_ts_ms=from_ms, trades_to_ts_ms=covered, trades_truncated=truncated,
                     note=f"{len(opts)} option trades ({n_opt} new), {len(futs)} futures trades -> "
                          f"{n_bars} bars, {skipped} skipped, truncated={truncated}", reason=reason)


# ---------------------------------------------------------------- index

def job_index(conn: psycopg.Connection, client: DeribitClient, currency: str,
              run_id: int, stats: RequestStats) -> JobResult:
    name = INDEX_NAMES[currency]
    result, recv = client.get("get_index_price", stats, index_name=name)
    # Endpoint returns no timestamp: recv_ts_ms is the observation time.
    n = insert_many(conn, "index_prices",
                    ("index_name", "recv_ts_ms", "index_price", "estimated_delivery_price", "run_id"),
                    [(name, recv, result["index_price"], result.get("estimated_delivery_price"), run_id)])
    return JobResult(n_rows=n)


# ---------------------------------------------------------------- run bookkeeping

JobFn = Callable[[psycopg.Connection, DeribitClient, str, int, RequestStats], JobResult]
SNAPSHOT_JOBS: tuple[tuple[str, JobFn], ...] = (
    ("instruments", job_instruments),  # first, so quotes and trades find their instrument ids
    ("quotes", job_quotes),
    ("index", job_index),
)


def pass_plan(pass_start_ms: int) -> list[tuple[str, str, JobFn]]:
    """(currency, job, fn) in run order: every snapshot job for every currency, then trades.
    Trades get the pass deadline pass_start_ms + PASS_BUDGET_MS."""
    deadline = pass_start_ms + PASS_BUDGET_MS
    trades = functools.partial(job_trades, deadline_ms=deadline)
    return ([(c, job, fn) for c in CURRENCIES for job, fn in SNAPSHOT_JOBS]
            + [(c, "trades", trades) for c in CURRENCIES])


def finish_run(conn: psycopg.Connection, run_id: int, status: str, stats: RequestStats,
               res: JobResult, error: str | None) -> None:
    """Record a job's outcome on its collector_runs row and commit."""
    conn.execute(
        "UPDATE collector_runs SET finished_ts_ms = %s, status = %s, n_requests = %s, n_errors = %s, "
        "n_rows = %s, trades_from_ts_ms = %s, trades_to_ts_ms = %s, trades_truncated = %s, error = %s "
        "WHERE run_id = %s",
        (now_ms(), status, stats.n_requests, stats.n_errors, res.n_rows, res.trades_from_ts_ms,
         res.trades_to_ts_ms, res.trades_truncated, error, run_id),
    )
    conn.commit()


def run_job(conn: psycopg.Connection, client: DeribitClient, job: str, fn: JobFn,
            currency: str, slot_ms: int, version: str | None) -> None:
    """Log a 'running' row, run the job in one transaction, then record the outcome.

    The 'running' row is committed first, so a crash leaves status = 'running' with
    finished_ts_ms NULL, which gap detection treats as a failed slot.
    """
    row = conn.execute(
        "INSERT INTO collector_runs (job, currency, scheduled_ts_ms, started_ts_ms, status, code_version) "
        "VALUES (%s, %s, %s, %s, 'running', %s) "
        "ON CONFLICT (job, currency, scheduled_ts_ms) DO NOTHING RETURNING run_id",
        (job, currency, slot_ms, now_ms(), version),
    ).fetchone()
    conn.commit()
    if row is None:
        log.info("%s %-11s skipped: slot already collected", currency, job)
        return
    run_id = row[0]
    stats = RequestStats()
    try:
        res = fn(conn, client, currency, run_id, stats)
        conn.commit()
        status, error = ("partial" if res.partial else "ok"), res.reason
    except Exception as exc:  # any failure: drop this job's data, record why, carry on with other jobs
        conn.rollback()
        res, status, error = JobResult(n_rows=0), "failed", f"{type(exc).__name__}: {exc}"
    finish_run(conn, run_id, status, stats, res, error)
    log.log(logging.ERROR if status == "failed" else logging.INFO,
            "%s %-11s %-7s rows=%-6d requests=%d errors=%d %s%s", currency, job, status, res.n_rows,
            stats.n_requests, stats.n_errors, res.note, f" {error}" if error else "")


def setup_logging(prefix: str = "collector") -> None:
    """Append to logs/<prefix>_YYYYMMDD.log (UTC date). Also echo to the console when one exists
    (pythonw.exe under Task Scheduler has no console, so sys.stdout is None there)."""
    LOG_DIR.mkdir(exist_ok=True)
    logging.Formatter.converter = time.gmtime  # log timestamps in UTC, matching the data
    fmt = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    handlers: list[logging.Handler] = [
        logging.FileHandler(LOG_DIR / f"{prefix}_{time.strftime('%Y%m%d', time.gmtime())}.log",
                            encoding="utf-8")
    ]
    if sys.stdout is not None:
        handlers.append(logging.StreamHandler(sys.stdout))
    for h in handlers:
        h.setFormatter(fmt)
        log.addHandler(h)
    log.setLevel(logging.INFO)


def main() -> int:
    """One collection pass. Returns a process exit code: 0 ok, 1 if the pass could not run at all
    (e.g. database unreachable). Individual job failures are logged and do not change the code."""
    setup_logging()
    start = now_ms()
    slot = slot_start(start)
    log.info("pass start slot=%d", slot)
    try:
        client = DeribitClient()
        version = code_version()
        with connect() as conn:
            for currency, job, fn in pass_plan(start):
                run_job(conn, client, job, fn, currency, slot, version)
    except Exception:  # e.g. database down: nothing can be recorded in collector_runs, so log it
        log.exception("pass aborted")
        return 1
    log.info("pass end")
    return 0


if __name__ == "__main__":
    sys.exit(main())
