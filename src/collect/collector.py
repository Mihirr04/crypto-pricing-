"""Deribit snapshot collector: one pass of every job for BTC and ETH.

Run once from the repo root:
    .venv\\Scripts\\python.exe -m src.collect.collector

Assumptions (stated explicitly, see docs/data_collection.md):
- Cadence: 5-minute grid. scheduled_ts_ms = floor(now / 300_000) * 300_000.
- Quotes come from public/get_book_summary_by_currency only. That endpoint has no top-of-book
  sizes and no bid/ask IV, so those columns are NULL with source = 'book_summary'.
- Trades window is [prev_to - 60 s, now]. The overlap catches trades published late;
  the trade_id primary key drops duplicates.
- Instruments are never deleted. Anything absent from the active list is set is_active = FALSE.
- Values are stored in Deribit's units (coin for option prices, USD for futures, IV in percent).
"""
import json
import logging
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable

import psycopg
import requests

from src.collect.deribit_client import DeribitClient, RequestStats, now_ms
from src.db.connection import REPO_ROOT, connect

CURRENCIES = ("BTC", "ETH")
INDEX_NAMES = {"BTC": "btc_usd", "ETH": "eth_usd"}
SLOT_MS = 5 * 60 * 1000
TRADE_OVERLAP_MS = 60_000
FIRST_TRADE_LOOKBACK_MS = SLOT_MS  # first ever trades run covers the last 5 minutes
TRADE_PAGE_SIZE = 1000             # Deribit maximum
MAX_TRADE_PAGES = 100              # per kind per run; beyond this the window is marked truncated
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


def slot_start(ts_ms: int) -> int:
    """Start of the 5-minute grid slot containing ts_ms (ms, UTC)."""
    return ts_ms - ts_ms % SLOT_MS


def code_version() -> str | None:
    """Short git hash of the working tree, with '+dirty' if there are uncommitted changes."""
    try:
        def git(*args: str) -> str:
            return subprocess.run(
                ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
            ).stdout.strip()
        return git("rev-parse", "--short", "HEAD") + ("+dirty" if git("status", "--porcelain") else "")
    except (OSError, subprocess.CalledProcessError):
        return None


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
                 from_ms: int, to_ms: int) -> tuple[list[dict[str, Any]], bool]:
    """All trades of one currency and kind with from_ms <= timestamp <= to_ms. See fetch_paged."""
    return fetch_paged(client, stats, "get_last_trades_by_currency_and_time", from_ms, to_ms,
                       currency=currency, kind=kind)


def fetch_paged(client: DeribitClient, stats: RequestStats, method: str, from_ms: int, to_ms: int,
                **params: Any) -> tuple[list[dict[str, Any]], bool]:
    """All trades from a time-paged trades endpoint, oldest first. Returns (trades, truncated).

    Each page restarts at the last trade's timestamp (inclusive), so trades sharing that
    millisecond are refetched rather than skipped. The result can therefore contain repeated
    trade_ids: the trades primary key drops them, other consumers must dedupe.
    """
    out: list[dict[str, Any]] = []
    start = from_ms
    for _ in range(MAX_TRADE_PAGES):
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


def job_trades(conn: psycopg.Connection, client: DeribitClient, currency: str,
               run_id: int, stats: RequestStats) -> JobResult:
    prev_to = conn.execute(
        "SELECT max(trades_to_ts_ms) FROM collector_runs "
        "WHERE job = 'trades' AND currency = %s AND status IN ('ok', 'partial')",
        (currency,),
    ).fetchone()[0]
    to_ms = now_ms()
    from_ms = prev_to - TRADE_OVERLAP_MS if prev_to is not None else to_ms - FIRST_TRADE_LOOKBACK_MS
    trades: list[dict[str, Any]] = []
    truncated = False
    for kind in ("option", "future"):
        batch, trunc = fetch_trades(client, stats, currency, kind, from_ms, to_ms)
        trades += batch
        truncated = truncated or trunc
    ids = resolve_ids(conn, client, stats, [t["instrument_name"] for t in trades])
    rows = [trade_row(t, ids[t["instrument_name"]], run_id) for t in trades if t["instrument_name"] in ids]
    skipped = len(trades) - len(rows)
    n = insert_many(conn, "trades", TRADE_COLS, rows)
    return JobResult(n_rows=n, partial=truncated or skipped > 0, trades_from_ts_ms=from_ms,
                     trades_to_ts_ms=to_ms, trades_truncated=truncated,
                     note=f"{len(trades)} fetched, {skipped} skipped, truncated={truncated}")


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
JOBS: tuple[tuple[str, JobFn], ...] = (
    ("instruments", job_instruments),  # first, so quotes and trades find their instrument ids
    ("quotes", job_quotes),
    ("trades", job_trades),
    ("index", job_index),
)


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
        status, error = ("partial" if res.partial else "ok"), None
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
    slot = slot_start(now_ms())
    log.info("pass start slot=%d", slot)
    try:
        client = DeribitClient()
        version = code_version()
        with connect() as conn:
            for currency in CURRENCIES:
                for job, fn in JOBS:
                    run_job(conn, client, job, fn, currency, slot, version)
    except Exception:  # e.g. database down: nothing can be recorded in collector_runs, so log it
        log.exception("pass aborted")
        return 1
    log.info("pass end")
    return 0


if __name__ == "__main__":
    sys.exit(main())
