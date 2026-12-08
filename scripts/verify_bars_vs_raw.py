"""Verify futures_bars_1s against the history API and against raw futures rows in `trades`.

Usage, from the repo root (dates are UTC, inclusive):
    .venv\\Scripts\\python.exe -m scripts.verify_bars_vs_raw --start 2026-11-28 --end 2026-11-30
    .venv\\Scripts\\python.exe -m scripts.verify_bars_vs_raw --start 2026-12-01 --end 2026-12-07 --instruments perps
    ... --cache C:\\tmp\\hist.pkl    # reuse / extend a saved API pull instead of refetching

Check 1, API vs bars: for every instrument and UTC day, rebuild each 1s bar from the history API's
on-book trades (no block_trade_id, no combo_id) and compare n_trades, volume, last price and last
trade time with the stored bar. The rebuild is written independently of src/collect/bars.py, so a
bug there shows up here. Seconds present on only one side count as mismatches.

Check 2, raw vs bars: raw futures rows in `trades` (kept from before 2026-11-30, deleted 2026-12-08)
grouped per (instrument, second) against the bars. Every discrepant raw row is looked up in the
API by trade_id. Discrepancies caused only by block/combo trades are expected (bars exclude them).

Exit code 0 if every bar matches the API and every raw discrepancy is a block/combo trade, else 1.
Rate: 5 requests/s on history.deribit.com, as in the backfill. Read-only on the database.
"""
import argparse
import datetime as dt
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from src.collect.backfill import DAY_MS, MAX_PAGES_PER_DAY, day_start_ms, stream_trades
from src.collect.deribit_client import HISTORY_URL, DeribitClient, RequestStats
from src.db.connection import connect

# Field order of a cached API trade tuple (also the cache file's "keys").
KEYS = ("trade_id", "trade_seq", "timestamp", "price", "amount", "direction",
        "block_trade_id", "combo_id", "liquidation")
K = {k: i for i, k in enumerate(KEYS)}
VOLUME_TOL = 1e-6  # USD; volumes are sums of integer-valued USD amounts


def utc(ms: int) -> str:
    return dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).isoformat(timespec="milliseconds")


def is_excluded(t: tuple) -> bool:
    """Block trades and combo legs are not in the bars (negotiated prices, not on-book)."""
    return bool(t[K["block_trade_id"]]) or bool(t[K["combo_id"]])


def expected_bars(trades: Iterable[tuple]) -> dict[int, tuple[float, int, float, int]]:
    """Second start -> (last_price, last_trade_ts_ms, volume_usd, n_trades) from on-book API trades.

    Bar s covers s <= ts < s + 1000; its last trade is the one with the largest (ts, trade_seq).
    """
    groups: dict[int, list[tuple]] = defaultdict(list)
    for t in trades:
        if not is_excluded(t):
            ts = t[K["timestamp"]]
            groups[ts - ts % 1000].append(t)
    out = {}
    for s, ts in groups.items():
        last = max(ts, key=lambda t: (t[K["timestamp"]], t[K["trade_seq"]]))
        out[s] = (last[K["price"]], last[K["timestamp"]], sum(t[K["amount"]] for t in ts), len(ts))
    return out


def bar_mismatches(expected: dict[int, tuple], stored: dict[int, tuple]) -> Counter:
    """Count per-second differences between expected and stored bars (both s -> (price, last_ts, vol, n))."""
    c: Counter = Counter()
    for s in expected.keys() | stored.keys():
        e, b = expected.get(s), stored.get(s)
        if e is None or b is None:
            c["second only in " + ("bars" if e is None else "API")] += 1
            continue
        if b[0] != e[0]: c["last_price"] += 1
        if b[1] != e[1]: c["last_ts"] += 1
        if abs(b[2] - e[2]) > VOLUME_TOL: c["volume"] += 1
        if b[3] != e[3]: c["n_trades"] += 1
    return c


# ---------------------------------------------------------------- data access

def fetch_api(names: list[str], lo: int, hi: int, cache: Path | None) -> dict[str, list[tuple]]:
    """API trades of each instrument in [lo, hi]; served from / added to the cache when given."""
    data: dict[str, list[tuple]] = {}
    if cache and cache.exists():
        saved = pickle.load(open(cache, "rb"))
        if saved["keys"] == KEYS and saved["lo"] <= lo and saved["hi"] >= hi:
            data = {n: [t for t in ts if lo <= t[K["timestamp"]] <= hi] for n, ts in saved["data"].items()}
        else:
            print(f"cache {cache} does not cover the range, refetching")
    client = DeribitClient(base_url=HISTORY_URL, timeout_s=60.0, max_retries=5, min_interval_s=0.2,
                           retry_seen_400=True)
    for n in names:
        if n in data:
            continue
        rows: list[tuple] = []
        _, trunc = stream_trades(client, RequestStats(), "get_last_trades_by_instrument_and_time", lo, hi,
                                 MAX_PAGES_PER_DAY, lambda page: rows.extend(tuple(t.get(k) for k in KEYS) for t in page),
                                 instrument_name=n)
        if trunc:
            raise RuntimeError(f"{n}: API pull truncated, cannot verify")
        data[n] = rows
        print(f"fetched {n}: {len(rows)} trades", flush=True)
    if cache:
        pickle.dump({"keys": KEYS, "lo": lo, "hi": hi, "data": data}, open(cache, "wb"))
    return data


def stored_bars(conn, ids: list[int], lo: int, hi: int) -> dict[tuple[int, int], tuple]:
    """(instrument_id, bar_start_ms) -> (last_price, last_trade_ts_ms, volume_usd, n_trades)."""
    return {(i, s): (p, lt, v, n) for i, s, p, lt, v, n in conn.execute(
        "SELECT instrument_id, bar_start_ms, last_price, last_trade_ts_ms, volume_usd, n_trades "
        "FROM futures_bars_1s WHERE instrument_id = ANY(%s) AND bar_start_ms BETWEEN %s AND %s", (ids, lo, hi))}


# ---------------------------------------------------------------- checks

def check_api_vs_bars(api: dict[str, list[tuple]], bars: dict, iid: dict[str, int], lo: int, hi: int) -> bool:
    print("=" * 20, "CHECK 1: history API vs bars, per instrument and UTC day")
    ok = True
    for name in sorted(api):
        for day in range(lo, hi, DAY_MS):
            trades = [t for t in api[name] if day <= t[K["timestamp"]] < day + DAY_MS]
            stored = {s: v for (i, s), v in bars.items() if i == iid[name] and day <= s < day + DAY_MS}
            if not trades and not stored:
                continue
            n_ex = sum(map(is_excluded, trades))
            n_bars = sum(v[3] for v in stored.values())
            mism = bar_mismatches(expected_bars(trades), stored)
            ok &= not mism
            print(f"{utc(day)[:10]} {name:16s} API {len(trades):8d}  block/combo {n_ex:5d}  on-book "
                  f"{len(trades) - n_ex:8d}  bars {n_bars:8d}  mismatches {dict(mism) or 'none'}")
    return ok


def check_raw_vs_bars(conn, api: dict[str, list[tuple]], ids: list[int], lo: int, hi: int) -> bool:
    print("=" * 20, "CHECK 2: raw futures rows in trades vs bars")
    raw = conn.execute(
        "SELECT t.trade_id, t.instrument_id, i.instrument_name, t.exchange_ts_ms, t.price, t.amount, "
        "t.block_trade_id, t.combo_id FROM trades t JOIN instruments i USING (instrument_id) "
        "WHERE t.instrument_id = ANY(%s) AND t.exchange_ts_ms BETWEEN %s AND %s", (ids, lo, hi)).fetchall()
    if not raw:
        print("no raw futures rows in range")
        return True
    bars = stored_bars(conn, sorted({r[1] for r in raw}), lo, hi)
    by_sec: dict[tuple[int, int], list] = defaultdict(list)
    for r in raw:
        by_sec[(r[1], r[3] - r[3] % 1000)].append(r)
    api_by_id = {t[K["trade_id"]]: (n, t) for n, ts in api.items() for t in ts}
    nobar = [r for k, rs in by_sec.items() if k not in bars for r in rs]
    extra_secs = {k: rs for k, rs in by_sec.items() if k in bars and len(rs) > bars[k][3]}
    fewer_secs = {k: rs for k, rs in by_sec.items() if k in bars and len(rs) < bars[k][3]}
    n_extra = sum(len(rs) - bars[k][3] for k, rs in extra_secs.items())
    print(f"raw rows {len(raw)}, coverage {utc(min(r[3] for r in raw))} to {utc(max(r[3] for r in raw))}")
    print(f"raw trades in seconds with no bar: {len(nobar)}; extra raw trades (raw > bar): {n_extra} "
          f"in {len(extra_secs)} seconds; seconds with bar > raw: {len(fewer_secs)}")

    ok = True
    def classify(rows: list, title: str) -> None:
        nonlocal ok
        c: Counter = Counter()
        for r in rows:
            a = api_by_id.get(r[0])
            if a is None:
                c["UNEXPLAINED: trade_id not in API pull"] += 1
                continue
            n, t = a
            same = n == r[2] and (t[K["timestamp"]], t[K["price"]], t[K["amount"]]) == (r[3], r[4], r[5])
            flag = "block/combo" if is_excluded(t) else "on-book"
            c[f"{flag}, API fields equal={same}"] += 1
        print(title)
        for k, v in c.most_common():
            print(f"   {v:7d}  {k}")
        ok &= all(k == "block/combo, API fields equal=True" for k in c)

    classify(nobar, "raw rows in seconds with no bar:")
    # In raw > bar seconds the bar must equal the on-book raw count; the excess must be block/combo.
    excess = [r for rs in extra_secs.values() for r in rs if r[6] or r[7]]
    onbook_ok = all(sum(not (r[6] or r[7]) for r in rs) == bars[k][3] for k, rs in extra_secs.items())
    classify(excess, f"block/combo raw rows in raw > bar seconds (on-book count equals bar: {onbook_ok}):")
    ok &= onbook_ok
    raw_ids = {r[0] for r in raw}
    for (i, s), rs in sorted(fewer_secs.items()):
        name = rs[0][2]
        miss = [t[K["trade_id"]] for t in api.get(name, []) if s <= t[K["timestamp"]] < s + 1000
                and t[K["trade_id"]] not in raw_ids]
        print(f"bar > raw: {name} {utc(s)} bar n={bars[(i, s)][3]} raw n={len(rs)}; API trades missing "
              f"from raw: {miss} (raw collection gap, not a bar error)")
    return ok


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--start", type=dt.date.fromisoformat, required=True)
    p.add_argument("--end", type=dt.date.fromisoformat, required=True)
    p.add_argument("--currencies", nargs="+", default=["BTC", "ETH"], choices=["BTC", "ETH"])
    p.add_argument("--instruments", choices=["all", "perps"], default="all",
                   help="all futures alive in the range (default), or perpetuals only")
    p.add_argument("--cache", type=Path, help="pickle file to reuse and extend the API pull")
    a = p.parse_args(argv)
    lo, hi = day_start_ms(a.start), day_start_ms(a.end) + DAY_MS - 1
    with connect() as conn:
        rows = conn.execute(
            "SELECT instrument_name, instrument_id FROM instruments WHERE kind = 'future' AND base_currency = ANY(%s) "
            "AND creation_ts_ms <= %s AND expiration_ts_ms >= %s AND (%s OR settlement_period = 'perpetual')",
            (a.currencies, hi, lo, a.instruments == "all")).fetchall()
        iid = dict(rows)
        api = fetch_api(sorted(iid), lo, hi, a.cache)
        api = {n: ts for n, ts in api.items() if n in iid}
        bars = stored_bars(conn, list(iid.values()), lo, hi)
        ok1 = check_api_vs_bars(api, bars, iid, lo, hi)
        ok2 = check_raw_vs_bars(conn, api, list(iid.values()), lo, hi)
    print("RESULT:", "all bars match the API, all raw discrepancies are block/combo" if ok1 and ok2
          else "UNEXPLAINED DIFFERENCES, see above")
    return 0 if ok1 and ok2 else 1


if __name__ == "__main__":
    sys.exit(main())
