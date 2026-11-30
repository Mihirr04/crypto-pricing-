"""1-second bars of futures trades, shared by the live collector and the backfill.

Bar s covers trades with s <= timestamp < s + 1000 (ms, UTC). Stored in futures_bars_1s.
Block trades and combo legs are excluded (negotiated prices, not on-book).
"""
from typing import Any, Iterable

import psycopg

BAR_COLS = ("instrument_id", "bar_start_ms", "last_price", "last_trade_ts_ms", "volume_usd",
            "n_trades", "run_id")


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


def dedupe_by_id(trades: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop repeated trade_ids (inclusive page restarts and window overlaps), keep first occurrence."""
    seen: set[str] = set()
    out = []
    for t in trades:
        if t["trade_id"] not in seen:
            seen.add(t["trade_id"])
            out.append(t)
    return out


def upsert_bars(conn: psycopg.Connection, rows: list[tuple]) -> int:
    """Insert bars, overwriting any existing bar for the same (instrument_id, bar_start_ms).

    Used by the live collector, whose bars are rebuilt from a complete trade window on every pass
    (see collector.job_trades), so the newest computation is always the most complete.
    Rows are written in primary-key order, like every other writer, to avoid deadlocks.
    """
    if not rows:
        return 0
    rows = sorted(rows, key=lambda r: r[:2])
    sql = (
        f"INSERT INTO futures_bars_1s ({', '.join(BAR_COLS)}) VALUES ({', '.join(['%s'] * len(BAR_COLS))}) "
        "ON CONFLICT (instrument_id, bar_start_ms) DO UPDATE SET "
        + ", ".join(f"{c} = EXCLUDED.{c}" for c in BAR_COLS[2:])
    )
    with conn.cursor() as cur:
        cur.executemany(sql, rows)
        return cur.rowcount
