"""Live collector: futures stored as 1s bars, options raw. No database or network access."""
from src.collect import bars as bars_mod
from src.collect import collector as c


def tr(tid, ts, seq, name="BTC-PERPETUAL", price=100.0, amount=10.0, **extra):
    return {"trade_id": tid, "timestamp": ts, "trade_seq": seq, "instrument_name": name,
            "price": price, "amount": amount, "direction": "buy", **extra}


def test_covered_to() -> None:
    trades = [tr("a", 1_000, 1), tr("b", 5_000, 2)]
    assert c.covered_to(trades, False, 0, 9_999) == 9_999           # complete window
    assert c.covered_to(trades, True, 0, 9_999) == 4_999            # resume before the cut ms
    assert c.covered_to([tr("a", 1_000, 1)], True, 1_000, 9_999) == 9_999  # cannot advance: give up


def test_future_bar_rows_dedupes_groups_and_skips_unknown() -> None:
    trades = [tr("1", 1_000, 1), tr("1", 1_000, 1), tr("2", 1_500, 2, price=101.0),
              tr("3", 1_200, 7, name="BTC-26DEC26", price=105.0),
              tr("4", 1_300, 3, block_trade_id="B1", price=999.0),
              tr("5", 1_100, 1, name="UNKNOWN")]
    rows = c.future_bar_rows(trades, {"BTC-PERPETUAL": 1, "BTC-26DEC26": 2}, run_id=9)
    assert sorted(rows) == [(1, 1_000, 101.0, 1_500, 20.0, 2, 9), (2, 1_000, 105.0, 1_200, 10.0, 1, 9)]


def test_overlapping_passes_with_overwrite_equal_one_pass() -> None:
    # Pass 1 ends mid-second (bar 2000 incomplete); pass 2 starts 1.5 s earlier, floored.
    allt = [tr(str(k), ts, k) for k, ts in enumerate([1_100, 1_900, 2_100, 2_400, 2_800, 3_300], 1)]
    ids = {"BTC-PERPETUAL": 1}
    store: dict = {}
    for w0, w1 in [(1_000, 2_500), (1_000, 3_999)]:
        window = [t for t in allt if w0 <= t["timestamp"] <= w1]
        for r in c.future_bar_rows(window, ids, 0):
            store[r[:2]] = r                                         # ON CONFLICT DO UPDATE
    assert sorted(store.values()) == sorted(c.future_bar_rows(allt, ids, 0))
    assert store[(1, 2_000)][5] == 3                                  # bar 2000 was completed by pass 2


def test_job_trades_stores_futures_as_bars_only(monkeypatch) -> None:
    written: dict = {"trades": [], "bars": []}

    class Conn:
        def execute(self, sql, params=None):
            class R:
                def fetchone(self_inner): return (12_345_678,)       # previous covered end
            return R()

    windows = []

    def fake_fetch(client, stats, currency, kind, from_ms, to_ms, deadline_ms=None):
        windows.append((kind, from_ms))
        if kind == "option":
            return [tr("o1", 12_300_000, 1, name="BTC-28NOV26-60000-C", iv=50.0)], False
        return [tr("f1", 12_300_500, 1), tr("f2", 12_300_700, 2)], True

    monkeypatch.setattr(c, "now_ms", lambda: 12_400_000)
    monkeypatch.setattr(c, "fetch_trades", fake_fetch)
    monkeypatch.setattr(c, "resolve_ids", lambda conn, client, stats, names:
                        {"BTC-28NOV26-60000-C": 5, "BTC-PERPETUAL": 1})
    monkeypatch.setattr(c, "insert_many", lambda conn, table, cols, rows: written["trades"].extend(rows) or len(rows))
    monkeypatch.setattr(c, "upsert_bars", lambda conn, rows: written["bars"].extend(rows) or len(rows))

    res = c.job_trades(Conn(), None, "BTC", run_id=3, stats=None)
    assert [r[0] for r in written["trades"]] == ["o1"]               # no raw futures trades
    assert written["bars"] == [(1, 12_300_000, 100.0, 12_300_700, 20.0, 2, 3)]
    assert windows == [("option", 12_285_000), ("future", 12_285_000)]  # 12_345_678 - 60 s, floored
    assert res.trades_truncated and res.partial
    assert res.trades_to_ts_ms == 12_300_699                          # futures cut: resume there


def test_upsert_bars_overwrites_non_key_columns() -> None:
    captured = []

    class Cur:
        rowcount = 1
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def executemany(self, sql, rows): captured.append((sql, rows))

    class Conn:
        def cursor(self): return Cur()

    bars_mod.upsert_bars(Conn(), [(2, 5, 1.0, 5, 1.0, 1, 0), (1, 9, 1.0, 9, 1.0, 1, 0)])
    sql, rows = captured[0]
    assert "ON CONFLICT (instrument_id, bar_start_ms) DO UPDATE SET last_price = EXCLUDED.last_price" in sql
    assert "instrument_id = EXCLUDED" not in sql and [r[0] for r in rows] == [1, 2]


def _job_trades_with_prev_end(monkeypatch, prev_to: int, now: int):
    class Conn:
        def execute(self, sql, params=None):
            class R:
                def fetchone(self_inner): return (prev_to,)
            return R()

    monkeypatch.setattr(c, "now_ms", lambda: now)
    monkeypatch.setattr(c, "fetch_trades", lambda client, stats, cur, kind, lo, hi, deadline_ms=None: ([], False))
    monkeypatch.setattr(c, "resolve_ids", lambda conn, client, stats, names: {})
    monkeypatch.setattr(c, "insert_many", lambda conn, table, cols, rows: 0)
    monkeypatch.setattr(c, "upsert_bars", lambda conn, rows: 0)
    return c.job_trades(Conn(), None, "BTC", run_id=1, stats=None)


def test_job_trades_window_beyond_live_retention_is_partial_with_reason(monkeypatch) -> None:
    now = 1_000 * 86_400_000
    res = _job_trades_with_prev_end(monkeypatch, now - 8 * 86_400_000, now)  # 8-day outage
    assert res.partial and not res.trades_truncated
    assert res.reason.startswith(c.RETENTION_REASON)
    assert res.trades_to_ts_ms == now                                     # still advances, no restart loop


def test_job_trades_window_within_live_retention_is_ok(monkeypatch) -> None:
    now = 1_000 * 86_400_000
    # w0 = prev_to - 60 s, so prev_to = now - 23 h + 61 s puts the window 1 s inside the limit
    res = _job_trades_with_prev_end(monkeypatch, now - c.LIVE_TRADES_RETENTION_MS + 61_000, now)
    assert not res.partial and res.reason is None
    res = _job_trades_with_prev_end(monkeypatch, now - c.LIVE_TRADES_RETENTION_MS + 59_000, now)
    assert res.partial                                                    # 1 s beyond the limit


def test_run_job_stores_partial_reason_in_error_column(monkeypatch) -> None:
    recorded = {}

    class Conn:
        def execute(self, sql, params=None):
            class R:
                def fetchone(self_inner): return (42,)                   # new run_id
            return R()
        def commit(self): pass
        def rollback(self): pass

    monkeypatch.setattr(c, "finish_run", lambda conn, run_id, status, stats, res, error:
                        recorded.update(run_id=run_id, status=status, error=error))
    job = lambda conn, client, cur, run_id, stats: c.JobResult(n_rows=0, partial=True, reason="why")
    c.run_job(Conn(), None, "trades", job, "BTC", 0, "v")
    assert recorded == {"run_id": 42, "status": "partial", "error": "why"}
