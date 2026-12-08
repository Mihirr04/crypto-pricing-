"""Unit tests for backfill helpers and client retry behaviour. No database or network access."""
import datetime as dt

import pytest

from src.collect import backfill as b
from src.collect import deribit_client as dc


def tr(trade_id: str, ts: int, seq: int, price: float = 100.0, amount: float = 10.0, **extra) -> dict:
    return {"trade_id": trade_id, "timestamp": ts, "trade_seq": seq, "price": price, "amount": amount, **extra}


def test_day_start_ms_is_utc_midnight() -> None:
    assert b.day_start_ms(dt.date(2026, 11, 27)) == 1795737600000
    assert b.day_start_ms(dt.date(2026, 11, 28)) - b.day_start_ms(dt.date(2026, 11, 27)) == b.DAY_MS


def test_seq_gaps_counts_missing_sequence_numbers() -> None:
    assert b.seq_gaps_of([5, 6, 7]) == 0
    assert b.seq_gaps_of([5, 9]) == 3       # 6, 7, 8 missing
    assert b.seq_gaps_of([5, 5]) == 0       # repeated seq is not a gap
    assert b.seq_gaps_of([]) == 0


def test_bars_1s_aggregates_per_second() -> None:
    trades = [
        tr("1", 1_000, 1, price=100.0, amount=10.0),
        tr("2", 1_999, 2, price=101.0, amount=20.0),  # same bar [1000, 2000)
        tr("3", 2_000, 3, price=102.0, amount=30.0),  # next bar starts exactly at 2000
    ]
    assert b.bars_1s(trades) == [
        (1_000, 101.0, 1_999, 30.0, 2),
        (2_000, 102.0, 2_000, 30.0, 1),
    ]


def test_bars_1s_last_price_uses_trade_seq_within_same_millisecond() -> None:
    # Input order is scrambled; seq 8 is the later trade at the same millisecond.
    trades = [tr("b", 5_500, 8, price=99.0), tr("a", 5_500, 7, price=98.0)]
    (bar,) = b.bars_1s(trades)
    assert bar[1] == 99.0 and bar[4] == 2


def test_bars_1s_excludes_block_and_combo_trades() -> None:
    trades = [
        tr("1", 1_000, 1, price=100.0),
        tr("2", 1_100, 2, price=150.0, block_trade_id="BLK"),
        tr("3", 1_200, 3, price=160.0, combo_id="BTC-FS-1"),
    ]
    (bar,) = b.bars_1s(trades)
    assert bar == (1_000, 100.0, 1_000, 10.0, 1)


def test_bar_accumulator_split_pages_equal_single_pass() -> None:
    trades = [tr("1", 1_000, 1, price=100.0), tr("2", 1_400, 2, price=101.0),
              tr("3", 1_400, 3, price=102.0), tr("4", 2_100, 4, price=103.0)]
    acc = b.BarAccumulator()
    acc.add(trades[2:])  # later page first, and a second split across pages
    acc.add(trades[:2])
    assert acc.rows() == b.bars_1s(trades)
    assert acc.rows()[0] == (1_000, 102.0, 1_400, 30.0, 3)


def test_seq_gaps_of_accepts_plain_ints() -> None:
    assert b.seq_gaps_of([3, 1, 2, 7]) == 3


class PagedFakeClient:
    """Serves canned pages; records start_timestamp per request."""

    def __init__(self, pages: list[dict]) -> None:
        self.pages, self.starts = pages, []

    def get(self, method, stats, **params):
        self.starts.append(params["start_timestamp"])
        return self.pages[len(self.starts) - 1], 0


def test_stream_trades_dedupes_only_restart_millisecond() -> None:
    client = PagedFakeClient([
        {"trades": [tr("a", 10, 1), tr("b", 20, 2), tr("c", 20, 3)], "has_more": True},
        {"trades": [tr("b", 20, 2), tr("c", 20, 3), tr("d", 20, 4), tr("e", 30, 5)], "has_more": False},
    ])
    seen: list[str] = []
    n, truncated = b.stream_trades(client, None, "m", 0, 100, 10,
                                   lambda page: seen.extend(t["trade_id"] for t in page))
    assert client.starts == [0, 20]
    assert seen == ["a", "b", "c", "d", "e"]  # b, c repeated at restart ms are dropped; d kept
    assert (n, truncated) == (5, False)


def test_stream_trades_flags_truncation_at_page_cap() -> None:
    client = PagedFakeClient([{"trades": [tr("a", 10, 1)], "has_more": True},
                              {"trades": [tr("b", 20, 2)], "has_more": True}])
    n, truncated = b.stream_trades(client, None, "m", 0, 100, 2, lambda page: None)
    assert (n, truncated) == (2, True)


def test_stream_trades_continues_past_collector_page_cap() -> None:
    # 2026-02-05 BTC: one dated future needed >100 pages; the backfill cap must not be 100.
    pages = [{"trades": [tr(str(k), 10 * k + 10, k + 1)], "has_more": k < 149} for k in range(150)]
    n, truncated = b.stream_trades(PagedFakeClient(pages), None, "m", 0, 10_000,
                                   b.MAX_PAGES_PER_DAY, lambda page: None)
    assert (n, truncated) == (150, False)


class RetryConn:
    def __init__(self) -> None:
        self.commits = self.rollbacks = 0
    def commit(self) -> None: self.commits += 1
    def rollback(self) -> None: self.rollbacks += 1


def test_retry_on_deadlock_reruns_then_succeeds(monkeypatch) -> None:
    monkeypatch.setattr(b.time, "sleep", lambda s: None)
    conn, calls = RetryConn(), []

    def fn():
        calls.append(1)
        if len(calls) < 3:
            raise b.psycopg.errors.DeadlockDetected("deadlock detected")
        return "done"

    assert b.retry_on_deadlock(conn, fn, "test", attempts=3) == "done"
    assert (len(calls), conn.rollbacks, conn.commits) == (3, 2, 1)


def test_retry_on_deadlock_gives_up_and_ignores_other_errors(monkeypatch) -> None:
    monkeypatch.setattr(b.time, "sleep", lambda s: None)
    conn = RetryConn()

    def deadlock():
        raise b.psycopg.errors.DeadlockDetected("deadlock detected")

    with pytest.raises(b.psycopg.errors.DeadlockDetected):
        b.retry_on_deadlock(conn, deadlock, "test", attempts=2)
    assert conn.rollbacks == 2

    calls = []
    def other():
        calls.append(1)
        raise ValueError("not a deadlock")
    with pytest.raises(ValueError):
        b.retry_on_deadlock(conn, other, "test", attempts=3)
    assert len(calls) == 1  # no retry


def test_default_jobs_exclude_perpetuals() -> None:
    args = b.parse_args(["--start", "2026-11-25", "--end", "2026-11-26"])
    assert args.jobs == [b.JOB_OPTIONS, b.JOB_FUTURES]
    assert b.parse_args(["--start", "2026-11-25", "--end", "2026-11-26", "--jobs", b.JOB_PERP]).jobs == [b.JOB_PERP]


def test_insert_many_writes_rows_in_key_order(monkeypatch) -> None:
    from src.collect import collector as c

    captured: list = []

    class Cur:
        rowcount = 0
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def executemany(self, sql, rows): captured.extend(rows)

    class Conn:
        def cursor(self): return Cur()

    c.insert_many(Conn(), "t", ("a", "b", "c"), [("z", 1, None), ("a", 2, None), ("m", 0, 5)])
    assert [r[0] for r in captured] == ["a", "m", "z"]  # same lock order in every writer


class FakeResponse:
    def __init__(self, status: int, body: dict) -> None:
        self.status_code, self._body = status, body
        self.ok = 200 <= status < 300
        self.text = str(body)

    def json(self) -> dict:
        return self._body


def make_client(monkeypatch, responses: list[FakeResponse]) -> tuple[dc.DeribitClient, list]:
    sleeps: list[float] = []
    monkeypatch.setattr(dc.time, "sleep", lambda s: sleeps.append(s))
    client = dc.DeribitClient(max_retries=3)
    it = iter(responses)
    monkeypatch.setattr(client.session, "get", lambda *a, **k: next(it))
    return client, sleeps


def test_client_retries_rate_limit_error_10028(monkeypatch) -> None:
    client, sleeps = make_client(monkeypatch, [
        FakeResponse(400, {"error": {"code": 10028, "message": "too_many_requests"}}),
        FakeResponse(200, {"result": {"ok": 1}}),
    ])
    stats = dc.RequestStats()
    result, _ = client.get("x", stats)
    assert result == {"ok": 1}
    assert (stats.n_requests, stats.n_errors) == (2, 1)
    assert sleeps == [1]


def test_client_does_not_retry_other_api_errors(monkeypatch) -> None:
    client, sleeps = make_client(monkeypatch, [
        FakeResponse(400, {"error": {"code": -32602, "message": "Invalid params"}}),
    ])
    stats = dc.RequestStats()
    with pytest.raises(RuntimeError, match="Invalid params"):
        client.get("x", stats)
    assert (stats.n_requests, stats.n_errors) == (1, 1) and sleeps == []


def test_client_gives_up_after_max_retries(monkeypatch) -> None:
    client, sleeps = make_client(monkeypatch, [FakeResponse(503, {})] * 4)
    stats = dc.RequestStats()
    with pytest.raises(RuntimeError, match="HTTP 503"):
        client.get("x", stats)
    assert stats.n_requests == 4 and sleeps == [1, 2, 4]


def test_instrument_upsert_does_not_set_key_columns() -> None:
    # Setting a UNIQUE column in ON CONFLICT DO UPDATE takes FOR UPDATE, which blocks the
    # FOR KEY SHARE taken by FK checks on trades inserts (the 2026-11-28 deadlock).
    from src.collect import collector as c

    captured: list[str] = []

    class Cur:
        rowcount = 0
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def executemany(self, sql, rows): captured.append(sql)

    class Conn:
        def cursor(self): return Cur()

    c.upsert_instruments(Conn(), [])
    set_clause = captured[0].split("DO UPDATE SET", 1)[1]
    assert "instrument_name =" not in set_clause and "instrument_id =" not in set_clause
    assert "first_seen_ts_ms =" not in set_clause and "last_seen_ts_ms = EXCLUDED" in set_clause


BAD_PARAMS = {"error": {"code": -32602, "message": "Invalid params",
                        "data": {"reason": "wrong format", "param": "instrument_name"}}}


def make_seen_client(monkeypatch, responses, retry_seen_400=True):
    client, sleeps = make_client(monkeypatch, responses)
    client.retry_seen_400 = retry_seen_400
    return client, sleeps


def test_client_retries_400_for_shape_that_succeeded_before(monkeypatch) -> None:
    # 2026-11-28 outage: spurious 400s for BTC-PERPETUAL after many successful pages.
    client, sleeps = make_seen_client(monkeypatch, [
        FakeResponse(200, {"result": {"page": 1}}),
        FakeResponse(400, BAD_PARAMS), FakeResponse(400, BAD_PARAMS),
        FakeResponse(200, {"result": {"page": 2}}),
    ])
    stats = dc.RequestStats()
    client.get("trades", stats, instrument_name="BTC-PERPETUAL", start_timestamp=0, end_timestamp=9)
    result, _ = client.get("trades", stats, instrument_name="BTC-PERPETUAL", start_timestamp=5, end_timestamp=9)
    assert result == {"page": 2}
    assert sleeps == list(dc.SEEN_SHAPE_400_BACKOFF_S[:2])
    assert (stats.n_requests, stats.n_errors) == (4, 2)


def test_client_400_on_unseen_shape_fails_fast_with_params(monkeypatch) -> None:
    client, sleeps = make_seen_client(monkeypatch, [
        FakeResponse(200, {"result": {}}),   # BTC-PERPETUAL succeeded ...
        FakeResponse(400, BAD_PARAMS),       # ... but a different instrument_name never has
    ])
    stats = dc.RequestStats()
    client.get("trades", stats, instrument_name="BTC-PERPETUAL", start_timestamp=0)
    with pytest.raises(RuntimeError) as exc:
        client.get("trades", stats, instrument_name="BTC-PERPTUAL", start_timestamp=0)
    assert sleeps == []
    assert "trades(instrument_name=BTC-PERPTUAL, start_timestamp=0)" in str(exc.value)


def test_client_400_retry_is_bounded_and_off_by_default(monkeypatch) -> None:
    n = len(dc.SEEN_SHAPE_400_BACKOFF_S)
    client, sleeps = make_seen_client(monkeypatch, [FakeResponse(200, {"result": {}})]
                                      + [FakeResponse(400, BAD_PARAMS)] * (n + 1))
    stats = dc.RequestStats()
    client.get("trades", stats, currency="BTC")
    with pytest.raises(RuntimeError, match="Invalid params"):
        client.get("trades", stats, currency="BTC")
    assert sleeps == list(dc.SEEN_SHAPE_400_BACKOFF_S)

    client, sleeps = make_seen_client(monkeypatch, [FakeResponse(200, {"result": {}}),
                                                    FakeResponse(400, BAD_PARAMS)], retry_seen_400=False)
    client.get("trades", stats, currency="BTC")
    with pytest.raises(RuntimeError):
        client.get("trades", stats, currency="BTC")
    assert sleeps == []


def test_request_shape_ignores_only_paging_params() -> None:
    a = dc.request_shape("m", {"instrument_name": "X", "start_timestamp": 1, "end_timestamp": 2, "count": 1000})
    b_ = dc.request_shape("m", {"instrument_name": "X", "start_timestamp": 7, "end_timestamp": 8, "count": 1000})
    c_ = dc.request_shape("m", {"instrument_name": "Y", "start_timestamp": 1, "end_timestamp": 2, "count": 1000})
    assert a == b_ and a != c_


def test_circuit_breaker_counts_consecutive_failures_only() -> None:
    cb = b.CircuitBreaker(limit=3)
    assert [cb.record(s) for s in ["failed", "failed", "ok", "failed", "skipped", "failed"]] == [False] * 6
    assert cb.record("failed") is True          # third in a row; the skip did not reset it
    cb2 = b.CircuitBreaker(limit=3)
    for s in ["failed", "failed", "partial"]:
        cb2.record(s)
    assert cb2.streak == 0


def test_main_stops_after_three_consecutive_failed_day_jobs(monkeypatch) -> None:
    import contextlib

    class Conn:
        def commit(self): pass
        def rollback(self): pass

    calls: list = []
    monkeypatch.setattr(b, "setup_logging", lambda prefix: None)
    monkeypatch.setattr(b, "connect", lambda: contextlib.nullcontext(Conn()))
    monkeypatch.setattr(b, "load_instruments", lambda *a: 0)
    monkeypatch.setattr(b, "run_day", lambda conn, client, job, cur, day, version:
                        calls.append((day, cur, job)) or ("failed", "RuntimeError: HTTP 400"))
    code = b.main(["--start", "2026-01-01", "--end", "2026-01-10", "--jobs", b.JOB_PERP])
    assert code == b.EXIT_CIRCUIT_BREAKER
    assert len(calls) == 3                       # 10 days x 2 currencies requested, stopped at 3


def test_last_days_covers_n_completed_days_ending_yesterday() -> None:
    yesterday = dt.datetime.now(dt.timezone.utc).date() - dt.timedelta(days=1)
    args = b.parse_args(["--last-days", "14", "--jobs", *b.JOBS])
    assert (args.start, args.end) == (yesterday - dt.timedelta(days=13), yesterday)
    assert args.jobs == list(b.JOBS)
    with pytest.raises(SystemExit):
        b.parse_args(["--last-days", "0"])
