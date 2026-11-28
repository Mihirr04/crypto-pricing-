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


def test_dedupe_keeps_first_occurrence_in_order() -> None:
    trades = [tr("a", 1, 1), tr("b", 2, 2), tr("a", 1, 1), tr("c", 3, 3)]
    assert [t["trade_id"] for t in b.dedupe(trades)] == ["a", "b", "c"]


def test_seq_gaps_counts_missing_sequence_numbers() -> None:
    assert b.seq_gaps([tr("a", 1, 5), tr("b", 2, 6), tr("c", 3, 7)]) == 0
    assert b.seq_gaps([tr("a", 1, 5), tr("b", 2, 9)]) == 3       # 6, 7, 8 missing
    assert b.seq_gaps([tr("a", 1, 5), tr("a2", 1, 5)]) == 0      # repeated seq is not a gap
    assert b.seq_gaps([]) == 0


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


def test_bars_1s_without_dedupe_would_double_count() -> None:
    # Guards the reason dedupe runs before bars_1s: inclusive page restarts repeat trades.
    trades = [tr("1", 1_000, 1, amount=10.0), tr("1", 1_000, 1, amount=10.0)]
    assert b.bars_1s(b.dedupe(trades))[0][3] == 10.0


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
