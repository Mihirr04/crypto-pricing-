"""Unit tests for the collector's pure functions. No database or network access.

Sample records are trimmed copies of real Deribit API responses (2026-11-28).
"""
import json

from src.collect import collector as c
from src.collect.deribit_client import RequestStats

OPTION_INSTRUMENT = {
    "instrument_id": 740203, "instrument_name": "BTC-28NOV26-52000-C", "kind": "option",
    "base_currency": "BTC", "settlement_currency": "BTC", "instrument_type": "reversed",
    "option_type": "call", "strike": 52000.0, "expiration_timestamp": 1795852800000,
    "settlement_period": "day", "creation_timestamp": 1795617300000, "tick_size": 0.0001,
    "tick_size_steps": [{"tick_size": 0.0005, "above_price": 0.005}], "contract_size": 1.0,
    "min_trade_amount": 0.1, "maker_commission": 0.0003, "taker_commission": 0.0003,
    "price_index": "btc_usd", "is_active": True,
}
PERP_INSTRUMENT = {
    "instrument_id": 210838, "instrument_name": "BTC-PERPETUAL", "kind": "future",
    "base_currency": "BTC", "settlement_currency": "BTC", "instrument_type": "reversed",
    "expiration_timestamp": 32503708800000, "settlement_period": "perpetual",
    "creation_timestamp": 1534242287000, "tick_size": 0.5, "tick_size_steps": [],
    "contract_size": 10.0, "min_trade_amount": 10.0, "maker_commission": 0.00015,
    "taker_commission": 0.00035, "price_index": "btc_usd", "is_active": True,
}
OPTION_SUMMARY = {
    "instrument_name": "BTC-25DEC26-84000-C", "bid_price": 0.0009, "ask_price": 0.0011,
    "open_interest": 1105.3, "mark_price": 0.00098969, "interest_rate": 0.0,
    "creation_timestamp": 1795845184726, "estimated_delivery_price": 59731.73, "volume": 0.1,
    "mark_iv": 57.29, "underlying_price": 59895.06, "underlying_index": "BTC-25DEC26",
    "volume_usd": 5.98, "last": 0.001,
}
PERP_SUMMARY = {
    "instrument_name": "BTC-PERPETUAL", "bid_price": 59733.5, "ask_price": 59734.0,
    "open_interest": 816792470, "mark_price": 59732.5, "creation_timestamp": 1795845185697,
    "current_funding": 0.0, "estimated_delivery_price": 59733.77, "funding_8h": 0.0,
    "volume": 41111.84152783, "volume_usd": 2488270200.0, "last": 59733.0,
}
TRADE = {
    "timestamp": 1795841619480, "iv": 48.67, "price": 0.0001, "direction": "sell",
    "index_price": 59958.91, "instrument_name": "BTC-28NOV26-61000-C", "trade_seq": 191,
    "amount": 0.1, "mark_price": 0.00012512, "tick_direction": 2, "trade_id": "477685027",
}


def as_dict(cols: tuple[str, ...], row: tuple) -> dict:
    assert len(cols) == len(row), "row length must match column list"
    return dict(zip(cols, row))


def test_slot_start_floors_to_5_minutes() -> None:
    slot = 1795845000000  # 2026-11-28 exact 5-minute boundary
    assert slot % c.SLOT_MS == 0
    assert c.slot_start(slot) == slot
    assert c.slot_start(slot + 299_999) == slot
    assert c.slot_start(slot + 300_000) == slot + 300_000


def test_instrument_row_option() -> None:
    row = as_dict(c.INSTRUMENT_COLS, c.instrument_row(OPTION_INSTRUMENT, seen_ms=123))
    assert row["instrument_id"] == 740203
    assert row["option_type"] == "call" and row["strike"] == 52000.0
    assert row["expiration_ts_ms"] == 1795852800000
    assert json.loads(row["tick_size_steps"]) == [{"tick_size": 0.0005, "above_price": 0.005}]
    assert row["first_seen_ts_ms"] == row["last_seen_ts_ms"] == 123


def test_instrument_row_future_has_no_strike_or_type() -> None:
    row = as_dict(c.INSTRUMENT_COLS, c.instrument_row(PERP_INSTRUMENT, seen_ms=1))
    assert row["option_type"] is None and row["strike"] is None
    assert row["settlement_period"] == "perpetual"
    assert row["tick_size_steps"] == "[]"


def test_instrument_row_missing_tick_steps_is_sql_null() -> None:
    rec = {k: v for k, v in OPTION_INSTRUMENT.items() if k != "tick_size_steps"}
    row = as_dict(c.INSTRUMENT_COLS, c.instrument_row(rec, seen_ms=1))
    assert row["tick_size_steps"] is None  # SQL NULL, not the JSON string 'null'


def test_instrument_type_fallbacks_for_history_records() -> None:
    base = {k: v for k, v in OPTION_INSTRUMENT.items() if k != "instrument_type"}
    assert c.instrument_type_of(OPTION_INSTRUMENT) == "reversed"              # live: explicit field
    assert c.instrument_type_of({**base, "future_type": "linear"}) == "linear"  # history future
    assert c.instrument_type_of(base) == "reversed"                           # BTC settled in BTC
    assert c.instrument_type_of({**base, "settlement_currency": "USDC"}) == "linear"


def test_option_quote_row_maps_fields_and_units() -> None:
    row = as_dict(c.OPTION_QUOTE_COLS, c.option_quote_row(OPTION_SUMMARY, 7, run_id=3, recv_ms=999))
    assert (row["run_id"], row["instrument_id"], row["recv_ts_ms"]) == (3, 7, 999)
    assert row["exchange_ts_ms"] == 1795845184726
    assert row["bid_price"] == 0.0009 and row["ask_price"] == 0.0011  # coin, unconverted
    assert row["mark_iv_pct"] == 57.29  # percent, as Deribit returns it
    assert row["underlying_price"] == 59895.06 and row["underlying_index"] == "BTC-25DEC26"
    assert row["index_price"] == 59731.73  # from estimated_delivery_price
    assert row["volume_24h"] == 0.1 and row["volume_24h_usd"] == 5.98
    assert row["source"] == "book_summary"


def test_option_quote_row_book_summary_fields_are_null() -> None:
    row = as_dict(c.OPTION_QUOTE_COLS, c.option_quote_row(OPTION_SUMMARY, 7, 3, 999))
    for col in ("bid_amount", "ask_amount", "bid_iv_pct", "ask_iv_pct"):
        assert row[col] is None


def test_option_quote_row_missing_bid_stays_null_not_zero() -> None:
    rec = {**OPTION_SUMMARY, "bid_price": None}
    row = as_dict(c.OPTION_QUOTE_COLS, c.option_quote_row(rec, 7, 3, 999))
    assert row["bid_price"] is None


def test_future_quote_row_perpetual_has_funding() -> None:
    row = as_dict(c.FUTURE_QUOTE_COLS, c.future_quote_row(PERP_SUMMARY, 210838, 3, 999))
    assert row["bid_price"] == 59733.5 and row["open_interest"] == 816792470
    assert row["funding_8h"] == 0.0 and row["current_funding"] == 0.0
    assert row["index_price"] == 59733.77


def test_future_quote_row_dated_future_has_null_funding() -> None:
    rec = {k: v for k, v in PERP_SUMMARY.items() if k not in ("funding_8h", "current_funding")}
    row = as_dict(c.FUTURE_QUOTE_COLS, c.future_quote_row(rec, 1, 3, 999))
    assert row["funding_8h"] is None and row["current_funding"] is None


def test_trade_row_optional_fields_default_to_null() -> None:
    row = as_dict(c.TRADE_COLS, c.trade_row(TRADE, 5, run_id=3))
    assert row["trade_id"] == "477685027" and row["trade_seq"] == 191
    assert row["direction"] == "sell" and row["iv_pct"] == 48.67
    assert row["liquidation"] is None and row["block_trade_id"] is None and row["combo_id"] is None


def test_trade_row_keeps_block_and_liquidation_flags() -> None:
    rec = {**TRADE, "liquidation": "T", "block_trade_id": "BLOCK-1", "combo_id": "BTC-CS-1"}
    row = as_dict(c.TRADE_COLS, c.trade_row(rec, 5, 3))
    assert (row["liquidation"], row["block_trade_id"], row["combo_id"]) == ("T", "BLOCK-1", "BTC-CS-1")


class FakeClient:
    """Returns canned trade pages and records the start_timestamp of each request."""

    def __init__(self, pages: list[dict]) -> None:
        self.pages = pages
        self.starts: list[int] = []

    def get(self, method: str, stats: RequestStats, **params):
        self.starts.append(params["start_timestamp"])
        stats.n_requests += 1
        return self.pages[len(self.starts) - 1], 0


def page(timestamps: list[int], has_more: bool) -> dict:
    return {"trades": [{"timestamp": t} for t in timestamps], "has_more": has_more}


def test_fetch_trades_restarts_at_last_timestamp_inclusive() -> None:
    client = FakeClient([page([10, 20, 30], True), page([30, 40], False)])
    trades, truncated = c.fetch_trades(client, RequestStats(), "BTC", "option", 0, 100)
    assert client.starts == [0, 30]  # second page starts AT 30, not 31: no same-ms trades skipped
    assert [t["timestamp"] for t in trades] == [10, 20, 30, 30, 40]  # repeat dropped later by PK
    assert truncated is False


def test_fetch_trades_flags_truncation_when_page_cannot_advance() -> None:
    client = FakeClient([page([50, 50, 50], True)])
    _, truncated = c.fetch_trades(client, RequestStats(), "BTC", "option", 50, 100)
    assert truncated is True


def test_fetch_trades_flags_truncation_at_page_cap(monkeypatch) -> None:
    monkeypatch.setattr(c, "MAX_TRADE_PAGES", 2)
    client = FakeClient([page([10], True), page([20], True)])
    _, truncated = c.fetch_trades(client, RequestStats(), "BTC", "option", 0, 100)
    assert truncated is True and len(client.starts) == 2


def test_fetch_trades_stops_at_deadline_after_first_page(monkeypatch) -> None:
    clock = iter([100, 200, 300])
    monkeypatch.setattr(c, "now_ms", lambda: next(clock))
    client = FakeClient([page([10], True), page([20], True), page([30], True)])
    trades, truncated = c.fetch_trades(client, RequestStats(), "BTC", "option", 0, 100, deadline_ms=200)
    assert truncated is True and len(client.starts) == 2   # page 1 always; page 2 at clock 100 < 200; stop at 200
    assert c.covered_to(trades, truncated, 0, 100) == 19  # resumes before the last fetched ms


def test_fetch_trades_past_deadline_still_fetches_one_page(monkeypatch) -> None:
    monkeypatch.setattr(c, "now_ms", lambda: 10**9)
    client = FakeClient([page([10], True)])
    _, truncated = c.fetch_trades(client, RequestStats(), "BTC", "option", 0, 100, deadline_ms=0)
    assert truncated is True and len(client.starts) == 1   # the window still advances every pass


def test_pass_plan_runs_all_snapshots_before_trades() -> None:
    plan = c.pass_plan(1_000)
    jobs = [(cur, job) for cur, job, _ in plan]
    assert jobs == [("BTC", "instruments"), ("BTC", "quotes"), ("BTC", "index"),
                    ("ETH", "instruments"), ("ETH", "quotes"), ("ETH", "index"),
                    ("BTC", "trades"), ("ETH", "trades")]
    assert plan[-1][2].keywords["deadline_ms"] == 1_000 + c.PASS_BUDGET_MS
