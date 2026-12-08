"""scripts/verify_bars_vs_raw.py: independent bar rebuild and per-second comparison. No DB or network."""
from scripts.verify_bars_vs_raw import KEYS, bar_mismatches, expected_bars


def t(tid, ts, seq, price=100.0, amount=10.0, block=None, combo=None):
    d = {"trade_id": tid, "trade_seq": seq, "timestamp": ts, "price": price, "amount": amount,
         "direction": "buy", "block_trade_id": block, "combo_id": combo, "liquidation": None}
    return tuple(d[k] for k in KEYS)


def test_expected_bars_excludes_block_and_combo_and_uses_seq_for_last() -> None:
    trades = [t("1", 1_500, 2, price=101.0), t("2", 1_500, 1, price=99.0),   # same ms: seq 2 is last
              t("3", 1_900, 3, price=500.0, combo="C1"), t("4", 2_000, 4, block="B1")]
    assert expected_bars(trades) == {1_000: (101.0, 1_500, 20.0, 2)}       # second 2000 has no on-book trade


def test_bar_mismatches_none_when_equal_and_flags_each_field() -> None:
    exp = {1_000: (101.0, 1_500, 20.0, 2), 2_000: (100.0, 2_100, 10.0, 1)}
    assert not bar_mismatches(exp, dict(exp))
    stored = {1_000: (102.0, 1_400, 30.0, 3), 3_000: (1.0, 3_000, 1.0, 1)}
    assert bar_mismatches(exp, stored) == {"last_price": 1, "last_ts": 1, "volume": 1, "n_trades": 1,
                                           "second only in API": 1, "second only in bars": 1}
