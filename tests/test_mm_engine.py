"""Tests for the Phase 4 replay engine (src/mm/engine.py)."""
import numpy as np
import pandas as pd
import pytest

from src.mm import engine as en
from src.pricing import black76 as b76

DAY = 86_400_000
T0 = 1_767_225_600_000            # 2026-01-01 00:00 UTC
EXP = T0 + 30 * DAY + 8 * 3_600_000


# ---------- fill rule ----------

def test_taker_buy_at_or_through_ask_fills_at_our_ask():
    qty, px = en.fill([1, 1, 1], [0.0105, 0.0100, 0.0099], [0.009] * 3, [0.0100] * 3, [1.0] * 3, [0.3, 5.0, 5.0])
    assert qty.tolist() == [-0.3, -1.0, 0.0]          # through, at, below our ask
    assert px[0] == px[1] == 0.0100 and np.isnan(px[2])


def test_taker_sell_fills_bid_and_haircut():
    qty, px = en.fill([-1, -1], [0.0089, 0.0091], [0.009, 0.009], [0.01, 0.01], [10.0, 10.0], [4.0, 4.0], haircut=0.5)
    assert qty.tolist() == [2.0, 0.0] and px[0] == 0.009


def test_no_bid_below_one_tick_and_tick_rounding():
    bid, ask = en.quotes([0.00012, 0.0062], [0.01, 0.01], 1.0)       # h = 0.0001 coin
    assert np.isnan(bid[0]) and ask[0] == pytest.approx(0.0003)
    assert bid[1] == pytest.approx(0.0060) and ask[1] == pytest.approx(0.0065)   # 0.0005 tick above 0.005


# ---------- no lookahead ----------

def test_no_lookahead_assertion():
    en.check_no_lookahead([10, 20], [5, 19], ["2026-01", "2026-01"], ["2026-01", "2026-01"])
    with pytest.raises(AssertionError):
        en.check_no_lookahead([10, 20], [5, 20])                      # trained up to the event itself
    with pytest.raises(AssertionError):
        en.check_no_lookahead([10], [5], ["2026-02"], ["2026-01"])    # prediction from another fold
    with pytest.raises(AssertionError):
        en.check_no_lookahead([10], [np.nan])                         # no training end recorded


# ---------- inverse delta ----------

def test_inverse_delta_correction_hand_example():
    """Sell one call for its premium: D = -Delta_B76 + V_c, and D = dW/dF of W = F (C + n V_c(F))."""
    F, K, T, iv = 100_000.0, 110_000.0, 0.1, 0.6
    Vc = b76.price(F, K, T, iv, True) / F
    d = b76.delta(F, K, T, iv, True)
    D = en.book_delta(cash=Vc, inv=0.0, n=np.array([-1.0]), delta=np.array([d]))
    assert D == pytest.approx(-d + Vc)
    W = lambda f: f * (Vc - b76.price(f, K, T, iv, True) / f)
    assert D == pytest.approx((W(F + 1) - W(F - 1)) / 2, rel=1e-5)
    # a long inverse perpetual of N USD bought at P adds N / P: W = N (F / P - 1)
    assert en.book_delta(0.0, 1000 / 100_000, np.array([]), np.array([])) == pytest.approx(0.01)


# ---------- limits, hedging, settlement, P&L lines ----------

def test_risk_allowed_blocks_only_risk_adding_side():
    assert not en.risk_allowed(4.8, 0.5, 5.0)       # adds beyond the limit
    assert en.risk_allowed(4.8, -0.5, 5.0)          # reduces exposure
    assert en.risk_allowed(5.5, -0.2, 5.0)          # already beyond, but reducing
    assert not en.risk_allowed(-4.9, -0.2, 5.0)


def test_hedge_size_band():
    assert en.hedge_size(0.4, 0.5, 100_000, 10) == 0.0
    assert en.hedge_size(0.73, 0.5, 100_000, 10) == -73_000.0
    assert en.hedge_size(-6.04, 5.0, 3_000, 1) == 18_120.0


def test_settlement_payoff():
    p = en.settlement_payoff([90_000, 110_000, 110_000], [True, True, False], 100_000)
    assert p == pytest.approx([0.1, 0.0, 0.1])


class FlatMarker:
    """Marking model with a constant IV and forward = perpetual price."""
    def __init__(self, iv): self.v = iv
    def iv(self, ccy, expiry, K, tau, p):
        K = np.asarray(K, float)
        return np.full(K.shape, self.v), np.full(K.shape, float(p))


def events(rows):
    base = dict(currency="BTC", instrument_name="BTC-X-C", expiry_ms=EXP, K=110_000.0, is_call=True,
                F0=100_000.0, smile_iv=0.6, score_gbm_qt=np.nan, qt_thr=np.nan, iv_60=0.6, F_60m=100_000.0,
                F_60s=100_000.0, p0=100_000.0)
    df = pd.DataFrame([{**base, **r} for r in rows])
    df["T"] = (df["expiry_ms"] - df["t"]) / en.YEAR_MS
    return df


def replay(ev, s=en.Settings(), price=100_000.0, delivery=None, fv=None):
    perp = {"BTC": (np.array([T0 - DAY, T0 + 400 * DAY]), np.array([price, price]))}
    if fv is None:
        fv = en.coin_value(ev["F0"], ev["K"], ev["T"], ev["smile_iv"], ev["is_call"])
    return en.Replay(ev, np.asarray(fv, float), s, perp, FlatMarker(0.6), delivery or {})


def test_vega_limit_blocks_adding_side_only():
    # five taker buys (we sell 1 each) then a taker sell (we buy): limit allows about 2 contracts of vega
    vega1 = b76.vega(100_000.0, 110_000.0, (EXP - T0) / en.YEAR_MS, 0.6, per_vol_point=True)
    s = en.Settings(vega_limit={"BTC": 2.5 * vega1, "ETH": 1e9})
    rows = [dict(t=T0 + 3_600_000 + i * 1000, side=1, price=1.0, amount=1.0) for i in range(5)]
    rows.append(dict(t=T0 + 3_600_000 + 9000, side=-1, price=0.0001, amount=1.0))
    r = replay(events(rows), s)
    r.run(T0 + DAY)
    acc = r.acc["BTC"]
    assert r.blocked["vega"] == 3 and acc.n.sum() == pytest.approx(-1.0)     # 2 sold, 3 blocked, 1 bought back


def test_hedge_triggers_outside_band():
    rows = [dict(t=T0 + 3_600_000, side=1, price=1.0, amount=1.0, K=100_000.0)]   # sell 1 ATM call, delta ~0.5
    s = en.Settings(band={"BTC": 0.3, "ETH": 5.0})
    r = replay(events(rows), s)
    r.run(T0 + 3_600_000 + 1000)
    a = r.acc["BTC"]
    D, _ = a.greeks(T0 + 3_600_000, 100_000.0)
    assert r.n_hedges == 1 and a.N > 0 and abs(D) < 1e-3   # contract rounding and the fee only
    r2 = replay(events(rows), en.Settings(band={"BTC": 0.9, "ETH": 5.0}))
    r2.run(T0 + 3_600_000 + 1000)
    assert r2.n_hedges == 0


def test_expiry_settlement_pays_coin_and_closes():
    rows = [dict(t=T0 + 3_600_000, side=-1, price=0.0001, amount=1.0, K=90_000.0)]  # we buy 1 ITM call
    r = replay(events(rows), en.Settings(band={"BTC": 1e9, "ETH": 1e9}), delivery={("BTC", EXP): 100_000.0})
    r.run(T0 + 3_600_000 + 1)
    cash_before = r.acc["BTC"].cash
    r.clock(T0 + 3_600_000 + 1, EXP + 60_000)
    a = r.acc["BTC"]
    assert a.n.sum() == 0 and not len(a.open)
    assert a.cash - cash_before == pytest.approx(0.1 - 0.00015)               # payoff minus delivery fee


def test_pnl_lines_sum_to_total_and_residual_small_in_static_market():
    rows = [dict(t=T0 + DAY - 60_000, side=1, price=1.0, amount=1.0)]          # fill one minute before 00:00
    r = replay(events(rows), en.Settings(band={"BTC": 1e9, "ETH": 1e9}))
    r.run(T0 + DAY)
    lines, daily = r.summary()
    dec = en.decompose(lines, daily)
    assert sum(dec[k] for k in ("spread", "adverse", "hedging", "fees", "residual")) == pytest.approx(dec["total"])
    assert dec["spread"] > 0 and dec["fees"] < 0
    assert abs(dec["residual"]) < 0.01 * dec["spread"]                        # only one minute of theta


def test_hedging_cost_is_tick_plus_fee_for_both_signs():
    for side, K in ((1, 100_000.0), (-1, 100_000.0)):                         # we sell, or buy, an ATM call
        rows = [dict(t=T0 + 3_600_000, side=side, price=1.0 if side > 0 else 0.0001, amount=1.0, K=K)]
        r = replay(events(rows), en.Settings(band={"BTC": 0.3, "ETH": 5.0}))
        r.run(T0 + 3_600_000 + 1000)
        h = [x for x in r.lines if x[2] == "hedge"]
        dN = abs(r.acc["BTC"].N)
        expected = dN * (0.00035 + 0.5 / 100_000.5)                       # USD: fee + one tick
        assert len(h) == 1 and h[0][5] == pytest.approx(-expected, rel=1e-4)
