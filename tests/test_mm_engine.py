"""Tests for the Phase 4 replay engine (src/mm/engine.py)."""
from dataclasses import replace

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


def replay(ev, s=en.BASE0, price=100_000.0, delivery=None, fv=None, perp=None, risk=None, funding=None):
    if perp is None:
        perp = {"BTC": (np.array([T0 - DAY, T0 + 400 * DAY]), np.array([price, price]))}
    if fv is None:
        fv = en.coin_value(ev["F0"], ev["K"], ev["T"], ev["smile_iv"], ev["is_call"])
    return en.Replay(ev, np.asarray(fv, float), s, perp, FlatMarker(0.6), delivery or {}, risk, funding)


def test_vega_limit_blocks_adding_side_only():
    # five taker buys (we sell 1 each) then a taker sell (we buy): limit allows about 2 contracts of vega
    vega1 = b76.vega(100_000.0, 110_000.0, (EXP - T0) / en.YEAR_MS, 0.6, per_vol_point=True)
    s = replace(en.BASE0, vega_limit={"BTC": 2.5 * vega1, "ETH": 1e9})
    rows = [dict(t=T0 + 3_600_000 + i * 1000, side=1, price=1.0, amount=1.0) for i in range(5)]
    rows.append(dict(t=T0 + 3_600_000 + 9000, side=-1, price=0.0001, amount=1.0))
    r = replay(events(rows), s)
    r.run(T0 + DAY)
    acc = r.acc["BTC"]
    assert r.blocked["vega"] == 3 and acc.n.sum() == pytest.approx(-1.0)     # 2 sold, 3 blocked, 1 bought back


def test_hedge_triggers_outside_band():
    rows = [dict(t=T0 + 3_600_000, side=1, price=1.0, amount=1.0, K=100_000.0)]   # sell 1 ATM call, delta ~0.5
    s = replace(en.BASE0, band={"BTC": 0.3, "ETH": 5.0})
    r = replay(events(rows), s)
    r.run(T0 + 3_600_000 + 1000)
    a = r.acc["BTC"]
    D, _ = a.greeks(T0 + 3_600_000, 100_000.0)
    assert r.n_hedges == 1 and a.N > 0 and abs(D) < 1e-3   # contract rounding and the fee only
    r2 = replay(events(rows), replace(en.BASE0, band={"BTC": 0.9, "ETH": 5.0}))
    r2.run(T0 + 3_600_000 + 1000)
    assert r2.n_hedges == 0


def test_expiry_settlement_pays_coin_and_closes():
    rows = [dict(t=T0 + 3_600_000, side=-1, price=0.0001, amount=1.0, K=90_000.0)]  # we buy 1 ITM call
    r = replay(events(rows), replace(en.BASE0, band={"BTC": 1e9, "ETH": 1e9}), delivery={("BTC", EXP): 100_000.0})
    r.run(T0 + 3_600_000 + 1)
    cash_before = r.acc["BTC"].cash
    r.clock(T0 + 3_600_000 + 1, EXP + 60_000)
    a = r.acc["BTC"]
    assert a.n.sum() == 0 and not len(a.open)
    assert a.cash - cash_before == pytest.approx(0.1 - 0.00015)               # payoff minus delivery fee


def test_pnl_lines_sum_to_total_and_residual_small_in_static_market():
    rows = [dict(t=T0 + DAY - 60_000, side=1, price=1.0, amount=1.0)]          # fill one minute before 00:00
    r = replay(events(rows), replace(en.BASE0, band={"BTC": 1e9, "ETH": 1e9}))
    r.run(T0 + DAY)
    lines, daily = r.summary()
    dec = en.decompose(lines, daily)
    assert sum(dec[k] for k in ("spread", "adverse", "hedging", "fees", "funding", "residual")) == pytest.approx(dec["total"])
    assert dec["spread"] > 0 and dec["fees"] < 0
    assert abs(dec["residual"]) < 0.01 * dec["spread"]                        # only one minute of theta


def test_hedging_cost_is_tick_plus_fee_for_both_signs():
    for side, K in ((1, 100_000.0), (-1, 100_000.0)):                         # we sell, or buy, an ATM call
        rows = [dict(t=T0 + 3_600_000, side=side, price=1.0 if side > 0 else 0.0001, amount=1.0, K=K)]
        r = replay(events(rows), replace(en.BASE0, band={"BTC": 0.3, "ETH": 5.0}))
        r.run(T0 + 3_600_000 + 1000)
        h = [x for x in r.lines if x[2] == "hedge"]
        dN = abs(r.acc["BTC"].N)
        expected = dN * (0.00035 + 0.5 / 100_000.5)                       # USD: fee + one tick
        assert len(h) == 1 and h[0][5] == pytest.approx(-expected, rel=1e-4)


# ---------- iteration 1: skew, ramp, gamma limit, band, funding, random control, residual split ----------

def risk_frame(s2=0.0, vv2=2.25, days=3):
    return pd.DataFrame({"currency": "BTC", "day_ms": [T0 + d * DAY for d in range(days)], "s2": s2, "volvol2": vv2})


def preload(r, n, K_idx=0, iv=0.6):
    a = r.acc["BTC"]
    a.n[K_idx] = n
    a.iv[K_idx], a.ratio[K_idx] = iv, 1.0
    a.refresh_open()
    return a


def test_reservation_shift_rule_and_sign():
    gam = en.risk_aversion(20_000.0, 2.25, 1.0)
    # at full vega usage the vega term equals one vol point of the option's vega (USD)
    assert en.reservation_shift(gam, 1e5, 0.0, 2.25, 1.0, 0.0, 0.0, 50.0, 0.0, 0.0, 20_000.0) == pytest.approx(50.0)
    # short-vega book: negative shift, the reservation price rises, so we buy more readily
    assert en.reservation_shift(gam, 1e5, 0.0, 2.25, 1.0, 0.0, 0.0, 50.0, 0.0, 0.0, -10_000.0) == pytest.approx(-25.0)
    # long delta book and a positive-delta option: positive shift (sell it)
    assert en.reservation_shift(gam, 1e5, 4e-4, 2.25, 1.0, 0.5, 0.0, 0.0, 2.0, 0.0, 0.0) > 0
    bid0, ask0 = en.quotes([0.05], [0.01], 1.0)
    bid1, ask1 = en.quotes([0.05], [0.01], 1.0, shift=[0.0001])
    assert bid1[0] < bid0[0] + 1e-12 and ask1[0] <= ask0[0]


def test_skew_makes_the_risk_reducing_fill_happen():
    """Book short 20 ATM calls with V at the vega limit: the shift is -h (one half-spread), so a
    taker sell one tick above the unskewed bid fills our (higher) bid; without skew it does not."""
    rows = [dict(t=T0 + 3_600_000, side=-1, price=0.0, amount=1.0, K=100_000.0)]
    ev = events(rows)
    fv = en.coin_value(ev["F0"], ev["K"], ev["T"], ev["smile_iv"], ev["is_call"])
    vega_coin = b76.vega(100_000.0, 100_000.0, ev["T"].iloc[0], 0.6) / 100_000.0
    bid0, _ = en.quotes(fv, [vega_coin], 1.0)
    ev["price"] = bid0[0] + 0.0005                                    # one tick above the unskewed bid
    V = 20 * b76.vega(100_000.0, 100_000.0, ev["T"].iloc[0], 0.6, per_vol_point=True)
    common = dict(band={"BTC": 1e9, "ETH": 1e9}, vega_limit={"BTC": V, "ETH": 1e9}, delta_limit={"BTC": 1e9, "ETH": 1e9})
    r0 = replay(ev, replace(en.BASE0, **common))
    preload(r0, -20.0)
    r0.run(T0 + 3_600_000 + 1)
    assert len(r0.fills) == 0
    r1 = replay(ev, replace(en.BASE0, skew=True, **common), risk=risk_frame())
    preload(r1, -20.0)
    r1.run(T0 + 3_600_000 + 1)
    assert len(r1.fills) == 1 and r1.acc["BTC"].n[0] == pytest.approx(-19.0)


def test_size_scale_linear_ramp_on_adding_side_only():
    assert en.size_scale(0.4, 1.0, 0.5) == 1.0
    assert en.size_scale(0.75, 1.0, 0.5) == pytest.approx(0.5)
    assert en.size_scale(-0.75, -1.0, 0.5) == pytest.approx(0.5)
    assert en.size_scale(-0.75, 1.0, 0.5) == 1.0                    # reducing
    assert en.size_scale(1.2, 1.0, 0.5) == 0.0


def test_gamma_limit_blocks_adding_side_only():
    g1 = 0.01 * 100_000.0 * b76.gamma(100_000.0, 100_000.0, (EXP - T0) / en.YEAR_MS, 0.6)
    s = replace(en.BASE0, gamma_limit={"BTC": 1.5 * g1, "ETH": 1e9}, band={"BTC": 1e9, "ETH": 1e9})
    rows = [dict(t=T0 + 3_600_000 + i * 1000, side=1, price=1.0, amount=1.0, K=100_000.0) for i in range(3)]
    rows.append(dict(t=T0 + 3_600_000 + 9000, side=-1, price=0.0001, amount=1.0, K=100_000.0))
    r = replay(events(rows), s)
    r.run(T0 + DAY)
    assert r.blocked["gamma"] == 2 and r.acc["BTC"].n.sum() == pytest.approx(0.0)   # sold 1, 2 blocked, bought 1


def test_ww_band_hand_example_and_hedge_to_edge():
    H = en.ww_band(5e-3, 1e5, 4e-4, 1.25e-5)
    assert H == pytest.approx(120 ** (1 / 3))                        # 3 x 4e-4 x 1e5 x 2.5e-5 / 2.5e-5
    assert en.ww_band(1e-2, 1e5, 4e-4, 1.25e-5) == pytest.approx(H * 2 ** (2 / 3))
    assert en.hedge_size(3.0, 2.0, 1e5, 10, to_edge=True) == -100_000.0   # back to D = 2, not 0
    assert en.hedge_size(1.9, 2.0, 1e5, 10, to_edge=True) == 0.0


def test_funding_long_perp_pays_positive_rate():
    rows = [dict(t=T0 + 3_600_000, side=1, price=1e-9, amount=1.0)]          # never fills
    hours = T0 + np.arange(1, 49) * 3_600_000
    s = replace(en.BASE0, funding=True, band={"BTC": 1e9, "ETH": 1e9})
    r = replay(events(rows), s, funding={"BTC": (hours, np.full(len(hours), 1e-4))})
    a = r.acc["BTC"]
    a.N, a.inv = 100_000.0, 1.0                                   # long 100,000 USD bought at 100,000
    r.run(T0 + DAY)
    lines, daily = r.summary()
    assert lines["funding"].sum() == pytest.approx(-100_000.0 * 1e-4 * 24, rel=1e-6)
    dec = en.decompose(lines, daily)
    assert dec["funding"] == pytest.approx(dec["total"], rel=1e-6)   # flat price: funding is all of it


def test_random_flags_match_overlay_counts_and_seed():
    month = np.array(["2026-02"] * 6 + ["2026-03"] * 6)
    ccy = np.array(["BTC", "ETH"] * 6)
    flag = np.array([1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0], bool)
    f0 = en.random_flags(month, ccy, flag, 0)
    for m in ("2026-02", "2026-03"):
        for c in ("BTC", "ETH"):
            sel = (month == m) & (ccy == c)
            assert f0[sel].sum() == flag[sel].sum()
    assert (en.random_flags(month, ccy, flag, 0) == f0).all()


def test_delta_checked_at_events_between_minute_ticks():
    """Long one ATM call hedged to D ~ 0; the price jumps 10% between minute ticks; the next order
    (which cannot fill) triggers the hedge before the next minute tick."""
    t_jump, t_ev = T0 + 3_600_000 + 10_000, T0 + 3_600_000 + 20_000
    perp = {"BTC": (np.array([T0 - DAY, t_jump]), np.array([100_000.0, 110_000.0]))}
    rows = [dict(t=t_ev, side=1, price=1e-9, amount=1.0, K=100_000.0, p0=110_000.0)]
    r = replay(events(rows), replace(en.BASE0, band={"BTC": 0.1, "ETH": 5.0}), perp=perp)
    a = preload(r, 1.0)
    d = b76.delta(100_000.0, 100_000.0, (EXP - T0) / en.YEAR_MS, 0.6, True)
    a.inv, a.N = -d, -d * 100_000.0
    r.run(t_ev)
    assert r.n_event_hedges == 1 and r.n_hedges == 1


def test_residual_split_explains_a_moving_market():
    """Sell one ATM call, no hedging, the price ramps 3% over the day: delta + gamma + theta explain
    the residual up to discretisation (unexplained < 2% of their gross size)."""
    t_fill = T0 + 3_600_000
    tt = np.r_[T0 - DAY, np.arange(t_fill + 120_000, T0 + DAY + 1, 60_000)]
    pp = np.r_[100_000.0, np.linspace(100_000.0, 103_000.0, len(tt) - 1)]
    rows = [dict(t=t_fill, side=1, price=1.0, amount=1.0, K=100_000.0)]
    r = replay(events(rows), replace(en.BASE0, band={"BTC": 1e9, "ETH": 1e9}), perp={"BTC": (tt, pp)})
    r.run(T0 + DAY)
    lines, daily = r.summary()
    dec = en.decompose(lines, daily)
    parts = [dec[f"res_{k}"] for k in en.SPLIT] + [dec["res_unexplained"]]
    assert sum(parts) == pytest.approx(dec["residual"])
    gross = abs(dec["res_delta"]) + abs(dec["res_gamma"]) + abs(dec["res_theta"])
    assert dec["res_gamma"] < 0 and dec["res_theta"] > 0                  # short gamma, long theta
    assert abs(dec["res_unexplained"]) < 0.02 * gross


def test_fused_greeks_match_pricing_module():
    rng = np.random.default_rng(0)
    F = rng.uniform(50_000, 150_000, 500)
    K = F * np.exp(rng.normal(0, 0.3, 500))
    T = rng.uniform(1 / 365, 1.0, 500)
    iv = rng.uniform(0.2, 1.5, 500)
    c = rng.random(500) < 0.5
    g = en.greeks_b76(F, K, T, iv, c)
    assert np.allclose(g["price"], b76.price(F, K, T, iv, c), rtol=1e-10, atol=1e-8)
    assert np.allclose(g["delta"], b76.delta(F, K, T, iv, c), rtol=1e-10, atol=1e-12)
    assert np.allclose(g["gamma"], b76.gamma(F, K, T, iv), rtol=1e-10)
    assert np.allclose(g["vega_vp"], b76.vega(F, K, T, iv, per_vol_point=True), rtol=1e-10)
    assert np.allclose(g["theta"], b76.theta(F, K, T, iv, c), rtol=1e-10)


# ---------- iteration 2: unwinding and short expiries ----------

def test_unwind_ticks_rule():
    assert en.unwind_ticks((0.3, 0.2, 0.9), (1, 1, 1), 0.1, 10) == 0          # nothing breached
    assert en.unwind_ticks((0.3, 0.2, 1.25), (1, 1, -1), 0.1, 10) == 3        # 25% beyond: 3 ticks
    assert en.unwind_ticks((0.3, 0.2, -1.04), (1, 1, 1), 0.1, 10) == 1        # any breach: at least 1
    assert en.unwind_ticks((0.3, 0.2, 2.5), (1, 1, -1), 0.1, 10) == 10        # capped
    assert en.unwind_ticks((0.3, 1.5, 1.25), (1, -1, 1), 0.1, 10) == -1       # adds to a breached vega
    assert en.unwind_ticks((0.3, 1.5, 0.5), (1, 0, 1), 0.1, 10) == 0          # no effect on the breach


def test_unwind_improves_the_reducing_quote_and_drops_the_adding_side():
    """Short 20 ATM calls with vega at 125% of the limit: a taker sell 2 ticks above our normal bid
    fills at our bid improved by 3 ticks; a taker buy (we would sell more vega) is not quoted."""
    rows = [dict(t=T0 + 3_600_000, side=-1, price=0.0, amount=1.0, K=100_000.0),
            dict(t=T0 + 3_600_000 + 1000, side=1, price=1.0, amount=1.0, K=100_000.0)]
    ev = events(rows)
    fv = en.coin_value(ev["F0"], ev["K"], ev["T"], ev["smile_iv"], ev["is_call"])
    vega_coin = b76.vega(100_000.0, 100_000.0, ev["T"].iloc[0], 0.6) / 100_000.0
    bid0, _ = en.quotes(fv[:1], [vega_coin], 1.0)
    ev.loc[0, "price"] = bid0[0] + 2 * 0.0005
    V = 20 * b76.vega(100_000.0, 100_000.0, ev["T"].iloc[0], 0.6, per_vol_point=True)
    s = replace(en.BASE0, unwind=True, band={"BTC": 1e9, "ETH": 1e9}, delta_limit={"BTC": 1e9, "ETH": 1e9},
                vega_limit={"BTC": V / 1.25, "ETH": 1e9})
    r = replay(ev, s)
    preload(r, -20.0)
    r.run(T0 + 3_600_000 + 2000)
    assert [j for j, *_ in r.fill_rec] == [0] and r.blocked["unwind_side"] == 1
    assert r.fill_rec[0][2] == pytest.approx(bid0[0] + 3 * 0.0005)


def test_no_adding_in_expiries_under_three_days():
    near = T0 + 2 * DAY
    rows = [dict(t=T0 + 3_600_000, side=1, price=1.0, amount=1.0, K=100_000.0, expiry_ms=near),
            dict(t=T0 + 3_600_000 + 1000, side=-1, price=0.0001, amount=1.0, K=100_000.0, expiry_ms=near)]
    s = replace(en.BASE0, min_T_add_days=3.0, band={"BTC": 1e9, "ETH": 1e9})
    r = replay(events(rows), s)
    a = preload(r, -1.0)                                  # already short 1: buying back is allowed
    r.run(T0 + 3_600_000 + 2000)
    assert r.blocked["short_T"] == 1 and a.n[0] == pytest.approx(0.0)


def test_prior_mark_is_strictly_before_and_fresh():
    from src.mm import data as md
    ev = pd.DataFrame({"currency": ["BTC"] * 4, "expiry_ms": [EXP] * 4, "K": [100_000.0, 100_000.0, 100_000.0, 90_000.0],
                       "t": [T0 + 1000, T0 + 2000, T0 + 2000 + 2 * 3_600_000, T0 + 5000]})
    marks = pd.DataFrame({"currency": ["BTC"] * 3, "expiry_ms": [EXP] * 3, "K": [100_000.0, 100_000.0, 90_000.0],
                          "t": [T0 + 1000, T0 + 1500, T0 + 5000], "mark_iv": [0.50, 0.55, 0.70]})
    out = md.prior_mark(ev, marks)
    assert np.isnan(out["mark_iv_prior"].iloc[0])          # only a mark at the order's own time
    assert out["mark_iv_prior"].iloc[1] == pytest.approx(0.55)
    assert np.isnan(out["mark_iv_prior"].iloc[2])          # latest mark older than 1 h
    assert np.isnan(out["mark_iv_prior"].iloc[3])          # other strike's mark at the same ms excluded
