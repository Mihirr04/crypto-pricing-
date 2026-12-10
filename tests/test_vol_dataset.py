"""src/features/vol_dataset.py: trailing fits, realized vol, and no lookahead.

The no-lookahead tests rerun the whole pipeline (stage1 + trailing features) for a sample of
trades on inputs truncated to what was known at each trade's time t: option trades strictly before
t plus the trade itself, and futures bars whose last trade is at or before t. Every feature and
the target must be identical to the full run.
"""
import numpy as np
import pandas as pd
import pytest

from src.features import vol_dataset as vd
from src.features.forward import MS_PER_YEAR
from src.pricing import black76

H = 3_600_000
COMPARE = ["F", "T", "k", "iv", "delta", "baseline_atm_iv", "n_atm", "rv_24h", "iv_25c", "iv_25p",
           "rr25", "direction_sign", "target", "smile_iv", "n_smile", "smile_resid", "smile_a",
           "smile_b", "smile_c"]


# ---- trailing_fit and realized_vol against naive versions ----

def naive_fit(tq, tp, x, y, x0, window, min_side):
    out = []
    for t in tq:
        m = (tp >= t - window) & (tp < t)
        xs, ys = x[m], y[m]
        if (xs < x0).sum() < min_side or (xs >= x0).sum() < min_side:
            out.append(np.nan)
            continue
        b, a = np.polyfit(xs - x0, ys, 1)
        out.append(a)
    return np.array(out)


def test_trailing_fit_matches_naive_ols_and_excludes_t():
    rng = np.random.default_rng(0)
    tp = np.sort(rng.integers(0, 10 * H, 400))
    x = rng.normal(0, 0.2, 400)
    y = 0.5 + 0.3 * x + rng.normal(0, 0.01, 400)
    tq = np.concatenate([tp[::7], [tp[50]]])                 # includes query times equal to pool times
    got, _ = vd.trailing_fit(tq, tp, x, y, 0.0, H, 2)
    np.testing.assert_allclose(got, naive_fit(tq, tp, x, y, 0.0, H, 2), rtol=1e-9, equal_nan=True)
    assert np.isfinite(got).mean() > 0.5
    # Strictly before t: a pool point exactly at t, however extreme, does not move the fit.
    y2 = y.copy()
    y2[50] = 99.0
    a1, _ = vd.trailing_fit(tp[50:51], tp, x, y, 0.0, H, 2)
    a2, _ = vd.trailing_fit(tp[50:51], tp, x, y2, 0.0, H, 2)
    assert a1[0] == a2[0]


def test_trailing_fit_requires_both_sides():
    tp = np.array([0, 1, 2, 3], np.int64)
    a, n = vd.trailing_fit(np.array([10]), tp, np.array([-1.0, -0.5, 0.5, 0.7]),
                           np.array([1.0, 1.0, 1.0, 1.0]), 0.0, 100, 2)
    assert a[0] == pytest.approx(1.0) and n[0] == 4
    a, _ = vd.trailing_fit(np.array([10]), tp, np.array([-1.0, 0.5, 0.6, 0.7]),
                           np.ones(4), 0.0, 100, 2)
    assert np.isnan(a[0])


def naive_quad(tq, xq, tp, x, y, window, min_n):
    out = []
    for t, x0 in zip(tq, xq):
        m = (tp >= t - window) & (tp < t)
        if m.sum() < min_n or not (x[m].min() <= x0 <= x[m].max()):
            out.append(np.nan)
            continue
        out.append(np.polyval(np.polyfit(x[m], y[m], 2), x0))
    return np.array(out)


def test_trailing_quadfit_matches_naive_and_does_not_extrapolate():
    rng = np.random.default_rng(5)
    tp = np.sort(rng.integers(0, 10 * H, 600))
    x = rng.normal(0, 0.3, 600)
    y = 0.5 - 0.2 * x + 0.6 * x * x + rng.normal(0, 0.01, 600)
    idx = np.arange(0, 600, 5)
    tq, xq = tp[idx], x[idx]
    got, n = vd.trailing_quadfit(tq, xq, tp, x, y, H, 8)
    want = naive_quad(tq, xq, tp, x, y, H, 8)
    np.testing.assert_allclose(got, want, rtol=1e-7, atol=1e-9, equal_nan=True)
    assert np.isfinite(got).mean() > 0.3
    # Coefficients reproduce the prediction: smile = c0 + c1 k + c2 k^2.
    _, _, cf = vd.trailing_quadfit(tq, xq, tp, x, y, H, 8, return_coefs=True)
    np.testing.assert_allclose(cf[:, 0] + cf[:, 1] * xq + cf[:, 2] * xq ** 2, got, equal_nan=True)
    assert (np.isnan(cf[:, 0]) == np.isnan(got)).all()
    # Outside the window's k range: NaN, even with plenty of points.
    far, _ = vd.trailing_quadfit(tq[-1:], np.array([9.0]), tp, x, y, H, 8)
    assert np.isnan(far[0])
    # Strictly before t: an extreme pool point exactly at t does not move the fit.
    y2 = y.copy()
    y2[idx[-1]] = 99.0
    a, _ = vd.trailing_quadfit(tq[-1:], xq[-1:], tp, x, y2, H, 8)
    assert a[0] == got[-1] or (np.isnan(a[0]) and np.isnan(got[-1]))


def test_realized_vol_matches_naive():
    rng = np.random.default_rng(1)
    ts = np.sort(rng.integers(0, 60 * H, 20000)).astype(np.int64)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 3e-4, ts.size)))
    t = np.array([30 * H + 123, 59 * H, 10 * H], np.int64)   # last one: not enough history
    got = vd.realized_vol(t, (ts, px))
    for ti, g in zip(t[:2], got[:2]):
        marks = (ti // 300_000) * 300_000 - 300_000 * np.arange(289)
        p = np.array([px[np.searchsorted(ts, m, "right") - 1] for m in marks])
        assert g == pytest.approx(np.sqrt(365 * np.sum(np.diff(np.log(p[::-1])) ** 2)), rel=1e-10)
    assert np.isfinite(got[:2]).all()
    early = vd.realized_vol(np.array([ts[0] + H], np.int64), (ts, px))
    assert np.isnan(early[0])


# ---- no lookahead ----

def truncate(trades: pd.DataFrame, bars: pd.DataFrame, row: pd.Series):
    t = row["t"]
    tr = trades[(trades["t"] < t) | (trades["trade_id"] == row["trade_id"])]
    return tr, bars[bars["last_trade_ts_ms"] <= t]


def assert_no_lookahead(trades, bars, sample_ids):
    full = vd.build_chunk(trades, bars).set_index("trade_id")
    for tid in sample_ids:
        row = trades[trades["trade_id"] == tid].iloc[0]
        tr, br = truncate(trades, bars, row)
        part = vd.build_chunk(tr, br).set_index("trade_id")
        a = full.loc[tid, COMPARE].to_numpy(float)
        b = part.loc[tid, COMPARE].to_numpy(float)
        np.testing.assert_allclose(b, a, rtol=1e-10, atol=0, equal_nan=True, err_msg=str(tid))
        assert full.loc[tid, "drop_reason"] == part.loc[tid, "drop_reason"]


def synthetic_inputs(seed=3):
    """Two days of perpetual and one dated future bars, a SYN and an own-future option expiry."""
    rng = np.random.default_rng(seed)
    t_end = 60 * H
    n = 40000
    ts = np.sort(rng.choice(np.arange(0, t_end, 997), n, replace=False)).astype(np.int64)
    perp = 50000 * np.exp(np.cumsum(rng.normal(0, 2e-4, n)))
    E_fut, E_syn = t_end + 30 * 24 * H, t_end + 10 * 24 * H
    fut_ts = ts[::5]
    fut = perp[::5] * np.exp(0.004)
    bars = pd.concat([
        pd.DataFrame({"is_perp": True, "expiry_ms": 32503708800000, "bar_start_ms": ts // 1000 * 1000,
                      "last_price": perp, "last_trade_ts_ms": ts}),
        pd.DataFrame({"is_perp": False, "expiry_ms": E_fut, "bar_start_ms": fut_ts // 1000 * 1000,
                      "last_price": fut, "last_trade_ts_ms": fut_ts})], ignore_index=True)
    m = 1500
    tt = np.sort(rng.integers(36 * H, t_end, m)).astype(np.int64)
    expiry = np.where(rng.random(m) < 0.5, E_fut, E_syn)
    spot = perp[np.searchsorted(ts, tt, "right") - 1]
    K = np.round(spot * np.exp(rng.normal(0, 0.15, m)), -3)
    is_call = K >= spot
    T = (expiry - tt) / MS_PER_YEAR
    sig = 0.5 - 0.3 * np.log(K / spot) + rng.normal(0, 0.01, m)
    coin = black76.price(spot, K, T, sig, is_call) / spot
    trades = pd.DataFrame({
        "trade_id": [f"x{i}" for i in range(m)], "t": tt, "price": np.round(coin, 4).clip(1e-4),
        "amount": 1.0, "direction": np.where(rng.random(m) < 0.5, "buy", "sell"),
        "index_price": spot, "iv_pct": sig * 100, "instrument_name": "SYNTH",
        "option_type": np.where(is_call, "call", "put"), "strike": K, "expiry_ms": expiry})
    return trades, bars


def test_no_lookahead_synthetic():
    trades, bars = synthetic_inputs()
    full = vd.build_chunk(trades, bars)
    ok = full[full["drop_reason"] == ""]
    assert ok["baseline_atm_iv"].notna().mean() > 0.5 and ok["rr25"].notna().any()
    assert set(ok["forward_method"]) >= {"own", "interp"}
    assert ok["smile_iv"].notna().mean() > 0.3
    rng = np.random.default_rng(0)
    sample = list(rng.choice(ok["trade_id"], 25, replace=False)) + list(full["trade_id"].tail(3))
    assert_no_lookahead(trades, bars, sample)


def test_no_lookahead_real_day():
    """Same check on a real UTC day from the database (skipped if it is unreachable)."""
    try:
        from src.db.connection import connect
        conn = connect()
    except Exception:
        pytest.skip("database unreachable")
    import datetime as dt
    t0 = int(dt.datetime(2026, 6, 15, 12, tzinfo=dt.timezone.utc).timestamp() * 1000)
    with conn:
        trades, bars = vd.load_inputs(conn, "ETH", t0, t0 + 2 * H)
    assert len(trades) > 100
    full = vd.build_chunk(trades, bars)
    in_win = full[full["t"] >= t0]
    ok = in_win[in_win["drop_reason"] == ""]
    rng = np.random.default_rng(0)
    with_base = ok[ok["baseline_atm_iv"].notna()]["trade_id"]
    sample = (list(rng.choice(with_base, min(10, len(with_base)), replace=False))
              + list(rng.choice(in_win["trade_id"], 10, replace=False)))
    assert_no_lookahead(trades, bars, sample)


def test_own_trade_never_enters_its_baseline():
    # Truncation keeps the trade itself, so leakage of its own IV needs a separate check:
    # changing its price must change its iv and target but not its baseline or RR.
    trades, bars = synthetic_inputs()
    full = vd.build_chunk(trades, bars).set_index("trade_id")
    ok = full[(full["drop_reason"] == "") & full["baseline_atm_iv"].notna()]
    for tid in ok.index[::60]:
        tr = trades.copy()
        tr.loc[tr["trade_id"] == tid, "price"] *= 1.3
        alt = vd.build_chunk(tr, bars).set_index("trade_id")
        if alt.loc[tid, "drop_reason"] != "":
            continue
        assert alt.loc[tid, "iv"] != full.loc[tid, "iv"]
        cols = ["baseline_atm_iv", "rr25", "smile_iv"]
        np.testing.assert_array_equal(alt.loc[tid, cols].to_numpy(float),
                                      full.loc[tid, cols].to_numpy(float))
