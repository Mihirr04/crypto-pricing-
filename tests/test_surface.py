"""Unit tests for src/pricing/surface.py."""
import numpy as np
import pandas as pd
import pytest

from src.pricing import black76
from src.pricing import surface as sf


def test_interp_no_extrap():
    x, y = np.array([0.2, -0.1, 0.1]), np.array([3.0, 0.0, 2.0])
    out = sf.interp_no_extrap(x, y, np.array([-0.2, -0.1, 0.0, 0.15, 0.2, 0.3]))
    np.testing.assert_allclose(out[1:5], [0.0, 1.0, 2.5, 3.0])
    assert np.isnan(out[0]) and np.isnan(out[5])
    assert np.isnan(sf.interp_no_extrap([1.0], [1.0], 1.0))


def test_atm_iv_linear_between_neighbours():
    assert sf.atm_iv(np.array([-0.1, 0.1, 0.3]), np.array([0.6, 0.5, 0.55])) == pytest.approx(0.55)
    assert np.isnan(sf.atm_iv(np.array([0.05, 0.1]), np.array([0.5, 0.5])))


def test_iv_at_delta():
    d, v = np.array([0.4, 0.3, 0.2, 0.1]), np.array([0.50, 0.52, 0.54, 0.56])
    assert sf.iv_at_delta(d, v, 0.25) == pytest.approx(0.53)
    assert np.isnan(sf.iv_at_delta(d, v, 0.05))                       # not bracketed
    assert np.isnan(sf.iv_at_delta(np.array([0.3, 0.3]), v[:2], 0.3))  # not strictly monotone


def make_clean(sigma_fn, T_days=(7, 30, 90), F=100.0):
    rows = []
    for td in T_days:
        T = td / 365
        for K in np.linspace(60, 160, 41):
            call = K >= F
            s = sigma_fn(np.log(K / F), T)
            rows.append({"expiry": pd.Timestamp("2027-01-01", tz="UTC") + pd.Timedelta(days=td),
                         "T": T, "option_type": "call" if call else "put", "K": K, "F": F,
                         "log_moneyness": np.log(K / F), "mid_iv": s, "bid_iv": s - 0.01,
                         "ask_iv": s + 0.01, "delta": black76.delta(F, K, T, s, call)})
    return pd.DataFrame(rows)


def test_flat_smile_metrics():
    m = sf.expiry_metrics(make_clean(lambda k, T: 0.5))
    np.testing.assert_allclose(m[["atm_iv", "iv_25c", "iv_25p"]].to_numpy(), 0.5, atol=1e-12)
    np.testing.assert_allclose(m[["rr25", "bf25"]].to_numpy(), 0.0, atol=1e-12)


def test_skew_signs():
    # Put skew (IV falls with k) -> RR25 < 0; convex smile -> BF25 > 0. (A smile symmetric in k
    # is not symmetric in delta, since d1 carries sigma^2 T / 2, so RR25 is not checked there.)
    m = sf.expiry_metrics(make_clean(lambda k, T: 0.5 - 0.2 * k))
    assert (m["rr25"] < 0).all()
    m2 = sf.expiry_metrics(make_clean(lambda k, T: 0.5 + 0.8 * k * k))
    assert (m2["bf25"] > 0).all()


def test_calendar_no_violation_for_flat_vol():
    grid = sf.total_variance_grid(make_clean(lambda k, T: 0.5), np.linspace(-0.2, 0.2, 9))
    assert sf.calendar_violations(grid).empty


def test_calendar_violation_detected_and_classified():
    # 30-day vol far below 7-day vol: w(30d) = 0.2^2*30/365 < w(7d) = 0.9^2*7/365 -> violation.
    vol = {7: 0.9, 30: 0.2, 90: 0.6}
    clean = make_clean(lambda k, T: vol[round(T * 365)])
    v = sf.calendar_violations(sf.total_variance_grid(clean, np.array([0.0])))
    assert len(v) == 1
    r = v.iloc[0]
    assert (round(r["T1_days"]), round(r["T2_days"])) == (7, 30)
    assert r["dw"] < 0 and bool(r["executable"])

    # Small violation inside the bid/ask band -> not executable.
    vol2 = {7: 0.5, 30: 0.5 * np.sqrt(7 / 30) * 0.99, 90: 0.6}
    v2 = sf.calendar_violations(sf.total_variance_grid(make_clean(lambda k, T: vol2[round(T * 365)]),
                                                       np.array([0.0])))
    assert len(v2) == 1 and not bool(v2.iloc[0]["executable"])


def one_expiry(sigma_fn, T_days=30, F=100.0, width=0.01):
    clean = make_clean(lambda k, T: sigma_fn(k), T_days=(T_days,), F=F)
    clean["mid_iv"] = [sigma_fn(k) for k in clean["log_moneyness"]]
    clean["bid_iv"], clean["ask_iv"] = clean["mid_iv"] - width, clean["mid_iv"] + width
    return clean


def test_butterfly_known_value_flat_vol():
    # Hand check against Black-76 for one triplet, uneven spacing (K = 90, 100, 120).
    g = one_expiry(lambda k: 0.5)
    g = g[g["K"].isin([90.0, 100.0, 120.0])]
    t = sf.butterfly_triplets(g).iloc[0]
    T = 30 / 365
    c = [black76.price(100.0, K, T, 0.5, True) for K in (90.0, 100.0, 120.0)]
    assert t["lam"] == pytest.approx(2 / 3)
    assert t["b_mid"] == pytest.approx(2 / 3 * c[0] + 1 / 3 * c[2] - c[1])
    assert t["b_mid"] > 0


@pytest.mark.parametrize("sigma_fn", [lambda k: 0.5, lambda k: 0.5 - 0.2 * k + 0.8 * k * k])
def test_butterfly_no_violation_for_smooth_smiles(sigma_fn):
    t = sf.butterfly_triplets(one_expiry(sigma_fn))
    assert len(t) == 41 - 2 and (t["b_mid"] > 0).all() and (t["b_exec"] > 0).all()


def test_butterfly_spike_detected_and_classified():
    spike = lambda width: one_expiry(lambda k: 0.5 + (0.15 if abs(k) < 1e-9 else 0.0), width=width)
    t = sf.butterfly_triplets(spike(0.01))
    bad = t[t["b_mid"] < 0]
    assert list(bad["K2"]) == [100.0]              # only the triplet centred on the spike
    assert (bad["b_exec"] < 0).all()               # 15 vol spike vs 1 vol half-width: executable
    t_wide = sf.butterfly_triplets(spike(0.30))
    assert (t_wide.loc[t_wide["K2"] == 100.0, "b_mid"] < 0).all()
    assert (t_wide["b_exec"] >= 0).all()           # same mid violation, inside a wide market


def test_butterfly_nan_ask_gives_nan_exec_and_short_input():
    g = one_expiry(lambda k: 0.5)
    g.loc[g["K"] == 60.0, "ask_iv"] = np.nan
    t = sf.butterfly_triplets(g)
    assert np.isnan(t.iloc[0]["b_exec"]) and np.isfinite(t.iloc[1:]["b_exec"]).all()
    assert sf.butterfly_triplets(g.head(2)).empty


def test_tick_coin_schedule():
    np.testing.assert_allclose(sf.tick_coin([0.0001, 0.0049, 0.005, 0.2]),
                               [0.0001, 0.0001, 0.0005, 0.0005])


def test_butterfly_tick_tolerance():
    g = one_expiry(lambda k: 0.5)
    g = g[g["K"].isin([90.0, 100.0, 120.0])].copy()
    assert np.isnan(sf.butterfly_triplets(g).iloc[0]["tol_tick"])   # no coin mid column
    g["mid"] = [0.12, 0.004, 0.003]                                   # ticks 0.0005, 0.0001, 0.0001
    t = sf.butterfly_triplets(g).iloc[0]
    assert t["tol_tick"] == pytest.approx(0.5 * 100.0 * (2 / 3 * 0.0005 + 0.0001 + 1 / 3 * 0.0001))


def test_monotonicity_known_value_and_tick():
    g = one_expiry(lambda k: 0.5)
    g = g[g["K"].isin([90.0, 120.0])].copy()
    g["mid"] = [0.12, 0.003]                                          # ticks 0.0005, 0.0001
    t = sf.monotonicity_pairs(g).iloc[0]
    T = 30 / 365
    c90, c120 = (black76.price(100.0, K, T, 0.5, True) for K in (90.0, 120.0))
    assert t["v_mid"] == pytest.approx(c90 - c120) and t["v_mid"] > 0
    assert t["v_exec"] == pytest.approx(black76.price(100.0, 90.0, T, 0.51, True)
                                        - black76.price(100.0, 120.0, T, 0.49, True))
    assert t["tol_tick"] == pytest.approx(0.5 * 100.0 * (0.0005 + 0.0001))


@pytest.mark.parametrize("sigma_fn", [lambda k: 0.5, lambda k: 0.5 - 0.2 * k + 0.8 * k * k])
def test_monotonicity_no_violation_for_smooth_smiles(sigma_fn):
    t = sf.monotonicity_pairs(one_expiry(sigma_fn))
    assert len(t) == 40 and (t["v_mid"] > 0).all() and (t["v_exec"] > 0).all()


def test_monotonicity_jump_detected_and_classified():
    # A far OTM call (k = ln 1.5) quoted 60 vol above its neighbour is worth more than the call one
    # strike lower: C(150) > C(147.5).
    jump = lambda width: one_expiry(lambda k: 0.5 + (0.6 if abs(k - np.log(1.5)) < 1e-9 else 0.0),
                                    width=width)
    t = sf.monotonicity_pairs(jump(0.01))
    bad = t[t["v_mid"] < 0]
    assert list(bad["K2"]) == [150.0] and (bad["v_exec"] < 0).all()
    t_wide = sf.monotonicity_pairs(jump(0.40))
    assert (t_wide.loc[t_wide["K2"] == 150.0, "v_mid"] < 0).all()
    assert (t_wide["v_exec"] >= 0).all()           # same mid violation, inside a wide market


def test_monotonicity_nan_and_short_input():
    g = one_expiry(lambda k: 0.5)
    g.loc[g["K"] == 62.5, "bid_iv"] = np.nan                         # K2 of the first pair
    t = sf.monotonicity_pairs(g)
    assert np.isnan(t.iloc[0]["v_exec"]) and np.isfinite(t.iloc[1:]["v_exec"]).all()
    assert np.isnan(t.iloc[0]["tol_tick"])                           # no coin mid column
    assert sf.monotonicity_pairs(g.head(1)).empty
