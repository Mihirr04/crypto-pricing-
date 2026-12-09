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
