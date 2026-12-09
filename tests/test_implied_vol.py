"""Unit tests for src/pricing/implied_vol.py."""
import numpy as np
import pytest

from src.pricing import black76
from src.pricing.implied_vol import SIGMA_HI, implied_vol, implied_vol_coin

# Round-trip grid: moneyness K/F from 0.5 to 2, 1 day to 2 years, 10 to 300 vol, r 0 and 5%.
F0 = 100.0
K_GRID = np.array([50.0, 80.0, 95.0, 100.0, 105.0, 125.0, 200.0])
T_GRID = np.array([1 / 365, 7 / 365, 0.25, 1.0, 2.0])
SIG_GRID = np.array([0.1, 0.4, 0.8, 1.5, 3.0])
R_GRID = np.array([0.0, 0.05])


def round_trip_grid():
    K, T, sig, r, call = (a.ravel() for a in np.meshgrid(K_GRID, T_GRID, SIG_GRID, R_GRID,
                                                          [True, False], indexing="ij"))
    F = np.full_like(K, F0)
    price = black76.price(F, K, T, sig, call, r)
    # sigma is only identifiable where the price carries time value above float noise:
    # an OTM-side price below ~1e-12 * F (e.g. 10 vol, 1 day, K/F = 2) is numerically zero.
    otm_price = np.where(K >= F, black76.price(F, K, T, sig, True, r),
                         black76.price(F, K, T, sig, False, r))
    keep = otm_price > 1e-10 * F
    return F[keep], K[keep], T[keep], sig[keep], r[keep], call[keep], price[keep]


def test_round_trip_recovers_sigma():
    F, K, T, sig, r, call, price = round_trip_grid()
    assert len(F) > 500  # most of the 700-point grid is identifiable
    res = implied_vol(price, F, K, T, call, r)
    assert np.all(res.reason == "ok")
    np.testing.assert_allclose(res.sigma, sig, rtol=0, atol=1e-8)


def test_coin_wrapper_round_trip():
    F, K, T, sig, call = 95_000.0, 120_000.0, 30 / 365, 0.55, True
    price_coin = black76.price(F, K, T, sig, call) / F   # verified Deribit conversion, r_coin = 0
    res = implied_vol_coin(price_coin, F, K, T, call)
    assert res.reason == "ok"
    assert res.sigma == pytest.approx(sig, abs=1e-8)


@pytest.mark.parametrize("K, T, sig", [
    (300.0, 0.25, 0.3),       # deep OTM call: vega / F tiny at the guess
    (50.0, 0.25, 0.3),        # deep ITM call, solved as a deep OTM put (time value 4e-6)
    (115.0, 1 / 365, 0.6),    # near expiry, OTM
    (88.0, 1 / 365, 0.6),     # near expiry, ITM
])
def test_hard_cases_use_bisection_and_converge(K, T, sig):
    price = black76.price(F0, K, T, sig, True)
    res = implied_vol(price, F0, K, T, True)
    assert res.reason == "ok"
    assert res.method == "bisection"
    assert res.sigma == pytest.approx(sig, abs=1e-8)


def test_bounds_reasons():
    F, K, T, r = 100.0, 90.0, 0.5, 0.05
    D = np.exp(-r * T)
    prices = np.array([D * 10.0 - 1e-6,   # below discounted intrinsic (call)
                       D * 10.0,          # exactly intrinsic: no time value
                       D * 100.0,         # at the D*F cap
                       D * 100.0 + 1.0])  # above it
    res = implied_vol(prices, F, K, T, True, r)
    assert res.reason.tolist() == ["below_intrinsic", "below_intrinsic", "above_max", "above_max"]
    assert np.all(np.isnan(res.sigma))
    # Puts: lower bound D*(K-F) with K > F, upper bound D*K
    res_p = implied_vol(np.array([D * 5.0 - 1e-6, D * 105.0]), 100.0, 105.0, T, False, r)
    assert res_p.reason.tolist() == ["below_intrinsic", "above_max"]


def test_root_outside_bracket_and_expired():
    # Price implied by sigma above SIGMA_HI: inside no-arb bounds, root outside the bracket.
    p = black76.price(F0, 100.0, 1.0, SIGMA_HI * 1.5, True)
    assert implied_vol(p, F0, 100.0, 1.0, True).reason == "no_convergence"
    # T == 0 with time value: no sigma can produce it.
    res = implied_vol(1.0, F0, 100.0, 0.0, True)
    assert res.reason == "no_convergence" and np.isnan(res.sigma)


def test_vectorized_matches_scalar():
    F, K, T, sig, r, call, price = round_trip_grid()
    price = price.copy()
    price[::7] = 1e6  # mix in above_max rows
    vec = implied_vol(price, F, K, T, call, r)
    for i in range(len(F)):
        one = implied_vol(price[i], F[i], K[i], T[i], call[i], r[i])
        assert one.reason == vec.reason[i] and one.method == vec.method[i]
        assert one.iterations == vec.iterations[i]
        np.testing.assert_equal(one.sigma, vec.sigma[i])


def test_shape_is_preserved():
    price = black76.price(F0, K_GRID[None, :], T_GRID[:, None], 0.5, True)
    res = implied_vol(price, F0, K_GRID[None, :], T_GRID[:, None], True)
    assert res.sigma.shape == (len(T_GRID), len(K_GRID))
