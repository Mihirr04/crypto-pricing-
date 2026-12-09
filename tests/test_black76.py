"""Unit tests for src/pricing/black76.py."""
import numpy as np
import pytest

from src.pricing import black76 as b76

# Grid used by parity, finite-difference and vectorization tests.
# Covers deep ITM/OTM, short and long expiries, low and crypto-high vols, zero and non-zero r.
F_GRID = np.array([60.0, 90.0, 100.0, 110.0, 160.0])
K_GRID = np.array([100.0])
T_GRID = np.array([7 / 365, 0.25, 1.0, 2.0])
SIG_GRID = np.array([0.2, 0.6, 1.2])
R_GRID = np.array([0.0, 0.05])


def grid():
    F, K, T, sig, r, call = np.meshgrid(F_GRID, K_GRID, T_GRID, SIG_GRID, R_GRID, [True, False],
                                        indexing="ij")
    return F.ravel(), K.ravel(), T.ravel(), sig.ravel(), r.ravel(), call.ravel()


def test_known_value_atm_call():
    # ATM, r=0: C = F [2 N(sigma sqrt T / 2) - 1] = 100 [2 N(0.1) - 1] = 7.9656
    c = b76.price(100.0, 100.0, 1.0, 0.2, True)
    assert round(c, 4) == 7.9656
    assert isinstance(c, float)
    # ATM put equals ATM call when D(F - K) = 0
    assert b76.price(100.0, 100.0, 1.0, 0.2, False) == pytest.approx(c, abs=1e-12)


def test_put_call_parity():
    F, K, T, sig, r, _ = grid()
    C = b76.price(F, K, T, sig, True, r)
    P = b76.price(F, K, T, sig, False, r)
    D = np.exp(-r * T)
    np.testing.assert_allclose(C - P, D * (F - K), atol=1e-10)


def _central(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)


@pytest.mark.parametrize("case", list(zip(*grid())))
def test_greeks_match_finite_differences(case):
    F, K, T, sig, r, call = case
    V = lambda f=F, t=T, s=sig: b76.price(f, K, t, s, call, r)

    # Steps: small enough that O(h^2) truncation is negligible, large enough to avoid
    # float cancellation. Tolerances combine rel=1e-4 with an absolute floor scaled to each
    # Greek's natural size (delta ~ 1, gamma ~ 1/F, vega ~ F sqrt T, theta ~ F sigma / sqrt T),
    # since deep OTM 7-day options have Greeks near 1e-70 where relative error is meaningless.
    hF = 1e-4 * F
    fd_delta = _central(lambda f: V(f=f), F, hF)
    fd_gamma = (V(f=F + hF) - 2 * V() + V(f=F - hF)) / hF**2
    hs = 1e-5
    fd_vega = _central(lambda s: V(s=s), sig, hs)
    hT = 1e-6
    fd_theta = -_central(lambda t: V(t=t), T, hT)  # theta = -dV/dT

    assert b76.delta(F, K, T, sig, call, r) == pytest.approx(fd_delta, rel=1e-4, abs=1e-6)
    assert b76.gamma(F, K, T, sig, r) == pytest.approx(fd_gamma, rel=1e-4, abs=1e-6)
    assert b76.vega(F, K, T, sig, r) == pytest.approx(fd_vega, rel=1e-4, abs=1e-6)
    assert b76.theta(F, K, T, sig, call, r) == pytest.approx(fd_theta, rel=1e-4, abs=1e-5)


def test_greek_unit_scalings():
    args = (105.0, 100.0, 0.5, 0.7)
    assert b76.vega(*args, per_vol_point=True) == pytest.approx(b76.vega(*args) / 100)
    assert b76.theta(*args, True, per_day=True) == pytest.approx(b76.theta(*args, True) / 365)


@pytest.mark.parametrize("F", [80.0, 100.0, 125.0])
@pytest.mark.parametrize("call", [True, False])
@pytest.mark.parametrize("r", [0.0, 0.05])
def test_limits_give_intrinsic(F, call, r):
    K, T = 100.0, 0.5
    intrinsic = max(F - K, 0.0) if call else max(K - F, 0.0)

    # Excess over intrinsic is largest ATM, about 0.4 F sigma sqrt(T), so tolerance is F * s.
    # sigma -> 0 at fixed T: discounted intrinsic D * max(+-(F-K), 0)
    D = np.exp(-r * T)
    for sig in (1e-10, 0.0):
        tol = F * sig * np.sqrt(T) + 1e-12
        assert b76.price(F, K, T, sig, call, r) == pytest.approx(D * intrinsic, abs=tol)

    # T -> 0 at fixed sigma: undiscounted intrinsic (D -> 1)
    for t in (1e-14, 0.0):
        tol = F * 0.8 * np.sqrt(t) + 1e-12
        assert b76.price(F, K, t, 0.8, call, r) == pytest.approx(intrinsic, abs=tol)


def test_degenerate_greeks_are_finite():
    F = np.array([80.0, 100.0, 125.0])
    for g in (b76.delta(F, 100.0, 0.0, 0.5, True), b76.gamma(F, 100.0, 0.0, 0.5),
              b76.vega(F, 100.0, 0.0, 0.5), b76.theta(F, 100.0, 0.0, 0.5, False)):
        assert np.all(np.isfinite(g))
    np.testing.assert_allclose(b76.delta(F, 100.0, 0.0, 0.5, True), [0.0, 0.5, 1.0])


def test_vectorized_matches_scalar_loop():
    F, K, T, sig, r, call = grid()
    funcs = {
        "price": lambda *a: b76.price(*a[:5], r=a[5]),
        "delta": lambda *a: b76.delta(*a[:5], r=a[5]),
        "gamma": lambda f, k, t, s, c, rr: b76.gamma(f, k, t, s, rr),
        "vega": lambda f, k, t, s, c, rr: b76.vega(f, k, t, s, rr),
        "theta": lambda *a: b76.theta(*a[:5], r=a[5]),
    }
    for name, fn in funcs.items():
        vec = fn(F, K, T, sig, call, r)
        loop = np.array([fn(*x) for x in zip(F, K, T, sig, call, r)])
        np.testing.assert_allclose(vec, loop, rtol=0, atol=1e-13, err_msg=name)


def test_rejects_bad_inputs():
    with pytest.raises(ValueError):
        b76.price(-1.0, 100.0, 1.0, 0.2, True)
    with pytest.raises(ValueError):
        b76.price(100.0, 100.0, -1.0, 0.2, True)
