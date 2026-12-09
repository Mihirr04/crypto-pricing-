"""src/features/forward.py: as-of prices, log-basis forward, interpolation and extrapolation."""
import numpy as np
import pytest

from src.features import forward as fw

H = 3_600_000
Y = fw.MS_PER_YEAR


def series(ts, px):
    return np.asarray(ts, np.int64), np.asarray(px, float)


def test_asof_uses_last_at_or_before_t():
    ts, px = series([10, 20, 30], [1.0, 2.0, 3.0])
    v, t = fw.asof(ts, px, np.array([5, 10, 25, 30, 99]))
    np.testing.assert_array_equal(v[1:], [1.0, 2.0, 3.0, 3.0])
    assert np.isnan(v[0]) and t[0] == -1 and t[2] == 20


def test_own_future_scales_basis_by_perp_move():
    # Future last traded at t0 = 1 h at 101 when perp was 100; perp is 110 at t = 1.5 h.
    t = int(1.5 * H)
    perp = series([0, H, int(1.4 * H)], [100.0, 100.0, 110.0])
    E = t + int(0.25 * Y)
    out = fw.forward(np.array([t]), np.array([E]), np.array([109.0]), perp, {E: series([H], [101.0])})
    assert out["method"][0] == "own"
    assert out["F"][0] == pytest.approx(110.0 * 101.0 / 100.0)
    assert out["basis_age_ms"][0] == pytest.approx(0.5 * H)


def test_interpolation_between_anchor_and_futures():
    t = 10 * H
    perp = series([t], [100.0])
    E1, E2 = t + int(0.1 * Y), t + int(0.3 * Y)
    futs = {E1: series([t], [100.0 * np.exp(0.01)]), E2: series([t], [100.0 * np.exp(0.03)])}
    idx = 100.0 * np.exp(-0.002)                                   # anchor b0 = -0.002
    exp_mid, exp_short = t + int(0.2 * Y), t + int(0.05 * Y)
    out = fw.forward(np.array([t, t]), np.array([exp_mid, exp_short]), np.array([idx, idx]), perp, futs)
    assert list(out["method"]) == ["interp", "interp"]
    np.testing.assert_allclose(np.log(out["F"] / 100.0), [0.02, -0.002 + 0.5 * (0.01 + 0.002)],
                               rtol=1e-6)


def test_extrapolation_is_linear_and_stale_future_unusable():
    t = 10 * H
    perp = series([t - 3 * H, t], [100.0, 100.0])
    E1, E2 = t + int(0.1 * Y), t + int(0.2 * Y)
    futs = {E1: series([t], [100.0 * np.exp(0.01)]),
            E2: series([t - 2 * H], [100.0 * np.exp(0.05)])}       # last trade 2 h old: unusable
    far = t + int(0.4 * Y)
    out = fw.forward(np.array([t, t]), np.array([far, E2]), np.array([100.0, 100.0]), perp, futs)
    # Points: anchor (0, 0) and E1 (0.1, 0.01): slope 0.1 per year.
    assert list(out["method"]) == ["extrap", "extrap"]
    np.testing.assert_allclose(np.log(out["F"] / 100.0), [0.04, 0.02], rtol=1e-6)


def test_anchor_only_and_no_perp():
    t = 10 * H
    out = fw.forward(np.array([t, 5]), np.array([t + H * 48, 5 + H * 48]), np.array([101.0, 101.0]),
                     series([10, t], [100.0, 100.0]), {})
    assert out["method"][0] == "anchor" and out["F"][0] == pytest.approx(101.0)
    assert out["method"][1] == "none" and np.isnan(out["F"][1])


def test_bar_with_last_trade_after_t_is_not_used():
    # A bar that started before t but whose last trade is after t must be ignored.
    t = 10 * H + 300
    perp = series([10 * H - 1000, 10 * H + 900], [100.0, 200.0])   # second bar: last trade at +900 ms
    out = fw.forward(np.array([t]), np.array([t + 48 * H]), np.array([100.0]), perp, {})
    assert out["perp"][0] == 100.0
