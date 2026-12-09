"""Unit tests for src/clean/filters.py, on small hand-built snapshots."""
import numpy as np
import pandas as pd
import pytest

from src.clean import filters as fl
from src.pricing import black76

DAY_MS = 86400 * 1000
OBS_MS = 1_800_000_000_000
F0 = 100_000.0


def quote(K, call, bid, ask, days=30.0, F=F0, run_id=1, ccy="BTC"):
    return {"run_id": run_id, "currency": ccy, "instrument_name": f"X-{K}-{'C' if call else 'P'}",
            "option_type": "call" if call else "put", "strike": K,
            "expiration_ts_ms": OBS_MS + int(days * DAY_MS), "exchange_ts_ms": OBS_MS,
            "bid_price": bid, "ask_price": ask, "mark_price": None, "mark_iv_pct": 50.0,
            "underlying_price": F, "underlying_index": "X", "index_price": F}


def fair(K, call, sigma=0.5, days=30.0, F=F0):
    """Coin price consistent with the verified conversion (r_coin = 0)."""
    return black76.price(F, K, days / 365, sigma, call) / F


def frame(rows):
    return fl.add_basics(pd.DataFrame(rows))


def test_quotes_valid():
    df = frame([quote(100e3, True, 0.01, 0.02), quote(100e3, True, None, 0.02),
                quote(100e3, True, 0.02, 0.02), quote(100e3, True, 0.03, 0.02),
                quote(100e3, True, 0.0, 0.02)])
    assert fl.f_quotes_valid(df).tolist() == [True, False, False, False, False]


def test_min_expiry():
    df = frame([quote(100e3, True, .01, .02, days=0.5), quote(100e3, True, .01, .02, days=1.0),
                quote(100e3, True, .01, .02, days=3.0)])
    assert fl.f_min_expiry(df, min_days=1.0).tolist() == [False, True, True]


def test_otm():
    df = frame([quote(90e3, False, .01, .02), quote(90e3, True, .1, .2),
                quote(100e3, True, .01, .02), quote(100e3, False, .01, .02),
                quote(110e3, True, .01, .02), quote(110e3, False, .1, .2)])
    assert list(fl.f_otm(df)) == [True, False, True, False, True, False]


def test_moneyness_scaled_and_unscaled():
    # T = 0.25: scaled band 1.5 -> |ln K/F| <= 0.75
    df = frame([quote(F0 * np.exp(0.7), True, .01, .02, days=365 * 0.25),
                quote(F0 * np.exp(0.8), True, .01, .02, days=365 * 0.25)])
    assert fl.f_moneyness(df, band=1.5, scale_sqrt_t=True).tolist() == [True, False]
    assert fl.f_moneyness(df, band=0.75, scale_sqrt_t=False).tolist() == [True, False]


def test_rel_spread():
    df = frame([quote(100e3, True, 0.0601, 0.10), quote(100e3, True, 0.059, 0.10)])
    # (0.10-0.0601)/0.08005 = 0.498 passes; (0.10-0.059)/0.0795 = 0.516 fails
    assert fl.f_rel_spread(df, max_rel=0.5).tolist() == [True, False]


def test_parity():
    K = 95e3
    c, p = fair(K, True), fair(K, False)
    h = 0.0005  # half-spread on each side
    rows = [
        quote(K, True, c - h, c + h), quote(K, False, p - h, p + h),              # consistent pair
        quote(105e3, True, fair(105e3, True) + 0.003 - h, fair(105e3, True) + 0.003 + h),
        quote(105e3, False, fair(105e3, False) - h, fair(105e3, False) + h),      # dev 0.003 > 0.001
        quote(110e3, True, fair(110e3, True) - h, fair(110e3, True) + h),        # no put: unchecked
        quote(120e3, True, fair(120e3, True) - h, fair(120e3, True) + h),
        quote(120e3, False, None, 0.3),                                           # put invalid
    ]
    assert fl.f_parity(frame(rows)).tolist() == [True, True, False, False, True, True, True]


def test_parity_threshold_is_executable_arbitrage():
    # dev exactly at (sC + sP) / 2 passes; just beyond fails.
    K, h = 100e3, 0.001
    c, p = fair(K, True), fair(K, False)
    at = frame([quote(K, True, c + 2 * h - h, c + 2 * h + h), quote(K, False, p - h, p + h)])
    beyond = frame([quote(K, True, c + 2.01 * h - h, c + 2.01 * h + h), quote(K, False, p - h, p + h)])
    assert fl.f_parity(at).all()
    assert not fl.f_parity(beyond).any()


def test_parity_pairs_within_snapshot_only():
    K, h = 95e3, 0.0005
    rows = [quote(K, True, fair(K, True) + 0.01 - h, fair(K, True) + 0.01 + h, run_id=1),
            quote(K, False, fair(K, False) - h, fair(K, False) + h, run_id=2)]
    assert fl.f_parity(frame(rows)).tolist() == [True, True]


def test_clean_quotes_waterfall_and_output():
    h = 0.0002
    rows = [
        quote(90e3, False, fair(90e3, False) - h, fair(90e3, False) + h),    # clean OTM put
        quote(90e3, True, fair(90e3, True) - h, fair(90e3, True) + h),       # ITM -> otm filter
        quote(110e3, True, fair(110e3, True) - h, fair(110e3, True) + h),    # clean OTM call
        quote(105e3, True, None, 0.05),                                      # quotes_valid
        quote(105e3, True, 0.01, 0.02, days=0.5),                            # min_expiry
        quote(300e3, True, 1e-4, 2e-4),                                      # moneyness
        quote(108e3, True, 0.005, 0.05),                                     # rel_spread
        quote(120e3, True, 0.90, 0.95),                                      # iv_ok
    ]
    # Last row: OTM call at 0.925 coin mid is below the 1-coin cap but needs sigma > 500%,
    # outside the solver bracket -> reason no_convergence -> removed by iv_ok.
    raw = pd.DataFrame(rows)
    clean, wf = fl.clean_quotes(raw)
    w = wf.iloc[0]
    assert w["rows_in"] == 8
    assert (w["removed_quotes_valid"], w["removed_min_expiry"], w["removed_otm"],
            w["removed_moneyness"], w["removed_rel_spread"], w["removed_parity"],
            w["removed_iv_ok"]) == (1, 1, 1, 1, 1, 0, 1)
    assert w["rows_out"] == 2
    assert w["rows_in"] - sum(w[f"removed_{k}"] for k in fl.FILTER_ORDER) == w["rows_out"]
    assert sorted(clean["K"]) == [90e3, 110e3]
    np.testing.assert_allclose(clean["mid_iv"], 0.5, atol=1e-8)
    for col in ("F", "K", "T", "log_moneyness", "mid", "bid_iv", "ask_iv", "delta", "gamma",
                "vega_per_volpt", "theta_per_day"):
        assert clean[col].notna().all(), col
    assert (clean["bid_iv"] < clean["mid_iv"]).all() and (clean["ask_iv"] > clean["mid_iv"]).all()


def test_clean_snapshot_rejects_multiple_runs():
    raw = pd.DataFrame([quote(90e3, False, .01, .02, run_id=1), quote(90e3, False, .01, .02, run_id=2)])
    with pytest.raises(ValueError):
        fl.clean_snapshot(raw)
