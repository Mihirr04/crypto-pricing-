"""src/models/toxic_baselines.py: missing indicator, training-only transforms, logistic fit."""
import numpy as np
import pandas as pd
import pytest

from src.features.toxic_dataset import FEATURES
from src.models import toxic_baselines as tb


def frame(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({c: rng.normal(size=n) for c in FEATURES})
    d["side"] = rng.choice([-1.0, 1.0], n)
    d["is_call"] = rng.random(n) < 0.5
    d["size_ratio"] = rng.lognormal(0, 1, n)
    d["secs_since_last"] = rng.exponential(30, n)
    d.loc[::3, "d_atm_iv_1h"] = np.nan
    d.loc[5, "size_ratio"] = np.nan
    d.loc[7, "perp_ret_5m"] = np.nan
    return d


def test_missing_indicator():
    d = frame()
    out = tb.add_missing_indicator(d)
    np.testing.assert_array_equal(out[tb.MISSING_INDICATOR].to_numpy(), d["d_atm_iv_1h"].isna().astype(float))
    assert out["d_atm_iv_1h"].notna().all()
    assert (out.loc[d["d_atm_iv_1h"].isna(), "d_atm_iv_1h"] == 0).all()
    present = d["d_atm_iv_1h"].notna()
    np.testing.assert_array_equal(out.loc[present, "d_atm_iv_1h"], d.loc[present, "d_atm_iv_1h"])
    assert tb.MISSING_INDICATOR in tb.MODEL_FEATURES and len(tb.MODEL_FEATURES) == len(FEATURES) + 1


def test_design_uses_training_stats_only():
    tr, te = frame(seed=1), frame(seed=2)
    Xtr, prep = tb.design(tr)
    np.testing.assert_allclose(Xtr.mean(axis=0), 0, atol=1e-12)
    te_shift = te.copy()
    te_shift["perp_ret_1m"] += 100.0                                         # a test-only shift
    Xa, _ = tb.design(te, prep)
    Xb, _ = tb.design(te_shift, prep)
    j = tb.MODEL_FEATURES.index("perp_ret_1m")
    np.testing.assert_allclose(Xb[:, j] - Xa[:, j], 100.0 / prep.std[j])     # not re-standardized
    k = tb.MODEL_FEATURES.index("size_ratio")
    assert np.isfinite(Xa).all() and np.isfinite(Xtr).all()                  # every NaN imputed
    assert prep.medians["size_ratio"] == pytest.approx(np.nanmedian(np.log(tr["size_ratio"])))


def test_logistic_recovers_coefficients():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(200_000, 3))
    beta = np.array([-1.5, 0.8, -0.4, 0.0])
    y = (rng.random(len(X)) < 1 / (1 + np.exp(-(beta[0] + X @ beta[1:])))).astype(float)
    est = tb.fit_logistic(X, y)
    np.testing.assert_allclose(est, beta, atol=0.03)
    p = tb.predict_logistic(est, X)
    assert p.mean() == pytest.approx(y.mean(), abs=1e-3)                    # MLE matches the mean


# ---- signed features (fifth round) ----

def test_taker_direction_convention():
    # call buy, call sell, put buy, put sell
    np.testing.assert_array_equal(tb.taker_direction([1, -1, 1, -1], [True, True, False, False]), [1, -1, -1, 1])


def test_signed_features_hand_example():
    # Perp rose 1% in the last minute. Call buyer and put seller trade with the move (+0.01);
    # put buyer and call seller trade against it (-0.01).
    d = pd.DataFrame({"side": [1, -1, 1, -1], "is_call": [True, False, False, True],
                      "perp_ret_1m": 0.01, "perp_ret_5m": -0.02, "flow_imb_5m": 0.5})
    out = tb.add_signed_features(d)
    np.testing.assert_allclose(out["perp_ret_1m_signed"], [0.01, 0.01, -0.01, -0.01])
    np.testing.assert_allclose(out["perp_ret_5m_signed"], [-0.02, -0.02, 0.02, 0.02])
    np.testing.assert_allclose(out["flow_imb_5m_signed"], [0.5, 0.5, -0.5, -0.5])
    np.testing.assert_allclose(out["perp_ret_1m"], 0.01)                     # unsigned kept


def test_feature_sets_and_frame():
    assert tb.SIGNED_FEATURES == tb.MODEL_FEATURES + tb.SIGNED
    d = frame()
    d["is_call"] = np.arange(len(d)) % 2 == 0
    fr = tb.feature_frame(d, tb.SIGNED_FEATURES)
    assert list(fr.columns) == tb.SIGNED_FEATURES
    np.testing.assert_allclose(fr["perp_ret_1m_signed"],
                               d["side"] * np.where(d["is_call"], 1, -1) * d["perp_ret_1m"])
    X, prep = tb.design(d, features=tb.SIGNED_FEATURES)
    assert X.shape == (len(d), len(tb.SIGNED_FEATURES)) and np.isfinite(X).all()
