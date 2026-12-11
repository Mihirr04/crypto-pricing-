"""src/models/toxic_gbm.py: calibration metrics and LightGBM parameters (no data files)."""
import numpy as np
import pytest

from src.models import toxic_gbm as g


def test_calibration_calibrated_vs_scaled():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.3, 400_000)
    y = (rng.random(len(p)) < p).astype(float)
    c, rel = g.calibration(y, p)
    assert c["ece"] < 0.003 and len(rel) == g.CAL_BINS
    assert c["brier"] == pytest.approx(np.mean(p * (1 - p)), rel=0.02)       # calibrated: E[(p-y)^2] = p(1-p)
    c2, _ = g.calibration(y, 2 * p)                                          # overconfident by 2x
    assert c2["ece"] == pytest.approx(p.mean(), rel=0.05) and c2["brier"] > c["brier"]


def test_lgb_params_leaves_cap():
    assert g.lgb_params(0.1, 4, 200)["num_leaves"] == 15
    assert g.lgb_params(0.1, 6, 200)["num_leaves"] == 63
    assert g.lgb_params(0.1, 8, 200)["num_leaves"] == 63
