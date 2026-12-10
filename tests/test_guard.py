"""src/models/guard.py and its use in step 3: training-only thresholds, firing, fallback."""
import numpy as np
import pytest

from src.models import guard as gd
from src.models import step3 as s3
from src.models import vol_models as vm
from tests.test_step3 import setup  # noqa: F401  (module fixture: shuffled 3-month frame + cache)


def test_thresholds_use_target_rows_and_ignore_nan():
    rv = np.r_[np.arange(100.0), 1e9, np.nan]
    has = np.r_[np.ones(100, bool), False, True]           # the 1e9 row has no target
    q_rv, q_atm = gd.thresholds(rv, rv, has)
    assert q_rv == pytest.approx(np.percentile(np.arange(100.0), 99)) and q_atm == q_rv


def test_mask_and_apply():
    rv = np.array([0.5, 2.0, np.nan, 0.5])
    atm = np.array([0.5, 0.5, 0.5, 3.0])
    m = gd.mask(rv, atm, 1.0, 1.0)
    np.testing.assert_array_equal(m, [False, True, False, True])     # NaN never fires
    out = gd.apply(np.array([1.0, 1.0, 1.0, 1.0]), np.array([9.0, 9.0, 9.0, 9.0]), m)
    np.testing.assert_array_equal(out, [1.0, 9.0, 1.0, 9.0])


def test_step3_guard_thresholds_ignore_test_rows(setup):  # noqa: F811
    df, cache, _ = setup
    fs = s3.folds(cache["t"])
    n = len(cache["order"])
    preds = {"smile_mlp_s0": np.zeros(n)}
    _, tab = s3.guarded(cache, fs, preds, ["smile_mlp_s0"])
    # Blow up every test-month input of the last fold: its thresholds must not move.
    f = fs[-1]
    X = np.array(cache["X"])
    X[f.lo:f.hi, vm.FULL_COLS.index("rv_24h")] *= 100
    c2 = dict(cache, X=X)
    out, tab2 = s3.guarded(c2, fs, preds, ["smile_mlp_s0"])
    a, b = tab[tab.month == f.month].iloc[0], tab2[tab2.month == f.month].iloc[0]
    assert a["q_rv"] == b["q_rv"] and a["q_atm"] == b["q_atm"]
    # Every test row of that fold now fires; guarded prediction = smile there (original order).
    assert (tab2[tab2.month == f.month]["fired_share"] == 1.0).all()
    rows = np.asarray(cache["order"])[f.lo:f.hi]
    np.testing.assert_array_equal(out["smile_mlp_guard_s0"][rows], df["smile_iv"].to_numpy()[rows])
