"""src/models/step3.py: time-sorted cache, slice folds, array fits equal DataFrame fits, cap, resume."""
import json

import numpy as np
import pandas as pd
import pytest

from src.models import evaluation as ev
from src.models import step3 as s3
from tests.test_vol_models import frame

DAY = 86_400_000
T0 = int(pd.Timestamp("2026-01-01", tz="UTC").timestamp() * 1000)


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    # 3 months of trades, rows shuffled in time; some targets missing.
    d = tmp_path_factory.mktemp("s3")
    df = frame(6000, seed=2)
    rng = np.random.default_rng(0)
    df["t"] = T0 + np.sort(rng.integers(0, 89 * DAY, len(df)))
    df.loc[rng.random(len(df)) < 0.1, ["smile_resid", "smile_iv"]] = np.nan
    df = df.sample(frac=1.0, random_state=1).reset_index(drop=True)
    df.to_parquet(d / "data.parquet")
    s3.build_cache(d / "data.parquet", d / "cache")
    return df, s3.load_cache(d / "cache"), d


def test_cache_sorted_and_folds_are_slices(setup):
    df, cache, _ = setup
    t = np.asarray(cache["t"])
    assert (np.diff(t) >= 0).all()
    np.testing.assert_array_equal(t, df["t"].to_numpy()[cache["order"]])
    fs = s3.folds(t)
    for f, (month, train, test) in zip(fs, ev.monthly_splits(df["t"])):
        assert f.month == month and f.n_train == train.sum() and f.hi - f.lo == test.sum()
        start = int(pd.Timestamp(month + "-01", tz="UTC").timestamp() * 1000)
        assert (t[:f.n_train] < start - DAY).all() and (t[f.n_train:] >= start - DAY).all()
        assert (t[f.lo:f.hi] >= start).all() and (t[:f.lo] < start).all()


@pytest.mark.parametrize("name", ["smile_ridge", "smile_mlp_s0", "mlp_only_s1"])
def test_array_fit_equals_dataframe_fit(setup, name):
    df, cache, _ = setup
    f = s3.folds(cache["t"])[-1]
    month, train, test = list(ev.monthly_splits(df["t"]))[-1]
    pred, meta = s3.fit_unit(cache, f, name, None)
    m = s3.make_model(name)
    m.fit(df, np.flatnonzero(train))
    want = m.predict(df, np.flatnonzero(test))
    got = np.full(len(df), np.nan)
    got[cache["order"][f.lo:f.hi]] = pred
    np.testing.assert_allclose(got[np.flatnonzero(test)], want, rtol=1e-6, atol=1e-9, equal_nan=True)
    if hasattr(m, "epochs"):                     # same seed -> the very same training run
        assert meta["epochs"] == m.epochs and meta["val_loss"] == m.val_loss


def test_cap_uses_most_recent_rows_only(setup):
    _, cache, d = setup
    f = s3.folds(cache["t"])[-1]
    cap = 1000
    pred, meta = s3.fit_unit(cache, f, "smile_mlp_s0", cap)
    assert meta["train_window_rows"] == cap
    assert meta["train_rows"] == np.isfinite(cache["smile_resid"][f.n_train - cap:f.n_train]).sum()
    # Rows before the window must not matter.
    c2 = {k: np.array(v) for k, v in cache.items()}
    c2["X"][: f.n_train - cap] *= 7
    c2["smile_resid"][: f.n_train - cap] += 1
    pred2, _ = s3.fit_unit(c2, f, "smile_mlp_s0", cap)
    np.testing.assert_array_equal(pred, pred2)


def test_unit_saved_atomically_and_resumable(tmp_path):
    assert not s3.is_done(tmp_path, "2026-01", "m")
    s3.save_unit(tmp_path, "2026-01", "m", np.arange(3.0), {"month": "2026-01", "model": "m"})
    assert s3.is_done(tmp_path, "2026-01", "m")
    s3.unit_paths(tmp_path, "2026-01", "m")[1].unlink()        # crash before the marker
    assert not s3.is_done(tmp_path, "2026-01", "m")


def test_run_key_depends_on_cap(setup):
    _, _, d = setup
    assert s3.run_key(d / "data.parquet", None) != s3.run_key(d / "data.parquet", 1_500_000)
