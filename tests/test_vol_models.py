"""src/models/vol_models.py: design matrix, train-only scaling, ridge and MLP behaviour."""
import numpy as np
import pandas as pd
import pytest

from src.models import vol_models as vm


def frame(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    k = rng.normal(0, 0.3, n)
    T = rng.uniform(2, 200, n) / 365
    smile = 0.5 - 0.1 * k + 0.4 * k ** 2
    resid = 0.02 * np.sin(4 * k) + 0.01 * rng.choice([-1, 1], n) + rng.normal(0, 0.002, n)
    df = pd.DataFrame({
        "t": np.arange(n, dtype=np.int64) * 1000, "currency": np.where(rng.random(n) < 0.3, "ETH", "BTC"),
        "k": k, "T": T, "baseline_atm_iv": np.where(rng.random(n) < 0.2, np.nan, 0.5),
        "smile_a": 0.5, "smile_b": -0.1, "smile_c": 0.4, "rv_24h": rng.uniform(0.3, 0.9, n),
        "rr25": np.where(rng.random(n) < 0.2, np.nan, -0.05), "direction_sign": rng.choice([-1, 1], n),
        "smile_iv": smile, "smile_resid": resid})
    df["iv"] = df["smile_iv"] + df["smile_resid"]
    return df


def test_design_columns_and_missing_flags():
    df = frame(50)
    X = vm.design(df)
    assert X.shape == (50, len(vm.FULL_COLS)) and X.dtype == np.float32
    j = vm.FULL_COLS.index
    np.testing.assert_allclose(X[:, j("k_sqrtT")], df["k"] / np.sqrt(df["T"]), rtol=1e-5)
    np.testing.assert_array_equal(X[:, j("miss_baseline")], df["baseline_atm_iv"].isna())
    np.testing.assert_array_equal(X[:, j("is_eth")], df["currency"] == "ETH")


def test_standardizer_uses_train_stats_and_clips():
    tr = np.array([[0.0, 1.0], [2.0, 1.0], [np.nan, 1.0]], np.float32)
    sc = vm.Standardizer().fit(tr)
    assert sc.mean[0] == pytest.approx(1.0) and sc.std[0] == pytest.approx(1.0) and sc.std[1] == 1.0
    z = sc.transform(np.array([[1e6, 5.0], [np.nan, 1.0]], np.float32))
    assert z[0, 0] == vm.CLIP and z[1, 0] == 0.0


@pytest.mark.parametrize("make", [lambda: vm.RidgeModel(),
                                  lambda: vm.MLPModel("m", True, vm.FULL_COLS, seed=0),
                                  lambda: vm.ablation_models()[0]])
def test_fit_uses_training_rows_only(make):
    # Changing every test row (features and targets) must not change the fitted model.
    df = frame(3000)
    train, test = np.arange(2000), np.arange(2000, 3000)
    m1 = make(); m1.fit(df, train)
    df2 = df.copy()
    for c in ("k", "rv_24h", "smile_resid", "iv", "baseline_atm_iv"):
        df2.loc[test, c] = df2.loc[test, c] * 7 + 3
    m2 = make(); m2.fit(df2, train)
    np.testing.assert_array_equal(m1.sc.mean, m2.sc.mean)
    np.testing.assert_allclose(m1.predict(df, train[:200]), m2.predict(df2, train[:200]), rtol=0, atol=0)


def test_ridge_recovers_linear_residual():
    df = frame(5000)
    df["smile_resid"] = 0.01 * df["k"] - 0.02 * df["rv_24h"] + 0.003
    df["iv"] = df["smile_iv"] + df["smile_resid"]
    m = vm.RidgeModel()
    idx = np.arange(5000)
    m.fit(df, idx[:4000])
    pred = m.predict(df, idx[4000:])
    # float32 inputs and the alpha = 1 shrinkage leave about 1e-5 (0.001 vol points)
    np.testing.assert_allclose(pred, df["iv"].to_numpy()[4000:], atol=5e-5)


def test_residual_models_predict_nan_without_smile():
    df = frame(2000)
    df.loc[1990:, "smile_iv"] = np.nan
    m = vm.RidgeModel()
    m.fit(df, np.arange(1500))
    p = m.predict(df, np.arange(1980, 2000))
    assert np.isfinite(p[:10]).all() and np.isnan(p[10:]).all()


def test_mlp_learns_nonlinearity_is_seeded_and_validates_on_latest_rows():
    df = frame(12000, seed=1)
    train, test = np.arange(10000), np.arange(10000, 12000)
    m = vm.MLPModel("m", True, vm.FULL_COLS, seed=0)
    m.fit(df, train)
    y = df["iv"].to_numpy()[test]
    mae = np.abs(m.predict(df, test) - y).mean()
    mae_smile = np.abs(df["smile_iv"].to_numpy()[test] - y).mean()
    assert mae < 0.9 * mae_smile                      # learns part of sin(4k) beyond the smile
    m2 = vm.MLPModel("m", True, vm.FULL_COLS, seed=0)
    m2.fit(df, train)
    np.testing.assert_array_equal(m.predict(df, test), m2.predict(df, test))
    assert 1 <= m.epochs <= vm.MAX_EPOCHS


def test_mlp_validation_split_is_by_time(monkeypatch):
    # Shuffle row order: the validation rows must still be the latest 10% by t.
    df = frame(2000).sample(frac=1.0, random_state=0).reset_index(drop=True)
    seen = {}
    real = vm.split_fit_val
    def spy(rows):
        f, v = real(rows)
        seen["fit_t"], seen["val_t"] = df["t"].to_numpy()[f], df["t"].to_numpy()[v]
        return f, v
    monkeypatch.setattr(vm, "split_fit_val", spy)
    vm.MLPModel("m", True, vm.FULL_COLS, seed=0).fit(df, np.arange(2000))
    fit_t, val_t = seen["fit_t"], seen["val_t"]
    assert len(val_t) == 200 and len(fit_t) == 1800 and fit_t.max() < val_t.min()


def test_huberlin_is_linear_and_recovers_linear_residual(monkeypatch):
    # No hidden layers: the net is one Linear layer, and it fits a linear residual like ridge.
    # Small batch so 3,600 rows give enough optimizer steps (at BATCH=4096 it is 1 step/epoch).
    import torch
    monkeypatch.setattr(vm, "BATCH", 64)
    df = frame(5000)
    df["smile_resid"] = 0.01 * df["k"] - 0.02 * df["rv_24h"] + 0.003
    df["iv"] = df["smile_iv"] + df["smile_resid"]
    names = [m.name for m in vm.ablation_models()]
    assert names == [f"smile_huberlin_s{s}" for s in vm.SEEDS]
    m = vm.ablation_models()[0]
    m.fit(df, np.arange(4000))
    assert [type(l) for l in m.net] == [torch.nn.Linear]
    pred = m.predict(df, np.arange(4000, 5000))
    np.testing.assert_allclose(pred, df["iv"].to_numpy()[4000:], atol=5e-4)
    assert vm.ablation_signature() != vm.signature()
